"""用临时 SQLite 验证动态基金双账户原子初始化与实际时钟恢复。"""

import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timedelta

import pytest
from test_provisional_comparison_policy import policy

from fund_research import provisional_paired_store as store
from fund_research.paper import PaperStore


def _clock():
    now = [datetime.fromisoformat("2026-01-01T12:00:00+08:00")]
    return now, lambda: now[0]


def _initialize(path, content, clock):
    return store.initialize(
        path,
        protocol=content,
        protocol_event_id="protocol-event",
        protocol_event_sha256="a" * 64,
        clock=clock,
    )


@pytest.mark.parametrize("codes", [["003096"], ["003096", "022653", "023520", "000001"]])
def test_dynamic_funds_atomic_two_accounts_and_idempotent_retry(tmp_path, codes):
    content = policy()
    template = next(iter(content["funds"].values()))
    content["funds"] = {
        code: {**deepcopy(template), "initial_budget": str(1000 + index)}
        for index, code in enumerate(codes)
    }
    now, clock = _clock()
    path = tmp_path / "paired.sqlite3"
    first = _initialize(path, content, clock)
    states = list(first["accounts"].values())
    total = str(sum(1000 + index for index in range(len(codes))))
    assert first["created"] is True
    assert first["timing_status"] == "before_start"
    assert first["identity_authentication"] == "caller_declared"
    assert first["formal_model_authorization"] is False
    assert {state["policy"]["arm"] for state in states} == {"baseline", "candidate"}
    assert all(state["policy"]["kind"] == "paired" and state["cash"] == total for state in states)
    assert "sentiment" not in first["accounts"]
    assert set(PaperStore(path).accounts()) == set(first["accounts"])
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT batch_id, payload FROM paired_valuation_batches").fetchall() == []
    now[0] += timedelta(days=2)
    second = _initialize(path, content, clock)
    assert second["created"] is False
    assert second["observation"] == first["observation"]
    assert store.inspect(path, clock=clock)["identity"] == first["identity"]


def test_changed_policy_and_existing_main_database_are_preserved(tmp_path):
    _, clock = _clock()
    path = tmp_path / "paired.sqlite3"
    content = policy()
    first = _initialize(path, content, clock)
    changed = deepcopy(content)
    changed["funds"]["003096"]["initial_budget"] = "1200"
    with pytest.raises(ValueError, match="identity conflict"):
        _initialize(path, changed, clock)
    assert store.inspect(path, clock=clock)["identity"] == first["identity"]
    main = tmp_path / "main.sqlite3"
    PaperStore(main).create_account("sentiment", "sentiment", "10000")
    with sqlite3.connect(main) as db:
        before = list(db.iterdump())
    with pytest.raises(ValueError):
        _initialize(main, content, clock)
    with sqlite3.connect(main) as db:
        assert list(db.iterdump()) == before
    link = tmp_path / "link.sqlite3"
    link.symlink_to(main)
    with pytest.raises(ValueError, match="symlink"):
        _initialize(link, content, clock)


def test_late_new_initialization_preserves_absence(tmp_path):
    now, clock = _clock()
    now[0] += timedelta(days=2)
    path = tmp_path / "paired.sqlite3"
    with pytest.raises(ValueError, match="already started"):
        _initialize(path, policy(), clock)
    assert not path.exists()


def test_interrupted_directory_sync_recovers_actual_observation_time(tmp_path, monkeypatch):
    now, clock = _clock()
    path = tmp_path / "paired.sqlite3"
    original = store._sync_file_and_directory
    seen = []

    def interrupted(target):
        seen.append(target)
        if len(seen) == 1:
            raise OSError("synthetic directory sync failure")
        return original(target)

    monkeypatch.setattr(store, "_sync_file_and_directory", interrupted)
    with pytest.raises(OSError, match="synthetic directory"):
        _initialize(path, policy(), clock)
    assert store.inspect(path, clock=clock)["timing_status"] == "unknown"
    now[0] += timedelta(days=2)
    recovered = _initialize(path, policy(), clock)
    assert recovered["created"] is False
    assert recovered["timing_status"] == "after_start"
    assert datetime.fromisoformat(recovered["observation"]["observed_at"]) == now[0]
    assert _initialize(path, policy(), clock)["observation"] == recovered["observation"]


@pytest.mark.parametrize("change", ["account", "request", "valuation"])
def test_missing_first_observation_rejects_prior_account_activity(tmp_path, monkeypatch, change):
    _, clock = _clock()
    path = tmp_path / "paired.sqlite3"
    original = store._sync_file_and_directory

    def fail_sync(_path):
        raise OSError("synthetic sync failure")

    monkeypatch.setattr(store, "_sync_file_and_directory", fail_sync)
    with pytest.raises(OSError, match="synthetic sync"):
        _initialize(path, policy(), clock)
    monkeypatch.setattr(store, "_sync_file_and_directory", original)
    with sqlite3.connect(path) as db:
        account_id, raw = db.execute(
            "SELECT id, state FROM accounts ORDER BY id LIMIT 1"
        ).fetchone()
        if change == "account":
            state = json.loads(raw)
            state["cash"] = "1"
            db.execute(
                "UPDATE accounts SET state = ? WHERE id = ?", (json.dumps(state), account_id)
            )
        elif change == "request":
            db.execute(
                "INSERT INTO requests VALUES (?, ?, ?, ?)", (account_id, "request", "{}", "order")
            )
        else:
            db.execute("INSERT INTO paired_valuation_batches VALUES (?, ?)", ("batch", "{}"))
        db.commit()
        before = list(db.iterdump())
    reason = (
        "paper request and order identity mismatch"
        if change == "request"
        else "changed before initialization observation"
    )
    with pytest.raises(ValueError, match=reason):
        _initialize(path, policy(), clock)
    with sqlite3.connect(path) as db:
        assert list(db.iterdump()) == before
        assert (
            db.execute("SELECT COUNT(*) FROM paired_initialization_observations").fetchone()[0] == 0
        )


def test_existing_observation_allows_subsequent_account_changes(tmp_path):
    _, clock = _clock()
    path = tmp_path / "paired.sqlite3"
    original = _initialize(path, policy(), clock)
    account_id = next(iter(original["accounts"]))
    with sqlite3.connect(path) as db:
        state = original["accounts"][account_id]
        state["cash"] = "1"
        db.execute("UPDATE accounts SET state = ? WHERE id = ?", (json.dumps(state), account_id))
    recovered = _initialize(path, policy(), clock)
    assert recovered["created"] is False
    assert recovered["accounts"][account_id]["cash"] == "1"
    assert recovered["observation"] == original["observation"]


def test_valid_paperstore_order_remains_readable_and_idempotent(tmp_path):
    now, clock = _clock()
    path = tmp_path / "paired.sqlite3"
    initial = _initialize(path, policy(), clock)
    account_id = next(iter(initial["accounts"]))
    now[0] = datetime.fromisoformat("2026-01-02T20:30:00+08:00")
    paper = PaperStore(path, clock=clock)
    kwargs = dict(
        account_id=account_id,
        request_id="synthetic-request",
        fund_code="003096",
        side="buy",
        execution_date="2026-01-05",
        rules=policy()["funds"]["003096"]["rules"],
        amount="100",
        prediction_id="prediction",
    )
    order = paper.submit_order(**kwargs)
    assert store.inspect(path, clock=clock)["accounts"][account_id]["orders"] == [order]
    assert paper.submit_order(**kwargs)["order_id"] == order["order_id"]
    assert _initialize(path, policy(), clock)["accounts"][account_id]["orders"] == [order]


def test_changed_requests_schema_and_duplicate_key_are_rejected(tmp_path):
    _, clock = _clock()
    path = tmp_path / "paired.sqlite3"
    initial = _initialize(path, policy(), clock)
    account_id = next(iter(initial["accounts"]))
    with sqlite3.connect(path) as db:
        db.execute("DROP TABLE requests")
        db.execute(
            "CREATE TABLE requests (account TEXT, request TEXT, payload TEXT, order_id TEXT)"
        )
        db.executemany(
            "INSERT INTO requests VALUES (?, ?, ?, ?)",
            [(account_id, "duplicate", "{}", "one"), (account_id, "duplicate", "{}", "two")],
        )
    with pytest.raises(ValueError, match="requests schema"):
        store.inspect(path, clock=clock)


@pytest.mark.parametrize("table", ["accounts", "requests"])
def test_trigger_on_paper_tables_is_rejected(tmp_path, table):
    _, clock = _clock()
    path = tmp_path / "paired.sqlite3"
    _initialize(path, policy(), clock)
    with sqlite3.connect(path) as db:
        db.execute(f"CREATE TRIGGER altered AFTER UPDATE ON {table} BEGIN SELECT 1; END")
    with pytest.raises(ValueError, match="schema"):
        store.inspect(path, clock=clock)


def test_orphan_request_and_unlinked_order_are_rejected(tmp_path):
    now, clock = _clock()
    path = tmp_path / "paired.sqlite3"
    initial = _initialize(path, policy(), clock)
    account_id = next(iter(initial["accounts"]))
    now[0] = datetime.fromisoformat("2026-01-02T20:30:00+08:00")
    paper = PaperStore(path, clock=clock)
    paper.submit_order(
        account_id=account_id,
        request_id="synthetic-request",
        fund_code="003096",
        side="buy",
        execution_date="2026-01-05",
        rules=policy()["funds"]["003096"]["rules"],
        amount="100",
        prediction_id="prediction",
    )
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM requests WHERE request='synthetic-request'")
    with pytest.raises(ValueError, match="request and order identity"):
        store.inspect(path, clock=clock)


def test_failure_before_atomic_link_leaves_no_partial_database(tmp_path, monkeypatch):
    _, clock = _clock()
    path = tmp_path / "paired.sqlite3"

    def fail(*_args, **_kwargs):
        raise OSError("synthetic link failure")

    monkeypatch.setattr(store.os, "link", fail)
    with pytest.raises(OSError, match="synthetic link"):
        _initialize(path, policy(), clock)
    assert not path.exists()
    assert not list(tmp_path.glob(".provisional-paired-*"))


def test_existing_file_replacement_before_write_does_not_modify_other_store(tmp_path, monkeypatch):
    _, clock = _clock()
    first = tmp_path / "first.sqlite3"
    second = tmp_path / "second.sqlite3"
    _initialize(first, policy(), clock)
    _initialize(second, policy(), clock)
    before = second.read_bytes()
    original = store._sync_file_and_directory

    def replace_after_sync(target):
        result = original(target)
        first.unlink()
        first.symlink_to(second)
        return result

    monkeypatch.setattr(store, "_sync_file_and_directory", replace_after_sync)
    with pytest.raises(ValueError, match="identity changed"):
        _initialize(first, policy(), clock)
    assert second.read_bytes() == before


def test_regular_file_replacement_after_final_sync_is_rejected(tmp_path, monkeypatch):
    _, clock = _clock()
    first = tmp_path / "first.sqlite3"
    second = tmp_path / "second.sqlite3"
    original = _initialize(first, policy(), clock)
    replacement = _initialize(second, policy(), clock)
    assert original["initialization_id"] != replacement["initialization_id"]
    sync = store._sync_file_and_directory
    calls = 0

    def replace_after_final_sync(target):
        nonlocal calls
        calls += 1
        result = sync(target)
        if calls == 2:
            os.replace(second, first)
        return result

    monkeypatch.setattr(store, "_sync_file_and_directory", replace_after_final_sync)
    with pytest.raises(ValueError, match="file identity changed"):
        _initialize(first, policy(), clock)


def test_inspect_detects_regular_file_replacement_during_read(tmp_path, monkeypatch):
    _, clock = _clock()
    first = tmp_path / "first.sqlite3"
    second = tmp_path / "second.sqlite3"
    _initialize(first, policy(), clock)
    _initialize(second, policy(), clock)
    original_inspect = store._inspect_db

    def replace_after_read(db, **kwargs):
        result = original_inspect(db, **kwargs)
        os.replace(second, first)
        return result

    monkeypatch.setattr(store, "_inspect_db", replace_after_read)
    with pytest.raises(ValueError, match="file identity changed"):
        store.inspect(first, clock=clock)


def test_concurrent_initializers_reuse_one_complete_database(tmp_path):
    _, clock = _clock()
    path = tmp_path / "paired.sqlite3"
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda _: _initialize(path, policy(), clock), range(4)))
    assert sum(result["created"] for result in results) == 1
    assert len({result["initialization_id"] for result in results}) == 1
    assert len({result["observation"]["sha256"] for result in results}) == 1
    assert len(store.inspect(path, clock=clock)["accounts"]) == 2


def test_account_or_observation_tampering_fails_closed(tmp_path):
    _, clock = _clock()
    path = tmp_path / "paired.sqlite3"
    initial = _initialize(path, policy(), clock)
    with sqlite3.connect(path) as db:
        account_id = next(iter(initial["accounts"]))
        state = initial["accounts"][account_id]
        state["initial_cash"] = "1"
        db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), account_id))
    with pytest.raises(ValueError, match="account identity"):
        store.inspect(path, clock=clock)
