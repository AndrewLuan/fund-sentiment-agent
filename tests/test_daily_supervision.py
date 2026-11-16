"""用临时 SQLite 与可控时钟检查日度反馈版本和事务时间。"""

import sqlite3
import threading
from datetime import datetime, timezone

from fund_research.daily_supervision import refresh
from fund_research.paper import PaperStore


def fixture(tmp_path):
    now = [datetime(2026, 11, 10, 12, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "paper.db", clock=lambda: now[0])
    store.create_account("a", "A", 101)
    with store._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        state = store._load(db, "a")
        state["orders"] = [
            dict(
                order_id="b",
                side="buy",
                status="confirmed",
                fund_code="f",
                units="100",
                execution_date="2026-11-04",
                executed_recorded_at="2026-11-04T12:00:00+00:00",
                confirmed_recorded_at="2026-11-05T12:00:00+00:00",
            )
        ]
        state["lots"] = [
            dict(
                buy_order_id="b", units="100", initial_cost_exact="101", cost_remaining_exact="101"
            )
        ]
        store._save(db, state)
        db.commit()
    nav = dict(fund_code="f", nav_date="2026-11-10", nav="1.2", observed_at=now[0].isoformat())
    coverage = dict(
        fund_code="f",
        from_date="2026-11-04",
        through_date="2026-11-10",
        observed_at=now[0].isoformat(),
        source="synthetic",
        complete=True,
        event_types=["cash_dividend", "share_conversion"],
        share_conversion_verified=True,
        share_conversion_unhandled=False,
    )
    return store, now, nav, coverage


def test_versions_and_late_nav(tmp_path):
    store, now, nav, coverage = fixture(tmp_path)
    first = refresh(store, "a", "b", "2026-11-10", nav, coverage)
    same = refresh(store, "a", "b", "2026-11-10", nav, coverage)
    assert first["version"] == same["version"] == 1 and not same["created"]
    now[0] = datetime(2026, 11, 10, 13, tzinfo=timezone.utc)
    late = dict(nav, nav="1.3", observed_at=now[0].isoformat())
    second = refresh(store, "a", "b", "2026-11-10", late, coverage)
    assert second["version"] == 2 and second["result"]["nav"]["observed_at"] == now[0].isoformat()
    with store._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        state = store._load(db, "a")
        state["lots"][0].update(units="60", cost_remaining_exact="60.6")
        allocation = dict(
            buy_order_id="b",
            units_exact="40",
            allocated_cost_exact="40.4",
            gross_exact="52",
            fee_exact="0",
            net_exact="52",
        )
        state["orders"].append(
            dict(
                order_id="s",
                fund_code="f",
                side="sell",
                status="executed",
                execution_date="2026-11-10",
                executed_recorded_at=now[0].isoformat(),
                units="40",
                fee="0",
                proceeds="52",
                allocations=[allocation],
            )
        )
        store._save(db, state)
        db.commit()
    third = refresh(store, "a", "b", "2026-11-10", late, coverage)
    assert third["version"] == 3 and third["result"]["sale_receivable_exact"] == "52"
    fourth = refresh(
        store, "a", "b", "2026-11-10", late, dict(coverage, source="synthetic-revised")
    )
    assert fourth["version"] == 4
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT count(*) FROM daily_supervision").fetchone()[0] == 4
        assert (
            db.execute("SELECT result_json FROM daily_supervision WHERE version=1").fetchone()[0]
            != db.execute("SELECT result_json FROM daily_supervision WHERE version=3").fetchone()[0]
        )


def test_clock_read_after_write_lock(tmp_path):
    store, now, nav, coverage = fixture(tmp_path)
    called = threading.Event()
    attempting_begin = threading.Event()
    connect = store._connect

    def traced_connect():
        connection = connect()
        connection.set_trace_callback(
            lambda statement: attempting_begin.set() if statement == "BEGIN IMMEDIATE" else None
        )
        return connection

    def clock():
        called.set()
        return now[0]

    store.clock = clock
    db = store._connect()
    db.execute("BEGIN IMMEDIATE")
    result, errors = [], []
    store._connect = traced_connect

    def work():
        try:
            result.append(refresh(store, "a", "b", "2026-11-10", nav, coverage))
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=work)
    thread.start()
    try:
        assert attempting_begin.wait(2)
        assert not called.is_set()
        now[0] = datetime(2026, 11, 10, 13, tzinfo=timezone.utc)
    finally:
        db.rollback()
        db.close()
        thread.join(5)
    assert not thread.is_alive() and not errors
    assert called.is_set() and result[0]["captured_at"] == now[0].isoformat()


def test_source_change_requires_reload(tmp_path, monkeypatch):
    from fund_research import daily_supervision

    store, now, nav, coverage = fixture(tmp_path)
    from pathlib import Path

    original = Path.read_bytes

    def changed(path):
        data = original(path)
        return data + b"changed" if path == Path(daily_supervision.__file__) else data

    monkeypatch.setattr(Path, "read_bytes", changed)
    import pytest

    with pytest.raises(RuntimeError, match="source changed.*reload"):
        refresh(store, "a", "b", "2026-11-10", nav, coverage)
    with sqlite3.connect(store.path) as db:
        assert (
            db.execute(
                "SELECT count(*) FROM sqlite_master WHERE name='daily_supervision'"
            ).fetchone()[0]
            == 0
        )


def test_read_snapshots_consistent_and_isolated(tmp_path):
    import hashlib

    from fund_research.daily_supervision import list_snapshots

    store, now, nav, coverage = fixture(tmp_path)
    store.create_account("other", "Other", 101)
    assert list_snapshots(store.path, "a") == []
    first = refresh(store, "a", "b", "2026-11-10", nav, coverage)
    refresh(store, "a", "b", "2026-11-10", dict(nav, nav="1.3"), coverage)
    with store._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        state = store._load(db, "a")
        state["orders"].append(dict(state["orders"][0], order_id="c"))
        state["lots"].append(dict(state["lots"][0], buy_order_id="c"))
        store._save(db, state)
        state = store._load(db, "other")
        state["orders"] = [
            dict(state_order, order_id="other-buy")
            for state_order in store._load(db, "a")["orders"][:1]
        ]
        state["lots"] = [
            dict(
                buy_order_id="other-buy",
                units="100",
                initial_cost_exact="101",
                cost_remaining_exact="101",
            )
        ]
        store._save(db, state)
        db.commit()
    refresh(store, "a", "c", "2026-11-10", nav, coverage)
    refresh(store, "other", "other-buy", "2026-11-10", nav, coverage)
    before = hashlib.sha256(open(store.path, "rb").read()).hexdigest()
    records = list_snapshots(store.path, "a")
    after = hashlib.sha256(open(store.path, "rb").read()).hexdigest()
    assert before == after
    assert [(r["result"]["buy_order_id"], r["version"]) for r in records] == [
        ("b", 1),
        ("b", 2),
        ("c", 1),
    ]
    assert records[0] == dict(first, created=False)
    assert [r["result"]["buy_order_id"] for r in list_snapshots(store.path, "other")] == [
        "other-buy"
    ]


def test_read_missing_or_invalid_database(tmp_path):
    import pytest

    from fund_research.daily_supervision import list_snapshots

    missing = tmp_path / "absent.db"
    with pytest.raises(ValueError, match="existing"):
        list_snapshots(missing, "a")
    assert not missing.exists()
    invalid = tmp_path / "invalid.db"
    invalid.write_text("invalid")
    with pytest.raises(ValueError, match="invalid"):
        list_snapshots(invalid, "a")


def test_account_and_snapshots_share_read_view(tmp_path, monkeypatch):
    import json

    from fund_research.daily_supervision import read_account_snapshots

    store, now, nav, coverage = fixture(tmp_path)
    with sqlite3.connect(store.path) as setup:
        setup.execute("PRAGMA journal_mode=WAL")
    refresh(store, "a", "b", "2026-11-10", nav, coverage)
    original_connect = sqlite3.connect
    changed = []

    def connect(*args, **kwargs):
        db = original_connect(*args, **kwargs)

        def trace(sql):
            if "SELECT 1 FROM sqlite_master" not in sql or changed:
                return
            changed.append(True)
            with original_connect(store.path) as writer:
                state = json.loads(
                    writer.execute("SELECT state FROM accounts WHERE id='a'").fetchone()[0]
                )
                state["name"] = "updated"
                writer.execute("UPDATE accounts SET state=? WHERE id='a'", (json.dumps(state),))
                writer.execute("""INSERT INTO daily_supervision SELECT account_id, buy_order_id, valuation_date,
                    2, fingerprint, captured_at, method_sha256, input_json, result_json
                    FROM daily_supervision WHERE account_id='a' AND version=1""")

        db.set_trace_callback(trace)
        return db

    monkeypatch.setattr(sqlite3, "connect", connect)
    snapshot = read_account_snapshots(store.path, "a")
    assert changed and snapshot["state"]["name"] == "A"
    assert [row["version"] for row in snapshot["snapshots"]] == [1]
    current = read_account_snapshots(store.path, "a")
    assert current["state"]["name"] == "updated"
    assert [row["version"] for row in current["snapshots"]] == [1, 2]


def test_account_snapshot_missing_and_isolation(tmp_path):
    import pytest

    from fund_research.daily_supervision import read_account_snapshots

    missing = tmp_path / "none.db"
    with pytest.raises(ValueError, match="existing"):
        read_account_snapshots(missing, "a")
    assert not missing.exists()
    store, now, nav, coverage = fixture(tmp_path)
    store.create_account("other", "Other", 1)
    refresh(store, "a", "b", "2026-11-10", nav, coverage)
    other = read_account_snapshots(store.path, "other")
    assert other["state"]["account_id"] == "other" and other["snapshots"] == []


def test_source_without_nav_is_frozen_and_versioned(tmp_path):
    store, now, _, coverage = fixture(tmp_path)
    source = {"path": "synthetic.csv", "sha256": "a" * 64, "observed_at": now[0].isoformat()}
    first = refresh(store, "a", "b", "2026-11-10", None, coverage, source=source)
    assert first["inputs"]["nav"] is None and first["inputs"]["source"] == source
    source["path"] = "changed.csv"
    assert first["inputs"]["source"]["path"] == "synthetic.csv"
    same = refresh(store, "a", "b", "2026-11-10", None, coverage, source=first["inputs"]["source"])
    assert same["version"] == 1 and not same["created"]
    changed = refresh(store, "a", "b", "2026-11-10", None, coverage, source=source)
    assert changed["version"] == 2 and changed["fingerprint"] != first["fingerprint"]
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT count(*) FROM daily_supervision").fetchone()[0] == 2


def test_verify_source_classifies_without_modifying_file(tmp_path):
    import hashlib

    from fund_research.daily_supervision import verify_source

    path = tmp_path / "source.csv"
    path.write_bytes(b"synthetic")
    source = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    assert verify_source(source) == "verified"
    assert verify_source(None) == "missing"
    assert verify_source({"path": str(path), "sha256": "invalid"}) == "invalid"
    path.write_bytes(b"different")
    assert verify_source(source) == "hash_mismatch"
    path.unlink()
    assert verify_source(source) == "missing"


def test_optional_requests_empty_and_account_isolated(tmp_path):
    import json

    from fund_research.daily_supervision import read_account_snapshots

    store, _, _, _ = fixture(tmp_path)
    store.create_account("other", "Other", 1)
    with sqlite3.connect(store.path) as db:
        db.execute(
            "INSERT INTO requests VALUES (?, ?, ?, ?)",
            ("a", "request-a", json.dumps({"fund_code": "f"}), "order-a"),
        )
        db.execute(
            "INSERT INTO requests VALUES (?, ?, ?, ?)",
            ("other", "request-b", json.dumps({"fund_code": "g"}), "order-b"),
        )
    default = read_account_snapshots(store.path, "a")
    assert set(default) == {"state", "snapshots"}
    a = read_account_snapshots(store.path, "a", include_requests=True)
    assert a["requests"] == [
        {"request": "request-a", "payload": {"fund_code": "f"}, "order_id": "order-a"}
    ]
    other = read_account_snapshots(store.path, "other", include_requests=True)
    assert [r["request"] for r in other["requests"]] == ["request-b"]
    store.create_account("empty", "Empty", 1)
    assert read_account_snapshots(store.path, "empty", include_requests=True)["requests"] == []


def test_requests_and_state_share_wal_snapshot(tmp_path, monkeypatch):
    import json

    import fund_research.daily_supervision as daily

    store, _, _, _ = fixture(tmp_path)
    with sqlite3.connect(store.path) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        db.execute(
            "INSERT INTO requests VALUES (?, ?, ?, ?)",
            ("a", "r", json.dumps({"tag": "old"}), "old-order"),
        )
    original_connect = sqlite3.connect
    account_read, writer_done = threading.Event(), threading.Event()
    failures = []

    class CursorProxy:
        def __init__(self, cursor):
            self.cursor = cursor

        def fetchone(self):
            value = self.cursor.fetchone()
            account_read.set()
            assert writer_done.wait(5)
            return value

        def __getattr__(self, name):
            return getattr(self.cursor, name)

    class ConnectionProxy:
        def __init__(self, connection):
            self.connection = connection

        def execute(self, sql, *args):
            cursor = self.connection.execute(sql, *args)
            return CursorProxy(cursor) if sql.startswith("SELECT state FROM accounts") else cursor

        def __getattr__(self, name):
            return getattr(self.connection, name)

    def connect(*args, **kwargs):
        return ConnectionProxy(original_connect(*args, **kwargs))

    def writer():
        try:
            assert account_read.wait(5)
            with original_connect(store.path) as db:
                old = json.loads(
                    db.execute("SELECT state FROM accounts WHERE id='a'").fetchone()[0]
                )
                old["name"] = "new-name"
                db.execute("UPDATE accounts SET state=? WHERE id='a'", (json.dumps(old),))
                db.execute(
                    "UPDATE requests SET payload=?, order_id=? WHERE account='a'",
                    (json.dumps({"tag": "new"}), "new-order"),
                )
        except BaseException as exc:
            failures.append(exc)
        finally:
            writer_done.set()

    monkeypatch.setattr(daily.sqlite3, "connect", connect)
    thread = threading.Thread(target=writer)
    thread.start()
    try:
        view = daily.read_account_snapshots(store.path, "a", include_requests=True)
    finally:
        thread.join(5)
    assert not thread.is_alive() and not failures
    assert view["state"]["name"] == "A"
    assert view["requests"] == [
        {"request": "r", "payload": {"tag": "old"}, "order_id": "old-order"}
    ]
    with original_connect(store.path) as db:
        assert (
            db.execute("SELECT order_id FROM requests WHERE account='a'").fetchone()[0]
            == "new-order"
        )
