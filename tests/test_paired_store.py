"""临时数据库验证配对账户原子初始化与身份隔离。"""

import sqlite3
from copy import deepcopy

import pytest
from test_paired_portfolio_protocol import protocol

from fund_research import paired_store
from fund_research.paper import PaperStore


def initialize(path, content=None):
    return paired_store.initialize(
        path,
        protocol=content or protocol(),
        protocol_event_id="event",
        protocol_event_sha256="a" * 64,
    )


def test_atomic_initialization_and_retry(tmp_path):
    path = tmp_path / "paired.sqlite"
    first = initialize(path)
    assert first["created"] and first["execution_authorized"] is False
    states = list(first["accounts"].values())
    assert len(states) == 2 and {s["policy"]["arm"] for s in states} == {"candidate", "baseline"}
    assert {s["cash"] for s in states} == {"3000"}
    assert paired_store.inspect(path)["identity"] == first["identity"]
    assert set(PaperStore(path).accounts()) == set(first["accounts"])
    assert not initialize(path)["created"]
    changed = deepcopy(protocol())
    changed["funds"]["003096"]["initial_budget"] = "900"
    with pytest.raises(ValueError, match="conflict"):
        initialize(path, changed)
    assert paired_store.inspect(path)["identity"] == first["identity"]


def test_existing_main_database_unchanged_and_symlink_rejected(tmp_path):
    main = tmp_path / "main.sqlite"
    store = PaperStore(main)
    store.create_account("main", "main", "100")
    with sqlite3.connect(main) as db:
        before = list(db.iterdump())
    with pytest.raises(ValueError):
        initialize(main)
    with sqlite3.connect(main) as db:
        assert list(db.iterdump()) == before
    symlink = tmp_path / "link.sqlite"
    symlink.symlink_to(main)
    with pytest.raises(ValueError, match="symlink"):
        initialize(symlink)
    assert not (tmp_path / "absent.sqlite").exists()
    with pytest.raises(ValueError):
        paired_store.inspect(tmp_path / "absent.sqlite")
    assert not (tmp_path / "absent.sqlite").exists()


def test_interruption_rolls_back_both_accounts(tmp_path, monkeypatch):
    path = tmp_path / "paired.sqlite"

    original = paired_store.json.dumps

    def fail(value, *args, **kwargs):
        if isinstance(value, dict) and value.get("policy", {}).get("arm") == "baseline":
            raise RuntimeError("interrupted")
        return original(value, *args, **kwargs)

    monkeypatch.setattr(paired_store.json, "dumps", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        initialize(path)
    assert not path.exists()
    with pytest.raises(ValueError):
        paired_store.inspect(path)


def test_tampered_account_identity_rejected(tmp_path):
    import json

    path = tmp_path / "paired.sqlite"
    first = initialize(path)
    key = next(iter(first["accounts"]))
    with sqlite3.connect(path) as db:
        state = first["accounts"][key]
        state["initial_cash"] = "1"
        db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), key))
    with pytest.raises(ValueError, match="identity invalid"):
        paired_store.inspect(path)


def test_replacement_during_write_never_touches_other_db(tmp_path, monkeypatch):
    import os

    path = tmp_path / "paired.sqlite"
    victim = tmp_path / "victim.sqlite"
    main = PaperStore(victim)
    main.create_account("main", "main", "100")
    with sqlite3.connect(victim) as db:
        before = list(db.iterdump())
    original = os.write

    def swap(fd, data):
        path.unlink()
        path.symlink_to(victim)
        return original(fd, data)

    monkeypatch.setattr(paired_store.os, "write", swap)
    with pytest.raises(ValueError, match="identity changed"):
        initialize(path)
    with sqlite3.connect(victim) as db:
        assert list(db.iterdump()) == before


def test_concurrent_initialization_reports_retryable_then_recovers(tmp_path, monkeypatch):
    import threading

    path = tmp_path / "paired.sqlite"
    entered, release = threading.Event(), threading.Event()
    original = paired_store.os.write

    def pause(fd, data):
        entered.set()
        assert release.wait(5)
        return original(fd, data)

    monkeypatch.setattr(paired_store.os, "write", pause)
    errors = []

    def run():
        try:
            initialize(path)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert entered.wait(5)
        with pytest.raises(paired_store.PairedStoreUnavailable, match="retry"):
            initialize(path)
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive() and errors == []
    assert not initialize(path)["created"]
