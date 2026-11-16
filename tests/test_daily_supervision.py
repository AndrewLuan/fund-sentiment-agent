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
