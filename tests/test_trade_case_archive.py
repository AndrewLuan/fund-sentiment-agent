"""用临时 Ledger、模拟订单和可控时钟检查不可变案例版本。"""

import copy
import os
import threading
from datetime import date, timedelta

import pytest
from filelock import Timeout
from test_live import rig as rig

import fund_research.trade_case_archive as archive


def test_versions_recovery_and_reversion(rig):
    live, clock, market = rig
    live.cycle()
    first = archive.archive_live_trade_cases(live, ["frequency"])
    assert len(first["events"]) == 2
    assert all(x["case"]["label"] == "unknown" for x in first["events"])
    assert archive.archive_live_trade_cases(live, ["frequency"])["events"] == first["events"]
    clock[0] += timedelta(days=1)
    market["last"] = date(2025, 3, 4)
    live.refresh()
    clock[0] += timedelta(days=1)
    market["last"] = date(2025, 3, 5)
    live.refresh()
    with live.paper._connect() as db:
        before = live.paper._load(db, "frequency")
    buy = next(o for o in before["orders"] if o["fund_code"] == "000001")
    live.paper.submit_order(
        "frequency",
        "sale",
        "000001",
        "sell",
        "2025-03-06",
        live.funds["000001"].rules,
        units=buy["units"],
    )
    clock[0] += timedelta(days=1)
    live.paper.advance(
        [dict(fund_code="000001", nav_date="2025-03-06", nav="2", observed_at=clock[0].isoformat())]
    )
    pending = archive.archive_live_trade_cases(live, ["frequency"])
    changed = next(x for x in pending["events"] if x["buy_order_id"] == buy["order_id"])
    prior = next(x for x in first["events"] if x["buy_order_id"] == buy["order_id"])
    assert changed["case"]["status"] == "pending_payment"
    assert changed["previous_event_id"] == prior["event_id"]
    with live.paper._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        live.paper._save(db, before)
        db.commit()
    clock[0] += timedelta(minutes=1)
    reverted = archive.archive_live_trade_cases(live, ["frequency"])
    event = next(x for x in reverted["events"] if x["buy_order_id"] == buy["order_id"])
    assert event["content_sha256"] == prior["content_sha256"]
    assert (
        event["event_id"] != prior["event_id"] and event["previous_event_id"] == changed["event_id"]
    )
    assert len(archive.read_trade_case_archive(live.ledger)) == 4


def test_partial_append_retry_and_future_rejection(rig, monkeypatch):
    live, clock, _ = rig
    live.cycle()
    original = live.ledger._append
    calls = []

    def fail_second(name, item):
        calls.append(item)
        if len(calls) == 2:
            raise RuntimeError("synthetic interruption")
        return original(name, item)

    monkeypatch.setattr(live.ledger, "_append", fail_second)
    with pytest.raises(RuntimeError, match="interruption"):
        archive.archive_live_trade_cases(live, ["frequency"])
    assert len(archive.read_trade_case_archive(live.ledger)) == 1
    monkeypatch.setattr(live.ledger, "_append", original)
    result = archive.archive_live_trade_cases(live, ["frequency"])
    assert len(result["events"]) == len(archive.read_trade_case_archive(live.ledger)) == 2
    original_build = archive.build_live_trade_cases

    def future(*args):
        built = copy.deepcopy(original_build(*args))
        built["generated_at"] = (clock[0] + timedelta(days=1)).isoformat()
        return built

    monkeypatch.setattr(archive, "build_live_trade_cases", future)
    with pytest.raises(ValueError, match="future"):
        archive.archive_live_trade_cases(live, ["frequency"])
    assert len(archive.read_trade_case_archive(live.ledger)) == 2


def test_missing_database_and_cycle_lock(rig):
    live, _, _ = rig
    os.unlink(live.paper.path)
    with pytest.raises(ValueError, match="existing"):
        archive.archive_live_trade_cases(live, ["frequency"])
    assert not os.path.exists(live.paper.path)
    assert not (live.ledger.root / "trade_case_archive.jsonl").exists()
    entered, release = threading.Event(), threading.Event()

    def holder():
        with live.lock:
            entered.set()
            assert release.wait(5)

    thread = threading.Thread(target=holder)
    thread.start()
    try:
        assert entered.wait(5)
        with pytest.raises(Timeout):
            archive.archive_live_trade_cases(live, ["frequency"])
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()


def test_invalid_labels_and_future_availability_do_not_append(rig, monkeypatch):
    live, clock, _ = rig
    live.cycle()
    built = archive.build_live_trade_cases(live, ["frequency"])
    original = copy.deepcopy(built)
    cases = [copy.deepcopy(original["cases"][0])]
    cases[0].update(
        status="completed",
        label="positive",
        final_profit_exact="1",
        verified_snapshot={"fingerprint": "synthetic"},
        label_available_at=(clock[0] + timedelta(days=1)).isoformat(),
    )
    monkeypatch.setattr(
        archive,
        "build_live_trade_cases",
        lambda *args: dict(generated_at=clock[0].isoformat(), cases=cases),
    )
    with pytest.raises(ValueError, match="availability"):
        archive.archive_live_trade_cases(live, ["frequency"])
    cases[0].update(status="holding", label="negative", label_available_at=None)
    with pytest.raises(ValueError, match="unknown"):
        archive.archive_live_trade_cases(live, ["frequency"])
    assert not (live.ledger.root / "trade_case_archive.jsonl").exists()
