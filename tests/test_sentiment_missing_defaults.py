"""通过合成账户验证缺证默认政策的开放日、并发与中断恢复。"""

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from threading import Event

import pytest
import test_live
from filelock import Timeout

from fund_research import sentiment_missing_defaults as defaults
from fund_research import sentiment_missing_policy as policy


def test_prepare_before_forecast_is_idempotent_and_preserves_frozen_action(tmp_path):
    live, clock, _ = test_live.rig.__wrapped__(tmp_path)
    clock[0] = clock[0].replace(hour=20, minute=0)
    live.initialize()
    first = defaults.prepare_missing_policy(live, {})
    assert first["status"] == "ready" and first["created"]
    assert first["window"]["action"] == "baseline"
    assert first["first_forecast_at"].startswith("2025-03-03T20:30")
    second = defaults.prepare_missing_policy(live, {"action": "hold"})
    assert not second["created"] and second["policy_id"] == first["policy_id"]
    assert second["window"]["action"] == "baseline" and second["configuration_changed"]
    assert len(live.ledger._read(policy._EVENTS)) == 1


def test_next_common_open_day_skips_weekend_and_fund_closure(tmp_path):
    live, clock, _ = test_live.rig.__wrapped__(tmp_path)
    clock[0] = clock[0].replace(day=7, hour=20, minute=25)
    live.funds["000001"].rules.closed_dates.append(date(2025, 3, 10))
    live.initialize()
    result = defaults.prepare_missing_policy(live, {})
    assert result["first_forecast_at"].startswith("2025-03-11T20:30")
    assert result["window"]["start_at"].startswith("2025-03-11T20:20")


def test_incomplete_policy_stays_waiting_without_new_record(tmp_path, monkeypatch):
    live, clock, _ = test_live.rig.__wrapped__(tmp_path)
    clock[0] = clock[0].replace(hour=20, minute=0)
    live.initialize()
    append = live.ledger._append

    def interrupted(name, item):
        append(name, item)
        if name == policy._OBSERVATIONS:
            raise OSError("synthetic interruption")

    monkeypatch.setattr(live.ledger, "_append", interrupted)
    with pytest.raises(OSError, match="interruption"):
        defaults.prepare_missing_policy(live, {})
    monkeypatch.setattr(live.ledger, "_append", append)
    result = defaults.prepare_missing_policy(live, {})
    assert result["status"] == "waiting" and result["reason"] == "existing_policy_incomplete"
    assert len(live.ledger._read(policy._EVENTS)) == 1
    assert not live.ledger._read(policy._FINALS)


def test_competing_preparations_freeze_one_policy(tmp_path, monkeypatch):
    live, clock, _ = test_live.rig.__wrapped__(tmp_path)
    clock[0] = clock[0].replace(hour=20, minute=0)
    live.initialize()
    entered, release = Event(), Event()
    next_window = defaults._next_window

    def paused(*args):
        entered.set()
        assert release.wait(timeout=10)
        return next_window(*args)

    monkeypatch.setattr(defaults, "_next_window", paused)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(defaults.prepare_missing_policy, live, {})
        assert entered.wait(timeout=5)
        competing = pool.submit(defaults.prepare_missing_policy, live, {})
        try:
            with pytest.raises(Timeout):
                competing.result(timeout=5)
        finally:
            release.set()
        saved = first.result(timeout=10)
    recovered = defaults.prepare_missing_policy(live, {})
    assert saved["created"] and not recovered["created"]
    assert saved["policy_id"] == recovered["policy_id"]
    assert len(live.ledger._read(policy._EVENTS)) == 1


def test_expired_policy_gets_future_replacement(tmp_path):
    live, clock, _ = test_live.rig.__wrapped__(tmp_path)
    clock[0] = clock[0].replace(hour=20, minute=0)
    live.initialize()
    first = defaults.prepare_missing_policy(live, {"window_days": 1})
    clock[0] += timedelta(days=2)
    second = defaults.prepare_missing_policy(live, {"action": "hold"})
    assert second["created"] and second["policy_id"] != first["policy_id"]
    assert second["window"]["action"] == "hold"


def test_prepare_successor_before_active_window_ends(tmp_path):
    live, clock, _ = test_live.rig.__wrapped__(tmp_path)
    clock[0] = clock[0].replace(hour=20, minute=0)
    live.initialize()
    first = defaults.prepare_missing_policy(live, {"window_days": 1})
    clock[0] = (clock[0] + timedelta(days=1)).replace(hour=8, minute=30)
    successor = defaults.prepare_missing_policy(live, {"window_days": 1})
    assert successor["created"] and successor["active_policy_id"] == first["policy_id"]
    assert successor["window"]["start_at"] == first["window"]["end_at"]
    assert successor["next_forecast_covered"] is True
    repeated = defaults.prepare_missing_policy(live, {"window_days": 1})
    assert not repeated["created"] and repeated["policy_id"] == successor["policy_id"]
