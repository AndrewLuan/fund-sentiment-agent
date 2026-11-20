"""离线合成验证逐建议影子协议的自动事前准备。"""

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from threading import Event

from test_shadow_advice_horizon_protocol import configured as configured

from fund_research import shadow_advice_horizon_defaults as defaults
from fund_research import shadow_advice_horizon_protocol as plans


def test_defaults_freeze_future_and_keep_existing_configuration(configured):
    live, clock, _ = configured
    clock[0] = clock[0].replace(hour=20, minute=0)
    first = defaults.prepare_default_protocol(live)
    assert first["status"] == "ready" and first["created"] is True
    policy = first["event"]["identity"]["policy"]
    assert policy["holding_sessions"] == 10
    assert first["first_forecast_at"].startswith("2025-03-03T20:30")
    assert first["next_forecast_is_today"] is True
    assert first["effective_start_at"].startswith("2025-03-03T20:20")
    assert policy["start_at"].startswith("2025-03-03T20:20")
    assert set(policy["funds"]) == set(live.funds)
    again = defaults.prepare_default_protocol(live, {"holding_sessions": 20})
    assert again["status"] == "ready" and again["created"] is False
    assert again["protocol_id"] == first["protocol_id"] and again["configuration_changed"] is True
    assert len(live.ledger._read(plans._EVENTS)) == 1


def test_defaults_skip_weekend_and_configured_fund_closure(configured):
    live, clock, _ = configured
    clock[0] = clock[0].replace(day=7, hour=20, minute=25)
    live.funds["000001"].rules.closed_dates.append(date(2025, 3, 10))
    _, _, forecast = defaults.windows._next_window(
        live, clock[0], defaults.windows.MissingPolicyDefaults()
    )
    assert forecast.isoformat().startswith("2025-03-11T20:30")
    # 账户初始化后改基金规则应保持不可用，避免错用旧账户身份。
    assert defaults.prepare_default_protocol(live)["status"] == "unknown"


def test_interrupted_plan_stays_unknown_without_duplicate(configured, monkeypatch):
    live, clock, _ = configured
    clock[0] = clock[0].replace(hour=20, minute=0)
    append = live.ledger._append

    def interrupted(name, value):
        append(name, value)
        if name == plans._OBSERVATIONS:
            raise OSError("synthetic interruption")

    monkeypatch.setattr(live.ledger, "_append", interrupted)
    first = defaults.prepare_default_protocol(live)
    assert first["status"] == "unknown"
    monkeypatch.setattr(live.ledger, "_append", append)
    second = defaults.prepare_default_protocol(live)
    assert second["status"] == "unknown" and second["reason"] == "protocol_observation_incomplete"
    assert len(live.ledger._read(plans._EVENTS)) == 1


def test_next_day_gets_new_future_window(configured):
    live, clock, _ = configured
    clock[0] = clock[0].replace(hour=20, minute=0)
    first = defaults.prepare_default_protocol(live, {"window_days": 1})
    assert first["status"] == "ready"
    clock[0] += timedelta(hours=2)
    second = defaults.prepare_default_protocol(live, {"window_days": 1})
    assert second["status"] == "ready" and second["created"]
    assert first["protocol_id"] != second["protocol_id"]
    assert second["first_forecast_at"].startswith("2025-03-04T20:30")
    assert second["effective_start_at"].startswith("2025-03-04T20:20")


def test_first_start_at_forecast_time_only_prepares_a_future_window(configured):
    live, clock, _ = configured
    clock[0] = clock[0].replace(hour=20, minute=30)
    result = defaults.prepare_default_protocol(live)
    assert result["status"] == "ready"
    assert result["next_forecast_is_today"] is False
    assert result["next_forecast_at"].startswith("2025-03-04T20:30")
    assert result["effective_start_at"].startswith("2025-03-04T20:20")
    assert not live.ledger._read("shadow_advice_horizon_bindings")


def test_parallel_default_preparations_share_one_window(configured, monkeypatch):
    live, clock, _ = configured
    clock[0] = clock[0].replace(hour=20, minute=0)
    entered, release, attempted = Event(), Event(), Event()
    next_window = defaults.windows._next_window

    def paused(*args):
        entered.set()
        assert release.wait(timeout=10)
        return next_window(*args)

    monkeypatch.setattr(defaults.windows, "_next_window", paused)

    def compete():
        attempted.set()
        return defaults.prepare_default_protocol(live)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(defaults.prepare_default_protocol, live)
        assert entered.wait(timeout=5)
        second = pool.submit(compete)
        try:
            assert attempted.wait(timeout=5)
        finally:
            release.set()
        a, b = first.result(timeout=30), second.result(timeout=30)
    assert a["status"] == "ready"
    if b["status"] == "waiting":
        assert b["reason"] == "protocol_locked"
        b = defaults.prepare_default_protocol(live)
    assert b["status"] == "ready" and a["protocol_id"] == b["protocol_id"]
    assert len(live.ledger._read(plans._EVENTS)) == 1
