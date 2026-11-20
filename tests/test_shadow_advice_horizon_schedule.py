"""离线核对固定期限提交窗口；不创建模拟订单。"""

from datetime import date, datetime, time, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from test_shadow_advice_horizon_binding import bound as bound
from test_shadow_advice_horizon_protocol import configured as configured

from fund_research import shadow_advice_horizon_schedule as schedules
from fund_research.paper import FundRules, _offset


def test_fixed_open_session_schedule_and_no_orders(bound):
    live, clock, _, _, binding = bound
    result = schedules.schedule(live, binding["binding_id"])
    entry = datetime.fromisoformat(result["entry_target_date"]).date()
    rules = live.funds[result["fund_code"]].rules
    assert result["planned_exit_date"] == _offset(entry, 10, rules).isoformat()
    assert result["phase"] == "before_submission"
    assert result["execution_authorized"] is False
    assert result["main_account_win_rate"] == "excluded"
    before = live.paper.report("frequency", [])["orders"]
    first = datetime.fromisoformat(result["first_submission_date"]).date()
    clock[0] = datetime.combine(first, time(20, 30), ZoneInfo("Asia/Shanghai"))
    due = schedules.schedule(live, binding["binding_id"])
    assert due["phase"] == "submission_window"
    assert due["possible_execution_date"] == result["planned_exit_date"]
    assert due["would_be_delayed"] is False
    clock[0] += timedelta(minutes=15)
    assert schedules.schedule(live, binding["binding_id"])["phase"] == "waiting_next_open_session"
    assert live.paper.report("frequency", [])["orders"] == before


def test_clock_crossing_submission_cutoff_stays_unknown(bound, monkeypatch):
    live, clock, _, _, binding = bound
    prior = schedules.schedule(live, binding["binding_id"])
    day = datetime.fromisoformat(prior["first_submission_date"]).date()
    clock[0] = datetime.combine(day, time(20, 44, 59), ZoneInfo("Asia/Shanghai"))
    read = schedules.bindings.read_binding

    def crossing(*args, **kwargs):
        result = read(*args, **kwargs)
        clock[0] += timedelta(seconds=2)
        return result

    monkeypatch.setattr(schedules, "bindings", SimpleNamespace(read_binding=crossing))
    result = schedules.schedule(live, binding["binding_id"])
    assert result["status"] == "unknown"
    assert result["reason"] == "submission_window_changed"


def test_target_date_uses_fund_closure_and_weekend():
    rules = FundRules(
        calendar="XSHG",
        closed_dates=[date(2025, 3, 10)],
        purchase_fee_rate=0,
        redemption_fee_bands=[{"max_days": None, "fee_rate": 0}],
        confirmation_sessions=1,
        redemption_payment_sessions=2,
    )
    assert _offset(date(2025, 3, 7), 1, rules) == date(2025, 3, 11)


def test_delayed_morning_submission_uses_next_open_session(bound):
    live, clock, _, _, binding = bound
    initial = schedules.schedule(live, binding["binding_id"])
    rules = live.funds[initial["fund_code"]].rules
    first = datetime.fromisoformat(initial["first_submission_date"]).date()
    following = _offset(first, 1, rules)
    clock[0] = datetime.combine(following, time(8, 30), ZoneInfo("Asia/Shanghai"))
    result = schedules.schedule(live, binding["binding_id"])
    assert result["phase"] == "submission_window"
    assert result["would_be_delayed"] is True
    assert result["possible_execution_date"] == _offset(following, 1, rules).isoformat()
    assert result["execution_date_rule"] == "next_fund_open_session_after_submission_local_date"
    assert result["execution_price"] == "official_nav_for_execution_date"
    assert result["submission_precheck"] == "same_day_official_nav_after_close_required"
