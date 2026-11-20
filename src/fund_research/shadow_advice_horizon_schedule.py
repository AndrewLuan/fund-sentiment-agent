# 功能概述：计算逐条影子建议的固定期限退出日期和当前观察阶段。
# 代码库关系：复用已认证的建议绑定、基金开放日历及固定期限协议。
# 输入输出与副作用：只读计算，返回计划日期与真实时钟下的阶段，不提交订单。
# 本机观察和外部日历认证各自保留；已到账收益由独立账本审计确认。

from datetime import datetime
from zoneinfo import ZoneInfo

from . import shadow_advice_horizon_binding as bindings
from . import shadow_advice_horizon_protocol as protocols
from .paper import _instant, _offset, _session
from .shadow_counterfactual_exit import _previous_session

_ZONE = ZoneInfo("Asia/Shanghai")


def schedule(session, binding_id):
    """读取事前协议和建议绑定，按基金规则计算可提交日。"""
    now = _instant(session.clock())
    bound = bindings.read_binding(session, binding_id)
    common = {
        "binding_id": binding_id,
        "scope": "local_shadow_simulation",
        "execution_authorized": False,
        "main_account_win_rate": "excluded",
        "independent_time_authentication": "unknown",
    }
    if bound["status"] != "ready":
        return {**common, "status": "unknown", "reason": "binding_unavailable"}
    item = bound["event"]["identity"]["binding"]
    plan = protocols.read_historical_protocol(session, item["protocol_id"])
    if (
        plan["status"] != "ready"
        or plan["event"]["event_sha256"] != item["protocol_event_sha256"]
        or plan["final_sync_observation"]["sync_observation_sha256"]
        != item["protocol_final_sync_sha256"]
    ):
        return {**common, "status": "unknown", "reason": "protocol_unavailable"}
    policy = protocols._policy(plan["event"]["identity"]["policy"])
    fund = policy.funds[item["fund_code"]]
    entry = datetime.fromisoformat(item["target_date"]).date()
    planned = _offset(entry, policy.holding_sessions, fund.rules)
    first = _previous_session(planned, fund.rules)
    local = now.astimezone(_ZONE)
    today = local.date()
    if today < first:
        phase, effective = "before_submission", None
    elif (
        not _session(today, fund.rules)
        or local.time().replace(tzinfo=None) >= policy.exit_submission_cutoff
    ):
        phase, effective = "waiting_next_open_session", None
    else:
        phase = "submission_window"
        effective = _offset(today, 1, fund.rules)
    after = _instant(session.clock())
    if after < now:
        return {**common, "status": "unknown", "reason": "clock_moved_backwards"}
    observed_local = after.astimezone(_ZONE)
    if observed_local.date() != today or (
        local.time().replace(tzinfo=None)
        < policy.exit_submission_cutoff
        <= observed_local.time().replace(tzinfo=None)
    ):
        return {**common, "status": "unknown", "reason": "submission_window_changed"}
    return {
        **common,
        "status": "scheduled",
        "strategy_account": item["strategy_account"],
        "origin": item["origin"],
        "action": item["action"],
        "fund_code": item["fund_code"],
        "holding_sessions": policy.holding_sessions,
        "entry_target_date": entry.isoformat(),
        "planned_exit_date": planned.isoformat(),
        "first_submission_date": first.isoformat(),
        "observed_at": now.isoformat(),
        "phase": phase,
        "possible_execution_date": effective.isoformat() if effective else None,
        "execution_date_rule": "next_fund_open_session_after_submission_local_date",
        "submission_cutoff": policy.exit_submission_cutoff.isoformat(),
        "submission_timezone": "Asia/Shanghai",
        "execution_price": "official_nav_for_execution_date",
        "submission_precheck": "same_day_official_nav_after_close_required",
        "would_be_delayed": effective > planned if effective else today > first,
        "sell_control_status": "requires_independent_holding_account"
        if item["action"] == "sell"
        else "not_applicable",
        "daily_floating_supervision": "separate",
        "paid_net_profit": "not_yet_audited",
    }
