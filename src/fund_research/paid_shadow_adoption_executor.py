# 功能概述：在独立配对账户中应用已固定的采用研究双臂动作。
# 主要职责：apply_action 复核账户绑定、动作、预测和时间，复用事务内核并在提交后读取回执。
# 代码库关系：使用 adoption_carrier、adoption_action、adoption_transaction 和现有配对库锁。
# 输入输出与副作用：只写绑定的 paid-adoption-paired 模拟库；异常保留可能已提交状态供重试。
# 写后观察、独立时间、跨进程持久性和非协作写入的认证范围按返回字段披露。

import sqlite3
from datetime import date
from decimal import Decimal
from zoneinfo import ZoneInfo

from . import local_event_proofs as proofs
from . import paid_shadow_adoption_action as actions
from . import paid_shadow_adoption_carrier as carriers
from . import paid_shadow_adoption_carrier_plan as plans
from . import paid_shadow_adoption_transaction as transaction
from . import paired_action_rules
from . import paired_portfolio_protocol as directories
from . import provisional_paired_daily as daily
from .models import Forecast
from .paper import FundRules, _instant, _offset, _session


def _result(status, **values):
    return {
        "status": status,
        **values,
        "scope": "independent_paired_simulation",
        "main_strategy_authorized": False,
        "independent_time_authentication": "unknown",
        "completion_durability_authentication": "unknown",
        "noncooperative_write_authentication": "unknown",
    }


def _dependencies(session, binding_id, action_id):
    carrier = carriers.read_carrier(session, binding_id)
    action = actions.read_action(session, action_id, historical=True)
    if carrier.get("status") != "locally_recorded" or action.get("status") != "locally_recorded":
        raise ValueError("carrier_or_action_unavailable")
    bound = carrier["event"]["identity"]
    plan = plans.read_plan(session, bound["plan_id"])
    if (
        plan.get("status") != "locally_recorded"
        or plan["event"]["event_sha256"] != bound["plan_event_sha256"]
    ):
        raise ValueError("carrier_plan_unavailable")
    identity = action["event"]["identity"]
    original = identity["baseline_action"]
    if carrier["archives_by_action"].get(original) != identity["assessment_id"]:
        raise ValueError("action_assessment_not_bound_to_carrier")
    policy = plan["event"]["identity"]["dependencies"]["carrier"]["protocol"]
    matches = [
        row
        for row in session.ledger.records("predictions")
        if row.get("prediction_id") == identity["prediction_id"]
    ]
    if len(matches) != 1:
        raise ValueError("prediction_unavailable_or_ambiguous")
    forecast = Forecast.model_validate(matches[0])
    start = _instant(policy["start_at"])
    decision = _instant(identity["decision"]["observed_at"])
    deadline = _instant(forecast.deadline)
    fund = policy["funds"][forecast.fund_code]
    rules = FundRules.model_validate(fund["rules"])
    zone = ZoneInfo(policy.get("timezone", "Asia/Shanghai"))
    if (
        forecast.method_id != policy["nav_method_id"]
        or forecast.fund_code != identity["fund_code"]
        or forecast.target_nav_date.isoformat() != identity["target_date"]
        or forecast.target_nav_date > date.fromisoformat(policy["end_date"])
        or Decimal(str(forecast.p_up)) != Decimal(identity["nav_p_up"])
        or _instant(forecast.deadline) != _instant(identity["decision"]["deadline"])
        or _instant(forecast.information_cutoff) < start
        or not _instant(forecast.information_cutoff)
        <= _instant(forecast.issued_at)
        <= decision
        < deadline
        or not _session(forecast.base_nav_date, rules)
        or _offset(forecast.base_nav_date, 1, rules) != forecast.target_nav_date
        or _offset(decision.astimezone(zone).date(), 1, rules) != forecast.target_nav_date
        or _offset(deadline.astimezone(zone).date(), 1, rules) != forecast.target_nav_date
        or paired_action_rules.nav_intent(
            forecast.p_up,
            buy_threshold=policy["buy_threshold"],
            sell_threshold=policy["sell_threshold"],
        )
        != original
        or forecast.mode != "forward"
        or forecast.late
    ):
        raise ValueError("prediction_carrier_scope_mismatch")
    now = _instant(session.clock())
    events, _, finals = proofs._records(session.ledger, now, *carriers._EVENTS)
    event = carrier["event"]
    if events.get(event["event_id"]) != event or event["event_id"] not in finals:
        raise ValueError("carrier_binding_observation_unavailable")
    sync = [
        row
        for row in session.ledger._read(carriers._EVENTS[2] + "_sync_observations")
        if row["event_id"] == event["event_id"]
    ]
    if len(sync) != 1 or _instant(sync[0]["observed_at"]) >= _instant(
        identity["decision"]["observed_at"]
    ):
        raise ValueError("action_predates_carrier_binding")
    return carrier, action, plan["event"], forecast


def apply_action(session, binding_id, action_id):
    """复用已提交回执，或在实际截止前原子写入两臂模拟建议及回执。"""
    commit_attempted = False
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            carrier, action, plan_event, forecast = _dependencies(session, binding_id, action_id)
            path = carrier["account_path"]
            carrier_hash = carrier["carrier_identity_sha256"]
            with daily._paired_database(path, session.clock) as (db, _, check_pair):
                prior = transaction.read_pair_tx(
                    db,
                    paired_path=path,
                    clock=session.clock,
                    verified_action=action,
                    carrier_identity_sha256=carrier_hash,
                )
                if prior["status"] == "observed":
                    db.rollback()
                    return _result(
                        "observed",
                        created=False,
                        receipt=prior["receipt"],
                        observation_time=_instant(session.clock()).isoformat(),
                    )
                if not action.get("execution_valid") or session.settings.enabled is not True:
                    return _result("waiting", reason="action_expired_or_forward_disabled")
                staged = transaction.apply_pair_tx(
                    db,
                    paired_path=path,
                    clock=session.clock,
                    verified_action=action,
                    carrier_identity_sha256=carrier_hash,
                )
                check()
                check_pair()
                current_carrier, current_action, current_plan, current_forecast = _dependencies(
                    session, binding_id, action_id
                )
                if (
                    current_carrier["event"] != carrier["event"]
                    or current_action["event"] != action["event"]
                    or current_action.get("execution_valid") is not True
                    or current_plan != plan_event
                    or current_forecast != forecast
                    or session.settings.enabled is not True
                    or _instant(session.clock())
                    >= _instant(action["event"]["identity"]["decision"]["deadline"])
                ):
                    raise ValueError("execution_dependencies_changed_or_expired")
                check_pair()
                commit_attempted = True
                db.commit()
            with daily._paired_database(path, session.clock) as (db, _, check_pair):
                checked = transaction.read_pair_tx(
                    db,
                    paired_path=path,
                    clock=session.clock,
                    verified_action=action,
                    carrier_identity_sha256=carrier_hash,
                )
                check_pair()
                db.rollback()
            if checked.get("status") != "observed" or checked["receipt"] != staged["receipt"]:
                raise ValueError("post_commit_receipt_unavailable")
            return _result(
                "observed",
                created=True,
                receipt=checked["receipt"],
                observation_time=_instant(session.clock()).isoformat(),
            )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RuntimeError,
        ArithmeticError,
        sqlite3.Error,
    ) as exc:
        return _result(
            "unknown",
            reason="paired_execution_unavailable",
            detail=f"{type(exc).__name__}: {exc}",
            transaction_may_have_committed=commit_attempted,
        )
