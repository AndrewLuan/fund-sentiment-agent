# 功能概述：只读发现固定期限共同影子计划和需要推进的既有影子场景。
# 主要职责：discover_shadow_counterfactuals 展示事前计划、窗口、逐基金入选条件、
# 当前模型与配置依赖，并按独立买卖单和退出证明识别待确认、持有、待到账和已到账。
# 代码库关系：复用 shadow_counterfactual_protocol、scenario、exit 的账本验证、
# 文件绑定和订单证明；锁顺序为周期、Ledger、主账户保留锁及影子库只读事务。
# 输入输出与副作用：接受已有 LiveSession，返回内存报告；同步已有证明文件，不
# 创建数据库、场景或订单。已到账须通过 FIFO、余额与费用核验；无法检查时保留
# 场景身份并标记发现不完整。已验证的未完成入场展示原冻结身份及恢复条件；
# 越截止、停用或依赖变化时保留 unknown，实际恢复由 create_scenario 再次核验。
# 来源真实性及公司行为覆盖保持未知。

import json
import sqlite3
from datetime import date
from decimal import Decimal
from zoneinfo import ZoneInfo

from . import ledger_net_audit
from . import paired_portfolio_protocol as directories
from . import provisional_comparison_registry as registry
from . import provisional_trade_cases as cases
from . import shadow_counterfactual_exit as exits
from . import shadow_counterfactual_protocol as plans
from . import shadow_counterfactual_scenario as scenarios
from .paper import _instant, _offset, _session

_ZONE = ZoneInfo("Asia/Shanghai")
_ERRORS = (
    OSError,
    sqlite3.Error,
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
    RuntimeError,
    ArithmeticError,
    IndexError,
)


def _error(exc):
    return f"{type(exc).__name__}: {exc}"


def _window(policy, now):
    if now < _instant(policy.start_at):
        return "before_start"
    return "active" if now.astimezone(_ZONE).date() <= policy.end_date else "ended"


def _sync_records(ledger, check, names_and_records):
    for name, records in names_and_records:
        if records:
            registry._sync(ledger, name, check)


def _plan_entry(session, event, receipt, confirmation, reserved, now):
    policy = plans.parse_protocol(event["identity"]["policy"])
    plans._verify_bound_records(session, event, now)
    current = plans._result(session, event, receipt, confirmation, created=False, reserved=reserved)
    window = _window(policy, now)
    local = now.astimezone(_ZONE)
    eligible = (
        session.settings.enabled is True
        and current["timing_status"] == "before_start"
        and current["current_configuration_status"] == "matching"
        and current["current_source_status"] == "matching"
        and window == "active"
        and local.time().replace(tzinfo=None) <= policy.observation_cutoff
    )
    funds = []
    for code, fund in sorted(policy.funds.items()):
        target = _offset(local.date(), 1, fund.rules)
        funds.append(
            {
                "fund_code": code,
                "next_target_date": target.isoformat(),
                "eligible_for_new_scenario": bool(
                    eligible
                    and fund.rules.subscription_allowed
                    and _session(local.date(), fund.rules)
                    and target <= policy.end_date
                ),
            }
        )
    result = {
        "plan_id": event["plan_id"],
        "name": policy.name,
        "start_at": policy.start_at.isoformat(),
        "end_date": policy.end_date.isoformat(),
        "window_status": window,
        "timing_status": current["timing_status"],
        "nav_method_id": policy.nav_method_id,
        "candidate_model_id": policy.candidate_model_id,
        "candidate_model_sha256": policy.candidate_model_sha256,
        "current_configuration_status": current["current_configuration_status"],
        "current_model_status": current["current_model_status"],
        "current_source_status": current["current_source_status"],
        "funds": funds,
        "status": "verified" if current["timing_status"] == "before_start" else "unknown",
    }
    if isinstance(policy, plans.CounterfactualColdProtocol):
        result["model_binding"] = policy.model_binding
    return result


def _scenario_entry(
    session,
    event,
    plan_event,
    plan_receipt,
    plan_confirmation,
    receipt,
    binding,
    observation,
    confirmation,
    exit_records,
    now,
    check,
):
    identity = event["identity"]
    entry = {
        "scenario_key": event["scenario_key"],
        "scenario_id": event["scenario_id"],
        "plan_id": identity["plan_id"],
        "fund_code": identity["fund_code"],
        "target_date": identity["target_date"],
        "stage": "unknown",
        "reason": None,
        "entry_timing_status": "unknown",
        "exit_timing_status": "unknown",
        "buy_order_id": None,
        "exit_order_id": None,
        "scenario_path": str(
            session.root / "shadow-counterfactual" / f"{event['scenario_id']}.sqlite3"
        ),
        "account_totals_consistency": "not_verified",
    }
    if plan_event is None or plan_receipt is None or plan_confirmation is None:
        raise ValueError("counterfactual plan proof unavailable")
    if (
        event["plan_event_sha256"] != plan_event["event_sha256"]
        or event["plan_receipt_sha256"] != plan_receipt["receipt_sha256"]
        or event["plan_confirmation_sha256"] != plan_confirmation["confirmation_sha256"]
    ):
        raise ValueError("counterfactual plan proof changed")
    policy = plans.parse_protocol(plan_event["identity"]["policy"])
    scenarios._verify_cold_signal(policy, event)
    plan = {
        "policy": policy,
        "receipt": plan_receipt,
        "confirmation": plan_confirmation,
        "model": plan_event["identity"]["model"],
    }
    linked = scenarios._verified(
        session,
        plan,
        identity["intent_id"],
        identity["prediction_id"],
        _instant(event["recorded_at"]),
    )
    prediction = linked["prediction"]
    fund = policy.funds[identity["fund_code"]]
    frozen = event["scenario"]
    if (
        frozen["fund_code"] != prediction.fund_code
        or frozen["execution_date"] != prediction.target_nav_date.isoformat()
        or frozen["advice_id"] != prediction.prediction_id
        or frozen["probability"] != prediction.p_up
        or frozen["cutoff"] != _instant(prediction.deadline).isoformat()
        or frozen["amount"] != str(fund.amount)
        or frozen["rules"] != fund.rules.model_dump(mode="json")
        or frozen["identity"]["method_id"] != prediction.method_id
        or frozen["identity"]["snapshot_sha256"] != prediction.data_snapshot_sha256
        or (
            event["signal"]["status"] != "signal_available"
            and event["signal"]["probability"] is not None
        )
    ):
        raise ValueError("counterfactual frozen scenario does not match plan or forecast")
    scenarios._verify_historical(session, plan, event, now, check)
    entry["scenario_source_status"] = (
        "matching"
        if scenarios._source_hash() == scenarios._LOADED_SOURCE == event["source_sha256"]
        else "changed"
    )
    path = session.root / "shadow-counterfactual" / f"{event['scenario_id']}.sqlite3"

    def incomplete(reason):
        """只对已核验事件展示原身份，按实际条件提示可否尝试恢复。"""
        deadline_passed = now > _instant(event["deadline"])
        try:
            configuration_matches = (
                plans._configuration(session, plan_event["identity"]["policy"])
                == plan_event["identity"]["configuration"]
            )
        except (ValueError, KeyError, TypeError):
            configuration_matches = False
        source_matches = (
            plans._source_hash() == plans._LOADED_SOURCE == plan_event["identity"]["source_sha256"]
            and entry["scenario_source_status"] == "matching"
        )
        if deadline_passed:
            recovery_reason = "deadline_passed"
        elif session.settings.enabled is not True:
            recovery_reason = "forward_disabled"
        elif not configuration_matches or not source_matches:
            recovery_reason = "dependencies_changed"
        elif (
            receipt is not None
            and binding is not None
            and (_instant(receipt["observed_at"]) >= now or _instant(binding["observed_at"]) >= now)
        ):
            recovery_reason = "observation_order_unknown"
        else:
            recovery_reason = None
        entry.update(
            stage="unknown" if deadline_passed else "entry_incomplete",
            reason=reason,
            intent_id=identity["intent_id"],
            prediction_id=identity["prediction_id"],
            signal_id=identity["signal_id"],
            deadline=event["deadline"],
            entry_deadline_passed=deadline_passed,
            recovery_status="unknown" if recovery_reason else "eligible_for_retry",
            recovery_reason=recovery_reason,
        )
        return entry

    if receipt is None:
        if binding is None and (path.exists() or path.is_symlink()):
            raise ValueError("unbound counterfactual store cannot be adopted")
        return incomplete("decision_receipt_missing")
    if binding is None:
        if path.exists() or path.is_symlink():
            raise ValueError("unbound counterfactual store cannot be adopted")
        return incomplete("store_binding_missing")
    with scenarios._bound_database(path, binding) as (db, check_store):
        order = scenarios._read_order(path, event, binding, db=db)
        if order is None:
            if observation is not None or confirmation is not None:
                raise ValueError("observed counterfactual order unavailable")
            return incomplete("buy_order_missing")
        if _instant(receipt["observed_at"]) >= _instant(order["submitted_at"]) or _instant(
            binding["observed_at"]
        ) >= _instant(order["submitted_at"]):
            raise ValueError("counterfactual order timing unavailable")
        if observation is not None and (
            observation["order_id"] != order["order_id"]
            or observation["order_submitted_at"] != order["submitted_at"]
        ):
            raise ValueError("counterfactual buy observation changed")
        entry["buy_order_id"] = order["order_id"]
        entry["buy_status"] = order["status"]
        entry["entry_timing_status"] = "within_deadline" if confirmation else "unknown"
        if order["status"] not in {"pending", "executed", "confirmed"}:
            raise ValueError("counterfactual buy status invalid")
        accounts = db.execute("SELECT id,state FROM accounts").fetchall()
        if len(accounts) != 1 or accounts[0][0] != event["scenario_id"]:
            raise ValueError("counterfactual store account scope changed")
        state = json.loads(accounts[0][1])
        sells = [item for item in state["orders"] if item.get("side") == "sell"]
        if len(sells) > 1:
            raise ValueError("counterfactual exit order ambiguous")
        if not sells:
            entry["stage"] = (
                "buy_settlement_pending" if order["status"] != "confirmed" else "holding"
            )
            if order["status"] == "confirmed":
                lots = [
                    lot for lot in state["lots"] if lot.get("buy_order_id") == order["order_id"]
                ]
                if len(lots) != 1:
                    raise ValueError("counterfactual buy lot unavailable")
                if not Decimal(lots[0]["units"]).is_finite() or Decimal(lots[0]["units"]) <= 0:
                    raise ValueError("counterfactual holding units invalid")
                entry["planned_exit_date"] = _offset(
                    date.fromisoformat(order["execution_date"]),
                    policy.holding_sessions,
                    policy.funds[identity["fund_code"]].rules,
                ).isoformat()
            check_store()
            return entry
        sale = sells[0]
        if sale["status"] not in {"pending", "executed", "awaiting_payment", "paid"}:
            raise ValueError("counterfactual exit status invalid")
        exit_events, exit_receipts, exit_observations, exit_confirmations = exit_records
        matching = [
            item
            for item in exit_events.values()
            if (
                item["identity"]["scenario_key"] == event["scenario_key"]
                and item["identity"]["scenario_event_sha256"] == event["event_sha256"]
                and item["identity"]["store_binding_sha256"] == binding["sha256"]
                and item["identity"]["buy_order_id"] == order["order_id"]
                and item["identity"]["target_date"] == sale["execution_date"]
                and item["exit_id"] in exit_receipts
            )
        ]
        if len(matching) != 1:
            raise ValueError("counterfactual exit proof unavailable or ambiguous")
        exit_event = matching[0]
        prior = exits._persisted_result(
            db,
            exit_event["identity"]["batch_id"],
            event["scenario_key"],
            exit_event["identity"]["manifest_sha256"],
        )
        if prior is None or prior.get("exit_order_id") != sale["order_id"]:
            raise ValueError("counterfactual exit submission batch unavailable")
        proof = exits._order_persistence(
            db,
            {**event, "buy_order_id": order["order_id"]},
            prior,
            exit_events,
            exit_receipts,
            exit_observations,
            exit_confirmations,
        )
        dividends = state.get("cash_dividends", [])
        if not isinstance(dividends, list) or any(
            item.get("status") not in {"registered", "receivable", "paid"} for item in dividends
        ):
            raise ValueError("counterfactual dividend state invalid")
        pending_dividends = sum(item["status"] != "paid" for item in dividends)
        if sale["status"] == "paid":
            if len(state["orders"]) != 2:
                raise ValueError("counterfactual paid order scope invalid")
            audit = ledger_net_audit._audit_shadow_ledger(event["scenario_id"], state, now)
            batches = audit["batches"]
            expected_status = "pending_payment" if pending_dividends else "completed"
            if (
                len(batches) != 1
                or batches[0]["buy_order_id"] != order["order_id"]
                or batches[0]["status"] != expected_status
            ):
                raise ValueError("counterfactual paid FIFO or holding audit incomplete")
            if not pending_dividends:
                from .shadow_counterfactual_audit import _accounting

                _accounting(state, batches[0], order, sale)
        entry.update(
            stage=("distribution_pending" if pending_dividends else "paid")
            if sale["status"] == "paid"
            else "exit_settlement_pending",
            exit_order_id=sale["order_id"],
            exit_status=sale["status"],
            exit_timing_status=proof["status"],
            pending_dividends=pending_dividends,
        )
        check_store()
        return entry


def discover_shadow_counterfactuals(session):
    """返回已登记计划及场景；整体账本和逐场景故障分别保留错误。"""
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        output = {
            "schema": "shadow_counterfactual_discovery_v1",
            "observed_at": now.isoformat(),
            "forward_enabled": session.settings.enabled is True,
            "plan_ledger_status": "valid",
            "scenario_ledger_status": "valid",
            "exit_ledger_status": "valid",
            "discovery_complete": True,
            "errors": {},
            "plans": [],
            "scenarios": [],
            "independent_time_authentication": "unknown",
        }
        try:
            plan_events, plan_receipts, plan_confirmations = plans._records(session.ledger, now)
            _sync_records(
                session.ledger,
                check,
                (
                    (plans._EVENTS, plan_events),
                    (plans._RECEIPTS, plan_receipts),
                    (plans._CONFIRMATIONS, plan_confirmations),
                ),
            )
        except _ERRORS as exc:
            output["plan_ledger_status"] = "invalid"
            output["discovery_complete"] = False
            output["errors"]["plans"] = _error(exc)
            plan_events, plan_receipts, plan_confirmations = {}, {}, {}
        try:
            scenario_records = scenarios._read(session.ledger, now)
            _sync_records(
                session.ledger,
                check,
                zip(
                    (
                        scenarios._EVENTS,
                        scenarios._RECEIPTS,
                        scenarios._BINDINGS,
                        scenarios._OBSERVATIONS,
                        scenarios._CONFIRMATIONS,
                    ),
                    scenario_records,
                ),
            )
        except _ERRORS as exc:
            output["scenario_ledger_status"] = "invalid"
            output["discovery_complete"] = False
            output["errors"]["scenarios"] = _error(exc)
            scenario_records = ({}, {}, {}, {}, {})
        try:
            exit_records = exits._exit_records(session.ledger, now)
            _sync_records(
                session.ledger,
                check,
                zip(
                    (exits._EVENTS, exits._RECEIPTS, exits._OBSERVATIONS, exits._CONFIRMATIONS),
                    exit_records,
                ),
            )
        except _ERRORS as exc:
            output["exit_ledger_status"] = "invalid"
            output["discovery_complete"] = False
            output["errors"]["exits"] = _error(exc)
            exit_records = ({}, {}, {}, {})
        if not plan_events and not scenario_records[0]:
            check()
            return output
        try:
            with cases._reserve_account(session) as reserved:
                verified = {}
                for plan_id, event in sorted(plan_events.items()):
                    try:
                        receipt = plan_receipts.get(event["event_id"])
                        confirmation = plan_confirmations.get(event["event_id"])
                        entry = _plan_entry(session, event, receipt, confirmation, reserved, now)
                        verified[plan_id] = (event, receipt, confirmation)
                    except _ERRORS as exc:
                        output["discovery_complete"] = False
                        policy = event["identity"]["policy"]
                        entry = {
                            "plan_id": plan_id,
                            "name": policy["name"],
                            "nav_method_id": policy["nav_method_id"],
                            "candidate_model_id": policy["candidate_model_id"],
                            "candidate_model_sha256": policy["candidate_model_sha256"],
                            "funds": sorted(policy["funds"]),
                            "status": "unknown",
                            "reason": _error(exc),
                        }
                    output["plans"].append(entry)
                events, receipts, bindings, observations, confirmations = scenario_records
                for key, event in sorted(events.items()):
                    try:
                        if output["exit_ledger_status"] != "valid":
                            raise ValueError("counterfactual exit ledger unavailable")
                        plan_event, plan_receipt, plan_confirmation = verified.get(
                            event["identity"]["plan_id"], (None, None, None)
                        )
                        entry = _scenario_entry(
                            session,
                            event,
                            plan_event,
                            plan_receipt,
                            plan_confirmation,
                            receipts.get(key),
                            bindings.get(key),
                            observations.get(key),
                            confirmations.get(key),
                            exit_records,
                            now,
                            check,
                        )
                    except _ERRORS as exc:
                        output["discovery_complete"] = False
                        entry = {
                            "scenario_key": key,
                            "scenario_id": event["scenario_id"],
                            "plan_id": event["identity"]["plan_id"],
                            "fund_code": event["identity"]["fund_code"],
                            "target_date": event["identity"]["target_date"],
                            "stage": "unknown",
                            "reason": _error(exc),
                        }
                    output["scenarios"].append(entry)
                check()
        except _ERRORS as exc:
            output["errors"]["account_reservation"] = _error(exc)
            output["discovery_complete"] = False
            reason = "account reservation unavailable: " + _error(exc)
            output["plans"] = [
                {
                    "plan_id": plan_id,
                    "name": event["identity"]["policy"]["name"],
                    "status": "unknown",
                    "reason": reason,
                }
                for plan_id, event in sorted(plan_events.items())
            ]
            output["scenarios"] = [
                {
                    "scenario_key": key,
                    "scenario_id": event["scenario_id"],
                    "plan_id": event["identity"]["plan_id"],
                    "fund_code": event["identity"]["fund_code"],
                    "target_date": event["identity"]["target_date"],
                    "stage": "unknown",
                    "reason": reason,
                }
                for key, event in sorted(scenario_records[0].items())
            ]
        return output
