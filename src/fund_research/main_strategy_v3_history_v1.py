# 功能概述：只读关联 V3 主账户历史建议与模拟订单。
# 主要职责：复验本机预测、冻结动作、执行事件和账户事务身份。
# 代码库关系：供主账户交易审计及影子来源适配复用；收益核算由现有交易审计负责。
# 输入输出与副作用：要求调用方已持项目锁和账户事务；独立时钟及来源认证保持未知。

import json

from . import main_strategy_atomic_executor as executor
from . import main_strategy_lock_state as locks
from . import main_strategy_order_identity as order_identity
from . import main_strategy_policy_v3 as plans
from . import main_strategy_rolling_action as rolling
from . import main_strategy_v3_history_contract as history_contract
from . import paired_action_rules as action_rules
from . import paired_portfolio_protocol as directories
from . import sentiment_advice_freeze as old_advice
from . import sentiment_forecast_intent as forecasts
from . import sentiment_missing_decision as missing
from .paper import FundRules, _instant


def verify_v3_trade_locked(session, db, *, prediction, intent, order):
    """复验本机 V3 订单来源；调用方另行核查净值、批次、费用及到账。"""
    locks.require_session_locks(session)
    if not db.in_transaction:
        raise ValueError("V3 history requires account transaction")
    now = _instant(session.clock())
    actions, action_observations, action_finals = rolling._records(session, now)
    candidates = [
        event
        for event in actions.values()
        if event["identity"]["action"]["prediction_id"] == prediction.prediction_id
        and event["identity"]["fund_code"] == intent.fund_code
        and event["identity"]["target_date"] == intent.execution_date.isoformat()
    ]
    if len(candidates) != 1:
        raise ValueError("V3 action unavailable or ambiguous")
    action_event = candidates[0]
    action_id, event_id = action_event["record_id"], action_event["event_id"]
    action = action_event["identity"]["action"]
    if event_id not in action_observations or event_id not in action_finals:
        raise ValueError("V3 action completion unavailable")
    sync = [
        row
        for row in session.ledger._read(rolling._FINALS + "_sync_observations")
        if row["event_id"] == event_id
    ]
    if len(sync) != 1:
        raise ValueError("V3 action final sync unavailable")
    plan_events, _, plan_finals = plans._records(session.ledger, now)
    plan_matches = [
        event for event in plan_events.values() if event["record_id"] == action["plan_id"]
    ]
    if len(plan_matches) != 1 or plan_matches[0]["event_id"] not in plan_finals:
        raise ValueError("V3 plan completion unavailable")
    plan_sync = [
        row
        for row in session.ledger._read(plans._FINALS + "_sync_observations")
        if row["event_id"] == plan_matches[0]["event_id"]
    ]
    if len(plan_sync) != 1 or _instant(plan_sync[0]["observed_at"]) >= _instant(
        action_event["recorded_at"]
    ):
        raise ValueError("V3 plan final sync timing unavailable")
    plan = plan_matches[0]["identity"]
    implementation = plan["implementation_identity"]
    history_contract.verify_contract(
        implementation.get("history_contract"),
        plan["source_sha256"],
        implementation.get("modules", {}),
    )
    spec = plans._parse(plan["plan"])
    if not _instant(spec.start_at) <= _instant(action_event["recorded_at"]) < _instant(spec.end_at):
        raise ValueError("V3 action outside frozen plan window")
    policy = plan["account"]["policy"]
    baseline = action_rules.nav_intent(
        prediction.p_up,
        buy_threshold=policy["buy_threshold"],
        sell_threshold=policy["sell_threshold"],
    )
    if (
        prediction.method_id != spec.candidate.nav_method_id
        or action["nav_action"] != baseline
        or (order is not None and policy["rules"][intent.fund_code] != order["rules"])
    ):
        raise ValueError("V3 frozen prediction contract differs")
    q = action["signal_probability"]
    if q is None:
        selected_id = action["evaluation_plan_id"]
        saved = action["local_signal_report"]
        if baseline == "buy" and spec.signal_rule.mode == "rolling_exact_model_v1":
            rules = FundRules.model_validate(policy["rules"][intent.fund_code])
            with directories._pinned_root(session.ledger) as check:
                selected = rolling._eligible_plan(session, spec, prediction, rules, now, check)
            expected_selection = (
                (selected_id, action["local_evaluation_binding"])
                if selected_id is not None
                else None
            )
            if selected != expected_selection:
                raise ValueError("V3 baseline evaluation selection changed")
        if selected_id is not None:
            rules = FundRules.model_validate(policy["rules"][intent.fund_code])
            with directories._pinned_root(session.ledger) as check:
                selected = rolling._eligible_plan(session, spec, prediction, rules, now, check)
            if selected != (selected_id, action["local_evaluation_binding"]):
                raise ValueError("V3 baseline evaluation binding changed")
            reports = [
                row
                for row in rolling.signals.read_evaluation_signals(session)
                if row["opportunity"]["identity"]["intent_id"] == action["intent_id"]
                and row["opportunity"]["identity"]["prediction_id"] == prediction.prediction_id
            ]
            if len(reports) > 1:
                raise ValueError("V3 baseline signal identity ambiguous")
            if (
                saved is None
                and reports
                and _instant(reports[0]["opportunity"]["recorded_at"])
                <= _instant(action_event["recorded_at"])
            ):
                raise ValueError("V3 baseline omitted an existing signal")
            if saved is not None:
                if not reports or saved.get("status") == "predicted":
                    raise ValueError("V3 baseline saved signal unavailable")
                for key in (
                    "opportunity",
                    "opportunity_receipt",
                    "result_event",
                    "result_receipt",
                    "completion",
                    "completion_observation",
                ):
                    old, new = saved.get(key), reports[0].get(key)
                    if old is not None and old != new:
                        raise ValueError("V3 baseline signal proof changed")
                    if old is None and new is not None:
                        stamp = new.get("recorded_at", new.get("observed_at"))
                        if _instant(stamp) <= _instant(action_event["recorded_at"]):
                            raise ValueError("V3 baseline omitted prior signal proof")
        elif saved is not None or action["signal_id"] is not None:
            raise ValueError("V3 baseline has unexpected signal")
        expected = baseline
    else:
        if baseline != "buy" or spec.signal_rule.mode != "rolling_exact_model_v1":
            raise ValueError("V3 model signal is incompatible with baseline")
        rules = FundRules.model_validate(policy["rules"][intent.fund_code])
        with directories._pinned_root(session.ledger) as check:
            selected = rolling._eligible_plan(session, spec, prediction, rules, now, check)
        if selected != (action["evaluation_plan_id"], action["local_evaluation_binding"]):
            raise ValueError("V3 model evaluation binding changed")
        reports = [
            row
            for row in rolling.signals.read_evaluation_signals(session)
            if row["opportunity"]["identity"]["intent_id"] == action["intent_id"]
            and row["opportunity"]["identity"]["prediction_id"] == prediction.prediction_id
        ]
        saved = action["local_signal_report"]
        if (
            len(reports) != 1
            or not isinstance(saved, dict)
            or reports[0].get("status") != "predicted"
            or reports[0].get("opportunity_timing") != "within_deadline"
            or any(
                not isinstance(saved.get(key), dict)
                for key in (
                    "opportunity",
                    "opportunity_receipt",
                    "result_event",
                    "result_receipt",
                    "completion",
                    "completion_observation",
                )
            )
        ):
            raise ValueError("V3 model signal history unavailable")
        current = reports[0]
        if (
            any(
                saved.get(key) != current.get(key)
                for key in (
                    "opportunity",
                    "opportunity_receipt",
                    "result_event",
                    "result_receipt",
                    "completion",
                    "completion_observation",
                )
            )
            or saved["opportunity"]["opportunity_id"] != action["signal_id"]
            or saved["result"]["fixed_horizon_net_profit_probability"] != q
            or current.get("result") != saved["result"]
            or _instant(saved["completion_observation"]["observed_at"])
            >= _instant(action_event["recorded_at"])
        ):
            raise ValueError("V3 model signal proof changed")
        expected = action_rules.paired_candidate_intent(
            prediction.p_up,
            q,
            buy_threshold=policy["buy_threshold"],
            sell_threshold=policy["sell_threshold"],
            min_net_profit_probability=spec.candidate.minimum_probability,
        )["action"]
    if action["action"] != expected:
        raise ValueError("V3 frozen action mapping changed")
    legacy, _, _ = old_advice._records(session.ledger, now)
    if any(
        item["account_id"] == "sentiment"
        and (
            item["prediction_id"] == prediction.prediction_id
            or (
                item["advice"]["fund_code"] == intent.fund_code
                and item["advice"]["execution_date"] == intent.execution_date.isoformat()
            )
        )
        for item in legacy.values()
    ):
        raise ValueError("V3 and legacy advice sources conflict")
    missing.assert_no_competing_decision(
        session.ledger, intent.fund_code, intent.execution_date.isoformat()
    )
    receipt = executor._receipt(db, action_id)
    if receipt is None or receipt["intent"] != intent.model_dump(mode="json"):
        raise ValueError("V3 account receipt unavailable")
    if (
        receipt["account_id"] != "sentiment"
        or receipt["outcome"].get("order_id") != (order["order_id"] if order else None)
        or action["action"] != intent.action
        or action["nav_probability"] != intent.probability
        or action["prediction_id"] != prediction.prediction_id
    ):
        raise ValueError("V3 advice identity differs")
    row = db.execute(
        "SELECT payload,order_id FROM main.requests WHERE account='sentiment' AND request=?",
        (intent.request_id,),
    ).fetchone()
    state_row = db.execute("SELECT state FROM main.accounts WHERE id='sentiment'").fetchone()
    if state_row is None:
        raise ValueError("V3 request unavailable")
    state = json.loads(state_row[0])
    advice = [item for item in state.get("advices", []) if item["intent"] == receipt["intent"]]
    if len(advice) != 1 or advice[0]["result"] != receipt["outcome"]:
        raise ValueError("V3 order or advice changed")
    if order is None:
        if (
            row is not None
            or receipt["outcome"].get("status") not in {"hold", "blocked"}
            or any(
                item.get("prediction_id") == prediction.prediction_id for item in state["orders"]
            )
        ):
            raise ValueError("V3 non-submitted advice conflicts with order")
    elif (
        row is None
        or row[1] != order["order_id"]
        or sum(item == order for item in state["orders"]) != 1
        or not order_identity.request_matches_order(json.loads(row[0]), order)
    ):
        raise ValueError("V3 order or advice changed")
    executions, _, execution_finals = executor._events(session, now)
    matched = [
        event for event in executions.values() if event["identity"]["action_id"] == action_id
    ]
    if (
        len(matched) != 1
        or matched[0]["event_id"] not in execution_finals
        or matched[0]["identity"]["receipt_sha256"] != receipt["receipt_sha256"]
    ):
        raise ValueError("V3 execution completion unavailable")
    linked = forecasts.verify_forecast_prediction(
        session.ledger,
        session.paper,
        intent_id=action["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    if (
        linked["prediction"] != prediction
        or linked["persistence_observation"] != action["local_prediction_proof"]
        or linked["authenticated_timing_score_eligibility"] != "eligible_if_other_checks_pass"
        or action["cycle_id"] != linked["intent"]["event"]["cycle_id"]
        or action["fund_code"] != prediction.fund_code
        or action["target_nav_date"] != prediction.target_nav_date.isoformat()
        or action["target_nav_date"] != intent.execution_date.isoformat()
        or _instant(action["deadline"]) != _instant(prediction.deadline)
        or _instant(action["deadline"]) != _instant(intent.deadline)
        or action["nav_probability"] != prediction.p_up
        or not _instant(linked["persistence_observation"]["observed_at"])
        < _instant(action_event["recorded_at"])
        or not _instant(action_event["recorded_at"])
        <= _instant(sync[0]["observed_at"])
        < _instant(advice[0]["recorded_at"])
        <= (
            _instant(order["submitted_at"])
            if order is not None
            else _instant(advice[0]["recorded_at"])
        )
        <= _instant(intent.deadline)
    ):
        raise ValueError("V3 forecast or order timing unavailable")
    return {
        "status": "local_records_verified",
        "action_id": action_id,
        "action_event": action_event,
        "receipt": receipt,
        "cycle_id": action["cycle_id"],
        "prediction_id": prediction.prediction_id,
        "decision_source": "fixed_horizon_signal" if q is not None else "nav_baseline",
        "original_completion_authentication": "unknown",
        "source_authentication": "unknown",
        "independent_time_authentication": "unknown",
        "profit_authentication": "requires_trade_audit",
    }
