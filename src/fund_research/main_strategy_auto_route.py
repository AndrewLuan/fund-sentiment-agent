# 功能概述：按本机已登记的 V3 策略、资格和逐基金预测选择模拟交易分支。
# 主要职责：select_route 为新机会验证预测方法，恢复时沿用已冻结动作及其计划。
# apply_selected 复核资格后提交指定动作；refresh_local_report 更新本地账户报告。
# freeze_qualified_action 为手动入口核对同一份资格，再登记模拟动作。
# 代码库关系：供 forward-apply 调用，复用计划、资格、预测及模拟账户事务。
# 输入输出与副作用：调用方持共享周期锁；冻结动作待核验时保留其身份和待处理状态。

import sqlite3

from . import main_strategy_atomic_executor as executor
from . import main_strategy_eligibility_v3 as eligibility
from . import main_strategy_lock_state as locks
from . import main_strategy_policy_v3 as plans
from . import main_strategy_rolling_action as rolling
from . import paired_portfolio_protocol as directories
from . import sentiment_forecast_intent as forecasts
from .paper import _instant


def _legacy(reason):
    return {"route": "legacy_sentiment", "reason": reason}


def select_route(session, *, target_date, fund_code, sentiment_method_id):
    """优先恢复已冻结动作；保持实际预测身份并防止旧分支重复申请。"""
    action_id = None
    try:
        with session.ledger.lock, directories._pinned_root(session.ledger) as check:
            locks.require_session_locks(session)
            actions, _, _ = rolling._records(session, _instant(session.clock()))
            matches = [
                event
                for event in actions.values()
                if event["identity"]["fund_code"] == fund_code
                and event["identity"]["target_date"] == target_date
            ]
            if len(matches) > 1:
                raise ValueError("duplicate future action")
            if matches:
                action_id = matches[0]["record_id"]
                existing = executor.inspect_existing_execution(session, action_id=action_id)
                check()
                if existing.get("status") == "observed":
                    return {
                        "route": "existing_strategy",
                        "reason": "existing_execution_observed",
                        "action_id": action_id,
                        "execution": existing,
                    }
                return _select_frozen(session, matches[0], check)
            return _select_new(
                session,
                target_date=target_date,
                fund_code=fund_code,
                sentiment_method_id=sentiment_method_id,
            )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RuntimeError,
        sqlite3.Error,
    ) as exc:
        return {
            "route": "future_pending",
            "reason": "action_discovery_unavailable",
            "detail": f"{type(exc).__name__}: {exc}",
            **({"action_id": action_id} if action_id is not None else {}),
        }


def _select_frozen(session, event, check):
    """为既有动作查找原计划的资格，保留已登记的动作时序。"""
    action_id = event["record_id"]
    pending = {
        "route": "future_pending",
        "reason": "frozen_action_requires_recovery",
        "action_id": action_id,
    }
    if not plans._LEGACY_INTERLOCK_READY:
        return {**pending, "detail": "legacy_interlock_not_integrated"}
    action = event["identity"]["action"]
    now = _instant(session.clock())
    if now >= _instant(action["deadline"]):
        return {**pending, "detail": "frozen_action_deadline_passed"}
    plan_id = action["plan_id"]
    plan = plans.read_main_strategy_plan(session, plan_id)
    if plan.get("status") != "waiting" or not isinstance(plan.get("event"), dict):
        return {**pending, "detail": "frozen_action_plan_unavailable"}
    spec = plans._parse(plan["event"]["identity"]["plan"])
    qualification = _qualification(session, plan_id, now)
    if qualification is None:
        return {**pending, "detail": "main_strategy_qualification_unavailable"}
    check()
    return {
        **_qualified_selection(session, spec, plan_id, qualification),
        "reason": "resume_frozen_action",
        "action_id": action_id,
        "intent_id": action["intent_id"],
        "prediction_id": action["prediction_id"],
    }


def _qualification(session, plan_id, now):
    events, _, completed = eligibility._records(session, now)
    matches = [
        item
        for key, item in events.items()
        if item["identity"].get("plan_id") == plan_id and key in completed
    ]
    return matches[0] if len(matches) == 1 else None


def _qualified_selection(session, spec, plan_id, qualification):
    path = session.root / "provisional-paired" / f"{spec.carrier_protocol_id}.sqlite3"
    return {
        "route": "future_strategy",
        "plan_id": plan_id,
        "eligibility_id": qualification["record_id"],
        "paired_path": str(path),
    }


def freeze_qualified_action(session, *, plan_id, intent_id, prediction_id, paired_path=None):
    """手动冻结与自动执行使用相同的独立配对资格。"""
    waiting = {"status": "waiting", "reason": "main_strategy_qualification_unverified"}
    with session.lock, session.ledger.lock:
        if not plans._LEGACY_INTERLOCK_READY:
            return {**waiting, "reason": "legacy_interlock_not_integrated"}
        qualification = _qualification(session, plan_id, _instant(session.clock()))
        if qualification is None:
            return waiting
        if paired_path is None:
            plan = plans.read_main_strategy_plan(session, plan_id)
            if plan.get("status") != "waiting" or not isinstance(plan.get("event"), dict):
                return waiting
            spec = plans._parse(plan["event"]["identity"]["plan"])
            paired_path = _qualified_selection(session, spec, plan_id, qualification)["paired_path"]
        result = eligibility.read_main_strategy_eligibility(
            session, paired_path, qualification["record_id"]
        )
        if result.get("status") != "eligible" or result["event"]["identity"]["plan_id"] != plan_id:
            return waiting
        return rolling.freeze_rolling_action(
            session, plan_id=plan_id, intent_id=intent_id, prediction_id=prediction_id
        )


def _select_new(session, *, target_date, fund_code, sentiment_method_id):
    """调用方持同一周期锁，使用资格及预测的真实记录选择单基金分支。"""
    if not plans._LEGACY_INTERLOCK_READY:
        return _legacy("legacy_interlock_not_integrated")
    try:
        with session.ledger.lock, directories._pinned_root(session.ledger) as check:
            locks.require_session_locks(session)
            now = _instant(session.clock())
            events, _, finals = plans._records(session.ledger, now)
            active = []
            for event_id, event in events.items():
                spec = plans._parse(event["identity"]["plan"])
                if _instant(spec.start_at) <= now < _instant(spec.end_at):
                    if event_id not in finals:
                        return _legacy("main_plan_incomplete")
                    active.append((event, spec))
            if not active:
                return _legacy("no_active_main_strategy")
            if len(active) != 1:
                return _legacy("main_strategy_identity_ambiguous")
            event, spec = active[0]
            if spec.candidate.nav_method_id != sentiment_method_id:
                return _legacy("prediction_method_contract_differs")
            if fund_code not in event["identity"]["account"]["policy"]["rules"]:
                return _legacy("fund_not_in_main_strategy")
            predictions = forecasts._prediction_rows(session.ledger)
            matches = [
                p
                for p in predictions.values()
                if p.fund_code == fund_code
                and p.target_nav_date.isoformat() == target_date
                and p.method_id == sentiment_method_id
                and p.mode == "forward"
            ]
            if len(matches) != 1:
                return _legacy("sentiment_prediction_unavailable_or_ambiguous")
            prediction = matches[0]
            persistence = forecasts._persistence_observations(session.ledger, now)
            observed = persistence.get(prediction.prediction_id)
            if observed is None:
                return _legacy("sentiment_prediction_proof_unavailable")
            evidence = forecasts.verify_forecast_prediction(
                session.ledger,
                session.paper,
                intent_id=observed["intent_id"],
                prediction_id=prediction.prediction_id,
            )
            if (
                evidence.get("authenticated_timing_score_eligibility")
                != "eligible_if_other_checks_pass"
            ):
                return _legacy("sentiment_prediction_unverified")
            plan_id = event["record_id"]
            qualification = _qualification(session, plan_id, now)
            if qualification is None:
                return _legacy("main_strategy_qualification_unavailable")
            check()
            return {
                **_qualified_selection(session, spec, plan_id, qualification),
                "reason": "eligible_plan_and_matching_prediction",
                "intent_id": observed["intent_id"],
                "prediction_id": prediction.prediction_id,
            }
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RuntimeError,
        sqlite3.Error,
    ) as exc:
        return {
            **_legacy("future_strategy_evidence_unavailable"),
            "detail": f"{type(exc).__name__}: {exc}",
        }


def apply_selected(session, selection):
    """资格复核通过后冻结并应用单基金；遇到不完整动作时保留其身份。"""
    if selection.get("route") != "future_strategy":
        return selection
    action_id = selection.get("action_id")
    result = eligibility.read_main_strategy_eligibility(
        session, selection["paired_path"], selection["eligibility_id"]
    )
    if (
        result.get("status") != "eligible"
        or result["event"]["identity"]["plan_id"] != selection["plan_id"]
    ):
        if action_id is not None:
            return {
                "route": "future_pending",
                "reason": "main_strategy_qualification_unverified",
                "action_id": action_id,
            }
        return _legacy("main_strategy_qualification_unverified")
    action = (
        rolling.read_frozen_rolling_action(session, action_id)
        if action_id is not None
        else rolling.freeze_rolling_action(
            session,
            plan_id=selection["plan_id"],
            intent_id=selection["intent_id"],
            prediction_id=selection["prediction_id"],
        )
    )
    if action.get("status") != "recorded" or (
        action_id is not None and action["event"]["record_id"] != action_id
    ):
        return {
            "route": "future_pending" if action_id is not None else "future_strategy",
            "reason": "rolling_action_unavailable",
            "action": action,
            **({"action_id": action_id} if action_id is not None else {}),
        }
    applied = executor.apply_future_strategy(
        session,
        action_id=action["event"]["record_id"],
        eligibility_id=selection["eligibility_id"],
        paired_path=selection["paired_path"],
    )
    return {
        "route": "future_strategy",
        "reason": selection["reason"],
        "action": action,
        "execution": applied,
    }


def refresh_local_report(session, previous):
    """保留上次行情状态，刷新账户记录并显式标识缺失的刷新依据。"""
    try:
        from .live import atomic_json

        funds = set(session.funds)
        if not funds:
            raise ValueError("configured funds unavailable")
        prior = previous if isinstance(previous, dict) else {}
        prior_market = prior.get("market_data")
        market_complete = (
            isinstance(prior_market, list)
            and len(prior_market) == len(funds)
            and all(
                isinstance(row, dict) and isinstance(row.get("fund_code"), str)
                for row in prior_market
            )
            and {row["fund_code"] for row in prior_market} == funds
        )
        warnings = prior.get("warnings", [])
        if not isinstance(warnings, list) or any(not isinstance(item, str) for item in warnings):
            raise ValueError("previous report warnings unavailable")
        batch = previous.get("refresh_batch") if isinstance(previous, dict) else None
        rows = batch.get("results") if isinstance(batch, dict) else None
        valid_batch = (
            isinstance(rows, list)
            and len(rows) == len(funds)
            and all(
                isinstance(row, dict)
                and isinstance(row.get("fund_code"), str)
                and type(row.get("usable_for_settlement")) is bool
                for row in rows
            )
            and {row["fund_code"] for row in rows} == funds
            and market_complete
        )
        prior_error = prior.get("error")
        if prior_error is not None and (not isinstance(prior_error, str) or not prior_error):
            raise ValueError("previous report error unavailable")
        error = prior_error or ("净值刷新来源未知" if not valid_batch else None)
        if prior.get("status") == "data_error" and not error:
            error = "上次行情刷新存在错误"
        unavailable = (
            [row["fund_code"] for row in rows if not row["usable_for_settlement"]]
            if valid_batch
            else sorted(funds)
        )
        report = session.write_report(
            None,
            error=error,
            refresh_batch=batch if valid_batch else None,
            unavailable_funds=unavailable,
        )
        if valid_batch:
            actual_market = {row["fund_code"]: row for row in report["market_data"]}
            recorded_market = {row["fund_code"]: row for row in prior_market}
            if any(
                row["usable_for_settlement"]
                and any(
                    actual_market.get(row["fund_code"], {}).get(key)
                    != recorded_market[row["fund_code"]].get(key)
                    for key in ("latest_nav_date", "observed_at")
                )
                for row in rows
            ):
                valid_batch = False
                error = prior_error or "本地行情与上次刷新批次不一致"
                report = session.write_report(None, error=error, unavailable_funds=sorted(funds))
        if market_complete:
            report["market_data"] = [dict(row) for row in prior_market]
            if not valid_batch:
                for row in report["market_data"]:
                    row["status"] = "unknown"
        elif not valid_batch:
            report["market_data"] = [
                {
                    "fund_code": code,
                    "latest_nav_date": None,
                    "observed_at": None,
                    "status": "unknown",
                }
                for code in sorted(funds)
            ]
        report["warnings"] = list(dict.fromkeys([*report.get("warnings", []), *warnings]))
        atomic_json(session.root / "report.json", report)
        return {
            "status": "updated" if valid_batch else "unknown",
            "reason": None if valid_batch else "refresh_source_unavailable",
            "report_status": report["status"],
            "market_data": report["market_data"],
        }
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        return {"status": "failed", "detail": f"{type(exc).__name__}: {exc}"}
