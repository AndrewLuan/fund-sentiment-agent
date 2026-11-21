# 功能概述：根据本机预测与事前规则研究未来主账户动作。
# 主要职责：inspect_rolling_action 选择滚动评价计划并计算 NAV 或模型动作；
# freeze_rolling_action 记录动作和写后证明。读回与执行前重验复用同一计划、预测及信号证明。
# 代码库关系：由主策略选路与执行器调用，使用 V3 计划、评价信号及 paired_action_rules。
# 输入输出与副作用：恢复缺信号的已冻结动作时，按原冻结时间检查当时已登记的机会。
# 只登记模拟建议证明；订单由账户执行器提交。

import math
import os
from copy import deepcopy
from zoneinfo import ZoneInfo

from . import local_event_proofs as proofs
from . import main_strategy_policy_v3 as plans
from . import paired_action_rules as actions
from . import paired_portfolio_protocol as directories
from . import sentiment_advice_freeze as old_advice
from . import sentiment_forecast_intent as forecasts
from . import sentiment_missing_decision as missing
from . import shadow_counterfactual_evaluation_plan as evaluations
from . import shadow_counterfactual_evaluation_signal as signals
from . import shadow_counterfactual_protocol as shadows
from .paper import FundRules, _instant, _offset, _session

MAIN_STRATEGY_ROLLING_READY = False
_EVENTS = "main_strategy_rolling_actions"
_OBSERVATIONS = "main_strategy_rolling_action_observations"
_FINALS = "main_strategy_rolling_action_final_observations"
_COMPLETED = {}


def _completion_key(session, action_id):
    return (os.getpid(), str(session.ledger.root.resolve()), action_id)


def _boundary(status, **values):
    return {
        "status": status,
        **values,
        "scope": "local_simulated_advice_only",
        "execution_authorized": False,
        "formal_model_authorization": False,
        "source_authentication": "unknown",
        "independent_time_authentication": "unknown",
    }


def _eligible_plan(session, spec, forecast, rules, now, check):
    """先按冻结规则选取首个计划，再核验其真实绑定。"""
    if signals._source_identity() != signals._LOADED_SOURCE:
        raise ValueError("evaluation signal implementation changed")
    events, _, completions, uncertain = evaluations._records(session.ledger, now)
    sync = {}
    for row in session.ledger._read(evaluations._SYNC_OBSERVATIONS):
        if row["event_id"] in sync:
            raise ValueError("duplicate evaluation completion observation")
        sync[row["event_id"]] = row
    candidates = []
    for event_id, event in events.items():
        identity = event["identity"]
        protocol = identity["protocol"]
        if (
            protocol["plan_id"] != spec.signal_rule.shadow_plan_id
            or protocol["model_id"] != spec.candidate.model_id
        ):
            continue
        if _instant(protocol["start_at"]) > _instant(forecast.information_cutoff):
            continue
        policy = identity["dependencies"]["plan_protocol"]
        if (
            forecast.fund_code,
            forecast.target_nav_date.isoformat(),
        ) not in evaluations._target_keys(protocol, policy):
            continue
        if event_id in uncertain:
            raise ValueError("selected evaluation has uncertain completion")
        if event_id not in completions or event_id not in sync:
            continue
        observed = _instant(sync[event_id]["observed_at"])
        if observed < _instant(forecast.information_cutoff):
            candidates.append((observed, event["plan_id"], event))
    if not candidates:
        return None
    selected_at, evaluation_id, event = min(candidates, key=lambda value: (value[0], value[1]))
    binding = signals._binding(session, evaluation_id, now, check)
    policy = shadows.parse_protocol(event["identity"]["dependencies"]["plan_protocol"])
    if (
        binding["evaluation_plan_id"] != evaluation_id
        or binding["event_sha256"] != event["event_sha256"]
        or binding["sync_observation_sha256"] != sync[event["event_id"]]["observation_sha256"]
        or _instant(binding["completed_at"]) != selected_at
        or binding["protocol"] != event["identity"]["protocol"]
        or binding["model_sha256"] != spec.candidate.model_sha256
        or binding["model_completion_sha256"] != spec.candidate.model_completion_sha256
        or _instant(binding["completed_at"]) >= _instant(forecast.information_cutoff)
        or _instant(binding["model_completed_at"]) >= _instant(forecast.information_cutoff)
        or policy.holding_sessions != spec.candidate.holding_sessions
        or policy.nav_method_id != spec.candidate.nav_method_id
        or forecast.fund_code not in policy.funds
        or policy.funds[forecast.fund_code].rules.model_dump(mode="json")
        != rules.model_dump(mode="json")
    ):
        raise ValueError("selected evaluation identity differs from frozen strategy")
    return evaluation_id, binding


def _signal(session, evaluation_id, intent_id, prediction_id, forecast, now):
    selected = []
    for report in signals.read_evaluation_signals(session):
        ident = report["opportunity"]["identity"]
        if ident["intent_id"] == intent_id and ident["prediction_id"] == prediction_id:
            if ident["evaluation_plan_id"] != evaluation_id:
                raise ValueError("forecast signal is bound to a different evaluation")
            selected.append(report)
    if len(selected) > 1:
        raise ValueError("duplicate forecast signal")
    if not selected:
        return None, "signal_not_generated", None, None
    report = selected[0]
    signal_id = report["opportunity"]["opportunity_id"]
    if report["status"] in {"late", "model_unavailable"}:
        return None, report["status"], signal_id, report
    if report["status"] == "unknown" and report["reason"] == "observation_incomplete":
        return None, "signal_incomplete", signal_id, report
    if report["status"] != "predicted":
        raise ValueError("signal proof unavailable")
    q = report["result"]["fixed_horizon_net_profit_probability"]
    completion = report["completion_observation"]
    if (
        report["opportunity_timing"] != "within_deadline"
        or not isinstance(completion, dict)
        or not _instant(completion["observed_at"]) < now
        or _instant(completion["observed_at"]) > _instant(forecast.deadline)
        or type(q) is not float
        or not math.isfinite(q)
        or not 0 <= q <= 1
    ):
        raise ValueError("signal completion or probability unavailable")
    return q, "signal_available", signal_id, report


def _inspection_signal(session, evaluation_id, intent_id, prediction_id, forecast, now, frozen_at):
    if frozen_at is None:
        return _signal(session, evaluation_id, intent_id, prediction_id, forecast, now)
    for report in signals.read_evaluation_signals(session):
        opportunity = report["opportunity"]
        identity = opportunity["identity"]
        if (
            identity["intent_id"] == intent_id
            and identity["prediction_id"] == prediction_id
            and _instant(opportunity["recorded_at"]) <= frozen_at
        ):
            raise ValueError("preexisting signal omitted from action")
    return None, "signal_not_generated", None, None


def inspect_rolling_action(session, *, plan_id, intent_id, prediction_id, frozen_at=None):
    """按已登记预测和计划产生只读建议；实际动作由后续入口冻结。"""
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            if session.settings.enabled is not True:
                raise ValueError("forward configuration is disabled")
            plan = plans.read_main_strategy_plan(session, plan_id)
            if plan.get("status") != "waiting" or not isinstance(plan.get("event"), dict):
                raise ValueError("main strategy plan proof unavailable")
            identity = plan["event"]["identity"]
            spec = plans._parse(identity["plan"])
            linked = forecasts.verify_forecast_prediction(
                session.ledger, session.paper, intent_id=intent_id, prediction_id=prediction_id
            )
            forecast = linked["prediction"]
            observation = linked["persistence_observation"]
            policy = identity["account"]["policy"]
            code = forecast.fund_code
            rules = FundRules.model_validate(policy["rules"][code])
            local_day = now.astimezone(ZoneInfo("Asia/Shanghai")).date()
            if (
                linked["authenticated_timing_score_eligibility"] != "eligible_if_other_checks_pass"
                or not isinstance(observation, dict)
                or not _instant(observation["observed_at"]) < now
                or forecast.prediction_id != prediction_id
                or forecast.method_id != spec.candidate.nav_method_id
                or forecast.mode != "forward"
                or forecast.late
                or not _instant(spec.start_at)
                <= _instant(forecast.information_cutoff)
                < _instant(spec.end_at)
                or not _instant(forecast.information_cutoff)
                <= _instant(forecast.issued_at)
                <= now
                <= _instant(forecast.deadline)
                or not _session(local_day, rules)
                or _offset(forecast.base_nav_date, 1, rules) != forecast.target_nav_date
                or _offset(local_day, 1, rules) != forecast.target_nav_date
            ):
                raise ValueError("forecast identity or timing unavailable")
            thresholds = {key: policy[key] for key in ("buy_threshold", "sell_threshold")}
            baseline = actions.nav_intent(forecast.p_up, **thresholds)
            selected, binding, signal_id, signal_report, q = None, None, None, None, None
            reason = "nav_action_not_buy" if baseline != "buy" else "signal_disabled"
            if baseline == "buy" and spec.signal_rule.mode == "rolling_exact_model_v1":
                selection = _eligible_plan(session, spec, forecast, rules, now, check)
                if selection is None:
                    reason = "evaluation_plan_unavailable"
                else:
                    selected, binding = selection
                    q, reason, signal_id, signal_report = _inspection_signal(
                        session, selected, intent_id, prediction_id, forecast, now, frozen_at
                    )
            action = baseline
            if q is not None:
                action = actions.paired_candidate_intent(
                    forecast.p_up,
                    q,
                    **thresholds,
                    min_net_profit_probability=spec.candidate.minimum_probability,
                )["action"]
                reason = (
                    "fixed_horizon_gate_met" if action == "buy" else "fixed_horizon_gate_not_met"
                )
            if plans.read_main_strategy_plan(session, plan_id) != plan:
                raise ValueError("main strategy plan changed during action inspection")
            if (
                forecasts.verify_forecast_prediction(
                    session.ledger, session.paper, intent_id=intent_id, prediction_id=prediction_id
                )
                != linked
            ):
                raise ValueError("forecast changed during action inspection")
            if baseline == "buy" and spec.signal_rule.mode == "rolling_exact_model_v1":
                if _eligible_plan(session, spec, forecast, rules, now, check) != (
                    (selected, binding) if selected is not None else None
                ):
                    raise ValueError("evaluation selection changed during action inspection")
                if selected is not None and _inspection_signal(
                    session, selected, intent_id, prediction_id, forecast, now, frozen_at
                ) != (q, "signal_available" if q is not None else reason, signal_id, signal_report):
                    raise ValueError("signal changed during action inspection")
            end = _instant(session.clock())
            if end < now or end > _instant(forecast.deadline):
                raise ValueError("action inspection deadline unavailable")
            check()
            return _boundary(
                "advice",
                plan_id=plan_id,
                cycle_id=linked["intent"]["event"]["cycle_id"],
                intent_id=intent_id,
                prediction_id=prediction_id,
                fund_code=code,
                target_nav_date=forecast.target_nav_date.isoformat(),
                deadline=forecast.deadline.isoformat(),
                nav_probability=forecast.p_up,
                nav_action=baseline,
                action=action,
                signal_probability=q,
                evaluation_plan_id=selected,
                signal_id=signal_id,
                reason=reason,
                observed_at=end.isoformat(),
                local_prediction_proof=deepcopy(observation),
                local_evaluation_binding=deepcopy(binding),
                local_signal_report=deepcopy(signal_report),
            )
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
        return _boundary(
            "unknown", reason="action_evidence_unavailable", detail=f"{type(exc).__name__}: {exc}"
        )


def _stable_advice(value):
    result = deepcopy(value)
    result.pop("observed_at", None)
    return result


def _records(session, now):
    events, observations, finals = proofs._records(
        session.ledger, now, _EVENTS, _OBSERVATIONS, _FINALS
    )
    used = set()
    for event in events.values():
        identity = event["identity"]
        action = identity["action"]
        key = (identity["fund_code"], identity["target_date"])
        if (
            set(identity)
            != {
                "schema",
                "policy_id",
                "fund_code",
                "target_date",
                "decision",
                "action",
                "action_sha256",
            }
            or identity["schema"] != "main_strategy_rolling_action_v1"
            or identity["policy_id"] != action["plan_id"]
            or identity["fund_code"] != action["fund_code"]
            or identity["target_date"] != action["target_nav_date"]
            or action["status"] != "advice"
            or action["execution_authorized"] is not False
            or _instant(identity["decision"]["deadline"]) != _instant(action["deadline"])
            or identity["action_sha256"] != directories._digest(action)
            or key in used
        ):
            raise ValueError("rolling action identity conflict")
        used.add(key)
    return events, observations, finals


def _no_legacy_freeze(session, fund, target, now):
    existing, _, _ = old_advice._records(session.ledger, now)
    for event in existing.values():
        advice = event["advice"]
        if advice["fund_code"] == fund and advice["execution_date"] == target:
            raise ValueError("legacy advice already frozen")
    missing.assert_no_competing_decision(session.ledger, fund, target)


def read_frozen_rolling_action(session, action_id):
    """重读本机动作完成记录，当前依赖仍由执行入口单独复验。"""
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            events, observations, finals = _records(session, now)
            matches = [item for item in events.values() if item["record_id"] == action_id]
            if len(matches) != 1:
                raise ValueError("rolling action unavailable")
            event = matches[0]
            event_id = event["event_id"]
            if event_id not in observations or event_id not in finals:
                return _boundary("unknown", reason="rolling_action_incomplete", event=event)
            sync = [
                item
                for item in session.ledger._read(_FINALS + "_sync_observations")
                if item["event_id"] == event_id
            ]
            if len(sync) != 1:
                raise ValueError("rolling action sync observation unavailable")
            action = event["identity"]["action"]
            proof = (event, observations[event_id], finals[event_id], sync[0])
            same_process = _COMPLETED.get(
                _completion_key(session, action_id)
            ) == directories._digest(proof)
            reviewed_at = None
            if not same_process:
                # 以当前真实时间重新检查动作；原写入的完成时刻仍未知。
                if now >= _instant(action["deadline"]):
                    return _boundary(
                        "unknown", reason="rolling_action_completion_unverified", event=event
                    )
                _no_legacy_freeze(session, action["fund_code"], action["target_nav_date"], now)
                fresh = inspect_rolling_action(
                    session,
                    plan_id=action["plan_id"],
                    intent_id=action["intent_id"],
                    prediction_id=action["prediction_id"],
                    frozen_at=_instant(event["recorded_at"])
                    if action["reason"] == "signal_not_generated"
                    else None,
                )
                reviewed_at = _instant(session.clock())
                if (
                    fresh.get("status") != "advice"
                    or _stable_advice(fresh) != action
                    or not now <= reviewed_at < _instant(action["deadline"])
                    or _records(session, reviewed_at) != (events, observations, finals)
                ):
                    raise ValueError("rolling action fresh review unavailable")
            check()
            return _boundary(
                "recorded",
                event=event,
                observation=observations[event_id],
                final_observation=finals[event_id],
                final_sync_observation=sync[0],
                current_dependencies_authentication="unknown",
                legacy_exclusion="ledger_observation_only",
                original_completion_authentication="same_process_observed"
                if same_process
                else "unknown",
                fresh_reviewed_at=reviewed_at.isoformat() if reviewed_at else None,
            )
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
        return _boundary(
            "unknown", reason="rolling_action_unavailable", detail=f"{type(exc).__name__}: {exc}"
        )


def freeze_rolling_action(session, *, plan_id, intent_id, prediction_id):
    """在截止前保存实际建议；不创建账户占位或订单。"""
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            events, _, _ = _records(session, now)
            existing = [
                item
                for item in events.values()
                if item["identity"]["action"]["intent_id"] == intent_id
                and item["identity"]["action"]["prediction_id"] == prediction_id
            ]
            if existing:
                if len(existing) != 1 or existing[0]["identity"]["policy_id"] != plan_id:
                    raise ValueError("rolling action identity conflict")
                return read_frozen_rolling_action(session, existing[0]["record_id"])
            action = inspect_rolling_action(
                session, plan_id=plan_id, intent_id=intent_id, prediction_id=prediction_id
            )
            if action.get("status") != "advice":
                raise ValueError("rolling advice unavailable")
            stable = _stable_advice(action)
            fund, target = stable["fund_code"], stable["target_nav_date"]
            if any(
                item["identity"]["fund_code"] == fund and item["identity"]["target_date"] == target
                for item in events.values()
            ):
                raise ValueError("rolling action fund and target already claimed")
            _no_legacy_freeze(session, fund, target, now)
            observed = _instant(session.clock())
            deadline = _instant(stable["deadline"])
            if not now <= observed < deadline:
                raise ValueError("rolling action deadline unavailable")
            identity = {
                "schema": "main_strategy_rolling_action_v1",
                "policy_id": plan_id,
                "fund_code": fund,
                "target_date": target,
                "decision": {"observed_at": observed.isoformat(), "deadline": deadline.isoformat()},
                "action": stable,
                "action_sha256": directories._digest(stable),
            }

            def validate():
                check()
                _no_legacy_freeze(session, fund, target, _instant(session.clock()))
                actual = inspect_rolling_action(
                    session, plan_id=plan_id, intent_id=intent_id, prediction_id=prediction_id
                )
                if actual.get("status") != "advice" or _stable_advice(actual) != stable:
                    raise ValueError("rolling advice dependencies changed")

            saved = proofs._save(
                session, _EVENTS, _OBSERVATIONS, _FINALS, identity, deadline, check, validate
            )
            if saved["status"] == "observed" and saved["created"]:
                validate()
                finished = _instant(session.clock())
                if not observed <= finished < deadline:
                    raise ValueError("rolling action completion deadline passed")
                stored = _records(session, finished)
                event = saved["event"]
                sync = [
                    item
                    for item in session.ledger._read(_FINALS + "_sync_observations")
                    if item["event_id"] == event["event_id"]
                ]
                proof = (
                    event,
                    saved["observation"],
                    saved["final_observation"],
                    saved["final_sync_observation"],
                )
                if (
                    stored[0].get(event["event_id"]) != event
                    or stored[1].get(event["event_id"]) != saved["observation"]
                    or stored[2].get(event["event_id"]) != saved["final_observation"]
                    or sync != [saved["final_sync_observation"]]
                    or _instant(session.clock()) >= deadline
                ):
                    raise ValueError("rolling action completion changed")
                _COMPLETED[_completion_key(session, event["record_id"])] = directories._digest(
                    proof
                )
            return _boundary(
                "recorded" if saved["status"] == "observed" else "unknown",
                **{key: value for key, value in saved.items() if key != "status"},
                legacy_exclusion="ledger_observation_only",
                current_dependencies_authentication="local_revalidated",
            )
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
        return _boundary(
            "unknown", reason="rolling_action_unavailable", detail=f"{type(exc).__name__}: {exc}"
        )


def revalidate_frozen_rolling_action(session, action_id):
    """重验冻结时已有的计划、预测和信号；后到信号不改写已冻结动作。"""
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            proof = read_frozen_rolling_action(session, action_id)
            if proof.get("status") != "recorded":
                raise ValueError("frozen rolling action unavailable")
            event = proof["event"]
            action = event["identity"]["action"]
            frozen_at = _instant(event["recorded_at"])
            plan_id, intent_id, prediction_id = (
                action["plan_id"],
                action["intent_id"],
                action["prediction_id"],
            )
            plan = plans.read_main_strategy_plan(session, plan_id)
            if plan.get("status") != "waiting" or not isinstance(plan.get("event"), dict):
                raise ValueError("frozen strategy plan unavailable")
            identity = plan["event"]["identity"]
            spec = plans._parse(identity["plan"])
            linked = forecasts.verify_forecast_prediction(
                session.ledger, session.paper, intent_id=intent_id, prediction_id=prediction_id
            )
            forecast = linked["prediction"]
            if (
                linked["authenticated_timing_score_eligibility"] != "eligible_if_other_checks_pass"
                or linked["persistence_observation"] != action["local_prediction_proof"]
                or forecast.prediction_id != prediction_id
                or forecast.fund_code != action["fund_code"]
                or forecast.target_nav_date.isoformat() != action["target_nav_date"]
                or forecast.deadline.isoformat() != action["deadline"]
                or forecast.method_id != spec.candidate.nav_method_id
                or forecast.p_up != action["nav_probability"]
                or linked["intent"]["event"]["cycle_id"] != action["cycle_id"]
                or _instant(linked["persistence_observation"]["observed_at"]) >= frozen_at
            ):
                raise ValueError("frozen forecast dependencies changed")
            policy = identity["account"]["policy"]
            rules = FundRules.model_validate(policy["rules"][forecast.fund_code])
            thresholds = {key: policy[key] for key in ("buy_threshold", "sell_threshold")}
            baseline = actions.nav_intent(forecast.p_up, **thresholds)
            if baseline != action["nav_action"]:
                raise ValueError("frozen NAV action changed")
            selected, binding = action["evaluation_plan_id"], action["local_evaluation_binding"]
            if baseline == "buy" and spec.signal_rule.mode == "rolling_exact_model_v1":
                current = _eligible_plan(session, spec, forecast, rules, now, check)
                if current != ((selected, binding) if selected is not None else None):
                    raise ValueError("frozen evaluation selection changed")
            elif selected is not None:
                raise ValueError("unexpected frozen evaluation")
            saved_report = action["local_signal_report"]
            if selected is not None:
                reports = [
                    item
                    for item in signals.read_evaluation_signals(session)
                    if item["opportunity"]["identity"]["intent_id"] == intent_id
                    and item["opportunity"]["identity"]["prediction_id"] == prediction_id
                ]
                if len(reports) > 1:
                    raise ValueError("multiple forecast signals")
                current_report = reports[0] if reports else None
                if saved_report is None:
                    if (
                        current_report
                        and _instant(current_report["opportunity"]["recorded_at"]) <= frozen_at
                    ):
                        raise ValueError("preexisting signal omitted from action")
                else:
                    if (
                        current_report is None
                        or current_report["status"] == "unknown"
                        and current_report["reason"] != "observation_incomplete"
                    ):
                        raise ValueError("frozen signal proof unavailable")
                    for key in (
                        "opportunity",
                        "opportunity_receipt",
                        "result_event",
                        "result_receipt",
                        "completion",
                        "completion_observation",
                    ):
                        old, new = saved_report[key], current_report[key]
                        if old is not None and old != new:
                            raise ValueError("frozen signal observation changed")
                        if old is None and new is not None:
                            stamp = new.get("recorded_at", new.get("observed_at"))
                            if _instant(stamp) <= frozen_at:
                                raise ValueError("signal observation predates frozen action")
            elif saved_report is not None or action["signal_id"] is not None:
                raise ValueError("unexpected frozen signal")
            q = action["signal_probability"]
            if q is None:
                expected = baseline
            else:
                expected = actions.paired_candidate_intent(
                    forecast.p_up,
                    q,
                    **thresholds,
                    min_net_profit_probability=spec.candidate.minimum_probability,
                )["action"]
                if (
                    saved_report is None
                    or saved_report["result"]["fixed_horizon_net_profit_probability"] != q
                ):
                    raise ValueError("frozen signal probability changed")
            if action["action"] != expected:
                raise ValueError("frozen action mapping changed")
            check()
            return {**proof, "current_dependencies_authentication": "local_revalidated"}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
        return _boundary(
            "unknown",
            reason="rolling_action_revalidation_unavailable",
            detail=f"{type(exc).__name__}: {exc}",
        )
