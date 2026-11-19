"""只读生成固定期限未来评价的基金开放日预期网格和逐层覆盖。

从事前评价协议的基金规则构造每个观察日、目标日窗口；按身份关联实际预测、
信号、影子场景和当前资金审计。缺失、迟到、歧义、暂停、未到账、零收益与
未知均保留，未来窗口单列。返回前重新核对账本和场景审计；本模块不评分、
生成信号、写入订单、请求行情或声明正式优效。
"""

import hashlib
import math
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from . import paired_portfolio_protocol as directories
from . import sentiment_forecast_intent as forecasts
from . import shadow_counterfactual_archive as archive
from . import shadow_counterfactual_audit as audit
from . import shadow_counterfactual_discovery as discovery
from . import shadow_counterfactual_evaluation_plan as evaluation_plans
from . import shadow_counterfactual_evaluation_signal as evaluation_signals
from . import shadow_counterfactual_future_signal as signals
from . import shadow_counterfactual_model_load as model_load
from . import shadow_counterfactual_model_registry as models
from . import shadow_counterfactual_protocol as plans
from . import shadow_counterfactual_scenario as scenarios
from .models import Forecast, ForecastInput
from .paper import _instant, _offset, _session

_ZONE = ZoneInfo("Asia/Shanghai")


def _source_hash():
    paths = (
        Path(__file__),
        Path(evaluation_plans.__file__),
        Path(evaluation_signals.__file__),
        Path(signals.__file__),
        Path(model_load.__file__),
        Path(models.__file__),
        Path(forecasts.__file__),
        Path(archive.__file__),
        Path(audit.__file__),
        Path(discovery.__file__),
        Path(scenarios.__file__),
        Path(plans.__file__),
    )
    return directories._digest({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})


_LOADED_SOURCE = _source_hash()


def _expected(protocol, policy, now):
    """枚举开放观察日；申购暂停单列，尚未到截止的窗口保留 future。"""
    start = _instant(protocol.start_at)
    day = protocol.start_at.astimezone(_ZONE).date()
    rows = []
    while day <= protocol.end_target_date:
        cutoff = datetime.combine(day, policy.observation_cutoff, _ZONE)
        if _instant(cutoff) >= start:
            for code, fund in sorted(policy.funds.items()):
                if not _session(day, fund.rules):
                    continue
                target = _offset(day, 1, fund.rules)
                if target > protocol.end_target_date:
                    continue
                enabled = bool(fund.rules.subscription_allowed)
                rows.append(
                    {
                        "fund_code": code,
                        "observation_date": day.isoformat(),
                        "target_nav_date": target.isoformat(),
                        "window_cutoff": _instant(cutoff).isoformat(),
                        "scope_status": "eligible" if enabled else "subscription_disabled",
                        "window_status": "future" if now <= _instant(cutoff) else "due",
                    }
                )
        day += timedelta(days=1)
    return rows


def _ledger_snapshot(session, now):
    return {
        "predictions": session.ledger.records("predictions"),
        "evidence": session.ledger.records("evidence"),
        "methods": session.ledger.records("methods"),
        "annotations": session.ledger.records("annotations"),
        "sentiment_snapshots": session.ledger.records("sentiment_snapshots"),
        "intents": forecasts._rows(session.ledger, now)[0],
        "scenarios": scenarios._read(session.ledger, now),
        "signal_records": signals._records(session.ledger, now),
        "evaluation_signal_records": evaluation_signals._records(session.ledger, now),
        "archive": archive._records(session.ledger, now),
        "models": models._records(session.ledger, now),
        "evaluation_plans": evaluation_plans._records(session.ledger, now),
    }


def _forecast_status(session, row, policy, protocol, snapshot):
    matches = [
        item
        for item in snapshot["predictions"]
        if item.get("fund_code") == row["fund_code"]
        and item.get("target_nav_date") == row["target_nav_date"]
        and item.get("method_id") == policy.nav_method_id
        and item.get("mode") == "forward"
    ]
    if not matches:
        return {"status": "no_prediction", "prediction_id": None}
    if len(matches) != 1:
        return {"status": "ambiguous", "prediction_id": None, "count": len(matches)}
    try:
        raw = matches[0]
        prediction = Forecast.model_validate(raw)
        deadline = _instant(prediction.deadline)
        if (
            prediction.late
            or _instant(prediction.issued_at) > deadline
            or _instant(prediction.issued_at) > _instant(row["window_cutoff"])
        ):
            return {"status": "late", "prediction_id": prediction.prediction_id}
        if deadline > _instant(row["window_cutoff"]):
            return {"status": "ineligible_deadline", "prediction_id": prediction.prediction_id}
        request = prediction.model_dump(mode="json", include=set(ForecastInput.model_fields))
        candidates = [
            event for event in snapshot["intents"].values() if event["request"] == request
        ]
        if len(candidates) != 1:
            return {
                "status": "unknown",
                "prediction_id": prediction.prediction_id,
                "reason": "intent_missing_or_ambiguous",
            }
        if (
            deadline.astimezone(_ZONE).date().isoformat() != row["observation_date"]
            or _instant(prediction.information_cutoff) < _instant(protocol.start_at)
            or _instant(prediction.information_cutoff) < _instant(policy.start_at)
        ):
            return {
                "status": "unknown",
                "prediction_id": prediction.prediction_id,
                "reason": "forecast_window_mismatch",
            }
        linked = forecasts.verify_forecast_prediction(
            session.ledger,
            session.paper,
            intent_id=candidates[0]["intent_id"],
            prediction_id=prediction.prediction_id,
        )
        if linked["prediction_persistence_status"] == "after_deadline":
            return {"status": "late", "prediction_id": prediction.prediction_id}
        if (
            linked["prediction_persistence_status"] != "within_deadline"
            or linked["authenticated_timing_score_eligibility"] != "eligible_if_other_checks_pass"
            or linked["prediction"].model_dump(mode="json") != raw
        ):
            return {
                "status": "unknown",
                "prediction_id": prediction.prediction_id,
                "reason": "forecast_timing_unverified",
            }
        return {
            "status": "timely_eligible"
            if prediction.p_up >= policy.buy_threshold
            else "ineligible_threshold",
            "prediction_id": prediction.prediction_id,
            "intent_id": candidates[0]["intent_id"],
            "p_up": prediction.p_up,
        }
    except (ValueError, KeyError, TypeError, OSError) as exc:
        return {
            "status": "unknown",
            "prediction_id": matches[0].get("prediction_id"),
            "reason": f"forecast_proof_unavailable: {exc}",
        }


def _signal_status(
    plan_id,
    model_id,
    forecast,
    signal_rows,
    dependencies,
    training_sources_complete,
    model_available=True,
    training_has_known_sources=None,
):
    if forecast["status"] != "timely_eligible":
        return {"status": "not_applicable"}
    found = [
        row
        for row in signal_rows
        if row["opportunity"]["identity"]["plan_id"] == plan_id
        and row["opportunity"]["identity"]["prediction_id"] == forecast["prediction_id"]
    ]
    if not found:
        return {"status": "missing_signal" if model_available else "model_unavailable"}
    if len(found) != 1:
        return {"status": "ambiguous", "count": len(found)}
    item = found[0]
    ident = item["opportunity"]["identity"]
    if ident["intent_id"] != forecast["intent_id"]:
        return {"status": "unknown", "reason": "signal_intent_mismatch"}
    if ident["model_id"] is not None and ident["model_id"] != model_id:
        return {"status": "unknown", "reason": "signal_model_mismatch"}
    completion = item.get("completion")
    deadline = item["opportunity"]["dependencies"]["deadline"]
    if item["opportunity_timing"] == "unknown":
        return {"status": "unknown", "reason": item.get("reason")}
    if (
        item["opportunity_timing"] == "late"
        or item["status"] == "late"
        or (completion is not None and _instant(completion["observed_at"]) > _instant(deadline))
    ):
        return {"status": "late"}
    if item["status"] == "unknown":
        return {"status": "unknown", "reason": item.get("reason")}
    if item["status"] == "model_unavailable":
        return {"status": "model_unavailable", "reason": item.get("reason")}
    if ident["model_id"] is None:
        return {"status": "unknown", "reason": "signal_model_missing"}
    if item["opportunity_timing"] != "within_deadline" or item["status"] != "predicted":
        return {"status": "unknown", "reason": item.get("reason")}
    result = item["result"]
    if not isinstance(result, dict) or result.get("probability_target") != plans._SHADOW_TARGET:
        return {"status": "unknown", "reason": "signal_target_mismatch"}
    baseline = result.get("baseline_probability")
    if (
        result.get("model_event_id") != dependencies["model_event_id"]
        or result.get("model_sha256") != dependencies["model_sha256"]
        or result.get("model_completion_sha256") != dependencies["model_completion_sha256"]
        or isinstance(baseline, bool)
        or not isinstance(baseline, (float, int))
        or not math.isclose(
            baseline, dependencies["baseline"]["probability"], rel_tol=1e-12, abs_tol=1e-12
        )
    ):
        return {"status": "unknown", "reason": "signal_model_or_baseline_mismatch"}
    overlap = result.get("overlap_source_urls")
    future_sources = result.get("source_urls")
    if training_has_known_sources is None:
        training_has_known_sources = training_sources_complete
    known_overlap = (
        "overlap"
        if result.get("source_status") == "verified_local_dependencies"
        and isinstance(overlap, list)
        and overlap
        else "none_in_known_sources"
        if result.get("source_status") == "verified_local_dependencies"
        and training_has_known_sources
        and isinstance(overlap, list)
        and isinstance(future_sources, list)
        and future_sources
        else "unknown"
    )
    source_overlap = (
        "overlap"
        if known_overlap == "overlap"
        else "no_common_url"
        if training_sources_complete and known_overlap == "none_in_known_sources"
        else "unknown"
    )
    return {
        "status": "timely",
        "opportunity_id": item["opportunity"]["opportunity_id"],
        "source_overlap": source_overlap,
        "known_url_overlap": known_overlap,
        "source_independence": "unknown",
        "model_selection_time_authentication": "unknown",
    }


def _v2_binding_valid(item, evaluation_plan_id, registered):
    """重新比较评价计划、模型和基线的事前完成观察及 cutoff。"""
    try:
        if registered.get("status") != "registered":
            return False
        event = registered["event"]
        protocol = event["identity"]["protocol"]
        dependencies = event["identity"]["dependencies"]
        opportunity = item["opportunity"]
        ident = opportunity["identity"]
        context = opportunity["dependencies"]
        binding = context["evaluation"]
        cutoff = _instant(context["forecast"]["information_cutoff"])
        return bool(
            item.get("evaluation_binding") == "predeclared_local_observation"
            and opportunity["schema"] == evaluation_signals._SCHEMA
            and ident["evaluation_plan_id"] == evaluation_plan_id
            and ident["plan_id"] == protocol["plan_id"]
            and ident["model_id"] == protocol["model_id"]
            and ident["prediction_id"] == context["forecast"]["prediction_id"]
            and context["plan_id"] == protocol["plan_id"]
            and context["plan_event_sha256"] == dependencies["plan_event_sha256"]
            and context["plan_confirmation_sha256"] == dependencies["plan_confirmation_sha256"]
            and binding["evaluation_plan_id"] == evaluation_plan_id
            and binding["event_sha256"] == event["event_sha256"]
            and binding["completion_sha256"] == registered["completion"]["completion_sha256"]
            and binding["finalization_sha256"] == registered["finalization"]["finalization_sha256"]
            and binding["sync_observation_sha256"]
            == registered["finalization_sync_observation"]["observation_sha256"]
            and binding["completed_at"]
            == registered["finalization_sync_observation"]["observed_at"]
            and _instant(binding["completed_at"]) < _instant(protocol["start_at"])
            and _instant(binding["model_completed_at"]) < _instant(protocol["start_at"])
            and _instant(binding["plan_completed_at"]) < _instant(protocol["start_at"])
            and _instant(protocol["start_at"]) <= cutoff
            and context["forecast"]["target_nav_date"] <= protocol["end_target_date"]
            and _instant(binding["completed_at"]) < cutoff
            and _instant(binding["model_completed_at"]) < cutoff
            and binding["protocol"] == protocol
            and binding["baseline"] == dependencies["baseline"]
            and all(
                binding[name] == dependencies[name]
                for name in (
                    "model_event_id",
                    "model_event_sha256",
                    "model_sha256",
                    "model_completion_sha256",
                    "model_completed_at",
                    "plan_event_sha256",
                    "plan_confirmation_sha256",
                    "plan_completion_sha256",
                    "plan_completed_at",
                )
            )
        )
    except (KeyError, TypeError, ValueError):
        return False


def _v2_signal_status(
    plan_id,
    model_id,
    forecast,
    signal_rows,
    dependencies,
    training_sources_complete,
    model_available,
    training_has_known_sources,
    evaluation_plan_id,
    registered,
):
    status = _signal_status(
        plan_id,
        model_id,
        forecast,
        signal_rows,
        dependencies,
        training_sources_complete,
        model_available,
        training_has_known_sources,
    )
    if status["status"] != "timely":
        return status
    matches = [
        item
        for item in signal_rows
        if item["opportunity"]["opportunity_id"] == status["opportunity_id"]
    ]
    if len(matches) != 1 or not _v2_binding_valid(matches[0], evaluation_plan_id, registered):
        return {"status": "unknown", "reason": "evaluation_binding_unavailable"}
    status["evaluation_binding"] = "predeclared_local_observation"
    return status


def _case_status(row, plan_id, forecast, scene_events, discovered, audited, archive_records):
    matching = [
        event
        for event in scene_events.values()
        if event["identity"]["plan_id"] == plan_id
        and event["identity"]["fund_code"] == row["fund_code"]
        and event["identity"]["target_date"] == row["target_nav_date"]
    ]
    if not matching:
        return {"status": "missing_scenario"}, {"status": "not_available"}
    if len(matching) != 1:
        return {"status": "ambiguous"}, {"status": "unknown"}
    event = matching[0]
    key = event["scenario_key"]
    if forecast.get("prediction_id") != event["identity"]["prediction_id"]:
        return {"status": "unknown", "reason": "scenario_prediction_mismatch"}, {
            "status": "unknown"
        }
    finding = audited[key]
    stage = discovered.get(key, {}).get("stage", "unknown")
    if finding["status"] == "excluded_delayed":
        case = {"status": "delayed_exit", "scenario_key": key}
    elif finding["status"] == "observed" and finding.get("label") in {
        "positive",
        "negative",
        "zero",
    }:
        case = {"status": finding["label"], "scenario_key": key}
    else:
        mapping = {
            "buy_settlement_pending": "pending_confirmation",
            "holding": "holding",
            "distribution_pending": "pending_payment",
        }
        if stage == "exit_settlement_pending":
            exit_status = discovered.get(key, {}).get("exit_status")
            mapping[stage] = {
                "pending": "pending_exit_execution",
                "executed": "pending_exit_confirmation",
                "awaiting_payment": "pending_payment",
            }.get(exit_status, "exit_pending")
        normal_pending = {
            "ValueError: scenario requires one buy and one sell": {
                "buy_settlement_pending",
                "holding",
            },
            "ValueError: buy confirmation or sale payment pending": {
                "buy_settlement_pending",
                "exit_settlement_pending",
            },
            "ValueError: dividend coverage or payment unavailable": {"distribution_pending"},
        }
        allowed = stage in normal_pending.get(finding.get("reason"), set())
        case = {
            "status": mapping.get(stage, "unknown") if allowed else "unknown",
            "scenario_key": key,
            "reason": finding.get("reason"),
        }
    case["discovery_stage"] = stage
    latest, receipts, confirmations = archive_records
    event_version = latest.get(key)
    if event_version is None:
        return case, {"status": "missing"}
    event_id = event_version["event_id"]
    if receipts.get(event_id) is None or confirmations.get(event_id) is None:
        return case, {"status": "confirmation_unknown"}
    try:
        if (
            event_version["case"]["archive_method_sha256"] != archive._LOADED_SOURCE
            or directories._digest(archive._canonical(finding, archive._LOADED_SOURCE))
            != event_version["case_sha256"]
        ):
            return case, {"status": "changed_or_unknown"}
    except (ValueError, KeyError, TypeError):
        return case, {"status": "changed_or_unknown"}
    return case, {
        "status": "confirmed",
        "case_event_id": event_id,
        "case_sha256": event_version["case_sha256"],
        "confirmed_at": confirmations[event_id]["confirmed_at"],
    }


def _audit_snapshots(session, scenes, plan_id, expected_keys):
    results = {}
    for event in scenes.values():
        if (
            event["identity"]["plan_id"] == plan_id
            and (event["identity"]["fund_code"], event["identity"]["target_date"]) in expected_keys
        ):
            finding = audit.audit_scenario(session, scenario_key=event["scenario_key"])
            results[event["scenario_key"]] = {
                k: v for k, v in finding.items() if k != "observed_at"
            }
    return results


def _cross_version_conflict_windows(plan_id, v1_events, v2_events):
    """原始机会同键即冲突，缺回执或缺预测时也保留窗口冲突。"""
    output = set()
    for key in set(v1_events) & set(v2_events):
        for item in (v1_events[key], v2_events[key]):
            ident = item.get("identity", {})
            forecast = item.get("dependencies", {}).get("forecast", {})
            if (
                ident.get("plan_id") == plan_id
                and forecast.get("fund_code")
                and forecast.get("target_nav_date")
            ):
                output.add((forecast["fund_code"], forecast["target_nav_date"]))
    return output


def _frozen_registered(session, evaluation_plan_id):
    """保留已完成的历史评价协议，并由调用者单列当前依赖状态。"""
    events, receipts, completions, uncertain = evaluation_plans._records(
        session.ledger, _instant(session.clock())
    )
    matched = [event for event in events.values() if event["plan_id"] == evaluation_plan_id]
    if len(matched) != 1:
        raise ValueError("frozen evaluation plan unavailable")
    event = matched[0]
    event_id = event["event_id"]
    shadow = plans.read_plan(session, event["identity"]["protocol"]["plan_id"])
    if any(
        evaluation_plans._overlap(
            item["identity"]["protocol"],
            event["identity"]["protocol"],
            item["identity"].get("dependencies", {}).get("plan_protocol"),
            event["identity"].get("dependencies", {}).get("plan_protocol"),
            shadow.get("protocol"),
        )
        for item in events.values()
        if item["event_id"] != event_id
    ):
        raise ValueError("overlapping evaluation window")
    if (
        event_id not in receipts
        or event_id not in completions
        or event_id in uncertain
        or evaluation_plans._source_identity() != evaluation_plans._LOADED_SOURCE
        or event["identity"]["source_identity"] != evaluation_plans._LOADED_SOURCE
    ):
        raise ValueError("frozen evaluation proof unavailable")
    dependencies = event["identity"]["dependencies"]
    protocol = evaluation_plans.FutureEvaluationProtocol.model_validate(
        event["identity"]["protocol"]
    )
    if (
        shadow["timing_status"] != "before_start"
        or shadow["event_sha256"] != dependencies["plan_event_sha256"]
        or shadow["confirmation"]["confirmation_sha256"] != dependencies["plan_confirmation_sha256"]
        or shadow["protocol"] != dependencies["plan_protocol"]
    ):
        raise ValueError("frozen shadow plan identity unavailable")
    if plans._automatic(shadow["protocol"]):
        matches = [
            row
            for row in session.ledger._read(plans._AUTOMATIC_COMPLETIONS)
            if row["event_id_ref"] == shadow["event_id"]
        ]
        if len(matches) != 1:
            raise ValueError("frozen shadow completion unavailable")
        completion_hash = matches[0]["completion_sha256"]
        completion_time = matches[0]["observed_at"]
    else:
        completion_hash = shadow["confirmation"]["confirmation_sha256"]
        completion_time = shadow["confirmation"]["confirmed_at"]
    if completion_hash != dependencies["plan_completion_sha256"] or _instant(
        completion_time
    ) != _instant(dependencies["plan_completed_at"]):
        raise ValueError("frozen shadow completion changed")
    model_events, model_receipts, model_confirmations, model_completions, model_uncertain = (
        models._records(session.ledger, _instant(session.clock()))
    )
    model_event_id = dependencies["model_event_id"]
    model = model_events[model_event_id]
    model_completion = model_completions[model_event_id]
    if (
        model_event_id in model_uncertain
        or model_event_id not in model_receipts
        or model_event_id not in model_confirmations
        or model["model_id"] != protocol.model_id
        or model["event_sha256"] != dependencies["model_event_sha256"]
        or model["model_sha256"] != dependencies["model_sha256"]
        or model_completion["completion_sha256"] != dependencies["model_completion_sha256"]
        or _instant(model_completion["observed_at"]) != _instant(dependencies["model_completed_at"])
    ):
        raise ValueError("frozen model identity unavailable")
    return event


def _same_model_inspection(first, second, started_at, first_end, second_start, second_end):
    a = {k: v for k, v in first.items() if k != "inspection_completed_at"}
    b = {k: v for k, v in second.items() if k != "inspection_completed_at"}
    if a != b:
        return False
    if not started_at <= first_end <= second_start <= second_end:
        return False
    if first.get("status") == "available":
        try:
            return (
                started_at <= _instant(first["inspection_completed_at"]) <= first_end
                and second_start <= _instant(second["inspection_completed_at"]) <= second_end
            )
        except (KeyError, TypeError, ValueError):
            return False
    return True


def evaluate_expected_coverage(session, *, evaluation_plan_id):
    """返回事前基金×开放日预期窗口和可核验的逐层覆盖。"""
    try:
        with session.lock, session.ledger.lock:
            now = _instant(session.clock())
            if _source_hash() != _LOADED_SOURCE or archive._source_hash() != archive._LOADED_SOURCE:
                return {"status": "unknown", "reason": "coverage_source_changed"}
            registered = evaluation_plans.read_future_evaluation(session, evaluation_plan_id)
            if registered.get("status") == "registered":
                event = registered["event"]
            elif registered.get("status") == "waiting" and registered.get("reason") in {
                "evaluation_dependencies_changed",
                "dependency_unavailable: fixed-horizon model unavailable for plan",
            }:
                event = _frozen_registered(session, evaluation_plan_id)
            else:
                return {
                    "status": "unknown",
                    "reason": "evaluation_plan_unusable",
                    "detail": registered.get("reason"),
                }
            identity = event["identity"]
            protocol = evaluation_plans.FutureEvaluationProtocol.model_validate(
                identity["protocol"]
            )
            policy = plans.parse_protocol(identity["dependencies"]["plan_protocol"])
            model_state = model_load.inspect_counterfactual_model(session, protocol.model_id)
            first_inspection_end = _instant(session.clock())
            if first_inspection_end < now:
                return {"status": "unknown", "reason": "coverage_clock_moved_backwards"}
            if (
                registered.get("status") != "registered"
                and model_state.get("status") == "available"
            ):
                return {
                    "status": "unknown",
                    "reason": "evaluation_dependencies_unavailable",
                    "detail": registered.get("reason"),
                }
            snapshot = _ledger_snapshot(session, now)
            signal_rows = signals.read_future_signals(session)
            v2_signal_rows = evaluation_signals.read_evaluation_signals(session)
            cross_version_conflicts = set(snapshot["signal_records"][0]) & set(
                snapshot["evaluation_signal_records"][0]
            )
            conflict_windows = _cross_version_conflict_windows(
                protocol.plan_id,
                snapshot["signal_records"][0],
                snapshot["evaluation_signal_records"][0],
            )
            discovered = discovery.discover_shadow_counterfactuals(session)
            if not discovered.get("discovery_complete"):
                return {
                    "status": "unknown",
                    "reason": "scenario_discovery_incomplete",
                    "errors": discovered.get("errors"),
                }
            by_scenario = {item["scenario_key"]: item for item in discovered["scenarios"]}
            scene_events = snapshot["scenarios"][0]
            rows = _expected(protocol, policy, now)
            expected_keys = {(row["fund_code"], row["target_nav_date"]) for row in rows}
            audit_results = _audit_snapshots(session, scene_events, protocol.plan_id, expected_keys)
            model_event = snapshot["models"][0][identity["dependencies"]["model_event_id"]]
            training_samples = model_event["evaluation"]["samples"]
            training_has_known_sources = any(
                isinstance(row.get("source_urls"), list) and row["source_urls"]
                for row in training_samples
            )
            training_sources_complete = bool(training_samples) and all(
                isinstance(row.get("source_urls"), list)
                and row["source_urls"]
                and all(isinstance(url, str) and bool(url) for url in row["source_urls"])
                for row in training_samples
            )
            for row in rows:
                if row["window_status"] == "future":
                    row.update(
                        prediction={"status": "future"},
                        signal={"status": "future"},
                        signal_v1={"status": "future"},
                        signal_v2={"status": "future"},
                        case={"status": "future"},
                        archive={"status": "future"},
                    )
                    if (row["fund_code"], row["target_nav_date"]) in conflict_windows:
                        conflict = {
                            "status": "unknown",
                            "reason": "cross_version_opportunity_conflict",
                        }
                        row.update(signal=conflict, signal_v1=conflict, signal_v2=conflict)
                    continue
                if row["scope_status"] != "eligible":
                    row.update(
                        prediction={"status": "not_applicable"},
                        signal={"status": "not_applicable"},
                        signal_v1={"status": "not_applicable"},
                        signal_v2={"status": "not_applicable"},
                        case={"status": "not_applicable"},
                        archive={"status": "not_applicable"},
                    )
                    if (row["fund_code"], row["target_nav_date"]) in conflict_windows:
                        conflict = {
                            "status": "unknown",
                            "reason": "cross_version_opportunity_conflict",
                        }
                        row.update(signal=conflict, signal_v1=conflict, signal_v2=conflict)
                    continue
                forecast = _forecast_status(session, row, policy, protocol, snapshot)
                row["prediction"] = forecast
                v1_status = _signal_status(
                    protocol.plan_id,
                    protocol.model_id,
                    forecast,
                    signal_rows,
                    identity["dependencies"],
                    training_sources_complete,
                    model_state.get("status") == "available",
                    training_has_known_sources,
                )
                v2_status = _v2_signal_status(
                    protocol.plan_id,
                    protocol.model_id,
                    forecast,
                    v2_signal_rows,
                    identity["dependencies"],
                    training_sources_complete,
                    model_state.get("status") == "available",
                    training_has_known_sources,
                    evaluation_plan_id,
                    registered,
                )
                has_conflict = (row["fund_code"], row["target_nav_date"]) in conflict_windows
                if forecast.get("prediction_id") and forecast.get("intent_id"):
                    logical_key = signals._hash(
                        [protocol.plan_id, forecast["intent_id"], forecast["prediction_id"]]
                    )
                    has_conflict = has_conflict or logical_key in cross_version_conflicts
                if has_conflict:
                    v1_status = v2_status = {
                        "status": "unknown",
                        "reason": "cross_version_opportunity_conflict",
                    }
                row["signal"] = v1_status
                row["signal_v1"] = v1_status
                row["signal_v2"] = v2_status
                row["case"], row["archive"] = _case_status(
                    row,
                    protocol.plan_id,
                    forecast,
                    scene_events,
                    by_scenario,
                    audit_results,
                    snapshot["archive"],
                )
            after_now = _instant(session.clock())
            if after_now < now:
                return {"status": "unknown", "reason": "coverage_clock_moved_backwards"}
            after = _ledger_snapshot(session, after_now)
            discovered_after = discovery.discover_shadow_counterfactuals(session)
            second_inspection_start = _instant(session.clock())
            model_state_after = model_load.inspect_counterfactual_model(session, protocol.model_id)
            second_inspection_end = _instant(session.clock())
            if (
                after != snapshot
                or {k: v for k, v in discovered_after.items() if k != "observed_at"}
                != {k: v for k, v in discovered.items() if k != "observed_at"}
                or signals.read_future_signals(session) != signal_rows
                or evaluation_signals.read_evaluation_signals(session) != v2_signal_rows
                or _audit_snapshots(session, after["scenarios"][0], protocol.plan_id, expected_keys)
                != audit_results
                or evaluation_plans.read_future_evaluation(session, evaluation_plan_id)
                != registered
                or not _same_model_inspection(
                    model_state,
                    model_state_after,
                    now,
                    first_inspection_end,
                    second_inspection_start,
                    second_inspection_end,
                )
                or _source_hash() != _LOADED_SOURCE
                or archive._source_hash() != archive._LOADED_SOURCE
            ):
                return {"status": "unknown", "reason": "coverage_inputs_changed"}
            if (
                after_now < first_inspection_end
                or second_inspection_start < after_now
                or _instant(session.clock()) < second_inspection_end
            ):
                return {"status": "unknown", "reason": "coverage_clock_moved_backwards"}
            counts = {
                key: dict(Counter(row[key]["status"] for row in rows))
                for key in ("prediction", "signal", "signal_v1", "signal_v2", "case", "archive")
            }
            due = [
                row
                for row in rows
                if row["window_status"] == "due" and row["scope_status"] == "eligible"
            ]
            timely_prediction = sum(
                row["prediction"]["status"] in {"timely_eligible", "ineligible_threshold"}
                for row in due
            )
            qualified = sum(row["prediction"]["status"] == "timely_eligible" for row in due)
            timely_signal = sum(row["signal"]["status"] == "timely" for row in due)
            paired = sum(
                row["signal"]["status"] == "timely"
                and row["case"]["status"] in {"positive", "negative"}
                and row["archive"]["status"] == "confirmed"
                for row in due
            )
            coverage = {
                "due_eligible_windows": len(due),
                "timely_predictions": timely_prediction,
                "qualified_predictions": qualified,
                "timely_signals": timely_signal,
                "paired_nonzero_archived": paired,
                "prediction_coverage": timely_prediction / len(due) if due else None,
                "signal_coverage_among_qualified": timely_signal / qualified if qualified else None,
                "paired_label_coverage_among_timely_signals": paired / timely_signal
                if timely_signal
                else None,
            }
            v2_timely = sum(row["signal_v2"]["status"] == "timely" for row in due)
            v2_paired = sum(
                row["signal_v2"]["status"] == "timely"
                and row["case"]["status"] in {"positive", "negative"}
                and row["archive"]["status"] == "confirmed"
                for row in due
            )
            return {
                "schema": "shadow_counterfactual_future_coverage_v1",
                "status": "observed",
                "evaluation_plan_id": evaluation_plan_id,
                "evaluation_dependency_status": registered.get("status"),
                "evaluation_dependency_reason": registered.get("reason"),
                "model_status": model_state.get("status"),
                "observed_at": now.isoformat(),
                "rows": rows,
                "counts": counts,
                "coverage": coverage,
                "signal_versions": {
                    "v1": {"timely_signals": timely_signal, "paired_nonzero_archived": paired},
                    "v2": {
                        "timely_signals": v2_timely,
                        "paired_nonzero_archived": v2_paired,
                        "signal_coverage_among_qualified": v2_timely / qualified
                        if qualified
                        else None,
                    },
                },
                "due_eligible_windows": sum(
                    row["window_status"] == "due" and row["scope_status"] == "eligible"
                    for row in rows
                ),
                "future_eligible_windows": sum(
                    row["window_status"] == "future" and row["scope_status"] == "eligible"
                    for row in rows
                ),
                "source_overlap_policy": "preserve_and_report_no_common_normalized_url_subset",
                "source_overlap_interpretation": "normalized_url_only",
                "source_independence": "unknown",
                "included_in_account_win_rate": False,
                "formal_forward_superiority_eligible": False,
                "model_selection_time_authentication": "unknown",
                "independent_time_authentication": "unknown",
                "corporate_action_coverage": "unknown",
                "source_authentication": "unknown",
            }
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, AttributeError) as exc:
        return {"status": "unknown", "reason": "coverage_verification_failed", "detail": str(exc)}
