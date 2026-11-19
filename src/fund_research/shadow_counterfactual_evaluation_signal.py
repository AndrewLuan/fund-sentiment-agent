"""登记绑定事前评价计划的固定期限未来信号。

record_evaluation_signal 从已确认评价计划派生模型、基金窗口与日期等权基线，
复用共同影子预测核验、模型加载和推理管线。机会、结果及写后观察保存在独立
v2 账本；v1/v2 共用逻辑键并在共同 Ledger 锁内检查冲突。模型或数据不可用时
保留机会和原因，旧事件不追加评价绑定。read_evaluation_signals 重验登记、
预测、模型和来源；该模块不创建订单或评价标签。
完成证明同步并重新核对依赖后，再记录实际完成观察；缺少观察的旧记录保持未知。

所有时间使用调用时本机时钟；机会写后、结果与完成分别观察。独立时钟、
最后一次持久化及非协作并发写入的认证保持未知。
"""

import hashlib
import math
import uuid
from copy import deepcopy
from pathlib import Path

from . import paired_portfolio_protocol as directories
from . import provisional_comparison_registry as registry
from . import shadow_counterfactual_evaluation_plan as evaluation
from . import shadow_counterfactual_future_signal as legacy
from .paper import _instant

_OPPORTUNITIES = "shadow_fixed_horizon_evaluation_signal_opportunities"
_OPPORTUNITY_RECEIPTS = "shadow_fixed_horizon_evaluation_signal_opportunity_receipts"
_RESULTS = "shadow_fixed_horizon_evaluation_signal_results"
_RESULT_RECEIPTS = "shadow_fixed_horizon_evaluation_signal_result_receipts"
_COMPLETIONS = "shadow_fixed_horizon_evaluation_signal_completions"
_COMPLETION_OBSERVATIONS = "shadow_fixed_horizon_evaluation_signal_completion_observations"
_SCHEMA = "shadow_fixed_horizon_evaluation_signal_v2"


def _source_identity():
    return {
        "module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "legacy_signal_sha256": legacy._source_hash(),
        "evaluation_source": evaluation._source_identity(),
    }


_LOADED_SOURCE = _source_identity()


def _records(ledger, now, *, include_unobserved=False):
    """核验 v2 各阶段身份和实际时间；不更改 v1 记录。"""
    opportunities, by_event, receipts, results, observed, completions = {}, {}, {}, {}, {}, {}
    for item in ledger._read(_OPPORTUNITIES):
        ident = item["identity"]
        uuid.UUID(item["event_id"])
        if (
            set(item)
            != {
                "schema",
                "opportunity_id",
                "event_id",
                "identity",
                "dependencies",
                "recorded_at",
                "event_sha256",
            }
            or set(ident)
            != {"evaluation_plan_id", "plan_id", "intent_id", "prediction_id", "model_id"}
            or item["schema"] != _SCHEMA
            or item["opportunity_id"]
            != legacy._hash([ident["plan_id"], ident["intent_id"], ident["prediction_id"]])
            or item["event_sha256"]
            != legacy._hash({k: v for k, v in item.items() if k != "event_sha256"})
            or item["opportunity_id"] in opportunities
            or item["event_id"] in by_event
            or _instant(item["dependencies"]["forecast_observation"]["observed_at"])
            >= _instant(item["recorded_at"])
            or _instant(item["recorded_at"]) > now
        ):
            raise ValueError("invalid evaluation-bound opportunity")
        opportunities[item["opportunity_id"]] = item
        by_event[item["event_id"]] = item
    for item in ledger._read(_OPPORTUNITY_RECEIPTS):
        event = by_event[item["event_id"]]
        if (
            set(item)
            != {"event_id", "opportunity_id", "event_sha256", "observed_at", "receipt_sha256"}
            or item["event_id"] in receipts
            or item["opportunity_id"] != event["opportunity_id"]
            or item["event_sha256"] != event["event_sha256"]
            or item["receipt_sha256"]
            != legacy._hash({k: v for k, v in item.items() if k != "receipt_sha256"})
            or not _instant(event["recorded_at"]) <= _instant(item["observed_at"]) <= now
        ):
            raise ValueError("invalid evaluation-bound opportunity receipt")
        receipts[item["event_id"]] = item
    for item in ledger._read(_RESULTS):
        event = opportunities[item["opportunity_id"]]
        receipt = receipts[event["event_id"]]
        uuid.UUID(item["event_id"])
        if (
            set(item)
            != {
                "schema",
                "event_id",
                "opportunity_id",
                "opportunity_event_sha256",
                "opportunity_receipt_sha256",
                "status",
                "reason",
                "result",
                "started_at",
                "recorded_at",
                "event_sha256",
            }
            or item["schema"] != _SCHEMA
            or item["opportunity_id"] in results
            or item["opportunity_event_sha256"] != event["event_sha256"]
            or item["opportunity_receipt_sha256"] != receipt["receipt_sha256"]
            or item["event_sha256"]
            != legacy._hash({k: v for k, v in item.items() if k != "event_sha256"})
            or item["status"] not in {"predicted", "model_unavailable", "late"}
            or not _instant(receipt["observed_at"])
            <= _instant(item["started_at"])
            <= _instant(item["recorded_at"])
            <= now
        ):
            raise ValueError("invalid evaluation-bound result")
        if item["status"] == "predicted":
            value = item["result"]
            if (
                item["reason"] is not None
                or not isinstance(value, dict)
                or value.get("probability_target") != legacy._TARGET
                or type(value.get("fixed_horizon_net_profit_probability")) is not float
                or not math.isfinite(value["fixed_horizon_net_profit_probability"])
                or not 0 <= value["fixed_horizon_net_profit_probability"] <= 1
                or value.get("baseline_probability")
                != event["dependencies"]["evaluation"]["baseline"]["probability"]
                or _instant(item["recorded_at"]) > _instant(event["dependencies"]["deadline"])
            ):
                raise ValueError("invalid evaluation-bound probability")
        elif item["result"] is not None or not isinstance(item["reason"], str):
            raise ValueError("invalid unavailable evaluation signal")
        results[item["opportunity_id"]] = item
    for name, target, parent, parent_hash, hash_name in (
        (_RESULT_RECEIPTS, observed, results, "event_sha256", "receipt_sha256"),
        (_COMPLETIONS, completions, observed, "receipt_sha256", "completion_sha256"),
    ):
        for item in ledger._read(name):
            source = parent[item["opportunity_id"]]
            if (
                set(item) != {"opportunity_id", "parent_sha256", "observed_at", hash_name}
                or item["opportunity_id"] in target
                or item["parent_sha256"] != source[parent_hash]
                or item[hash_name]
                != legacy._hash({k: v for k, v in item.items() if k != hash_name})
                or not _instant(source.get("recorded_at", source.get("observed_at")))
                <= _instant(item["observed_at"])
                <= now
            ):
                raise ValueError("invalid evaluation signal observation")
            target[item["opportunity_id"]] = item
    final_observations = _completion_observations(ledger, opportunities, results, completions, now)
    if not include_unobserved:
        completions = {
            key: value for key, value in completions.items() if key in final_observations
        }
    return opportunities, receipts, results, observed, completions


def _completion_observations(ledger, opportunities, results, completions, now):
    """核验完成证明的写后观察；缺失观察保持未完成。"""
    output = {}
    for item in ledger._read(_COMPLETION_OBSERVATIONS):
        key = item["opportunity_id"]
        completion = completions[key]
        result = results[key]
        if (
            set(item) != {"opportunity_id", "parent_sha256", "observed_at", "observation_sha256"}
            or key in output
            or item["parent_sha256"] != completion["completion_sha256"]
            or item["observation_sha256"]
            != legacy._hash({k: v for k, v in item.items() if k != "observation_sha256"})
            or not _instant(completion["observed_at"]) <= _instant(item["observed_at"]) <= now
            or (
                result["status"] == "predicted"
                and _instant(item["observed_at"])
                > _instant(opportunities[key]["dependencies"]["deadline"])
            )
        ):
            raise ValueError("invalid evaluation signal completion observation")
        output[key] = item
    return output


def _binding(session, evaluation_plan_id, now, check):
    """重验评价账本、完成观察与冻结基线；模型当前失效不抹掉原选择。"""
    events, receipts, completions, uncertain = evaluation._records(session.ledger, now)
    matches = [item for item in events.values() if item["plan_id"] == evaluation_plan_id]
    if len(matches) != 1:
        raise ValueError("evaluation plan unavailable")
    event = matches[0]
    event_id = event["event_id"]
    if event_id in uncertain or event_id not in receipts or event_id not in completions:
        raise ValueError("evaluation completion unavailable")
    policy = event["identity"]["protocol"]
    deps = event["identity"]["dependencies"]
    plan_events, _, plan_confirmations = legacy.plans._records(session.ledger, now)
    plan_event = plan_events.get(policy["plan_id"])
    plan_confirmation = plan_confirmations.get(plan_event["event_id"]) if plan_event else None
    if plan_event is None or plan_confirmation is None:
        raise ValueError("shadow plan completion unavailable")
    registered_policy = plan_event["identity"]["policy"]
    if any(
        evaluation._overlap(
            item["identity"]["protocol"],
            event["identity"]["protocol"],
            item["identity"].get("dependencies", {}).get("plan_protocol"),
            event["identity"].get("dependencies", {}).get("plan_protocol"),
            registered_policy,
        )
        for item in events.values()
        if item["event_id"] != event_id
    ):
        raise ValueError("overlapping evaluation window")
    if (
        evaluation._source_identity() != evaluation._LOADED_SOURCE
        or event["identity"]["source_identity"] != evaluation._LOADED_SOURCE
    ):
        raise ValueError("evaluation source changed")
    final = [
        x for x in session.ledger._read(evaluation._FINALIZATIONS) if x["event_id"] == event_id
    ]
    sync = [
        x for x in session.ledger._read(evaluation._SYNC_OBSERVATIONS) if x["event_id"] == event_id
    ]
    if len(final) != 1 or len(sync) != 1:
        raise ValueError("evaluation final observation unavailable")
    for name in (
        evaluation._EVENTS,
        evaluation._RECEIPTS,
        evaluation._COMPLETIONS,
        evaluation._FINALIZATIONS,
        evaluation._SYNC_OBSERVATIONS,
    ):
        registry._sync(session.ledger, name, check)
    if uncertain:
        registry._sync(session.ledger, evaluation._UNCERTAINTIES, check)
    legacy.plans._verify_bound_records(session, plan_event, now)
    if legacy.plans._automatic(plan_event["identity"]["policy"]):
        observed = [
            item
            for item in session.ledger._read(legacy.plans._AUTOMATIC_COMPLETIONS)
            if item["event_id_ref"] == plan_event["event_id"]
        ]
        if len(observed) != 1:
            raise ValueError("shadow plan completion unavailable")
        plan_completion_sha256 = observed[0]["completion_sha256"]
        plan_completed_at = observed[0]["observed_at"]
    else:
        plan_completion_sha256 = plan_confirmation["confirmation_sha256"]
        plan_completed_at = plan_confirmation["confirmed_at"]
    if (
        deps["plan_event_sha256"] != plan_event["event_sha256"]
        or deps["plan_confirmation_sha256"] != plan_confirmation["confirmation_sha256"]
        or deps["plan_completion_sha256"] != plan_completion_sha256
        or deps["plan_completed_at"] != plan_completed_at
        or deps.get("plan_protocol") != registered_policy
    ):
        raise ValueError("shadow plan completion changed")
    return {
        "evaluation_plan_id": evaluation_plan_id,
        "event_sha256": event["event_sha256"],
        "completion_sha256": completions[event_id]["completion_sha256"],
        "finalization_sha256": final[0]["finalization_sha256"],
        "sync_observation_sha256": sync[0]["observation_sha256"],
        "completed_at": sync[0]["observed_at"],
        "protocol": deepcopy(policy),
        "baseline": deepcopy(deps["baseline"]),
        "model_event_id": deps["model_event_id"],
        "model_event_sha256": deps["model_event_sha256"],
        "model_sha256": deps["model_sha256"],
        "model_completion_sha256": deps["model_completion_sha256"],
        "model_completed_at": deps["model_completed_at"],
        "plan_event_sha256": deps["plan_event_sha256"],
        "plan_confirmation_sha256": deps["plan_confirmation_sha256"],
        "plan_completion_sha256": plan_completion_sha256,
        "plan_completed_at": plan_completed_at,
    }


def _check_binding(binding, context):
    policy, forecast = binding["protocol"], context["forecast"]
    cutoff = _instant(forecast["information_cutoff"])
    if (
        policy["plan_id"] != context["plan_id"]
        or _instant(policy["start_at"]) > cutoff
        or _instant(binding["completed_at"]) >= cutoff
        or _instant(binding["model_completed_at"]) >= cutoff
        or forecast["target_nav_date"] > policy["end_target_date"]
        or binding["plan_event_sha256"] != context["plan_event_sha256"]
        or binding["plan_confirmation_sha256"] != context["plan_confirmation_sha256"]
        or not math.isfinite(float(binding["baseline"]["probability"]))
        or not 0 <= float(binding["baseline"]["probability"]) <= 1
    ):
        raise ValueError("evaluation binding not available before forecast cutoff")


def _captured(session, event):
    pair, reason = legacy._model_and_inputs(session, event)
    if reason:
        return None, reason
    model, capture = pair
    binding = event["dependencies"]["evaluation"]
    if (
        capture["model_event"]["event_id"] != binding["model_event_id"]
        or capture["model_event"]["event_sha256"] != binding["model_event_sha256"]
        or capture["model_event"]["model_sha256"] != binding["model_sha256"]
        or capture["model_completion"]["completion_sha256"] != binding["model_completion_sha256"]
        or legacy._hash(capture["model_event"]["evaluation"]["samples"])
        != binding["baseline"]["sample_sha256"]
        or not math.isclose(
            capture["baseline_probability"],
            binding["baseline"]["probability"],
            rel_tol=0,
            abs_tol=1e-12,
        )
    ):
        raise ValueError("evaluation baseline or model changed")
    capture["baseline_probability"] = binding["baseline"]["probability"]
    return (model, capture), None


def _context(session, binding, intent_id, prediction_id, now, *, require_current=True):
    plan_id = binding["protocol"]["plan_id"]
    context = legacy._context(
        session, plan_id, intent_id, prediction_id, now, require_current=require_current
    )
    context = {
        **context,
        "plan_id": plan_id,
        "evaluation": binding,
        "v2_source_identity": _LOADED_SOURCE,
    }
    _check_binding(binding, context)
    return context


def _result(event, receipts, results, observed, completions, completion_observation=None):
    result = legacy._result(event, receipts, results, observed, completions)
    result.update(
        evaluation_binding="predeclared_local_observation",
        completion_durability_authentication="unknown",
        runtime_source_equivalence="unknown",
        concurrent_write_authentication="unknown",
        completion_observation=completion_observation,
    )
    return result


def record_evaluation_signal(session, *, evaluation_plan_id, intent_id, prediction_id):
    """按事前评价计划登记实际机会，模型与基线由该计划固定。"""
    if any(
        not isinstance(x, str) or not x.strip() or x != x.strip()
        for x in (evaluation_plan_id, intent_id, prediction_id)
    ):
        raise ValueError("evaluation plan, intent and prediction identities required")
    if _source_identity() != _LOADED_SOURCE:
        raise ValueError("evaluation signal source changed")
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        binding = _binding(session, evaluation_plan_id, now, check)
        plan_id, model_id = binding["protocol"]["plan_id"], binding["protocol"]["model_id"]
        key = legacy._hash([plan_id, intent_id, prediction_id])
        old = legacy._records(session.ledger, now)[0]
        if key in old:
            raise ValueError("legacy signal opportunity already fixed")
        events, receipts, results, observed, completions = _records(session.ledger, now)
        identity = {
            "evaluation_plan_id": evaluation_plan_id,
            "plan_id": plan_id,
            "intent_id": intent_id,
            "prediction_id": prediction_id,
            "model_id": model_id,
        }
        prior = events.get(key)
        if prior is not None:
            if prior["identity"] != identity:
                raise ValueError("evaluation signal opportunity already fixed")
            return next(
                item
                for item in read_evaluation_signals(session)
                if item["opportunity"]["opportunity_id"] == key
            )
        context = _context(session, binding, intent_id, prediction_id, now)
        recorded = _instant(session.clock())
        if recorded < now or recorded <= _instant(context["forecast_observation"]["observed_at"]):
            raise ValueError("evaluation opportunity clock predates forecast")
        if (
            _binding(session, evaluation_plan_id, _instant(session.clock()), check) != binding
            or _source_identity() != _LOADED_SOURCE
        ):
            raise ValueError("evaluation binding changed before opportunity")
        event = {
            "schema": _SCHEMA,
            "opportunity_id": key,
            "event_id": uuid.uuid4().hex,
            "identity": identity,
            "dependencies": context,
            "recorded_at": recorded.isoformat(),
        }
        event["event_sha256"] = legacy._hash(event)
        legacy._append(session.ledger, _OPPORTUNITIES, event, check)
        observed_at = _instant(session.clock())
        if observed_at < recorded:
            raise ValueError("evaluation opportunity clock moved backwards")
        receipt = {
            "event_id": event["event_id"],
            "opportunity_id": key,
            "event_sha256": event["event_sha256"],
            "observed_at": observed_at.isoformat(),
        }
        receipt["receipt_sha256"] = legacy._hash(receipt)
        legacy._append(session.ledger, _OPPORTUNITY_RECEIPTS, receipt, check)
        started = _instant(session.clock())
        if started < observed_at:
            raise ValueError("evaluation signal start clock moved backwards")
        deadline = _instant(context["deadline"])
        result, reason = None, None
        if started > deadline:
            status, reason = "late", "opportunity_after_deadline"
        elif session.settings.enabled is not True:
            status, reason = "model_unavailable", "forward_disabled"
        else:
            pair, reason = _captured(session, event)
            if pair is None:
                status = "model_unavailable"
            else:
                model, capture = pair
                if _source_identity() != _LOADED_SOURCE:
                    raise ValueError("evaluation signal source changed before inference")
                probability = legacy.existing_signal._probability(model, capture)
                if _source_identity() != _LOADED_SOURCE:
                    raise ValueError("evaluation signal source changed after inference")
                if (
                    _context(
                        session,
                        _binding(session, evaluation_plan_id, _instant(session.clock()), check),
                        intent_id,
                        prediction_id,
                        _instant(session.clock()),
                    )
                    != context
                ):
                    raise ValueError("evaluation signal dependencies changed")
                checked, checked_reason = _captured(session, event)
                if checked_reason or checked[1] != capture:
                    raise ValueError("evaluation model dependencies changed")
                status, result = "predicted", legacy._payload(probability, capture)
        ended = _instant(session.clock())
        if ended < started:
            raise ValueError("evaluation signal clock moved backwards")
        if _source_identity() != _LOADED_SOURCE:
            raise ValueError("evaluation signal source changed")
        if ended > deadline:
            status, reason, result = "late", "signal_after_deadline", None
        record = {
            "schema": _SCHEMA,
            "event_id": uuid.uuid4().hex,
            "opportunity_id": key,
            "opportunity_event_sha256": event["event_sha256"],
            "opportunity_receipt_sha256": receipt["receipt_sha256"],
            "status": status,
            "reason": reason,
            "result": result,
            "started_at": started.isoformat(),
            "recorded_at": ended.isoformat(),
        }
        record["event_sha256"] = legacy._hash(record)
        legacy._append(session.ledger, _RESULTS, record, check)
        result_time = _instant(session.clock())
        if result_time < ended:
            raise ValueError("evaluation result observation clock moved backwards")
        result_receipt = legacy._observation(
            key, record["event_sha256"], result_time, "receipt_sha256"
        )
        legacy._append(session.ledger, _RESULT_RECEIPTS, result_receipt, check)
        final_time = _instant(session.clock())
        if final_time < result_time:
            raise ValueError("evaluation completion clock moved backwards")
        if status == "predicted":
            if (
                final_time > deadline
                or _binding(session, evaluation_plan_id, final_time, check) != binding
            ):
                return _result(
                    event, {event["event_id"]: receipt}, {key: record}, {key: result_receipt}, {}
                )
            if (
                _context(session, binding, intent_id, prediction_id, _instant(session.clock()))
                != context
            ):
                return _result(
                    event, {event["event_id"]: receipt}, {key: record}, {key: result_receipt}, {}
                )
            final_pair, final_reason = _captured(session, event)
            if final_reason or final_pair[1] != capture:
                return _result(
                    event, {event["event_id"]: receipt}, {key: record}, {key: result_receipt}, {}
                )
            final_time = _instant(session.clock())
            if final_time > deadline or final_time < result_time:
                return _result(
                    event, {event["event_id"]: receipt}, {key: record}, {key: result_receipt}, {}
                )
        if _source_identity() != _LOADED_SOURCE:
            raise ValueError("evaluation signal source changed before completion")
        final_now = _instant(session.clock())
        if _binding(session, evaluation_plan_id, final_now, check) != binding:
            raise ValueError("evaluation binding changed before completion")
        current = _records(session.ledger, final_now)
        if (
            current[0].get(key) != event
            or current[1].get(event["event_id"]) != receipt
            or current[2].get(key) != record
            or current[3].get(key) != result_receipt
            or key in current[4]
            or key in legacy._records(session.ledger, final_now)[0]
        ):
            raise ValueError("evaluation signal proof changed before completion")
        final_time = _instant(session.clock())
        if final_time < final_now:
            raise ValueError("evaluation completion clock moved backwards")
        if _source_identity() != _LOADED_SOURCE:
            raise ValueError("evaluation signal source changed before completion")
        if status == "predicted" and final_time > deadline:
            return _result(
                event, {event["event_id"]: receipt}, {key: record}, {key: result_receipt}, {}
            )
        if status == "predicted" and session.settings.enabled is not True:
            raise ValueError("forward disabled before evaluation signal completion")
        completion = legacy._observation(
            key, result_receipt["receipt_sha256"], final_time, "completion_sha256"
        )
        legacy._append(session.ledger, _COMPLETIONS, completion, check)
        after_sync = _instant(session.clock())
        if after_sync < final_time:
            raise ValueError("evaluation completion sync clock moved backwards")
        if status == "predicted" and after_sync > deadline:
            return _result(
                event, {event["event_id"]: receipt}, {key: record}, {key: result_receipt}, {}
            )
        if _binding(session, evaluation_plan_id, after_sync, check) != binding:
            raise ValueError("evaluation binding changed after completion")
        if (
            _context(session, binding, intent_id, prediction_id, _instant(session.clock()))
            != context
        ):
            raise ValueError("evaluation forecast changed after completion")
        if status == "predicted":
            checked_pair, checked_reason = _captured(session, event)
            if checked_reason or checked_pair[1] != capture or session.settings.enabled is not True:
                raise ValueError("evaluation model changed after completion")
        checked = _instant(session.clock())
        current = _records(session.ledger, checked, include_unobserved=True)
        if (
            checked < after_sync
            or current[0].get(key) != event
            or current[1].get(event["event_id"]) != receipt
            or current[2].get(key) != record
            or current[3].get(key) != result_receipt
            or current[4].get(key) != completion
            or key in legacy._records(session.ledger, checked)[0]
            or _source_identity() != _LOADED_SOURCE
        ):
            raise ValueError("evaluation completion evidence changed")
        final_observed = _instant(session.clock())
        if final_observed < checked:
            raise ValueError("evaluation completion observation clock moved backwards")
        if status == "predicted" and final_observed > deadline:
            return _result(
                event, {event["event_id"]: receipt}, {key: record}, {key: result_receipt}, {}
            )
        final_observation = legacy._observation(
            key, completion["completion_sha256"], final_observed, "observation_sha256"
        )
        legacy._append(session.ledger, _COMPLETION_OBSERVATIONS, final_observation, check)
        return _result(
            event,
            {event["event_id"]: receipt},
            {key: record},
            {key: result_receipt},
            {key: completion},
            final_observation,
        )


def read_evaluation_signals(session):
    """只读重验 v2 信号；旧版同键、来源变化或缺失证明均保留 unknown。"""
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        records = _records(session.ledger, now)
        events, receipts, results, observed, completions = records
        completion_observations = _completion_observations(
            session.ledger, events, results, completions, now
        )
        old = legacy._records(session.ledger, now)[0]
        reports = []
        for key, event in events.items():
            report = _result(
                event, receipts, results, observed, completions, completion_observations.get(key)
            )
            try:
                ident = event["identity"]
                if key in old or _source_identity() != _LOADED_SOURCE:
                    raise ValueError("conflicting opportunity or changed source")
                binding = _binding(
                    session, ident["evaluation_plan_id"], _instant(session.clock()), check
                )
                context = _context(
                    session,
                    binding,
                    ident["intent_id"],
                    ident["prediction_id"],
                    _instant(session.clock()),
                    require_current=False,
                )
                if (
                    context != event["dependencies"]
                    or binding["protocol"]["model_id"] != ident["model_id"]
                ):
                    raise ValueError("evaluation signal dependencies changed")
                if report["status"] == "predicted":
                    pair, reason = _captured(session, event)
                    if (
                        reason
                        or legacy._payload(legacy.existing_signal._probability(*pair), pair[1])
                        != report["result"]
                    ):
                        raise ValueError("evaluation signal proof unavailable")
                if (
                    _records(session.ledger, _instant(session.clock())) != records
                    or _completion_observations(
                        session.ledger, events, results, completions, _instant(session.clock())
                    )
                    != completion_observations
                    or legacy._records(session.ledger, _instant(session.clock()))[0] != old
                    or _source_identity() != _LOADED_SOURCE
                ):
                    raise ValueError("evaluation signal records changed")
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, AttributeError):
                report.update(
                    status="unknown", reason="current_signal_proof_unavailable", result=None
                )
            reports.append(report)
        return reports
