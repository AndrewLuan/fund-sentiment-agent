"""冻结共同影子固定期限目标的前向模型信号与观察机会。

先登记计划、预测及当时选定的模型身份，再运行已确认的独立模型；不改变旧计划、
主账户 q 或共同影子买入选择。机会、结果、写后观察和完成证明分开保存；缺模型、
逾期和中断均保留实际时间及原因。频率基线使用模型训练样本的目标日期等权阳性率。
机会记录必须晚于预测写后观察，推理、结果、回执和完成观察依次使用实际时钟；
读取账本重新验证时序。时钟回拨保留未完成状态，独立时钟认证保持未知。
完成证明同步后复核依赖并单独记录实际完成观察，旧记录缺该观察保持未知。
冻结推理适配、特征投影、模型加载、预测验证与运行环境指纹，在推理前后复验；
运行内存与源码一致性及非协作写入保持未知。
来源比较沿认证预测及其基线依赖收集截止前证据；依赖或 URL 无法核验时保留
来源状态 unknown。候选特征仍使用其冻结输入包，原始证据和重复表达保持原样。
本模块只生成研究信号，不采集行情、不创建订单或标签，也不授权真实交易。
"""

import hashlib
import math
import re
import uuid
from collections import Counter
from copy import deepcopy
from pathlib import Path

from . import context_adjustment, trade_learning
from . import ledger as ledger_module
from . import paired_portfolio_protocol as directories
from . import provisional_comparison_registry as registry
from . import provisional_future_signal as existing_signal
from . import sentiment_forecast_intent as forecasts
from . import shadow_counterfactual_model_load as loader
from . import shadow_counterfactual_model_registry as models
from . import shadow_counterfactual_protocol as plans
from . import shadow_counterfactual_scenario as scenarios
from . import shadow_counterfactual_training as training
from .models import Evidence, Forecast, Method
from .paper import _instant

_OPPORTUNITIES = "shadow_fixed_horizon_signal_opportunities"
_OPPORTUNITY_RECEIPTS = "shadow_fixed_horizon_signal_opportunity_receipts"
_RESULTS = "shadow_fixed_horizon_signal_results"
_RESULT_RECEIPTS = "shadow_fixed_horizon_signal_result_receipts"
_COMPLETIONS = "shadow_fixed_horizon_signal_completions"
_COMPLETION_OBSERVATIONS = "shadow_fixed_horizon_signal_completion_observations"
_SCHEMA = "shadow_fixed_horizon_future_signal_v1"
_TARGET = training._TARGET


def _hash(value):
    return directories._digest(value)


def _source_identity():
    """固定预测验证、模型加载和推理适配的源码及运行环境。"""
    paths = {
        "future_signal": Path(__file__),
        "probability_adapter": Path(existing_signal.__file__),
        "feature_projection": Path(trade_learning.__file__),
        "model_loader": Path(loader.__file__),
        "forecast_verification": Path(forecasts.__file__),
        "scenario_eligibility": Path(scenarios.__file__),
        "counterfactual_protocol": Path(plans.__file__),
        "baseline_validation": Path(context_adjustment.__file__),
        "forecast_dependency_validation": Path(ledger_module.__file__),
    }
    return {
        "files": {
            name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()
        },
        "model_registry_and_environment": models._source_identity(),
    }


def _source_hash():
    return _hash(_source_identity())


_LOADED_IDENTITY = _source_identity()
_LOADED_SOURCE = _hash(_LOADED_IDENTITY)


def _records(ledger, now, *, include_unobserved=False):
    """验证机会、结果及观察之间的哈希和实际时间顺序。"""
    opportunities, by_event, receipts, results, observed, completions = {}, {}, {}, {}, {}, {}
    for event in ledger._read(_OPPORTUNITIES):
        ident = event["identity"]
        uuid.UUID(event["event_id"])
        if (
            set(event)
            != {
                "schema",
                "opportunity_id",
                "event_id",
                "identity",
                "dependencies",
                "recorded_at",
                "event_sha256",
            }
            or set(ident) != {"plan_id", "intent_id", "prediction_id", "model_id"}
            or event["schema"] != _SCHEMA
            or event["opportunity_id"]
            != _hash([ident["plan_id"], ident["intent_id"], ident["prediction_id"]])
            or event["event_sha256"]
            != _hash({k: v for k, v in event.items() if k != "event_sha256"})
            or event["opportunity_id"] in opportunities
            or event["event_id"] in by_event
            or _instant(event["dependencies"]["forecast_observation"]["observed_at"])
            >= _instant(event["recorded_at"])
            or _instant(event["recorded_at"]) > now
        ):
            raise ValueError("invalid fixed-horizon signal opportunity")
        opportunities[event["opportunity_id"]] = event
        by_event[event["event_id"]] = event
    for item in ledger._read(_OPPORTUNITY_RECEIPTS):
        event = by_event[item["event_id"]]
        if (
            set(item)
            != {"event_id", "opportunity_id", "event_sha256", "observed_at", "receipt_sha256"}
            or item["event_id"] in receipts
            or item["opportunity_id"] != event["opportunity_id"]
            or item["event_sha256"] != event["event_sha256"]
            or item["receipt_sha256"]
            != _hash({k: v for k, v in item.items() if k != "receipt_sha256"})
            or not _instant(event["recorded_at"]) <= _instant(item["observed_at"]) <= now
        ):
            raise ValueError("invalid signal opportunity receipt")
        receipts[item["event_id"]] = item
    for event in ledger._read(_RESULTS):
        opportunity = opportunities[event["opportunity_id"]]
        receipt = receipts[opportunity["event_id"]]
        uuid.UUID(event["event_id"])
        if (
            set(event)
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
            or event["schema"] != _SCHEMA
            or event["opportunity_id"] in results
            or event["opportunity_event_sha256"] != opportunity["event_sha256"]
            or event["opportunity_receipt_sha256"] != receipt["receipt_sha256"]
            or event["event_sha256"]
            != _hash({k: v for k, v in event.items() if k != "event_sha256"})
            or event["status"] not in {"predicted", "model_unavailable", "late"}
            or not _instant(receipt["observed_at"])
            <= _instant(event["started_at"])
            <= _instant(event["recorded_at"])
            <= now
        ):
            raise ValueError("invalid fixed-horizon signal result")
        if event["status"] == "predicted":
            value = event["result"]
            if (
                event["reason"] is not None
                or not isinstance(value, dict)
                or value.get("probability_target") != _TARGET
                or not isinstance(value.get("fixed_horizon_net_profit_probability"), float)
                or not math.isfinite(value["fixed_horizon_net_profit_probability"])
                or not 0 <= value["fixed_horizon_net_profit_probability"] <= 1
                or _instant(event["recorded_at"])
                > _instant(opportunity["dependencies"]["deadline"])
            ):
                raise ValueError("invalid fixed-horizon probability")
        elif event["result"] is not None or not isinstance(event["reason"], str):
            raise ValueError("invalid unavailable signal result")
        results[event["opportunity_id"]] = event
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
                or item[hash_name] != _hash({k: v for k, v in item.items() if k != hash_name})
                or not _instant(source.get("recorded_at", source.get("observed_at")))
                <= _instant(item["observed_at"])
                <= now
            ):
                raise ValueError("invalid fixed-horizon signal observation")
            target[item["opportunity_id"]] = item
    final_observations = _completion_observations(ledger, opportunities, results, completions, now)
    if not include_unobserved:
        completions = {
            key: value for key, value in completions.items() if key in final_observations
        }
    return opportunities, receipts, results, observed, completions


def _completion_observations(ledger, opportunities, results, completions, now):
    """核验完成证明的实际写后观察及准时信号的截止。"""
    output = {}
    for item in ledger._read(_COMPLETION_OBSERVATIONS):
        key = item["opportunity_id"]
        completion, result = completions[key], results[key]
        if (
            set(item) != {"opportunity_id", "parent_sha256", "observed_at", "observation_sha256"}
            or key in output
            or item["parent_sha256"] != completion["completion_sha256"]
            or item["observation_sha256"]
            != _hash({k: v for k, v in item.items() if k != "observation_sha256"})
            or not _instant(completion["observed_at"]) <= _instant(item["observed_at"]) <= now
            or (
                result["status"] == "predicted"
                and _instant(item["observed_at"])
                > _instant(opportunities[key]["dependencies"]["deadline"])
            )
        ):
            raise ValueError("invalid fixed-horizon signal completion observation")
        output[key] = item
    return output


def _context(session, plan_id, intent_id, prediction_id, now, *, require_current=True):
    plan = plans.read_plan(session, plan_id)
    if (
        plan["timing_status"] != "before_start"
        or (require_current and plan["current_configuration_status"] != "matching")
        or (require_current and plan["current_source_status"] != "matching")
    ):
        raise ValueError("counterfactual plan unavailable")
    policy = plans.parse_protocol(plan["protocol"])
    # 历史截止用于检查已冻结预测的资格；记录时始终使用实际当前时钟。
    linked = forecasts.verify_forecast_prediction(
        session.ledger, session.paper, intent_id=intent_id, prediction_id=prediction_id
    )
    prediction = linked["prediction"]
    deadline = _instant(prediction.deadline)
    checked_at = min(now, deadline)
    verified = scenarios._verified(
        session,
        {
            "policy": policy,
            "receipt": plan["durability_receipt"],
            "confirmation": plan["confirmation"],
        },
        intent_id,
        prediction_id,
        checked_at,
    )
    if verified["prediction"] != prediction:
        raise ValueError("forecast changed during opportunity verification")
    bundle = linked["intent"]["input_bundle"]["bundle"]
    return {
        "plan_event_sha256": plan["event_sha256"],
        "plan_receipt_sha256": plan["durability_receipt"]["receipt_sha256"],
        "plan_confirmation_sha256": plan["confirmation"]["confirmation_sha256"],
        "protocol": plan["protocol"],
        "forecast": prediction.model_dump(mode="json"),
        "forecast_observation": linked["persistence_observation"],
        "intent_event": linked["intent"]["event"],
        "bundle": bundle,
        "deadline": deadline.isoformat(),
        "source_sha256": _LOADED_SOURCE,
        "source_identity": _LOADED_IDENTITY,
    }


def _model_and_inputs(session, event):
    ident, context = event["identity"], event["dependencies"]
    model_id = ident["model_id"]
    if model_id is None:
        return None, "model_not_selected"
    prediction = context["forecast"]
    status = loader.load_counterfactual_model(
        session, model_id, information_cutoff=prediction["information_cutoff"]
    )
    if status["status"] != "available":
        return None, status.get("reason", "model_unavailable")
    if status["plan_id"] != ident["plan_id"] or status["target"] != _TARGET:
        return None, "model_plan_or_target_mismatch"
    events, _, _, completions, uncertain = models._records(
        session.ledger, _instant(session.clock())
    )
    model_event = events[status["event_id"]]
    completion = completions.get(status["event_id"])
    if (
        completion is None
        or status["event_id"] in uncertain
        or model_event["model_id"] != model_id
        or model_event["model_sha256"] != status["model_sha256"]
        or model_event["identity"]["candidate"] != status["candidate"]
        or completion["observed_at"] != status["model_completed_at"]
        or _instant(completion["observed_at"]) >= _instant(prediction["information_cutoff"])
    ):
        return None, "model_completion_unknown"
    rows = model_event["evaluation"]["samples"]
    if not rows or any(
        type(row["label"]) is not int
        or row["label"] not in (0, 1)
        or _instant(row["label_available_at"]) >= _instant(prediction["information_cutoff"])
        for row in rows
    ):
        return None, "baseline_training_cases_unavailable"
    counts = Counter(row["target_nav_date"] for row in rows)
    baseline = sum(row["label"] / counts[row["target_nav_date"]] for row in rows) / len(counts)
    features = trade_learning.project_prediction_features(
        prediction, context["bundle"]["material"]["evidence"]
    )
    values = trade_learning.candidate_feature_values([{"features": features}], status["candidate"])
    source = _source_dependencies(session, prediction, context["bundle"], rows)
    captured = {
        "model_event": deepcopy(model_event),
        "model_completion": deepcopy(completion),
        "model_input": values,
        "baseline_probability": float(baseline),
        "baseline_case_ids": [row["case_id"] for row in rows],
        **source,
    }
    return (status["model"], captured), None


def _source_dependencies(session, prediction, bundle, training_rows):
    """复验直接预测及基线链的证据来源；无法核对时不声称无重叠。"""
    unknown = {"source_status": "unknown", "source_urls": None, "overlap_source_urls": None}
    try:
        raw_predictions = forecasts.inputs._records(session.ledger, "predictions", "prediction_id")
        raw_methods = forecasts.inputs._records(session.ledger, "methods", "method_id")
        raw_evidence = forecasts.inputs._records(session.ledger, "evidence", "evidence_id")
        predictions = {
            key: Forecast.model_validate(value) for key, value in raw_predictions.items()
        }
        methods = {key: Method.model_validate(value) for key, value in raw_methods.items()}
        candidate = Forecast.model_validate(prediction)
        if (
            candidate.prediction_id not in predictions
            or predictions[candidate.prediction_id] != candidate
        ):
            raise ValueError("forecast identity unavailable")
        direct = bundle["material"]["evidence"]
        direct_by_id = {item["evidence_id"]: item for item in direct}
        if len(direct_by_id) != len(direct) or set(direct_by_id) != set(candidate.evidence_ids):
            raise ValueError("frozen forecast evidence unavailable")
        owners, seen = [], set()
        owner = candidate
        while True:
            if owner.prediction_id in seen:
                raise ValueError("forecast baseline dependency cycle")
            seen.add(owner.prediction_id)
            owners.append(owner)
            context_adjustment.validate_adjustment(
                owner, methods=methods, baselines=list(predictions.values())
            )
            if owner.context_adjustment is None:
                break
            baseline_id = owner.context_adjustment.baseline_prediction_id
            if baseline_id not in predictions:
                raise ValueError("forecast baseline unavailable")
            baseline = predictions[baseline_id]
            if (
                baseline.fund_code != owner.fund_code
                or baseline.target_nav_date != owner.target_nav_date
                or _instant(baseline.issued_at) > _instant(owner.information_cutoff)
                or _instant(baseline.information_cutoff) > _instant(owner.information_cutoff)
            ):
                raise ValueError("forecast baseline time or scope invalid")
            history = ledger_module._forecast_snapshot_history(
                session.ledger, baseline, _instant(baseline.information_cutoff)
            )
            if (
                history.empty
                or baseline.fund_code not in set(history.fund_code)
                or (history.nav_date >= baseline.target_nav_date).any()
                or (history.observed_at > _instant(baseline.information_cutoff)).any()
            ):
                raise ValueError("forecast baseline snapshot unavailable")
            owner = baseline
        session.ledger.validate_forecast_dependencies(owners)
        urls = set()
        for owner in owners:
            cutoff = _instant(owner.information_cutoff)
            for identity in owner.evidence_ids:
                item = raw_evidence[identity]
                source = Evidence.model_validate(item)
                if (
                    max(_instant(source.observed_at), _instant(source.recorded_at)) > cutoff
                    or (source.published_at and _instant(source.published_at) > cutoff)
                    or (source.related_funds and owner.fund_code not in source.related_funds)
                    or (owner is candidate and direct_by_id.get(identity) != item)
                ):
                    raise ValueError("forecast evidence identity or timing unavailable")
                urls.add(trade_learning._source_url(str(source.url)))
        if not urls:
            raise ValueError("forecast sources unavailable")
        training_urls = set()
        for row in training_rows:
            sources = row["source_urls"]
            if not isinstance(sources, list):
                raise ValueError("training sources unavailable")
            training_urls.update(trade_learning._source_url(url) for url in sources)
        return {
            "source_status": "verified_local_dependencies",
            "source_urls": sorted(urls),
            "overlap_source_urls": sorted(urls & training_urls),
        }
    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        AttributeError,
        RuntimeError,
        ArithmeticError,
    ):
        return unknown


def _append(ledger, name, value, check):
    ledger._append(name, value)
    registry._sync(ledger, name, check)


def _observation(opportunity_id, parent, now, name):
    value = {
        "opportunity_id": opportunity_id,
        "parent_sha256": parent,
        "observed_at": now.isoformat(),
    }
    value[name] = _hash(value)
    return value


def _payload(probability, captured):
    return {
        "probability_target": _TARGET,
        "fixed_horizon_net_profit_probability": probability,
        "baseline_probability": captured["baseline_probability"],
        "baseline_case_ids": captured["baseline_case_ids"],
        "model_event_id": captured["model_event"]["event_id"],
        "model_sha256": captured["model_event"]["model_sha256"],
        "model_completion_sha256": captured["model_completion"]["completion_sha256"],
        "model_input_sha256": _hash(captured["model_input"]),
        "source_status": captured["source_status"],
        "source_urls": captured["source_urls"],
        "overlap_source_urls": captured["overlap_source_urls"],
    }


def record_future_signal(session, *, plan_id, intent_id, prediction_id, model_id=None):
    """以真实时钟登记机会并记录信号或失败；同一机会不可更换模型。"""
    if any(
        not isinstance(x, str) or not x.strip() or x != x.strip()
        for x in (plan_id, intent_id, prediction_id)
    ):
        raise ValueError("plan, intent and prediction identities required")
    if model_id is not None and (
        not isinstance(model_id, str) or re.fullmatch(r"[a-f0-9]{64}", model_id) is None
    ):
        raise ValueError("invalid fixed-horizon model identity")
    if _source_hash() != _LOADED_SOURCE:
        raise ValueError("fixed-horizon signal source changed")
    identity = {
        "plan_id": plan_id,
        "intent_id": intent_id,
        "prediction_id": prediction_id,
        "model_id": model_id,
    }
    opportunity_id = _hash([plan_id, intent_id, prediction_id])
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        from . import shadow_counterfactual_evaluation_signal as evaluated

        if opportunity_id in evaluated._records(session.ledger, now)[0]:
            raise ValueError("evaluation signal opportunity already fixed")
        opportunities, receipts, results, observed, completions = _records(session.ledger, now)
        event = opportunities.get(opportunity_id)
        if event is not None:
            if event["identity"] != identity:
                raise ValueError("opportunity model identity already fixed")
            return next(
                report
                for report in read_future_signals(session)
                if report["opportunity"]["opportunity_id"] == opportunity_id
            )
        context = _context(session, plan_id, intent_id, prediction_id, now)
        recorded = _instant(session.clock())
        if recorded < now or recorded <= _instant(context["forecast_observation"]["observed_at"]):
            raise ValueError("opportunity clock predates verified forecast")
        event = {
            "schema": _SCHEMA,
            "opportunity_id": opportunity_id,
            "event_id": uuid.uuid4().hex,
            "identity": identity,
            "dependencies": context,
            "recorded_at": recorded.isoformat(),
        }
        event["event_sha256"] = _hash(event)
        _append(session.ledger, _OPPORTUNITIES, event, check)
        observed_at = _instant(session.clock())
        if observed_at < recorded:
            raise ValueError("opportunity observation clock moved backwards")
        receipt = {
            "event_id": event["event_id"],
            "opportunity_id": opportunity_id,
            "event_sha256": event["event_sha256"],
            "observed_at": observed_at.isoformat(),
        }
        receipt["receipt_sha256"] = _hash(receipt)
        _append(session.ledger, _OPPORTUNITY_RECEIPTS, receipt, check)
        started = _instant(session.clock())
        if started < observed_at:
            raise ValueError("signal start clock moved backwards")
        deadline = _instant(context["deadline"])
        result, reason = None, None
        if started > deadline:
            status, reason = "late", "opportunity_after_deadline"
        elif not session.settings.enabled:
            status, reason = "model_unavailable", "forward_disabled"
        else:
            pair, reason = _model_and_inputs(session, event)
            if pair is None:
                status = "model_unavailable"
            else:
                model, captured = pair
                if _source_hash() != _LOADED_SOURCE:
                    raise ValueError("signal source changed before inference")
                probability = existing_signal._probability(model, captured)
                if _source_hash() != _LOADED_SOURCE:
                    raise ValueError("signal source changed after inference")
                if (
                    _context(session, plan_id, intent_id, prediction_id, _instant(session.clock()))
                    != context
                ):
                    raise ValueError("signal forecast dependencies changed")
                checked_pair, checked_reason = _model_and_inputs(session, event)
                if (
                    checked_reason
                    or checked_pair[1] != captured
                    or _source_hash() != _LOADED_SOURCE
                ):
                    raise ValueError("signal model dependencies changed")
                status = "predicted"
                result = _payload(probability, captured)
        ended = _instant(session.clock())
        if _source_hash() != _LOADED_SOURCE:
            raise ValueError("signal source changed after inference")
        if ended < started:
            raise ValueError("signal clock moved backwards")
        if ended > deadline:
            status, reason, result = "late", "signal_after_deadline", None
        record = {
            "schema": _SCHEMA,
            "event_id": uuid.uuid4().hex,
            "opportunity_id": opportunity_id,
            "opportunity_event_sha256": event["event_sha256"],
            "opportunity_receipt_sha256": receipt["receipt_sha256"],
            "status": status,
            "reason": reason,
            "result": result,
            "started_at": started.isoformat(),
            "recorded_at": ended.isoformat(),
        }
        record["event_sha256"] = _hash(record)
        _append(session.ledger, _RESULTS, record, check)
        result_time = _instant(session.clock())
        if result_time < ended:
            raise ValueError("signal result observation clock moved backwards")
        result_receipt = _observation(
            opportunity_id, record["event_sha256"], result_time, "receipt_sha256"
        )
        _append(session.ledger, _RESULT_RECEIPTS, result_receipt, check)
        final_time = _instant(session.clock())
        if status == "predicted":
            if (
                final_time > deadline
                or _context(session, plan_id, intent_id, prediction_id, final_time) != context
            ):
                return _result(
                    event,
                    {event["event_id"]: receipt},
                    {opportunity_id: record},
                    {opportunity_id: result_receipt},
                    {},
                )
            final_pair, final_reason = _model_and_inputs(session, event)
            if final_reason or final_pair[1] != captured or _source_hash() != _LOADED_SOURCE:
                return _result(
                    event,
                    {event["event_id"]: receipt},
                    {opportunity_id: record},
                    {opportunity_id: result_receipt},
                    {},
                )
            final_time = _instant(session.clock())
            if final_time > deadline:
                return _result(
                    event,
                    {event["event_id"]: receipt},
                    {opportunity_id: record},
                    {opportunity_id: result_receipt},
                    {},
                )
        if final_time < result_time:
            raise ValueError("signal completion clock moved backwards")
        if _source_hash() != _LOADED_SOURCE:
            raise ValueError("signal source changed before completion")
        completion = _observation(
            opportunity_id, result_receipt["receipt_sha256"], final_time, "completion_sha256"
        )
        _append(session.ledger, _COMPLETIONS, completion, check)
        after_sync = _instant(session.clock())
        if after_sync < final_time:
            raise ValueError("signal completion sync clock moved backwards")
        if status == "predicted" and after_sync > deadline:
            return _result(
                event,
                {event["event_id"]: receipt},
                {opportunity_id: record},
                {opportunity_id: result_receipt},
                {},
            )
        if _context(session, plan_id, intent_id, prediction_id, after_sync) != context:
            raise ValueError("signal forecast changed after completion")
        if status == "predicted":
            checked_pair, checked_reason = _model_and_inputs(session, event)
            if (
                checked_reason
                or checked_pair[1] != captured
                or session.settings.enabled is not True
            ):
                raise ValueError("signal model changed after completion")
        checked = _instant(session.clock())
        current = _records(session.ledger, checked, include_unobserved=True)
        if (
            checked < after_sync
            or current[0].get(opportunity_id) != event
            or current[1].get(event["event_id"]) != receipt
            or current[2].get(opportunity_id) != record
            or current[3].get(opportunity_id) != result_receipt
            or current[4].get(opportunity_id) != completion
            or opportunity_id in evaluated._records(session.ledger, checked)[0]
            or _source_hash() != _LOADED_SOURCE
        ):
            raise ValueError("signal completion evidence changed")
        final_observed = _instant(session.clock())
        if final_observed < checked:
            raise ValueError("signal completion observation clock moved backwards")
        if status == "predicted" and final_observed > deadline:
            return _result(
                event,
                {event["event_id"]: receipt},
                {opportunity_id: record},
                {opportunity_id: result_receipt},
                {},
            )
        final_observation = _observation(
            opportunity_id, completion["completion_sha256"], final_observed, "observation_sha256"
        )
        _append(session.ledger, _COMPLETION_OBSERVATIONS, final_observation, check)
        return _result(
            event,
            {event["event_id"]: receipt},
            {opportunity_id: record},
            {opportunity_id: result_receipt},
            {opportunity_id: completion},
            final_observation,
        )


def _result(event, receipts, results, observed, completions, completion_observation=None):
    key = event["opportunity_id"]
    receipt, result, observation, completion = (
        receipts.get(event["event_id"]),
        results.get(key),
        observed.get(key),
        completions.get(key),
    )
    deadline = _instant(event["dependencies"]["deadline"])
    timely = bool(receipt and _instant(receipt["observed_at"]) <= deadline)
    complete = bool(result and observation and completion)
    if result and result["status"] == "predicted":
        complete = complete and _instant(completion["observed_at"]) <= deadline
    return {
        "opportunity": event,
        "opportunity_receipt": receipt,
        "opportunity_timing": "within_deadline" if timely else "late" if receipt else "unknown",
        "status": result["status"] if complete else "unknown",
        "reason": result["reason"] if complete else "observation_incomplete",
        "result": result["result"] if complete else None,
        "result_event": result,
        "result_receipt": observation,
        "completion": completion,
        "completion_observation": completion_observation,
        "completion_durability_authentication": "unknown",
        "formal_model_authorization": False,
        "model_selection_time_authentication": "unknown",
        "formal_forward_superiority_eligible": False,
        "independent_time_authentication": "unknown",
        "runtime_source_equivalence": "unknown",
        "concurrent_write_authentication": "unknown",
    }


def read_future_signals(session):
    """列出已登记机会及其不可回填的观察状态。"""
    with session.lock, session.ledger.lock:
        from . import shadow_counterfactual_evaluation_signal as evaluated

        v2_opportunities = evaluated._records(session.ledger, _instant(session.clock()))[0]
        opportunities, receipts, results, observed, completions = _records(
            session.ledger, _instant(session.clock())
        )
        completion_observations = _completion_observations(
            session.ledger, opportunities, results, completions, _instant(session.clock())
        )
        reports = []
        for event in opportunities.values():
            report = _result(
                event,
                receipts,
                results,
                observed,
                completions,
                completion_observations.get(event["opportunity_id"]),
            )
            try:
                ident = event["identity"]
                if event["opportunity_id"] in v2_opportunities:
                    raise ValueError("evaluation signal opportunity conflicts")
                context = _context(
                    session,
                    ident["plan_id"],
                    ident["intent_id"],
                    ident["prediction_id"],
                    _instant(session.clock()),
                    require_current=False,
                )
                if context != event["dependencies"] or _source_hash() != _LOADED_SOURCE:
                    raise ValueError("opportunity dependencies unavailable")
                if report["status"] == "predicted":
                    pair, reason = _model_and_inputs(session, event)
                    if reason:
                        raise ValueError("signal dependencies unavailable")
                    model, captured = pair
                    if (
                        _payload(existing_signal._probability(model, captured), captured)
                        != report["result"]
                    ):
                        raise ValueError("signal dependencies changed")
                current = _records(session.ledger, _instant(session.clock()))
                if current != (opportunities, receipts, results, observed, completions) or (
                    _completion_observations(
                        session.ledger,
                        opportunities,
                        results,
                        completions,
                        _instant(session.clock()),
                    )
                    != completion_observations
                ):
                    raise ValueError("signal records changed")
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, AttributeError):
                report.update(
                    status="unknown", reason="current_signal_proof_unavailable", result=None
                )
            reports.append(report)
        return reports
