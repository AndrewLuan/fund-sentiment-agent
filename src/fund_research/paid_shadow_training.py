# 功能概述：对逐建议到账影子案例进行分目标的非 LLM 开发评价。
# 主要职责：evaluate_paid_shadow 收集已到账案例，核对预测和实际可见时间，构造时间隔离折并训练候选。
# 代码库关系：复用 shadow_advice_horizon_research、shadow_trade_learning 的时间折与 trade_learning 特征，
# 以及现有 sklearn 基线、数值和字符模型；到账标签保持原本的买入净利或卖出减持有对照。
# 输入输出与副作用：读取本机模拟数据及研究案例审计；输出开发折结果，不保存模型、不进行策略推广。
# 样本不完整和零收益分别列出；训练前后检验截止时间，来源与独立时钟认证按原案例边界处理。

from collections import Counter
from datetime import date
from decimal import Decimal, InvalidOperation
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from . import attitude, experiment, shadow_trade_learning, trade_learning
from . import shadow_advice_horizon_archive as archive
from . import shadow_advice_horizon_binding as bindings
from . import shadow_advice_horizon_research as research
from .paper import _instant

_TARGETS = {"buy": "paid_buy_net_profit", "sell": "paid_sell_minus_holding_control_net_profit"}


def _local_label_times(session, entries):
    """重读本机版本链，以完整且内容一致的最早回执声明标记历史回放时间。"""
    events, observations, finals, _ = archive._records(session, _instant(session.clock()))
    syncs = session.ledger._read(archive._FINALS + "_sync_observations")
    result = {}
    for entry in entries:
        if entry.get("status") != "observed":
            continue
        case = entry["case"]
        binding_id = case["binding_id"]
        kind = "buy" if case["action"] == "buy" else "sell_comparison"
        try:
            versions = sorted(
                (
                    event
                    for event in events.values()
                    if event["identity"]["case"]["binding_id"] == binding_id
                    and event["identity"]["case"]["kind"] == kind
                ),
                key=lambda event: event["identity"]["case"]["revision"],
            )
            if not versions or versions[-1]["event_sha256"] != case["archive_event_sha256"]:
                raise ValueError("current_archive_identity_unavailable")
            current = versions[-1]["identity"]["case"]["content"]
            for event in versions:
                content = event["identity"]["case"]["content"]
                if any(
                    content[key] != current[key]
                    for key in ("binding_event_sha256", "inputs", "result")
                ):
                    raise ValueError("archive_revision_content_conflict")
                event_id = event["event_id"]
                matching = [row for row in syncs if row["event_id"] == event_id]
                if event_id not in observations or event_id not in finals or len(matching) != 1:
                    raise ValueError("archive_original_completion_unavailable")
            initial_sync = next(row for row in syncs if row["event_id"] == versions[0]["event_id"])
            declared = _instant(initial_sync["observed_at"])
            if declared > _instant(case["label_observed_at"]):
                raise ValueError("archive_label_time_conflict")
            result[binding_id] = {
                "status": "declared",
                "observed_at": declared.isoformat(),
                "source_event_sha256": versions[0]["event_sha256"],
            }
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            result[binding_id] = {"status": "unknown", "reason": str(exc) or type(exc).__name__}
    return result


def _sample(case, prediction, action, cutoff, source_overlap_policy, historical):
    """验证到账案例和预测身份，转换为现有折隔离工具的输入。"""
    if case["action"] != action or case["target"] != _TARGETS[action]:
        raise ValueError("different_action_or_target")
    if case["source_coverage"] not in {"complete", "unknown"} or (
        case["source_coverage"] != "complete" and source_overlap_policy == "require_verified"
    ):
        raise ValueError("source_identity_unavailable")
    if case["local_research_eligible"] is not True or case["main_account_win_rate"] != "excluded":
        raise ValueError("case_scope_unavailable")
    if (
        prediction["prediction_id"] != case["prediction_id"]
        or prediction["fund_code"] != case["fund_code"]
        or prediction["target_nav_date"] != case["holding_start_date"]
        or prediction["evidence_ids"] != case["evidence_ids"]
    ):
        raise ValueError("prediction_identity_mismatch")
    start = date.fromisoformat(case["holding_start_date"])
    end = date.fromisoformat(case["holding_end_date"])
    information = _instant(prediction["information_cutoff"])
    if historical.get("status") != "declared":
        raise ValueError(historical.get("reason", "historical_label_time_unavailable"))
    available = _instant(historical["observed_at"])
    reviewed = _instant(case["label_observed_at"])
    projected = _instant(case["feature_projection_observed_at"])
    if (
        end < start
        or available.astimezone(ZoneInfo("Asia/Shanghai")).date() < end
        or not information < available <= reviewed <= projected < cutoff
    ):
        raise ValueError("case_time_or_holding_interval_invalid")
    value = Decimal(case["net_value_exact"])
    if (
        not value.is_finite()
        or (case["label"] is not None and type(case["label"]) is not int)
        or case["label"] != (1 if value > 0 else 0 if value < 0 else None)
    ):
        raise ValueError("case_label_mismatch")
    if value == 0:
        raise ValueError("zero_outcome")
    features = case["features"]
    evidence = features["evidence"]
    if trade_learning.project_prediction_features(prediction, evidence) != features:
        raise ValueError("feature_projection_mismatch")
    urls = case["source_urls"]
    if not isinstance(urls, list) or len(urls) != len(evidence):
        raise ValueError("source_identity_unavailable")
    known_urls = set()
    source_unknown = case["source_coverage"] != "complete"
    for url in urls:
        try:
            known_urls.add(trade_learning._source_url(url))
        except (TypeError, ValueError):
            if source_overlap_policy == "require_verified":
                raise ValueError("source_identity_unavailable") from None
            source_unknown = True
    return {
        "case_id": case["case_id"],
        "scenario_id": case["binding_id"],
        "fund_code": case["fund_code"],
        "target_nav_date": start.isoformat(),
        "holding_start": start.isoformat(),
        "holding_end": end.isoformat(),
        "information_cutoff": information.isoformat(),
        "label_available_at": available.isoformat(),
        "label_time_basis": "local_archive_sync_declared_retrospective",
        "historical_time_source_event_sha256": historical["source_event_sha256"],
        "historical_completion_authentication": "unknown",
        "independent_time_authentication": "unknown",
        "current_review_observed_at": reviewed.isoformat(),
        "feature_projection_observed_at": projected.isoformat(),
        "label": case["label"],
        "net_value_exact": str(value),
        "prediction_ids": [case["prediction_id"]],
        "evidence_ids": list(case["evidence_ids"]),
        "source_urls": sorted(known_urls),
        "source_urls_observed": urls,
        "source_overlap_status": "unknown" if source_unknown else "checked_known_urls",
        "features": features,
        "archive_event_sha256": case["archive_event_sha256"],
    }


def evaluate_paid_shadow(
    session,
    binding_ids,
    *,
    action,
    training_cutoff,
    n_splits=2,
    min_train_samples=4,
    source_overlap_policy="require_verified",
):
    """在事前训练截止内输出单一目标的隔离开发评价及排除原因。"""
    if (
        action not in _TARGETS
        or type(n_splits) is not int
        or n_splits < 2
        or type(min_train_samples) is not int
        or min_train_samples < 2
        or source_overlap_policy not in {"require_verified", "exploratory_unknown"}
    ):
        raise ValueError("invalid paid shadow evaluation parameters")
    cutoff = _instant(training_cutoff)
    with session.lock, session.ledger.lock:
        collected = research.collect_research_cases(session, binding_ids, training_cutoff=cutoff)
        if collected.get("status") != "observed":
            return {
                "status": "waiting" if collected.get("status") == "waiting" else "unknown",
                "reason": "case_collection_unavailable",
                "collection": collected,
            }
        predictions = session.ledger.records("predictions")
        try:
            historical_times = _local_label_times(session, collected["cases"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
            return {
                "status": "unknown",
                "reason": "historical_archive_unavailable",
                "detail": f"{type(exc).__name__}: {exc}",
            }
        if _instant(session.clock()) >= cutoff:
            return {"status": "waiting", "reason": "training_cutoff_passed"}
    rows, excluded, seen = [], [], set()
    for entry in collected["cases"]:
        identity = entry.get("binding_id") or entry.get("case", {}).get("binding_id")
        if entry.get("status") != "observed":
            excluded.append(
                {"binding_id": identity, "reason": entry.get("reason", "case_unavailable")}
            )
            continue
        try:
            case = entry["case"]
            matches = [
                row for row in predictions if row.get("prediction_id") == case["prediction_id"]
            ]
            if len(matches) != 1:
                raise ValueError("prediction_unavailable_or_ambiguous")
            row = _sample(
                case,
                matches[0],
                action,
                cutoff,
                source_overlap_policy,
                historical_times.get(identity, {}),
            )
            if row["case_id"] in seen or row["scenario_id"] in {
                item["scenario_id"] for item in rows
            }:
                raise ValueError("duplicate_case_identity")
            seen.add(row["case_id"])
            rows.append(row)
        except (KeyError, TypeError, ValueError, InvalidOperation, ArithmeticError) as exc:
            excluded.append({"binding_id": identity, "reason": str(exc) or type(exc).__name__})
    rows.sort(key=lambda row: (row["target_nav_date"], row["case_id"]))
    folds, reasons = shadow_trade_learning._temporal_folds(rows, n_splits, min_train_samples)
    common = {
        "action": action,
        "target": _TARGETS[action],
        "training_cutoff": cutoff.isoformat(),
        "samples": rows,
        "excluded": excluded,
        "folds": folds,
        "reasons": reasons,
        "evaluation_mode": "development_only",
        "source_overlap_policy": source_overlap_policy,
        "source_overlap_status": "unknown"
        if any(row["source_overlap_status"] == "unknown" for row in rows)
        else "checked_known_urls",
        "fold_interpretation": "retrospective_research_not_historical_model_execution",
        "formal_model_authorization": False,
        "main_account_win_rate": "excluded",
    }
    common["input_sha256"] = trade_learning._hash(
        {
            "action": action,
            "target": _TARGETS[action],
            "source_overlap_policy": source_overlap_policy,
            "samples": rows,
            "excluded": excluded,
        }
    )
    common["split_sha256"] = trade_learning._hash(
        {"n_splits": n_splits, "min_train_samples": min_train_samples, "folds": folds}
    )
    if reasons:
        return {**common, "status": "waiting", "reason": "insufficient_data"}
    outputs = {name: [] for name in ("frequency", "numeric_logistic", "char_tfidf_logistic")}
    for fold in folds:
        train = [rows[i] for i in fold["train_indices"]]
        valid = [rows[i] for i in fold["validation_indices"]]
        labels = np.asarray([row["label"] for row in train], dtype=int)
        for name in outputs:
            try:
                if name == "frequency":
                    model = DummyClassifier(strategy="prior")
                    counts = Counter(row["target_nav_date"] for row in train)
                    model.fit(
                        np.zeros((len(train), 1)),
                        labels,
                        sample_weight=np.asarray(
                            [1 / counts[row["target_nav_date"]] for row in train]
                        ),
                    )
                    inputs = np.zeros((len(valid), 1))
                else:
                    training = trade_learning.candidate_feature_values(train, name)
                    inputs = trade_learning.candidate_feature_values(valid, name)
                    if name == "numeric_logistic":
                        model = experiment._pipeline("logistic")
                        training, inputs = pd.DataFrame(training), pd.DataFrame(inputs)
                    else:
                        model = attitude.build_candidate("char_tfidf_logistic")
                    model.fit(training, labels)
                probabilities = model.predict_proba(inputs)[:, list(model.classes_).index(1)]
                if (
                    len(probabilities) != len(valid)
                    or not np.isfinite(probabilities).all()
                    or np.any((probabilities < 0) | (probabilities > 1))
                ):
                    raise ValueError("invalid candidate probabilities")
                outputs[name].append(
                    {
                        "fold": fold["fold"],
                        "status": "ok",
                        "cases": [
                            {
                                "case_id": row["case_id"],
                                "label": row["label"],
                                "probability": float(probability),
                            }
                            for row, probability in zip(valid, probabilities, strict=True)
                        ],
                    }
                )
            except Exception as exc:
                outputs[name].append(
                    {
                        "fold": fold["fold"],
                        "status": "failed",
                        "reason": f"{type(exc).__name__}: {exc}",
                    }
                )
    if _instant(session.clock()) >= cutoff:
        return {**common, "status": "waiting", "reason": "training_cutoff_passed"}
    all_ok = all(item["status"] == "ok" for results in outputs.values() for item in results)
    samples_by_id = {row["case_id"]: row for row in rows}
    baseline = {
        case["case_id"]: case
        for fold in outputs["frequency"]
        if fold["status"] == "ok"
        for case in fold["cases"]
    }
    metrics = {}
    for name, result_folds in outputs.items():
        cases = [
            case
            for fold in result_folds
            if fold["status"] == "ok"
            for case in fold["cases"]
            if case["case_id"] in baseline
        ]
        if not cases:
            metrics[name] = {"metrics": None, "paired_baseline_metrics": None, "paired_cases": 0}
            continue
        labels = pd.Series([case["label"] for case in cases])
        dates = pd.Series([samples_by_id[case["case_id"]]["target_nav_date"] for case in cases])

        def score(values):
            result = experiment._metrics(labels, np.asarray(values), dates)
            result["positive_effect_accuracy"] = result.pop("direction_accuracy")
            return result

        try:
            metrics[name] = {
                "metrics": score([case["probability"] for case in cases]),
                "paired_baseline_metrics": score(
                    [baseline[case["case_id"]]["probability"] for case in cases]
                ),
                "paired_cases": len(cases),
            }
        except ValueError as exc:
            all_ok = False
            metrics[name] = {
                "metrics": None,
                "paired_baseline_metrics": None,
                "paired_cases": len(cases),
                "reason": f"{type(exc).__name__}: {exc}",
            }
    completed = _instant(session.clock())
    if completed >= cutoff:
        return {**common, "status": "waiting", "reason": "training_cutoff_passed"}
    return {
        **common,
        "status": "completed" if all_ok else "partial",
        "candidates": outputs,
        "metrics": metrics,
        "completed_at": completed.isoformat(),
    }


def discover_and_evaluate_paid_shadow(session, **parameters):
    """在项目锁内发现全部逐建议绑定并交给到账案例评价入口。"""
    with session.lock, session.ledger.lock:
        try:
            events, _, _ = bindings._records(session, _instant(session.clock()))
            identities = [event["record_id"] for event in events.values()]
            if any(not isinstance(value, str) or not value for value in identities) or len(
                set(identities)
            ) != len(identities):
                raise ValueError("binding list identity invalid")
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
            return {
                "status": "unknown",
                "reason": "binding_discovery_unavailable",
                "detail": f"{type(exc).__name__}: {exc}",
            }
        return evaluate_paid_shadow(session, sorted(identities), **parameters)
