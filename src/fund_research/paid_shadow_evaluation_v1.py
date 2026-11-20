# 功能概述：核验到账影子评价 v1 的冻结样本、时间折和指标。
# 代码库关系：从首次受审实现固定预测投影、时间隔离与日期等权指标；未来版本单独分派。
# 输入输出与副作用：只检查已保存数据，不读取真实行情、不执行归档代码或生成交易。

import hashlib
import json
import math
import platform
import sys
from collections import Counter
from datetime import date, datetime, timezone
from decimal import Decimal
from importlib.metadata import version
from urllib.parse import urlsplit, urlunsplit
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss
from sklearn.model_selection import TimeSeriesSplit

_TARGETS = {"buy": "paid_buy_net_profit", "sell": "paid_sell_minus_holding_control_net_profit"}


def environment():
    return {
        "python": sys.version,
        "implementation": platform.python_implementation(),
        "libraries": {
            name: version(name)
            for name in (
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "exchange-calendars",
                "pydantic",
                "jsonlines",
                "filelock",
                "joblib",
            )
        },
    }


def validate_plan(spec):
    """按 v1 冻结契约检查计划，保留开发研究的目标和门槛。"""
    keys = {
        "action",
        "training_cutoff",
        "source_overlap_policy",
        "selection_policy",
        "n_splits",
        "min_train_samples",
        "target",
    }
    if not isinstance(spec, dict) or set(spec) != keys:
        raise ValueError("paid shadow v1 plan unavailable")
    action = spec["action"]
    if (
        action not in _TARGETS
        or spec["target"] != _TARGETS[action]
        or spec["source_overlap_policy"] not in {"require_verified", "exploratory_unknown"}
        or type(spec["n_splits"]) is not int
        or spec["n_splits"] < 2
        or type(spec["min_train_samples"]) is not int
        or spec["min_train_samples"] < 2
        or _instant(spec["training_cutoff"]).isoformat() != spec["training_cutoff"]
    ):
        raise ValueError("paid shadow v1 plan differs")
    policy = spec["selection_policy"]
    if not isinstance(policy, dict) or set(policy) != {
        "min_cases",
        "min_dates",
        "min_per_class",
        "min_brier_improvement",
        "candidate_order",
        "evaluation_mode",
        "status",
    }:
        raise ValueError("paid shadow v1 selection policy unavailable")
    if (
        policy["evaluation_mode"] != "development_only"
        or policy["status"] != "provisional"
        or any(
            type(policy[key]) is not int or policy[key] < 1
            for key in ("min_cases", "min_dates", "min_per_class")
        )
    ):
        raise ValueError("paid shadow v1 selection policy differs")
    delta, order = policy["min_brier_improvement"], policy["candidate_order"]
    if (
        isinstance(delta, bool)
        or not isinstance(delta, (int, float))
        or not math.isfinite(delta)
        or delta < 0
        or not isinstance(order, list)
        or not order
        or len(order) != len(set(order))
        or not set(order).issubset({"numeric_logistic", "char_tfidf_logistic"})
    ):
        raise ValueError("paid shadow v1 candidate policy differs")
    return spec


def _instant(value):
    value = datetime.fromisoformat(value) if isinstance(value, str) else value
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timezone-aware timestamp required")
    return value.astimezone(timezone.utc)


def project_prediction_features(forecast, evidence):
    """投影已认证预测的引用材料；保留输入顺序和重复传播。"""
    probability = forecast["p_up"]
    if (
        isinstance(probability, bool)
        or not isinstance(probability, (float, int))
        or not 0 <= probability <= 1
    ):
        raise ValueError("invalid probability")
    refs = forecast["evidence_ids"]
    if not isinstance(refs, list) or len(refs) != len(set(refs)):
        raise ValueError("invalid forecast evidence references")
    identities = [item["evidence_id"] for item in evidence]
    if len(identities) != len(set(identities)) or not set(refs).issubset(identities):
        raise ValueError("evidence identity mismatch")
    selected = [item for item in evidence if item["evidence_id"] in refs]
    if any(not isinstance(item["content"], str) for item in selected):
        raise ValueError("invalid evidence content")
    return dict(p_up=float(probability), evidence=selected)


def _hash(value):
    raw = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _source_url(value):
    """归一化域名、默认端口和片段，保留路径及查询作为来源身份。"""
    if not isinstance(value, str):
        raise ValueError("evidence source URL unavailable")
    parsed = urlsplit(value)
    if (
        parsed.scheme.lower() not in ("http", "https")
        or not parsed.hostname
        or parsed.username
        or parsed.password
    ):
        raise ValueError("invalid evidence source URL")
    host = parsed.hostname.lower()
    port = parsed.port
    if port is not None and not (
        (parsed.scheme.lower() == "http" and port == 80)
        or (parsed.scheme.lower() == "https" and port == 443)
    ):
        host += f":{port}"
    return urlunsplit((parsed.scheme.lower(), host, parsed.path or "/", parsed.query, ""))


def _temporal_folds(samples, n_splits, min_train_samples):
    """先按目标日分折，再逐项清除跨折依赖与重叠收益区间。"""
    dates = sorted({sample["target_nav_date"] for sample in samples})
    if len(dates) <= n_splits:
        return [], ["insufficient_independent_dates"]
    folds, failures = [], []
    for number, (train_dates, valid_dates) in enumerate(
        TimeSeriesSplit(n_splits=n_splits).split(dates), 1
    ):
        train_set = {dates[index] for index in train_dates}
        valid_set = {dates[index] for index in valid_dates}
        validation = [
            index for index, row in enumerate(samples) if row["target_nav_date"] in valid_set
        ]
        candidates = [
            index for index, row in enumerate(samples) if row["target_nav_date"] in train_set
        ]
        cutoff = min(_instant(samples[index]["information_cutoff"]) for index in validation)
        first_start = min(samples[index]["holding_start"] for index in validation)
        valid_scenarios = {samples[index]["scenario_id"] for index in validation}
        valid_predictions = {
            item for index in validation for item in samples[index]["prediction_ids"]
        }
        valid_evidence = {item for index in validation for item in samples[index]["evidence_ids"]}
        valid_urls = {item for index in validation for item in samples[index]["source_urls"]}
        train, purged = [], []
        for index in candidates:
            row = samples[index]
            reasons = []
            if _instant(row["label_available_at"]) >= cutoff:
                reasons.append("label_not_available")
            if row["holding_end"] >= first_start:
                reasons.append("holding_interval_overlap")
            if row["scenario_id"] in valid_scenarios:
                reasons.append("shared_scenario")
            if set(row["prediction_ids"]) & valid_predictions:
                reasons.append("shared_prediction")
            if set(row["evidence_ids"]) & valid_evidence:
                reasons.append("shared_evidence")
            if set(row["source_urls"]) & valid_urls:
                reasons.append("shared_source")
            if reasons:
                purged.append({"index": index, "reasons": reasons})
            else:
                train.append(index)
        classes = {samples[index]["label"] for index in train}
        usable = len(train) >= min_train_samples and classes == {0, 1}
        if len(train) < min_train_samples:
            failures.append(f"fold_{number}_insufficient_training_samples")
        if classes != {0, 1}:
            failures.append(f"fold_{number}_insufficient_training_classes")
        folds.append(
            {
                "fold": number,
                "usable": usable,
                "train_indices": train,
                "validation_indices": validation,
                "purged": purged,
                "validation_cutoff": cutoff.isoformat(),
                "validation_holding_start": first_start,
            }
        )
    return folds, failures


def _metrics(
    labels: pd.Series, probabilities: np.ndarray, target_dates: pd.Series
) -> dict[str, float | int | str]:
    weights = 1 / target_dates.groupby(target_dates).transform("size").to_numpy()
    return {
        "n": len(labels),
        "n_target_dates": int(target_dates.nunique()),
        "weighting": "equal_target_dates",
        "brier_score": float(brier_score_loss(labels, probabilities, sample_weight=weights)),
        "direction_accuracy": float(
            accuracy_score(labels, probabilities >= 0.5, sample_weight=weights)
        ),
        "forecast_coverage": 1.0,
    }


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
    if project_prediction_features(prediction, evidence) != features:
        raise ValueError("feature_projection_mismatch")
    urls = case["source_urls"]
    if not isinstance(urls, list) or len(urls) != len(evidence):
        raise ValueError("source_identity_unavailable")
    known_urls = set()
    source_unknown = case["source_coverage"] != "complete"
    for url in urls:
        try:
            known_urls.add(_source_url(url))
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


def _projection_consistent(projection, evaluation, times, spec):
    rows, excluded, seen = [], [], set()
    for entry in projection["cases"]:
        identity = entry.get("binding_id") or entry.get("case", {}).get("binding_id")
        if entry.get("status") != "observed":
            excluded.append(
                {"binding_id": identity, "reason": entry.get("reason", "case_unavailable")}
            )
            continue
        try:
            case = entry["case"]
            predictions = projection["predictions"]
            matching = [
                row for row in predictions if row.get("prediction_id") == case["prediction_id"]
            ]
            if len(matching) != 1:
                raise ValueError("prediction_unavailable_or_ambiguous")
            row = _sample(
                case,
                matching[0],
                spec["action"],
                _instant(spec["training_cutoff"]),
                spec["source_overlap_policy"],
                times.get(identity, {}),
            )
            if row["case_id"] in seen or row["scenario_id"] in {
                item["scenario_id"] for item in rows
            }:
                raise ValueError("duplicate_case_identity")
            seen.add(row["case_id"])
            rows.append(row)
        except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
            excluded.append({"binding_id": identity, "reason": str(exc) or type(exc).__name__})
    rows.sort(key=lambda row: (row["target_nav_date"], row["case_id"]))

    def stable(row):
        return {key: value for key, value in row.items() if key != "feature_projection_observed_at"}

    if [stable(row) for row in rows] != [
        stable(row) for row in evaluation["samples"]
    ] or excluded != evaluation["excluded"]:
        raise ValueError("evaluation_and_projection_differ")


def _validate_evaluation(evaluation, spec):
    """核验输入、隔离折和全部基线；候选失败单独保留供后续选择。"""
    if (
        evaluation.get("status") not in {"completed", "partial"}
        or evaluation.get("action") != spec["action"]
        or evaluation.get("target") != spec["target"]
        or evaluation.get("training_cutoff") != spec["training_cutoff"]
        or evaluation.get("source_overlap_policy") != spec["source_overlap_policy"]
        or evaluation.get("formal_model_authorization") is not False
    ):
        raise ValueError("evaluation_scope_unavailable")
    samples, excluded = evaluation["samples"], evaluation["excluded"]
    expected_input = _hash(
        {
            "action": spec["action"],
            "target": spec["target"],
            "source_overlap_policy": spec["source_overlap_policy"],
            "samples": samples,
            "excluded": excluded,
        }
    )
    folds, reasons = _temporal_folds(samples, spec["n_splits"], spec["min_train_samples"])
    expected_split = _hash(
        {
            "n_splits": spec["n_splits"],
            "min_train_samples": spec["min_train_samples"],
            "folds": folds,
        }
    )
    if (
        evaluation.get("input_sha256") != expected_input
        or evaluation.get("split_sha256") != expected_split
        or evaluation.get("folds") != folds
        or evaluation.get("reasons") != reasons
        or reasons
        or not folds
    ):
        raise ValueError("evaluation_input_or_folds_unavailable")
    baseline = evaluation["candidates"]["frequency"]
    if len(baseline) != len(folds):
        raise ValueError("baseline_folds_incomplete")
    for fold, result in zip(folds, baseline, strict=True):
        if not fold["usable"] or result.get("fold") != fold["fold"] or result.get("status") != "ok":
            raise ValueError("baseline_fold_unavailable")
        train = [samples[i] for i in fold["train_indices"]]
        valid = [samples[i] for i in fold["validation_indices"]]
        counts = Counter(row["target_nav_date"] for row in train)
        prior = sum(row["label"] / counts[row["target_nav_date"]] for row in train) / len(counts)
        observed = result["cases"]
        if len(observed) != len(valid) or any(
            case.get("case_id") != row["case_id"]
            or case.get("label") != row["label"]
            or isinstance(case.get("probability"), bool)
            or not isinstance(case.get("probability"), (int, float))
            or not math.isclose(case["probability"], prior, rel_tol=1e-12, abs_tol=1e-12)
            for case, row in zip(observed, valid, strict=True)
        ):
            raise ValueError("baseline_cases_or_probabilities_changed")
    _validate_candidate_metrics(evaluation, folds, samples)


def _validate_candidate_metrics(evaluation, folds, samples):
    """逐折重验案例，并对每个成功子集重算日期等权指标。"""
    names = {"frequency", "numeric_logistic", "char_tfidf_logistic"}
    candidates = evaluation["candidates"]
    metrics = evaluation["metrics"]
    if set(candidates) != names or set(metrics) != names:
        raise ValueError("candidate_set_unavailable")
    baseline = {
        (fold["fold"], case["case_id"]): case
        for fold in candidates["frequency"]
        for case in fold["cases"]
    }
    any_failed = False
    for name in sorted(names):
        results = candidates[name]
        if not isinstance(results, list) or len(results) != len(folds):
            raise ValueError("candidate_folds_unavailable")
        paired = []
        for fold, result in zip(folds, results, strict=True):
            if result.get("fold") != fold["fold"]:
                raise ValueError("candidate_fold_identity_changed")
            if result.get("status") == "failed":
                if not isinstance(result.get("reason"), str) or not result["reason"]:
                    raise ValueError("candidate_failure_reason_unavailable")
                any_failed = True
                continue
            if result.get("status") != "ok" or not isinstance(result.get("cases"), list):
                raise ValueError("candidate_fold_status_unavailable")
            valid = [samples[index] for index in fold["validation_indices"]]
            if len(result["cases"]) != len(valid):
                raise ValueError("candidate_cases_incomplete")
            for case, row in zip(result["cases"], valid, strict=True):
                probability = case.get("probability")
                key = (fold["fold"], row["case_id"])
                if (
                    case.get("case_id") != row["case_id"]
                    or type(case.get("label")) is not int
                    or case["label"] != row["label"]
                    or isinstance(probability, bool)
                    or not isinstance(probability, (int, float))
                    or not math.isfinite(probability)
                    or not 0 <= probability <= 1
                    or key not in baseline
                ):
                    raise ValueError("candidate_case_or_probability_changed")
                paired.append((row, probability, baseline[key]["probability"]))
        saved = metrics[name]
        if not paired:
            expected = {"metrics": None, "paired_baseline_metrics": None, "paired_cases": 0}
        else:
            labels = pd.Series([row["label"] for row, _, _ in paired])
            dates = pd.Series([row["target_nav_date"] for row, _, _ in paired])

            def score(probabilities):
                result = _metrics(labels, np.asarray(probabilities), dates)
                result["positive_effect_accuracy"] = result.pop("direction_accuracy")
                return result

            expected = {
                "metrics": score([probability for _, probability, _ in paired]),
                "paired_baseline_metrics": score([probability for _, _, probability in paired]),
                "paired_cases": len(paired),
            }
        if set(saved) != set(expected) or saved["paired_cases"] != expected["paired_cases"]:
            raise ValueError("candidate_metrics_changed")
        for metric_name in ("metrics", "paired_baseline_metrics"):
            actual, wanted = saved[metric_name], expected[metric_name]
            if actual is None or wanted is None:
                if actual != wanted:
                    raise ValueError("candidate_metrics_changed")
                continue
            if not isinstance(actual, dict) or set(actual) != set(wanted):
                raise ValueError("candidate_metrics_changed")
            for key, value in wanted.items():
                observed = actual[key]
                if isinstance(value, float):
                    if (
                        isinstance(observed, bool)
                        or not isinstance(observed, (int, float))
                        or not math.isfinite(observed)
                        or not math.isclose(observed, value, rel_tol=1e-12, abs_tol=1e-12)
                    ):
                        raise ValueError("candidate_metrics_changed")
                elif type(observed) is not type(value) or observed != value:
                    raise ValueError("candidate_metrics_changed")
    if evaluation["status"] == "completed" and any_failed:
        raise ValueError("candidate_failure_status_changed")
