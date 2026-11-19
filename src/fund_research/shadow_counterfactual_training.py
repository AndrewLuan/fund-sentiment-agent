"""按固定期限净利目标训练和评价本地开发候选。

从确认后的共同影子案例和原始预测证据构造单计划样本，复用日期隔离折、
sklearn 候选及日期等权频率基线；拟合前后比较受控输入，变化时返回 stale。
候选选择沿用开发策略门槛。结果是内存中的暂定评价，不登记模型或执行交易。
"""

from collections import Counter
from copy import deepcopy
from datetime import date
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from . import (
    attitude,
    experiment,
    shadow_trade_learning,
    shadow_trade_training,
    trade_candidate_selection,
    trade_learning,
)
from . import (
    paired_portfolio_protocol as directories,
)
from . import (
    shadow_counterfactual_archive as archive,
)
from . import (
    shadow_counterfactual_protocol as plans,
)
from . import (
    shadow_counterfactual_scenario as scenarios,
)
from .models import Forecast
from .paper import _instant

_TARGET = "positive_final_net_profit_fixed_holding_sessions_among_completed_nonzero_cases"
_QUALITY = "provisional_shadow_registered_ledger"
_CANDIDATES = {"numeric_logistic", "char_tfidf_logistic"}


def _source_identity():
    """固定评价入口、特征与候选管线源码以及归档依赖。"""
    paths = {
        "training": Path(__file__),
        "temporal_folds": Path(shadow_trade_learning.__file__),
        "features": Path(trade_learning.__file__),
        "numeric_pipeline": Path(experiment.__file__),
        "text_pipeline": Path(attitude.__file__),
        "selection_policy": Path(trade_candidate_selection.__file__),
        "environment": Path(shadow_trade_training.__file__),
    }
    return {
        "files": {name: sha256(path.read_bytes()).hexdigest() for name, path in paths.items()},
        "archive_dependencies_sha256": archive._source_hash(),
    }


_LOADED_SOURCE_IDENTITY = _source_identity()


def _runtime_identity():
    return {
        "source": _source_identity(),
        "environment": shadow_trade_training._environment(),
        "runtime_source_equivalence": "unknown",
    }


def _policy(policy):
    # 复用主账户选择器的公开策略校验，不复用其账户目标和案例。
    trade_candidate_selection.plan_candidate({}, policy, {}, [])
    if not set(policy["candidate_order"]).issubset(_CANDIDATES):
        raise ValueError("unsupported fixed-horizon candidate")


def _snapshot(session, plan_id, cutoff):
    """重取已认证案例、预测和证据；同一计划才形成同一训练队列。"""
    with session.lock, session.ledger.lock:
        plan = plans.read_plan(session, plan_id)
        protocol = plans.parse_protocol(plan["protocol"])
        if (
            plan["timing_status"] != "before_start"
            or protocol.fixed_horizon_label_target != _TARGET
        ):
            raise ValueError("fixed-horizon plan unavailable")
        archived = archive.training_cases(session, training_cutoff=cutoff)
        events = scenarios._read(session.ledger, _instant(session.clock()))[0]
        predictions, prediction_counts = shadow_trade_learning._unique_rows(
            session.ledger.records("predictions"), "prediction_id"
        )
        evidence, evidence_counts = shadow_trade_learning._unique_rows(
            session.ledger.records("evidence"), "evidence_id"
        )
        rows, excluded = [], list(archived["excluded"])
        for entry in archived["samples"]:
            case = entry["case"]
            if case["plan_id"] != plan_id:
                continue
            try:
                event = events[case["scenario_key"]]
                forecast = Forecast.model_validate(event["forecast"])
                record = forecast.model_dump(mode="json")
                available = _instant(entry["label_available_at"])
                if (
                    case["status"] != "observed"
                    or case["label_target"] != _TARGET
                    or case["label_quality"] != _QUALITY
                    or type(entry["label"]) is not int
                    or entry["label"] not in (0, 1)
                    or case["binary_label"] != entry["label"]
                    or available >= _instant(cutoff)
                    or _instant(forecast.information_cutoff) >= available
                    or case["forecast_sha256"] != directories._digest(record)
                    or case["scenario_event_sha256"] != event["event_sha256"]
                    or case["prediction_id"] != forecast.prediction_id
                    or case["fund_code"] != forecast.fund_code
                    or case["target_nav_date"] != forecast.target_nav_date.isoformat()
                    or case["method_id"] != forecast.method_id
                    or _instant(case["information_cutoff"]) != _instant(forecast.information_cutoff)
                    or prediction_counts[forecast.prediction_id] != 1
                    or predictions[forecast.prediction_id] != record
                ):
                    raise ValueError("case or forecast identity mismatch")
                dependencies = [forecast]
                if forecast.context_adjustment is not None:
                    base_id = forecast.context_adjustment.baseline_prediction_id
                    if prediction_counts[base_id] != 1:
                        raise ValueError("baseline forecast unavailable")
                    dependencies.append(Forecast.model_validate(predictions[base_id]))
                session.ledger.validate_forecast_dependencies(dependencies)
                deadlines = {}
                for owner in dependencies:
                    owner_cutoff = _instant(owner.information_cutoff)
                    if (
                        owner.fund_code != forecast.fund_code
                        or owner.target_nav_date != forecast.target_nav_date
                        or owner_cutoff > _instant(forecast.information_cutoff)
                    ):
                        raise ValueError("forecast dependency mismatch")
                    if owner is not forecast and _instant(owner.issued_at) > _instant(
                        forecast.information_cutoff
                    ):
                        raise ValueError("baseline unavailable at cutoff")
                    for key in owner.evidence_ids:
                        deadlines[key] = min(deadlines.get(key, owner_cutoff), owner_cutoff)
                selected = []
                for key in sorted(deadlines):
                    if evidence_counts[key] != 1:
                        raise ValueError("evidence unavailable")
                    item = evidence[key]
                    if (
                        any(
                            _instant(item[name]) > deadlines[key]
                            for name in ("observed_at", "recorded_at")
                        )
                        or (
                            item.get("published_at")
                            and _instant(item["published_at"]) > deadlines[key]
                        )
                        or (
                            item.get("related_funds")
                            and forecast.fund_code not in item["related_funds"]
                        )
                    ):
                        raise ValueError("evidence unavailable at cutoff")
                    selected.append(item)
                start = date.fromisoformat(case["target_nav_date"])
                end = date.fromisoformat(case["sell_execution_date"])
                if end < start:
                    raise ValueError("invalid holding interval")
                features = trade_learning.project_prediction_features(record, selected)
                rows.append(
                    {
                        "case_id": entry["event_id"],
                        "case_sha256": entry["case_sha256"],
                        "receipt_sha256": entry["receipt_sha256"],
                        "confirmation_sha256": entry["confirmation_sha256"],
                        "scenario_id": case["scenario_id"],
                        "fund_code": case["fund_code"],
                        "target_nav_date": start.isoformat(),
                        "holding_start": start.isoformat(),
                        "holding_end": end.isoformat(),
                        "information_cutoff": case["information_cutoff"],
                        "label_available_at": entry["label_available_at"],
                        "label": entry["label"],
                        "prediction_ids": [x.prediction_id for x in dependencies],
                        "evidence_ids": sorted(deadlines),
                        "source_urls": sorted(
                            {trade_learning._source_url(x["url"]) for x in selected}
                        ),
                        "features": features,
                    }
                )
            except (KeyError, TypeError, ValueError) as exc:
                excluded.append({"scenario_key": case.get("scenario_key"), "reason": str(exc)})
        rows.sort(key=lambda row: (row["target_nav_date"], row["scenario_id"]))
        if len({row["scenario_id"] for row in rows}) != len(rows):
            raise ValueError("duplicate scenario identity")
        return {
            "plan_id": plan_id,
            "plan_event_sha256": plan["event_sha256"],
            "plan_confirmation_sha256": plan["confirmation"]["confirmation_sha256"],
            "protocol": plan["protocol"],
            "training_cutoff": _instant(cutoff).isoformat(),
            "samples": rows,
            "excluded": excluded,
        }


def _evaluate(prepared, policy, n_splits, min_train_samples):
    rows = prepared["samples"]
    folds, reasons = shadow_trade_learning._temporal_folds(rows, n_splits, min_train_samples)
    result = {
        "status": "waiting",
        "reasons": list(reasons),
        "folds": folds,
        "baseline": None,
        "candidates": {},
        "selected": "baseline",
    }
    if not folds or reasons or any(not f["usable"] for f in folds):
        return result
    outputs = {name: [] for name in ["baseline", *policy["candidate_order"]]}
    failures = {}
    for fold in folds:
        train = [rows[i] for i in fold["train_indices"]]
        valid = [rows[i] for i in fold["validation_indices"]]
        labels = np.asarray([x["label"] for x in train], dtype=int)
        counts = Counter(x["target_nav_date"] for x in train)
        weights = [1 / counts[x["target_nav_date"]] for x in train]
        baseline = DummyClassifier(strategy="prior").fit(
            np.zeros((len(train), 1)), labels, sample_weight=weights
        )
        prior = baseline.predict_proba(np.zeros((len(valid), 1)))[
            :, list(baseline.classes_).index(1)
        ]
        for row, probability in zip(valid, prior, strict=True):
            outputs["baseline"].append(
                {
                    "case_id": row["case_id"],
                    "target_nav_date": row["target_nav_date"],
                    "label": row["label"],
                    "probability": float(probability),
                }
            )
        for name in policy["candidate_order"]:
            try:
                x_train = trade_learning.candidate_feature_values(train, name)
                x_valid = trade_learning.candidate_feature_values(valid, name)
                if name == "numeric_logistic":
                    model = experiment._pipeline("logistic")
                    x_train, x_valid = pd.DataFrame(x_train), pd.DataFrame(x_valid)
                else:
                    model = attitude.build_candidate(name)
                model.fit(x_train, labels)
                probabilities = model.predict_proba(x_valid)[:, list(model.classes_).index(1)]
                if not np.isfinite(probabilities).all() or np.any(
                    (probabilities < 0) | (probabilities > 1)
                ):
                    raise ValueError("invalid candidate probabilities")
                for row, probability in zip(valid, probabilities, strict=True):
                    outputs[name].append(
                        {
                            "case_id": row["case_id"],
                            "target_nav_date": row["target_nav_date"],
                            "label": row["label"],
                            "probability": float(probability),
                        }
                    )
            except (ValueError, TypeError) as exc:
                failures[name] = str(exc)
    base = outputs["baseline"]
    classes = Counter(x["label"] for x in base)
    dates = {x["target_nav_date"] for x in base}
    if (
        len(base) < policy["min_cases"]
        or len(dates) < policy["min_dates"]
        or min(classes.get(0, 0), classes.get(1, 0)) < policy["min_per_class"]
    ):
        result["reasons"].append("validation_sample_thresholds_not_met")
        return result

    def metrics(items):
        return experiment._metrics(
            pd.Series([x["label"] for x in items]),
            np.asarray([x["probability"] for x in items]),
            pd.Series([x["target_nav_date"] for x in items]),
        )

    result["baseline"] = {"oof": base, "metrics": metrics(base)}
    eligible = []
    for name in policy["candidate_order"]:
        actual = outputs[name]
        if (
            name in failures
            or len(actual) != len(base)
            or any(
                x["case_id"] != y["case_id"] or x["label"] != y["label"]
                for x, y in zip(actual, base, strict=False)
            )
        ):
            result["candidates"][name] = {
                "status": "failed",
                "reason": failures.get(name, "incomplete_folds"),
            }
            continue
        score = metrics(actual)
        gain = result["baseline"]["metrics"]["brier_score"] - score["brier_score"]
        accepted = gain >= policy["min_brier_improvement"]
        result["candidates"][name] = {
            "status": "eligible" if accepted else "below_threshold",
            "metrics": score,
            "brier_improvement": gain,
            "oof": actual,
        }
        if accepted:
            eligible.append((gain, name))
    if eligible:
        best = max(x[0] for x in eligible)
        result["selected"] = next(
            name for name in policy["candidate_order"] if (best, name) in eligible
        )
    result["status"] = "completed"
    return result


def evaluate_counterfactual_candidates(
    session, *, plan_id, training_cutoff, policy, n_splits=2, min_train_samples=4
):
    """只读训练并对比一个固定期限计划的已确认案例。"""
    policy = deepcopy(policy)
    _policy(policy)
    if (
        type(n_splits) is not int
        or n_splits < 2
        or type(min_train_samples) is not int
        or min_train_samples < 2
    ):
        raise ValueError("invalid temporal fold configuration")
    runtime = _runtime_identity()
    if runtime["source"] != _LOADED_SOURCE_IDENTITY:
        return {"status": "stale", "reasons": ["training_source_changed"]}
    prepared = _snapshot(session, plan_id, training_cutoff)
    result = _evaluate(prepared, policy, n_splits, min_train_samples)
    current = _snapshot(session, plan_id, training_cutoff)
    if _runtime_identity() != runtime:
        return {"status": "stale", "reasons": ["training_runtime_changed"]}
    if directories._digest(prepared) != directories._digest(current):
        return {"status": "stale", "reasons": ["training_inputs_changed"]}
    return {
        "schema": "shadow_counterfactual_candidate_evaluation_v1",
        **result,
        "evaluation_mode": "development_only",
        "label_target": _TARGET,
        "label_quality": _QUALITY,
        "plan_id": plan_id,
        "training_cutoff": prepared["training_cutoff"],
        "input_sha256": directories._digest(prepared),
        "selection_policy": policy,
        "selection_policy_sha256": directories._digest(policy),
        "runtime_identity": runtime,
        "runtime_identity_sha256": directories._digest(runtime),
        "sample_count": len(prepared["samples"]),
        "samples": prepared["samples"],
        "excluded": prepared["excluded"],
        "corporate_action_coverage": "unknown",
        "source_authentication": "unknown",
        "independent_time_authentication": "unknown",
        "formal_model_authorization": False,
    }
