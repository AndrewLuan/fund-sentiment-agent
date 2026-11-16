"""对可信前向预测计算开发阶段条件净盈利概率。"""

import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from . import (
    trade_candidate_live,
    trade_future_features,
    trade_learning,
    trade_model_load,
    trade_research,
)
from .paper import _instant


def _source_hash():
    digest = hashlib.sha256()
    for path in (
        Path(__file__),
        Path(trade_future_features.__file__),
        Path(trade_model_load.__file__),
    ):
        raw = path.read_bytes()
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


_LOADED_SOURCE = _source_hash()


def _source_independence(cases, predictions, evidence, prediction_id):
    """比较训练案例和预测依赖的证据身份与规范来源。"""
    try:
        prediction = next(p for p in predictions if p["prediction_id"] == prediction_id)
        owners = [prediction]
        adjustment = prediction.get("context_adjustment")
        if adjustment:
            owners.append(
                next(
                    p
                    for p in predictions
                    if p["prediction_id"] == adjustment["baseline_prediction_id"]
                )
            )
        refs = {key for owner in owners for key in owner["evidence_ids"]}
        future = [item for item in evidence if item["evidence_id"] in refs]
        counts = Counter(item["evidence_id"] for item in future)
        if any(counts[key] != 1 for key in refs):
            raise ValueError("missing or ambiguous forecast evidence")
        training = [item for case in cases for item in case["evidence"]]
        if not training or not future:
            raise ValueError("source evidence unavailable")
        old_ids = {item["evidence_id"] for item in training}
        new_ids = {item["evidence_id"] for item in future}
        old_urls = {trade_learning._source_url(item["url"]) for item in training}
        new_urls = {trade_learning._source_url(item["url"]) for item in future}
        ids, urls = sorted(old_ids & new_ids), sorted(old_urls & new_urls)
        return dict(
            source_independence="overlap" if ids or urls else "candidate_independent",
            source_overlap=dict(evidence_ids=ids, urls=urls),
        )
    except (KeyError, TypeError, ValueError, StopIteration):
        return dict(source_independence="unknown", source_overlap=None)


def _freeze(live_session, prediction_id, policy):
    """调用方持周期锁和账本锁，重建模型、预测与训练日期。"""
    if _source_hash() != _LOADED_SOURCE:
        raise ValueError("inference source changed")
    loaded = trade_model_load.load_live_candidate(live_session, policy)
    features = trade_future_features.project_live_forecast(live_session, prediction_id)
    registry = loaded["registry"]
    if (
        features["model_id"] != registry["model_id"]
        or features["model_event_id"] != registry["event_id"]
    ):
        raise ValueError("model registration changed")
    run, _, payload, now = trade_candidate_live._freeze(
        live_session, registry["identity"]["research_run_id"]
    )
    if run["event_id"] != registry["identity"]["research_event_id"]:
        raise ValueError("research changed")
    cutoff = _instant(features["information_cutoff"])
    if (
        cutoff <= _instant(registry["recorded_at"])
        or cutoff <= _instant(registry["manifest"]["cutoff"])
        or cutoff <= _instant(loaded["durability_receipt"]["observed_at"])
    ):
        raise ValueError("forecast precedes model registration")
    training = {(r["account_id"], r["buy_order_id"]) for r in registry["manifest"]["cases"]}
    selected = [c for c in payload["cases"] if (c["account_id"], c["buy_order_id"]) in training]
    if len(selected) != len(training):
        raise ValueError("training cases unavailable")
    if any(
        features["target_nav_date"] <= c["grouping"]["holding_end"]
        or features["target_nav_date"] <= c["grouping"]["target_nav_date"]
        for c in selected
    ):
        raise ValueError("forecast target overlaps training")
    dependencies = {
        name: live_session.ledger.records(name)
        for name in ("predictions", "evidence", "methods", "sentiment_snapshots", "annotations")
    }
    dependency_hash = trade_research._digest(dependencies)
    independence = _source_independence(
        selected, dependencies["predictions"], dependencies["evidence"], prediction_id
    )
    return loaded["model"], features, registry, now, dependency_hash, independence


def predict_live_development(live_session, prediction_id, policy):
    """完成认证、锁外推理及返回前复核；异常或变化返回 stale。"""
    fallback = dict(status="stale", evaluation_mode="development_only", reasons=[])
    try:
        with live_session.lock:
            with live_session.ledger.lock:
                model, features, registry, first_checked, dependency_hash, independence = _freeze(
                    live_session, prediction_id, policy
                )
        values = features["model_input"]
        inputs = pd.DataFrame(values) if features["candidate"] == "numeric_logistic" else values
        probabilities = np.asarray(model.predict_proba(inputs))
        if (
            probabilities.shape != (1, 2)
            or list(model.classes_) != [0, 1]
            or not np.isfinite(probabilities).all()
            or (probabilities < 0).any()
            or (probabilities > 1).any()
            or not np.allclose(probabilities.sum(axis=1), 1)
        ):
            raise ValueError("invalid model probabilities")
        probability = float(probabilities[0, 1])
        with live_session.lock:
            with live_session.ledger.lock:
                (
                    _,
                    current_features,
                    current_registry,
                    checked,
                    current_dependencies,
                    current_independence,
                ) = _freeze(live_session, prediction_id, policy)
                if (
                    trade_research._digest(
                        {k: v for k, v in features.items() if k != "generated_at"}
                    )
                    != trade_research._digest(
                        {k: v for k, v in current_features.items() if k != "generated_at"}
                    )
                    or registry != current_registry
                    or dependency_hash != current_dependencies
                    or independence != current_independence
                    or checked < first_checked
                ):
                    raise ValueError("model or forecast changed during inference")
                return dict(
                    status="provisional",
                    evaluation_mode="development_only",
                    prediction_id=prediction_id,
                    model_id=registry["model_id"],
                    model_event_id=registry["event_id"],
                    net_profit_probability=probability,
                    probability_target="positive_final_net_profit_among_completed_nonzero_cases",
                    nav_p_up=features["features"]["p_up"],
                    information_cutoff=features["information_cutoff"],
                    target_nav_date=features["target_nav_date"],
                    model_input_sha256=features["model_input_sha256"],
                    evidence_ids=[e["evidence_id"] for e in features["features"]["evidence"]],
                    **independence,
                    method_sha256=_LOADED_SOURCE,
                    checked_at=checked.isoformat(),
                )
    except Exception as exc:
        fallback["reasons"].append(f"{type(exc).__name__}: {exc}")
        return fallback
