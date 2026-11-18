# 功能概述：在共同样本上比较价格概率与固定舆情修正。
# 主要职责：重放冻结舆情快照，按开发折训练价格模型并输出同向、反向及常数对照。
# 代码库关系：复用版本化净值折、舆情适配、sklearn 管道及日期等权指标。
# 参数和时间为调用者声明；语义、来源与历史持久化未知，不导出或晋升模型。

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import (
    context_adjustment,
    experiment,
    sentiment,
    sentiment_sample_adapter,
    versioned_nav_evaluation,
    versioned_nav_folds,
)
from . import (
    ledger as ledger_module,
)
from .context_adjustment import ContextPolicy, adjusted_probability


def evaluate_sentiment_contrasts(
    ledger,
    versions,
    predictions,
    snapshot_by_sample,
    *,
    delta,
    selection_cutoff,
    evaluation_as_of,
    n_splits=3,
    test_fraction=0.2,
    min_train_dates=2,
):
    """固定修正幅度并比较共同案例；测试结果不参与选择。"""
    if type(delta) not in (int, float) or not math.isfinite(delta) or not 0 < delta <= 1:
        raise ValueError("delta must be finite and within (0,1]")
    if type(min_train_dates) is not int or min_train_dates < 2:
        raise ValueError("min_train_dates must be at least two")
    if not isinstance(snapshot_by_sample, dict) or any(
        not isinstance(k, str) or not isinstance(v, str) or not v
        for k, v in snapshot_by_sample.items()
    ):
        raise ValueError("invalid snapshot mapping")
    frozen_mapping = dict(snapshot_by_sample)
    samples = predictions.to_dict("records")
    if len({r["sample_id"] for r in samples}) != len(samples):
        raise ValueError("duplicate sample identity")
    if set(snapshot_by_sample) - {r["sample_id"] for r in samples}:
        raise ValueError("snapshot mapping has unknown sample")
    policy = ContextPolicy(
        kind="bounded_context_adjustment",
        version=1,
        baseline_method_name="price_logistic",
        allowed_deltas=[-float(delta), 0.0, float(delta)],
        probability_floor=0.0,
        probability_ceiling=1.0,
    )
    protocol = dict(
        version="fixed_sentiment_contrasts_v1",
        delta=float(delta),
        candidates=[
            "price",
            "same_direction",
            "reverse_direction",
            "constant_minus",
            "constant_plus",
        ],
        signal="negative_share",
        clipping=[0.0, 1.0],
        selection="all_candidates_fixed",
        selection_cutoff=selection_cutoff,
        evaluation_as_of=evaluation_as_of,
        n_splits=n_splits,
        test_fraction=test_fraction,
        min_train_dates=min_train_dates,
    )
    frozen = versioned_nav_folds.build_versioned_folds(
        versions,
        predictions,
        selection_cutoff=selection_cutoff,
        evaluation_as_of=evaluation_as_of,
        n_splits=n_splits,
        test_fraction=test_fraction,
        include_test=False,
    )
    test_ids = set(frozen["test_sample_ids"])
    protocol["test_sample_ids"] = sorted(test_ids)
    protocol_hash = hashlib.sha256(
        json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    signals = {}

    def load_signals(chosen):
        with ledger.lock:
            for r in samples:
                if r["sample_id"] in chosen:
                    signals[r["sample_id"]] = sentiment_sample_adapter.adapt_sample(
                        ledger,
                        sample_id=r["sample_id"],
                        fund_code=r["fund_code"],
                        base_nav_date=r["base_nav_date"],
                        target_nav_date=r["target_nav_date"],
                        prediction_cutoff=r["prediction_cutoff"],
                        snapshot_id=frozen_mapping.get(r["sample_id"]),
                    )

    development_ids = {
        r["sample_id"]
        for f in frozen["folds"]
        for group in (f["train"], f["validation"])
        for r in group
    }
    development_ids.update(r["sample_id"] for r in frozen["final_fit"])
    load_signals(development_ids)
    output = dict(
        protocol=protocol,
        input_read_scope="full_raw_tables_before_development",
        protocol_sha256=protocol_hash,
        input_identity=frozen["input_identity"],
        label_precision=frozen["label_precision"],
        feature_precision=frozen["feature_precision"],
        snapshot_mapping_sha256=hashlib.sha256(
            json.dumps(frozen_mapping, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        environment=versioned_nav_evaluation._environment_identity(),
        code_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                Path(__file__),
                Path(experiment.__file__),
                Path(versioned_nav_folds.__file__),
                Path(sentiment_sample_adapter.__file__),
                Path(context_adjustment.__file__),
                Path(ledger_module.__file__),
                Path(sentiment.__file__),
            )
        },
        source_authentication="unknown",
        calendar_completeness="unknown",
        semantic_verification="unknown",
        historical_persistence_status="unknown",
        model_exported=False,
        automatic_promotion=False,
        status="running",
        folds=[],
        test_status="not_started",
    )

    def evaluate(train_rows, valid_rows):
        def pick(rows):
            included, excluded = [], []
            for row in rows:
                signal = signals[row["sample_id"]]
                reasons = [
                    field
                    for field in ("feature_status", "label_status")
                    if row.get(field) != "available"
                ]
                if signal.get("signal_status") != "caller_declared":
                    reasons.append("sentiment_unknown")
                item = dict(row, sentiment=signal)
                if reasons:
                    excluded.append(dict(item, exclusion_reasons=reasons))
                else:
                    included.append(item)
            return included, excluded

        train, train_excluded = pick(train_rows)
        valid, valid_excluded = pick(valid_rows)
        result = dict(
            status="failed",
            train=train,
            train_excluded=train_excluded,
            evaluation_excluded=valid_excluded,
            evaluation=[],
            metric_scope="eligible_subset",
            evaluation_total=len(valid_rows),
            evaluation_eligible=len(valid),
        )
        try:
            if len({r["target_nav_date"] for r in train}) < min_train_dates:
                raise ValueError("insufficient training dates")
            if len({r["y_up"] for r in train}) != 2:
                raise ValueError("training labels require two classes")
            if not valid:
                raise ValueError("no common evaluation samples")
            model = experiment._pipeline("logistic")
            model.fit(
                pd.DataFrame([r["features"] for r in train], columns=experiment.PRICE_FEATURES),
                [r["y_up"] for r in train],
            )
            prices = model.predict_proba(
                pd.DataFrame([r["features"] for r in valid], columns=experiment.PRICE_FEATURES)
            )[:, 1]
            if not np.isfinite(prices).all():
                raise ValueError("nonfinite probabilities")
            out = []
            for row, price in zip(valid, prices, strict=True):
                value = row["sentiment"]["signal"]
                probs = dict(
                    price=float(price),
                    same_direction=adjusted_probability(float(price), -delta * value, policy),
                    reverse_direction=adjusted_probability(float(price), delta * value, policy),
                    constant_minus=adjusted_probability(float(price), -delta, policy),
                    constant_plus=adjusted_probability(float(price), delta, policy),
                )
                out.append(dict(row, probabilities=probs))
            labels = pd.Series([r["y_up"] for r in out])
            dates = pd.Series([r["target_nav_date"] for r in out])
            metrics = {}
            for candidate in protocol["candidates"]:
                metric = experiment._metrics(
                    labels, np.array([r["probabilities"][candidate] for r in out]), dates
                )
                metric.pop("forecast_coverage", None)
                metrics[candidate] = metric
            result.update(status="completed", evaluation=out, metrics=metrics)
        except (ValueError, FloatingPointError) as exc:
            result["reason"] = str(exc)
        return result

    for fold in frozen["folds"]:
        output["folds"].append(
            dict(
                fold=fold["fold"],
                training_cutoff=fold["training_cutoff"],
                **evaluate(fold["train"], fold["validation"]),
            )
        )
    if any(f["status"] != "completed" for f in output["folds"]):
        output["status"] = "development_incomplete"
        return output
    if snapshot_by_sample != frozen_mapping:
        raise ValueError("snapshot mapping changed before test")
    output["selection"] = "all_candidates_fixed"
    test_frozen = versioned_nav_folds.build_versioned_folds(
        versions,
        predictions,
        selection_cutoff=selection_cutoff,
        evaluation_as_of=evaluation_as_of,
        n_splits=n_splits,
        test_fraction=test_fraction,
        include_test=True,
    )
    if (
        test_frozen["input_identity"] != frozen["input_identity"]
        or test_frozen["test_sample_ids"] != frozen["test_sample_ids"]
        or test_frozen["final_fit"] != frozen["final_fit"]
        or test_frozen["folds"] != frozen["folds"]
    ):
        raise ValueError("frozen input changed before test")
    if snapshot_by_sample != frozen_mapping:
        raise ValueError("snapshot mapping changed before test")
    load_signals(test_ids)
    output["test"] = evaluate(test_frozen["final_fit"], test_frozen["test"])
    output["test_status"] = output["test"]["status"]
    output["status"] = "completed" if output["test_status"] == "completed" else "test_incomplete"
    return output
