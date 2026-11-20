# 功能概述：复核到账影子选择的固定 v1 规则，支持当前编排变更后的历史读取。
# 主要职责：choose_v1 重算固定时间折、日期等权基线和完整候选；identity 固定校验器及依赖身份。
# 代码库关系：由 paid_shadow_selection 按已登记版本调用，复用既有分折、策略和指标模块。
# 输入输出与副作用：仅读内存数据和当前源码文件，返回选择或抛错；不执行任何归档代码。
# 若本文件、依赖或环境改变，历史调用方须拒绝该版本并等待兼容适配。

import hashlib
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from . import (
    experiment,
    shadow_trade_learning,
    shadow_trade_training,
    trade_candidate_selection,
    trade_learning,
)
from . import paired_portfolio_protocol as directories


def identity():
    paths = {
        "verifier": Path(__file__),
        "folds": Path(shadow_trade_learning.__file__),
        "features": Path(trade_learning.__file__),
        "policy": Path(trade_candidate_selection.__file__),
        "metrics": Path(experiment.__file__),
    }
    return {
        "version": "paid_shadow_selector_v1",
        "files": {
            name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()
        },
        "environment": shadow_trade_training._environment(),
        "loaded_runtime_equivalence": "unknown",
    }


def choose_v1(spec, evaluation):
    """对每个完整候选重算共同案例 Brier 和事前策略门槛。"""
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
    expected_input = trade_learning._hash(
        {
            "action": spec["action"],
            "target": spec["target"],
            "source_overlap_policy": spec["source_overlap_policy"],
            "samples": samples,
            "excluded": excluded,
        }
    )
    computed_folds, reasons = shadow_trade_learning._temporal_folds(
        samples, spec["n_splits"], spec["min_train_samples"]
    )
    expected_split = trade_learning._hash(
        {
            "n_splits": spec["n_splits"],
            "min_train_samples": spec["min_train_samples"],
            "folds": computed_folds,
        }
    )
    if (
        evaluation.get("input_sha256") != expected_input
        or evaluation.get("split_sha256") != expected_split
        or evaluation.get("folds") != computed_folds
        or evaluation.get("reasons") != reasons
        or reasons
        or not computed_folds
    ):
        raise ValueError("evaluation_input_or_folds_unavailable")
    if evaluation.get("source_overlap_status") != "checked_known_urls" or any(
        row.get("source_overlap_status") != "checked_known_urls" for row in evaluation["samples"]
    ):
        raise ValueError("source_overlap_unknown")
    policy = spec["selection_policy"]
    trade_candidate_selection.plan_candidate({}, policy, {}, [])
    folds = computed_folds
    baseline_folds = evaluation["candidates"]["frequency"]
    if len(baseline_folds) != len(folds):
        raise ValueError("baseline_folds_incomplete")
    expected = {}
    for fold, base in zip(folds, baseline_folds, strict=True):
        if not fold["usable"] or base.get("fold") != fold["fold"] or base.get("status") != "ok":
            raise ValueError("baseline_fold_unavailable")
        train = [samples[index] for index in fold["train_indices"]]
        counts = Counter(row["target_nav_date"] for row in train)
        prior = sum(row["label"] / counts[row["target_nav_date"]] for row in train) / len(counts)
        if len(base["cases"]) != len(fold["validation_indices"]):
            raise ValueError("baseline_cases_unavailable")
        for index, case in zip(fold["validation_indices"], base["cases"], strict=True):
            row = samples[index]
            probability = case["probability"]
            if (
                case.get("case_id") != row["case_id"]
                or type(case.get("label")) is not int
                or case["label"] != row["label"]
                or isinstance(probability, bool)
                or not isinstance(probability, (int, float))
                or not math.isclose(probability, prior, rel_tol=1e-12, abs_tol=1e-12)
            ):
                raise ValueError("baseline_cases_or_probabilities_changed")
            key = (fold["fold"], row["case_id"])
            if key in expected:
                raise ValueError("duplicate_baseline_case")
            expected[key] = {
                "label": row["label"],
                "date": row["target_nav_date"],
                "probability": case["probability"],
            }
    if not expected:
        raise ValueError("baseline_cases_unavailable")
    classes = Counter(row["label"] for row in expected.values())
    dates = {row["date"] for row in expected.values()}
    output = {
        "selected": "baseline",
        "selection_policy": policy,
        "selection_policy_sha256": directories._digest(policy),
        "sample_count": len(expected),
        "date_count": len(dates),
        "class_counts": {"negative": classes.get(0, 0), "positive": classes.get(1, 0)},
        "candidates": {},
        "reasons": [],
        "evaluation_mode": "development_only",
        "source_overlap_status": "checked_known_urls",
    }
    if (
        len(expected) < policy["min_cases"]
        or len(dates) < policy["min_dates"]
        or min(classes.get(0, 0), classes.get(1, 0)) < policy["min_per_class"]
    ):
        output["reasons"].append("validation_sample_thresholds_not_met")
        output["candidates"] = {
            name: {"status": "waiting", "reason": "validation_sample_thresholds_not_met"}
            for name in policy["candidate_order"]
        }
        return output
    labels = pd.Series([row["label"] for row in expected.values()])
    dates_series = pd.Series([row["date"] for row in expected.values()])
    baseline_score = experiment._metrics(
        labels, np.asarray([row["probability"] for row in expected.values()]), dates_series
    )["brier_score"]
    output["baseline_brier"] = baseline_score
    eligible = []
    for name in policy["candidate_order"]:
        try:
            results = evaluation["candidates"][name]
            if len(results) != len(folds):
                raise ValueError("candidate_folds_incomplete")
            actual = {}
            for fold, result in zip(folds, results, strict=True):
                if result.get("status") != "ok" or result.get("fold") != fold["fold"]:
                    raise ValueError(
                        "candidate_fold_failed: " + str(result.get("reason", "unavailable"))
                    )
                for case in result["cases"]:
                    key = (fold["fold"], case["case_id"])
                    probability = case["probability"]
                    if (
                        key in actual
                        or key not in expected
                        or type(case["label"]) is not int
                        or case["label"] != expected[key]["label"]
                        or isinstance(probability, bool)
                        or not isinstance(probability, (float, int))
                        or not math.isfinite(probability)
                        or not 0 <= probability <= 1
                    ):
                        raise ValueError("candidate_case_or_probability_mismatch")
                    actual[key] = probability
            if set(actual) != set(expected):
                raise ValueError("candidate_baseline_pairing_incomplete")
            score = experiment._metrics(
                labels, np.asarray([actual[key] for key in expected]), dates_series
            )["brier_score"]
            improvement = baseline_score - score
            accepted = improvement >= policy["min_brier_improvement"]
            output["candidates"][name] = {
                "status": "eligible" if accepted else "below_threshold",
                "brier": score,
                "baseline_brier": baseline_score,
                "improvement": improvement,
            }
            if accepted:
                eligible.append((improvement, name))
        except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
            output["candidates"][name] = {
                "status": "failed",
                "reason": str(exc) or type(exc).__name__,
            }
    if eligible:
        best = max(item[0] for item in eligible)
        output["selected"] = next(
            name for name in policy["candidate_order"] if (best, name) in eligible
        )
    else:
        output["reasons"].append("no_eligible_candidate")
    return output
