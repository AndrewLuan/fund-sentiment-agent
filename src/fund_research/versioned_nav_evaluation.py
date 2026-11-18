# 功能概述：对声明时点的版本化净值折进行离线开发评价。
# 主要职责：固定候选与频率基线，使用相同可用样本并保留逐例与排除原因。
# 代码库关系：复用 versioned_nav_folds、experiment 的 sklearn 管道和日期等权评分。
# 先构造开发折，完成后重建测试折并核对身份；原始输入整表读取和校验。
# 数据源、日历和历史持久化保持未知；不保存模型或自动晋升。

import hashlib
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

from . import experiment, versioned_nav_folds


def _environment_identity():
    """固定实际运行依赖版本及项目依赖声明字节。"""
    try:
        versions = {
            name: version(name)
            for name in ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl")
        }
        root = Path(__file__).resolve().parents[2]
        files = {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ("pyproject.toml", "uv.lock")
        }
    except (PackageNotFoundError, OSError) as exc:
        raise ValueError("environment dependency identity unavailable") from exc
    return dict(python=platform.python_version(), packages=versions, dependency_file_sha256=files)


def evaluate_versioned_folds(
    versions,
    predictions,
    *,
    selection_cutoff,
    evaluation_as_of,
    n_splits=3,
    test_fraction=0.2,
    min_train_dates=2,
):
    """重新构造折并比较固定逻辑回归和日期等权频率基线。"""
    if type(min_train_dates) is not int or min_train_dates < 2:
        raise ValueError("min_train_dates must be at least two")
    frozen = versioned_nav_folds.build_versioned_folds(
        versions,
        predictions,
        selection_cutoff=selection_cutoff,
        evaluation_as_of=evaluation_as_of,
        n_splits=n_splits,
        test_fraction=test_fraction,
        include_test=False,
    )
    result = dict(
        protocol="versioned_nav_evaluation_v1",
        status="running",
        evaluation_mode="development_and_heldout",
        input_read_scope="full_input_validated_before_development",
        automatic_promotion=False,
        model_exported=False,
        source_authentication="unknown",
        calendar_completeness="unknown",
        historical_persistence_status="unknown",
        input_identity=frozen["input_identity"],
        label_precision=frozen["label_precision"],
        feature_precision=frozen["feature_precision"],
        environment=_environment_identity(),
        selection_cutoff=frozen["selection_cutoff"],
        evaluation_as_of=frozen["evaluation_as_of"],
        candidate="price_logistic",
        baseline="equal_target_date_frequency",
        feature_columns=list(experiment.PRICE_FEATURES),
        n_splits=n_splits,
        test_fraction=test_fraction,
        min_train_dates=min_train_dates,
        code_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), Path(versioned_nav_folds.__file__), Path(experiment.__file__))
        },
        folds=[],
        test_status="not_started",
    )

    def eligible(rows):
        good, excluded = [], []
        for row in rows:
            reasons = [k for k in ("feature_status", "label_status") if row.get(k) != "available"]
            (excluded if reasons else good).append(dict(row, exclusion_reasons=reasons))
        return good, excluded

    def fit_and_score(train_rows, eval_rows):
        train, train_excluded = eligible(train_rows)
        valid, valid_excluded = eligible(eval_rows)

        def coverage(all_rows, included):
            total_dates = {r["target_nav_date"] for r in all_rows}
            included_dates = {r["target_nav_date"] for r in included}
            return dict(
                total_cases=len(all_rows),
                eligible_cases=len(included),
                case_fraction=len(included) / len(all_rows) if all_rows else None,
                total_target_dates=len(total_dates),
                eligible_target_dates=len(included_dates),
                target_date_fraction=len(included_dates) / len(total_dates)
                if total_dates
                else None,
            )

        output = dict(
            metric_scope="eligible_subset",
            train_coverage=coverage(train_rows, train),
            evaluation_coverage=coverage(eval_rows, valid),
            train_sample_ids=[r["sample_id"] for r in train],
            train_samples=train,
            train_excluded=train_excluded,
            evaluation_excluded=valid_excluded,
            evaluation=[],
            status="failed",
        )
        try:
            if len({r["target_nav_date"] for r in train}) < min_train_dates:
                raise ValueError("insufficient training dates")
            if len({r["y_up"] for r in train}) != 2:
                raise ValueError("training labels require two classes")
            if not valid:
                raise ValueError("no available evaluation samples")
            x_train = pd.DataFrame(
                [r["features"] for r in train], columns=experiment.PRICE_FEATURES
            )
            x_valid = pd.DataFrame(
                [r["features"] for r in valid], columns=experiment.PRICE_FEATURES
            )
            labels = pd.Series([r["y_up"] for r in train])
            baseline = float(pd.DataFrame(train).groupby("target_nav_date")["y_up"].mean().mean())
            pipeline = experiment._pipeline("logistic")
            pipeline.fit(x_train, labels)
            probs = pipeline.predict_proba(x_valid)[:, 1]
            if not np.isfinite(probs).all():
                raise ValueError("nonfinite model probabilities")
            y = pd.Series([r["y_up"] for r in valid])
            dates = pd.Series([r["target_nav_date"] for r in valid])
            candidate_metrics = experiment._metrics(y, probs, dates)
            baseline_metrics = experiment._metrics(y, np.full(len(valid), baseline), dates)
            candidate_metrics.pop("forecast_coverage", None)
            baseline_metrics.pop("forecast_coverage", None)
            output.update(
                status="completed",
                baseline_probability=baseline,
                candidate_metrics=candidate_metrics,
                baseline_metrics=baseline_metrics,
                evaluation=[
                    dict(row, probability=float(prob), baseline_probability=baseline)
                    for row, prob in zip(valid, probs, strict=True)
                ],
            )
        except (ValueError, FloatingPointError) as exc:
            output["reason"] = str(exc)
        return output

    for fold in frozen["folds"]:
        evaluated = fit_and_score(fold["train"], fold["validation"])
        result["folds"].append(
            dict(fold=fold["fold"], training_cutoff=fold["training_cutoff"], **evaluated)
        )
    if any(f["status"] != "completed" for f in result["folds"]):
        result["status"] = "development_incomplete"
        return result
    # 候选与基线固定；测试始终独立呈现，不据测试结果调整选择。
    result["selection"] = "fixed_candidate_for_evaluation"
    test_frozen = versioned_nav_folds.build_versioned_folds(
        versions,
        predictions,
        selection_cutoff=selection_cutoff,
        evaluation_as_of=evaluation_as_of,
        n_splits=n_splits,
        test_fraction=test_fraction,
        include_test=True,
    )
    for key in (
        "input_identity",
        "test_sample_ids",
        "test_base_dates",
        "selection_cutoff",
        "evaluation_as_of",
        "final_fit_cutoff",
        "final_fit",
        "folds",
    ):
        if test_frozen[key] != frozen[key]:
            raise ValueError(f"frozen evaluation changed: {key}")
    result["test"] = fit_and_score(test_frozen["final_fit"], test_frozen["test"])
    result["test_status"] = result["test"]["status"]
    result["status"] = "completed" if result["test_status"] == "completed" else "test_incomplete"
    return result
