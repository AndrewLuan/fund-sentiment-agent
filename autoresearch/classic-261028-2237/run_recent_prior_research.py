"""在原标题研究的开发折上检验一个固定的最近 120 目标日期先验。

load_frozen_inputs 先核对协议、脚本、依赖代码、已登记方法及两份输入的哈希，
再只选开发 OOF 和开发截止前的 NAV；不读取测试预测、模型或原始全时期行情。
reconstruct_folds 复用 experiment.build_features/_range/_metrics/_prediction_rows，
逐项核对原分折、价格输入、标签及频率基线；全部核验完成后才允许拟合。
evaluate_recent_prior 每折只拟合一个 sklearn DummyClassifier(strategy='prior')，
日期等权、固定 120 日期、不滚动引入验证标签，且显式处理单类别概率列。
main 校验 recent-prior-freeze.json 后生成 recent-prior-development.json；失败另存
recent-prior-failure.json，任一输出已存在均拒绝重跑。本脚本没有导入时执行副作用，
不登记方法或实验、不保存模型，不修改生产候选集合；结果仅作 development_reuse。
"""

from __future__ import annotations

import json
import math
import tomllib
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path

import jsonlines
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from fund_research import experiment, feedback
from fund_research.models import Method

RUN_REL = Path("autoresearch/classic-261028-2237")
PROTOCOL_REL = Path("config/recent-prior-research-protocol.toml")
SCRIPT_REL = RUN_REL / "run_recent_prior_research.py"
EXPERIMENT_REL = Path("src/fund_research/experiment.py")
FEEDBACK_REL = Path("src/fund_research/feedback.py")
WINDOW = 120
CASE_FIELDS = [
    "fund_code",
    "base_nav_date",
    "target_nav_date",
    "y_up",
    "target_return",
    "baseline_p_up",
    "fold_id",
    "train_last_base_date",
    "train_last_target_date",
]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def strict_json(raw: bytes) -> dict:
    def invalid(value):
        raise ValueError(f"非有限 JSON 值: {value}")

    value = json.loads(raw, parse_constant=invalid)
    require(isinstance(value, dict), "JSON 根节点必须为对象")
    return value


def json_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")


def checked_bytes(path: Path, digest: str) -> bytes:
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == digest, f"SHA256 不一致: {path}")
    return raw


def verify_protocol(protocol: dict) -> None:
    candidate, evaluation = protocol["candidate"], protocol["evaluation"]
    require(candidate["name"] == "recent120_prior", "仅允许 recent120_prior")
    require(candidate["estimator"] == "sklearn.dummy.DummyClassifier", "估计器改变")
    require(candidate["strategy"] == "prior", "策略改变")
    require(
        type(candidate["recent_target_dates"]) is int
        and candidate["recent_target_dates"] == WINDOW,
        "只允许固定 120 日期窗口",
    )
    require(
        candidate["positive_class"] == 1 and candidate["direction_threshold"] == 0.5,
        "标签或阈值改变",
    )
    require(
        evaluation["mode"] == "development_only" and evaluation["status"] == "development_reuse",
        "仅允许开发复用",
    )
    require(
        evaluation["primary_metric"] == "brier_score"
        and evaluation["weighting"] == "equal_target_dates",
        "评分口径改变",
    )
    for key in (
        "promote_automatically",
        "search_windows",
        "calibrate_models",
        "test_predictions",
        "create_model_artifact",
    ):
        require(evaluation[key] is False, f"协议禁止 {key}")


def development_projection(wrapped: dict) -> dict:
    """仅投影开发字段；测试区间只保留反馈校验所需的隔离边界元数据。"""
    original = wrapped.get("result", wrapped)
    require(original.get("evaluation_mode") == "development_only", "原结果不是 development_only")
    fields = (
        "status",
        "experiment_id",
        "development_feedback",
        "validation_folds",
        "code_hash",
        "point_in_time_status",
        "usage_restriction",
        "sentiment_time_mode",
        "data_hashes",
        "validation_baseline_metrics",
        "validation_baseline_brier_score",
    )
    selected = {key: deepcopy(original[key]) for key in fields if key in original}
    selected["split"] = {
        "development": deepcopy(original["split"]["development"]),
        "test": {"first_base_date": original["split"]["test"]["first_base_date"]},
    }
    selected["candidates"] = [
        {
            key: deepcopy(candidate[key])
            for key in (
                "name",
                "status",
                "feedback_status",
                "feature_columns",
                "oof_predictions",
                "error",
            )
            if key in candidate
        }
        for candidate in original["candidates"]
    ]
    checked = feedback.summarize_development_cases(selected)
    require(checked["status"] == "completed" and not checked["partial"], "原开发反馈不完整")
    return selected


def load_frozen_inputs(project: Path) -> tuple[dict, dict, pd.DataFrame, dict]:
    run = project / RUN_REL
    freeze_raw = (run / "recent-prior-freeze.json").read_bytes()
    freeze = strict_json(freeze_raw)
    require(freeze["protocol_path"] == PROTOCOL_REL.as_posix(), "协议路径改变")
    require(freeze["script_path"] == SCRIPT_REL.as_posix(), "脚本路径改变")
    paths = {
        PROTOCOL_REL: "protocol_sha256",
        SCRIPT_REL: "script_sha256",
        EXPERIMENT_REL: "experiment_code_sha256",
        FEEDBACK_REL: "feedback_code_sha256",
    }
    snapshots = {
        path.as_posix(): checked_bytes(project / path, freeze[key]).decode("utf-8")
        for path, key in paths.items()
    }
    protocol = tomllib.loads(snapshots[PROTOCOL_REL.as_posix()])
    verify_protocol(protocol)
    frozen_at = pd.Timestamp(freeze["frozen_at"])
    require(
        not pd.isna(frozen_at)
        and frozen_at.tzinfo is not None
        and frozen_at <= pd.Timestamp.now(tz="UTC"),
        "冻结时间无效",
    )
    method_id = freeze["method_id"]
    require(isinstance(method_id, str) and bool(method_id.strip()), "缺少已登记 method_id")
    with jsonlines.open(project / "data/research/ledger/methods.jsonl") as reader:
        methods = [
            Method.model_validate(row) for row in reader if row.get("method_id") == method_id
        ]
    require(len(methods) == 1, "method_id 未登记或重复")
    method = methods[0]
    require(pd.Timestamp(method.recorded_at) <= frozen_at, "方法晚于冻结时点")
    require(
        all(method.files.get(key) == text for key, text in snapshots.items()),
        "方法快照与冻结代码不一致",
    )
    identity = {
        key: getattr(method, key) for key in ("name", "hypothesis", "files", "parent_method_id")
    }
    require(
        sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        == method_id,
        "方法 ID 与快照内容不一致",
    )
    source = protocol["source"]
    require(
        source["previous_result"] == (RUN_REL / "title-development.json").as_posix(),
        "原结果路径改变",
    )
    require(source["nav"] == "data/research/title-panel/nav.csv", "只允许已裁剪的 title-panel NAV")
    previous_raw = checked_bytes(
        project / source["previous_result"], source["previous_result_sha256"]
    )
    previous = development_projection(strict_json(previous_raw))
    require(previous["code_hash"] == freeze["experiment_code_sha256"], "原实验算法与当前代码不一致")
    require(
        previous["split"]["development"]["last_target_date"]
        == source["development_last_target_date"],
        "开发截止日期与原实验不一致",
    )
    nav_raw = checked_bytes(project / source["nav"], source["nav_sha256"])
    nav = pd.read_csv(
        BytesIO(nav_raw), dtype={"fund_code": str}, usecols=["fund_code", "nav_date", "unit_nav"]
    )
    # 此处立即裁剪，之后的 build_features、分折和评分都看不到保留区间。
    dates = experiment._date_column(nav["nav_date"], "nav_date")
    require(
        (dates < pd.Timestamp(source["reserved_from"])).all(), "固定 title-panel 输入出现保留年份"
    )
    cutoff = pd.Timestamp(source["development_last_target_date"])
    nav = nav.loc[dates <= cutoff].copy()
    require(set(nav["fund_code"]) == set(source["fund_codes"]), "基金集合不一致")
    provenance = {
        "method_id": method_id,
        "freeze_sha256": sha256(freeze_raw).hexdigest(),
        "frozen_at": freeze["frozen_at"],
        "protocol_sha256": freeze["protocol_sha256"],
        "script_sha256": freeze["script_sha256"],
        "experiment_code_sha256": freeze["experiment_code_sha256"],
        "feedback_code_sha256": freeze["feedback_code_sha256"],
        "source_result_sha256": source["previous_result_sha256"],
        "nav_sha256": source["nav_sha256"],
        "nav_crop_last_target_date": source["development_last_target_date"],
    }
    return protocol, previous, nav, provenance


def same_metrics(actual: dict, expected: dict, label: str) -> None:
    require(actual.keys() == expected.keys(), f"{label} 评分字段不一致")
    for key, value in actual.items():
        other = expected[key]
        if isinstance(value, float):
            require(
                isinstance(other, (int, float))
                and math.isfinite(other)
                and math.isclose(value, other, rel_tol=0, abs_tol=1e-12),
                f"{label}.{key} 不一致",
            )
        else:
            require(value == other, f"{label}.{key} 不一致")


def reconstruct_folds(
    nav: pd.DataFrame, previous: dict, protocol: dict
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """在任何新 fit 之前恢复、校验全部原分折与逐例身份。"""
    source = protocol["source"]
    cutoff = pd.Timestamp(source["development_last_target_date"])
    require(
        (experiment._date_column(nav["nav_date"], "nav_date") <= cutoff).all(),
        "NAV 未先裁剪开发截止日",
    )
    samples = experiment.build_features(nav)
    require(experiment._range(samples) == previous["split"]["development"], "复原开发范围不一致")
    require(len(previous["validation_folds"]) == 3, "原分折必须为三折")
    candidates = {candidate["name"]: candidate for candidate in previous["candidates"]}
    require(len(candidates) == len(previous["candidates"]), "原候选名称重复")
    selected = candidates[source["previous_candidate"]]
    require(selected["feature_columns"] == experiment.PRICE_FEATURES, "原价格输入列不一致")
    require(previous["development_feedback"]["features_included"] is True, "原 OOF 缺少价格输入")
    reference = selected["oof_predictions"]
    folds, restored_rows, baseline_predictions, validation_frames = [], [], [], []
    for fold_id, record in enumerate(previous["validation_folds"], start=1):
        train_range, validation_range = record["train"], record["validation"]
        validation_start = pd.Timestamp(validation_range["first_base_date"])
        train = samples.loc[
            samples["base_nav_date"].between(
                pd.Timestamp(train_range["first_base_date"]),
                pd.Timestamp(train_range["last_base_date"]),
            )
            & (samples["target_nav_date"] < validation_start)
        ].copy()
        validation = samples.loc[
            samples["base_nav_date"].between(
                validation_start, pd.Timestamp(validation_range["last_base_date"])
            )
        ].copy()
        require(experiment._range(train) == train_range, f"第 {fold_id} 折训练范围不一致")
        require(experiment._range(validation) == validation_range, f"第 {fold_id} 折验证范围不一致")
        prior = float(train.groupby("target_nav_date")["y_up"].mean().mean())
        require(prior == record["baseline_p_up"], f"第 {fold_id} 折训练频率不一致")
        probabilities = np.full(len(validation), prior)
        same_metrics(
            experiment._metrics(validation["y_up"], probabilities, validation["target_nav_date"]),
            record["baseline"],
            f"第 {fold_id} 折原频率",
        )
        restored_rows.extend(
            experiment._prediction_rows(
                validation,
                probabilities,
                fold_id=fold_id,
                training_range=train_range,
                baseline_p_up=prior,
                feature_columns=experiment.PRICE_FEATURES,
            )
        )
        folds.append((train, validation))
        validation_frames.append(validation)
        baseline_predictions.append(probabilities)
    require(
        len(restored_rows) == len(reference) == source["expected_validation_cases"],
        "OOF 数量不一致",
    )
    for index, (actual, expected) in enumerate(zip(restored_rows, reference, strict=True)):
        require(
            all(actual[key] == expected[key] for key in CASE_FIELDS),
            f"OOF 第 {index} 条身份、目标或边界不一致",
        )
        require(actual["features"] == expected["features"], f"OOF 第 {index} 条原价格输入不一致")
    for candidate in previous["candidates"]:
        rows = candidate["oof_predictions"]
        require(len(rows) == len(reference), "原候选 OOF 数量不同")
        for actual, expected in zip(rows, reference, strict=True):
            require(
                all(actual[key] == expected[key] for key in CASE_FIELDS), "原候选 OOF 身份不一致"
            )
            require(
                all(
                    actual["features"][key] == expected["features"][key]
                    for key in experiment.PRICE_FEATURES
                ),
                "原候选共享价格输入不一致",
            )
    combined = pd.concat(validation_frames)
    require(
        combined["target_nav_date"].nunique() == source["expected_validation_target_dates"],
        "OOF 目标日期数不一致",
    )
    baseline = experiment._metrics(
        combined["y_up"], np.concatenate(baseline_predictions), combined["target_nav_date"]
    )
    same_metrics(baseline, previous["validation_baseline_metrics"], "原整体频率")
    require(
        math.isclose(
            baseline["brier_score"],
            previous["validation_baseline_brier_score"],
            rel_tol=0,
            abs_tol=1e-12,
        ),
        "原整体频率 Brier 字段不一致",
    )
    require(
        math.isclose(
            baseline["brier_score"],
            protocol["evaluation"]["original_frequency_brier"],
            rel_tol=0,
            abs_tol=1e-12,
        ),
        "协议原频率 Brier 不一致",
    )
    return folds


def up_probability(classifier: DummyClassifier, x: np.ndarray) -> np.ndarray:
    """按真实 classes_ 定位上涨列；全负类训练的上涨概率明确为零。"""
    classes = np.asarray(classifier.classes_)
    require(set(classes.tolist()).issubset({0, 1}) and len(classes) >= 1, "分类器出现未知标签")
    probabilities = classifier.predict_proba(x)
    column = np.flatnonzero(classes == 1)
    return probabilities[:, int(column[0])] if len(column) else np.zeros(len(x))


def evaluate_recent_prior(
    folds: list[tuple[pd.DataFrame, pd.DataFrame]], previous: dict, protocol: dict, provenance: dict
) -> dict:
    """仅在已通过全量复原校验后执行三个常数先验拟合，返回严格 JSON 结果。"""
    cases, metrics, windows, validation_frames, probabilities = [], [], [], [], []
    constant_folds = []
    for fold_id, ((train, validation), original) in enumerate(
        zip(folds, previous["validation_folds"], strict=True), start=1
    ):
        target_dates = np.sort(train["target_nav_date"].unique())
        require(len(target_dates) >= WINDOW, "训练折不足 120 个目标日期")
        selected_dates = target_dates[-WINDOW:]
        recent = train.loc[train["target_nav_date"].isin(selected_dates)].copy()
        require(
            recent["target_nav_date"].max() < validation["base_nav_date"].min(),
            "近期窗口越过训练标签边界",
        )
        weights = 1 / recent.groupby("target_nav_date")["y_up"].transform("size").to_numpy()
        classifier = DummyClassifier(strategy="prior")
        classifier.fit(np.zeros((len(recent), 1)), recent["y_up"], sample_weight=weights)
        p = up_probability(classifier, np.zeros((len(validation), 1)))
        expected_prior = float(recent.groupby("target_nav_date")["y_up"].mean().mean())
        require(
            np.allclose(p, expected_prior, rtol=0, atol=1e-12),
            "DummyClassifier 与日期等权频率不一致",
        )
        dates = [pd.Timestamp(value).date().isoformat() for value in selected_dates]
        windows.append(
            {
                "fold_id": fold_id,
                "original_training_range": deepcopy(original["train"]),
                "actual_recent_training_range": experiment._range(recent),
                "n_target_dates": len(dates),
                "target_dates": dates,
                "target_dates_sha256": sha256(json_bytes(dates)).hexdigest(),
                "training_weight_sum": float(weights.sum()),
                "classes": classifier.classes_.tolist(),
                "p_up": float(p[0]),
                "within_fold_updates": False,
            }
        )
        cases.extend(
            experiment._prediction_rows(
                validation,
                p,
                fold_id=fold_id,
                training_range=original["train"],
                baseline_p_up=original["baseline_p_up"],
            )
        )
        metrics.append(experiment._metrics(validation["y_up"], p, validation["target_nav_date"]))
        constant_folds.append(
            experiment._metrics(
                validation["y_up"], np.full(len(validation), 0.5), validation["target_nav_date"]
            )
        )
        validation_frames.append(validation)
        probabilities.append(p)
    combined = pd.concat(validation_frames)
    overall = experiment._metrics(
        combined["y_up"], np.concatenate(probabilities), combined["target_nav_date"]
    )
    constant = experiment._metrics(
        combined["y_up"], np.full(len(combined), 0.5), combined["target_nav_date"]
    )
    require(
        constant["brier_score"] == protocol["evaluation"]["constant_half_brier"],
        "恒 0.5 评分不一致",
    )
    result = {
        "status": "completed",
        "computed_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_mode": "development_only",
        "evaluation_status": "development_reuse",
        "promotion": "no_auto_promotion",
        "heldout_status": "reserved_not_evaluated",
        "method_id": provenance["method_id"],
        "code_hash": provenance["script_sha256"],
        "data_hashes": {
            "source_result": provenance["source_result_sha256"],
            "nav": provenance["nav_sha256"],
        },
        "provenance": provenance,
        "protocol": deepcopy(protocol),
        "versions": {name: version(name) for name in ("scikit-learn", "pandas", "numpy")},
        "source_experiment_id": previous["experiment_id"],
        "point_in_time_status": previous.get(
            "point_in_time_status", "historical_assumptions_unverified"
        ),
        "usage_restriction": protocol["evaluation"]["usage_restriction"],
        "source_context": {
            key: previous[key]
            for key in ("point_in_time_status", "usage_restriction", "sentiment_time_mode")
            if key in previous
        },
        "split": deepcopy(previous["split"]),
        "validation_folds": deepcopy(previous["validation_folds"]),
        "development_feedback": {
            "evaluation_role": "out_of_fold_development",
            "independent_test": False,
            "direction_threshold": 0.5,
            "status": "completed",
            "features_included": False,
            "feature_stage": None,
        },
        "candidates": [
            {
                "name": "recent120_prior",
                "status": "completed",
                "feedback_status": "completed",
                "feature_columns": [],
                "estimator": "sklearn.dummy.DummyClassifier",
                "estimator_parameters": {"strategy": "prior"},
                "recent_target_dates": WINDOW,
                "recent_training_folds": windows,
                "folds": metrics,
                "oof_predictions": cases,
                "validation_metrics": overall,
                "validation_brier_score": overall["brier_score"],
            }
        ],
        "references": {
            "original_expanding_train_up_frequency": {
                "overall": deepcopy(previous["validation_baseline_metrics"]),
                "folds": [deepcopy(fold["baseline"]) for fold in previous["validation_folds"]],
            },
            "constant_half": {"overall": constant, "folds": constant_folds},
        },
        "comparison": {
            "brier_minus_original_frequency": overall["brier_score"]
            - previous["validation_baseline_brier_score"],
            "brier_minus_constant_half": overall["brier_score"] - constant["brier_score"],
            "supports_specific_window_on_development": overall["brier_score"]
            < previous["validation_baseline_brier_score"],
            "independent_evidence": False,
            "auto_adoption": False,
            "interpretation": "改善也可能只是概率更接近 0.5；本对照不能据此证明旧先验滞后的因果机制。",
        },
    }
    checked = feedback.summarize_development_cases(result)
    require(checked["status"] == "completed" and not checked["partial"], "新开发反馈未通过校验")
    return json.loads(json_bytes(result))


def write_exclusive(path: Path, value: dict) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as handle:
        handle.write(payload)


def main(project: Path | None = None) -> None:
    project = project or Path(__file__).resolve().parents[2]
    run = project / RUN_REL
    output, failure = run / "recent-prior-development.json", run / "recent-prior-failure.json"
    if output.exists() or failure.exists():
        raise ValueError("研究输出或失败记录已存在，拒绝重跑或覆盖")
    stage = "freeze_and_inputs"
    provenance = None
    try:
        protocol, previous, nav, provenance = load_frozen_inputs(project)
        stage = "reconstruct_all_folds"
        folds = reconstruct_folds(nav, previous, protocol)
        stage = "fit_recent_prior"
        result = evaluate_recent_prior(folds, previous, protocol, provenance)
        stage = "persist_result"
        write_exclusive(output, result)
    except Exception as error:
        write_exclusive(
            failure,
            {
                "status": "failed",
                "failed_at": datetime.now(timezone.utc).isoformat(),
                "stage": stage,
                "error_type": type(error).__name__,
                "error": str(error),
                "provenance": provenance,
                "evaluation_status": "development_reuse",
                "promotion": "no_auto_promotion",
            },
        )
        raise
    print(
        json.dumps(
            {
                "output": str(output),
                "sha256": sha256(output.read_bytes()).hexdigest(),
                "metrics": result["candidates"][0]["validation_metrics"],
                "comparison": result["comparison"],
            },
            ensure_ascii=False,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
