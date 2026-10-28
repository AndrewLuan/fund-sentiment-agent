"""功能概述：只在原标题开发折上检验四基金分别估计的固定 120 日期先验。

主要职责：load_frozen_inputs 校验协议、当前代码、旧驱动、登记方法及输入哈希，
立即裁剪 NAV；旧驱动 development_projection/reconstruct_folds 负责原开发案例和
分折复原。prepare_windows 在任何 fit 前核对三个完整四基金窗口及保存的 pooled
先验。evaluate_fund_prior 只调用十二次 sklearn DummyClassifier，复用旧驱动的
单类别概率处理及项目评分，不训练价格模型、不搜索参数、不生成正式模型产物。
代码库关系：新协议为 config/fund-prior-research-protocol.toml；旧驱动与旧结果只读。
当前 experiment/feedback/models 和旧驱动均须登记到新方法并冻结，原实验算法哈希
另保留；当前算法必须逐例复原旧案例，不能以文件全文相同替代可见计算核验。
输入输出与副作用：main 读取 root 审查后创建的 fund-prior-freeze.json；FileLock
阻止并发拟合，并以独占写入保存新结果或失败。任一记录存在均拒绝重跑。导入本模块
不运行真实研究，不联网、不登记方法、不访问测试评分或 2026 行情；合成测试可调用
纯函数。失败结果保留 stage，成功结果仍为 development_reuse，绝不自动晋升。
"""

from __future__ import annotations

import importlib.util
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
from filelock import FileLock
from sklearn.dummy import DummyClassifier

from fund_research import experiment, feedback, models

RUN_REL = Path("autoresearch/classic-261028-2237")
PROTOCOL_REL = Path("config/fund-prior-research-protocol.toml")
SCRIPT_REL = RUN_REL / "run_fund_prior_research.py"
HELPER_REL = RUN_REL / "run_recent_prior_research.py"
EXPERIMENT_REL = Path("src/fund_research/experiment.py")
FEEDBACK_REL = Path("src/fund_research/feedback.py")
MODELS_REL = Path("src/fund_research/models.py")
CODE_PATHS = {
    SCRIPT_REL: "script_sha256",
    HELPER_REL: "helper_sha256",
    EXPERIMENT_REL: "experiment_code_sha256",
    FEEDBACK_REL: "feedback_code_sha256",
    MODELS_REL: "models_code_sha256",
}
FUNDS = ["000001", "000051", "110022", "161725"]
WINDOW = 120
SPEC = importlib.util.spec_from_file_location(
    "fund_prior_existing_recent_driver", Path(__file__).with_name(HELPER_REL.name)
)
prior = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prior)
require = prior.require
RUNTIME_HASHES = {
    SCRIPT_REL: sha256(Path(__file__).read_bytes()).hexdigest(),
    HELPER_REL: sha256(Path(prior.__file__).read_bytes()).hexdigest(),
    EXPERIMENT_REL: sha256(Path(experiment.__file__).read_bytes()).hexdigest(),
    FEEDBACK_REL: sha256(Path(feedback.__file__).read_bytes()).hexdigest(),
    MODELS_REL: sha256(Path(models.__file__).read_bytes()).hexdigest(),
}


def verify_protocol(protocol: dict) -> None:
    """固定生产研究的样本身份、唯一候选和评价边界；合成测试也遵守这些常量。"""
    source, candidate, evaluation = (
        protocol["source"],
        protocol["candidate"],
        protocol["evaluation"],
    )
    require(source["fund_codes"] == FUNDS, "只允许固定四基金")
    require(source["development_last_target_date"] == "2021-03-17", "开发截止改变")
    require(source["reserved_from"] == "2026-01-01", "保留年份改变")
    require(source["previous_candidate"] == "price_only", "原价格候选改变")
    require(
        source["expected_validation_cases"] == 2316
        and source["expected_validation_target_dates"] == 579,
        "原 OOF 数量改变",
    )
    require(candidate["name"] == "fund_recent120_prior", "仅允许 fund_recent120_prior")
    require(candidate["group_by"] == "fund_code", "必须逐基金估计")
    adapted = deepcopy(protocol)
    adapted["candidate"]["name"] = "recent120_prior"
    prior.verify_protocol(adapted)
    require(evaluation["constant_half_brier"] == 0.25, "恒 0.5 参照改变")
    require(evaluation["new_sentiment_claim"] is False, "不是舆情增益实验")
    require(evaluation["unit_nav_return_target_unchanged"] is True, "目标不可改变")


def pooled_projection(wrapped: dict) -> dict:
    """复用开发反馈校验，只补入已有近期窗口、开发评分和来源，不读取测试评分。"""
    original = wrapped.get("result", wrapped)
    selected = prior.development_projection(wrapped)
    require(original["evaluation_status"] == "development_reuse", "pooled 结果角色改变")
    require(len(original["candidates"]) == 1, "pooled 候选数量改变")
    candidate = original["candidates"][0]
    require(candidate["name"] == "recent120_prior", "pooled 候选名称改变")
    for key in ("recent_training_folds", "recent_target_dates", "folds", "validation_metrics"):
        selected["candidates"][0][key] = deepcopy(candidate[key])
    selected["provenance"] = deepcopy(original["provenance"])
    return selected


def load_frozen_inputs(project: Path) -> tuple[dict, dict, dict, pd.DataFrame, dict]:
    """先核验全部冻结与登记内容，之后只载入历史开发投影并裁剪净值。"""
    freeze_raw = (project / RUN_REL / "fund-prior-freeze.json").read_bytes()
    freeze = prior.strict_json(freeze_raw)
    require(freeze["protocol_path"] == PROTOCOL_REL.as_posix(), "协议路径改变")
    require(freeze["script_path"] == SCRIPT_REL.as_posix(), "脚本路径改变")
    paths = {PROTOCOL_REL: "protocol_sha256", **CODE_PATHS}
    snapshots = {
        path.as_posix(): prior.checked_bytes(project / path, freeze[key]).decode("utf-8")
        for path, key in paths.items()
    }
    require(
        all(RUNTIME_HASHES[path] == freeze[key] for path, key in CODE_PATHS.items()),
        "已载入模块与冻结代码不一致",
    )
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
    require(isinstance(method_id, str) and bool(method_id.strip()), "缺少登记方法")
    with jsonlines.open(project / "data/research/ledger/methods.jsonl") as reader:
        found = [
            models.Method.model_validate(row) for row in reader if row.get("method_id") == method_id
        ]
    require(len(found) == 1, "方法未登记或重复")
    method = found[0]
    require(pd.Timestamp(method.recorded_at) <= frozen_at, "方法晚于冻结时点")
    require(all(method.files.get(k) == v for k, v in snapshots.items()), "方法快照不一致")
    identity = {
        key: getattr(method, key) for key in ("name", "hypothesis", "files", "parent_method_id")
    }
    require(
        sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        == method_id,
        "方法 ID 与登记内容不一致",
    )
    source = protocol["source"]
    for key, expected in (
        ("previous_result", RUN_REL / "title-development.json"),
        ("pooled_result", RUN_REL / "recent-prior-development.json"),
        ("nav", Path("data/research/title-panel/nav.csv")),
    ):
        require(source[key] == expected.as_posix(), f"固定 {key} 路径改变")
    previous = prior.development_projection(
        prior.strict_json(
            prior.checked_bytes(
                project / source["previous_result"], source["previous_result_sha256"]
            )
        )
    )
    pooled = pooled_projection(
        prior.strict_json(
            prior.checked_bytes(project / source["pooled_result"], source["pooled_result_sha256"])
        )
    )
    require(previous["code_hash"] == source["original_experiment_code_sha256"], "原算法身份改变")
    require(
        pooled["provenance"]["experiment_code_sha256"] == previous["code_hash"]
        and pooled["provenance"]["source_result_sha256"] == source["previous_result_sha256"]
        and pooled["provenance"]["nav_sha256"] == source["nav_sha256"],
        "pooled 来源与原标题研究不一致",
    )
    require(
        previous["split"]["development"]["last_target_date"]
        == source["development_last_target_date"],
        "原开发截止不一致",
    )
    nav_raw = prior.checked_bytes(project / source["nav"], source["nav_sha256"])
    nav = pd.read_csv(
        BytesIO(nav_raw), dtype={"fund_code": str}, usecols=experiment.HISTORY_COLUMNS
    )
    dates = experiment._date_column(nav["nav_date"], "nav_date")
    require((dates < pd.Timestamp(source["reserved_from"])).all(), "固定输入含保留年份")
    nav = nav.loc[dates <= pd.Timestamp(source["development_last_target_date"])].copy()
    require(set(nav["fund_code"]) == set(FUNDS), "基金集合不一致")
    provenance = {
        "method_id": method_id,
        "freeze_sha256": sha256(freeze_raw).hexdigest(),
        "frozen_at": freeze["frozen_at"],
        **{key: freeze[key] for key in paths.values()},
        "source_result_sha256": source["previous_result_sha256"],
        "pooled_result_sha256": source["pooled_result_sha256"],
        "original_experiment_code_sha256": previous["code_hash"],
        "nav_sha256": source["nav_sha256"],
        "nav_crop_last_target_date": source["development_last_target_date"],
    }
    return protocol, previous, pooled, nav, provenance


def prepare_windows(folds: list, previous: dict, pooled: dict, protocol: dict) -> list[dict]:
    """所有窗口先检查完整面板、purge、保存的 pooled 概率及评分；此函数不 fit。"""
    verify_protocol(protocol)
    require(len(folds) == len(previous["validation_folds"]) == 3, "必须为原三折")
    require(pooled["validation_folds"] == previous["validation_folds"], "pooled 原折不同")
    require(pooled["split"] == previous["split"], "pooled 开发隔离边界不同")
    saved = pooled["candidates"][0]
    require(saved["recent_target_dates"] == WINDOW, "pooled 窗口不同")
    require(len(saved["recent_training_folds"]) == len(saved["folds"]) == 3, "pooled 折记录不全")
    windows, expected_cases, frames, ps = [], [], [], []
    for fold_id, ((train, validation), original, old_window, old_metrics) in enumerate(
        zip(
            folds,
            previous["validation_folds"],
            saved["recent_training_folds"],
            saved["folds"],
            strict=True,
        ),
        1,
    ):
        require(experiment._range(train) == original["train"], "训练范围漂移")
        require(experiment._range(validation) == original["validation"], "验证范围漂移")
        require(
            train["target_nav_date"].max() < validation["base_nav_date"].min(), "训练越过 purge"
        )
        dates = np.sort(train["target_nav_date"].unique())[-WINDOW:]
        require(len(dates) == WINDOW, "训练不足 120 日期")
        recent = train.loc[train["target_nav_date"].isin(dates)].copy()
        for label, frame in (("近期训练", recent), ("验证", validation)):
            require(set(frame["fund_code"]) == set(FUNDS), f"{label} 基金不全")
            require(
                not frame.duplicated(["fund_code", "target_nav_date"]).any(),
                f"{label} 基金日期重复",
            )
            require(
                frame.groupby("target_nav_date").size().eq(len(FUNDS)).all(),
                f"{label} 非完整四基金面板",
            )
        date_strings = [pd.Timestamp(d).date().isoformat() for d in dates]
        q = float(recent.groupby("target_nav_date")["y_up"].mean().mean())
        require(
            old_window["fold_id"] == fold_id
            and old_window["target_dates"] == date_strings
            and old_window["target_dates_sha256"]
            == sha256(prior.json_bytes(date_strings)).hexdigest()
            and old_window["original_training_range"] == original["train"]
            and old_window["actual_recent_training_range"] == experiment._range(recent)
            and old_window["n_target_dates"] == WINDOW
            and old_window["training_weight_sum"] == WINDOW
            and old_window["within_fold_updates"] is False
            and old_window["classes"] == sorted(recent["y_up"].unique().tolist())
            and math.isclose(old_window["p_up"], q, rel_tol=0, abs_tol=1e-12),
            "保存的 pooled 窗口或先验漂移",
        )
        p = np.full(len(validation), q)
        prior.same_metrics(
            experiment._metrics(validation["y_up"], p, validation["target_nav_date"]),
            old_metrics,
            "pooled 折",
        )
        expected_cases.extend(
            experiment._prediction_rows(
                validation,
                p,
                fold_id=fold_id,
                training_range=original["train"],
                baseline_p_up=original["baseline_p_up"],
            )
        )
        by_fund = {}
        for fund in FUNDS:
            group = recent.loc[recent["fund_code"] == fund].copy()
            require(
                len(group) == WINDOW
                and set(group["target_nav_date"]) == set(pd.to_datetime(dates)),
                "每基金必须完整 120 日期",
            )
            by_fund[fund] = group
        windows.append({"fold_id": fold_id, "target_dates": date_strings, "by_fund": by_fund})
        frames.append(validation)
        ps.append(p)
    require(len(expected_cases) == len(saved["oof_predictions"]) == 2316, "pooled 案例数量不一致")
    for actual, expected in zip(saved["oof_predictions"], expected_cases, strict=True):
        require(
            all(actual[k] == expected[k] for k in prior.CASE_FIELDS), "pooled OOF 身份或标签漂移"
        )
        require(
            math.isclose(actual["p_up"], expected["p_up"], rel_tol=0, abs_tol=1e-12),
            "pooled OOF 概率漂移",
        )
    combined = pd.concat(frames)
    require(combined["target_nav_date"].nunique() == 579, "验证目标日期数漂移")
    score = experiment._metrics(combined["y_up"], np.concatenate(ps), combined["target_nav_date"])
    prior.same_metrics(score, saved["validation_metrics"], "pooled 整体")
    require(
        math.isclose(
            score["brier_score"],
            protocol["evaluation"]["pooled_recent120_brier"],
            rel_tol=0,
            abs_tol=1e-12,
        ),
        "协议 pooled Brier 不一致",
    )
    return windows


def evaluate_fund_prior(
    folds: list, previous: dict, pooled: dict, protocol: dict, provenance: dict
) -> dict:
    """先全量检查后拟合十二个小先验；不调用旧驱动的拟合函数或生产实验入口。"""
    windows = prepare_windows(folds, previous, pooled, protocol)
    cases, fold_metrics, fitted_windows, frames, probabilities, half_folds = [], [], [], [], [], []
    for window, (_, validation), original in zip(
        windows, folds, previous["validation_folds"], strict=True
    ):
        fund_records, by_fund_probability = [], {}
        for fund, train in window["by_fund"].items():
            weights = 1 / train.groupby("target_nav_date")["y_up"].transform("size").to_numpy()
            classifier = DummyClassifier(strategy="prior")
            classifier.fit(np.zeros((len(train), 1)), train["y_up"], sample_weight=weights)
            q = float(prior.up_probability(classifier, np.zeros((1, 1)))[0])
            require(
                math.isclose(q, float(train["y_up"].mean()), rel_tol=0, abs_tol=1e-12),
                "逐基金 Dummy 先验不一致",
            )
            by_fund_probability[fund] = q
            fund_records.append(
                {
                    "fund_code": fund,
                    "training_range": experiment._range(train),
                    "n_target_dates": WINDOW,
                    "classes": classifier.classes_.tolist(),
                    "p_up": q,
                    "training_weight_sum": float(weights.sum()),
                }
            )
        p = validation["fund_code"].map(by_fund_probability).to_numpy(dtype=float)
        require(np.isfinite(p).all(), "验证基金缺少概率")
        cases.extend(
            experiment._prediction_rows(
                validation,
                p,
                fold_id=window["fold_id"],
                training_range=original["train"],
                baseline_p_up=original["baseline_p_up"],
            )
        )
        fitted_windows.append(
            {
                "fold_id": window["fold_id"],
                "target_dates": window["target_dates"],
                "target_dates_sha256": sha256(prior.json_bytes(window["target_dates"])).hexdigest(),
                "within_fold_updates": False,
                "fund_priors": fund_records,
            }
        )
        fold_metrics.append(
            experiment._metrics(validation["y_up"], p, validation["target_nav_date"])
        )
        half_folds.append(
            experiment._metrics(
                validation["y_up"], np.full(len(validation), 0.5), validation["target_nav_date"]
            )
        )
        frames.append(validation)
        probabilities.append(p)
    combined, all_p = pd.concat(frames), np.concatenate(probabilities)
    overall = experiment._metrics(combined["y_up"], all_p, combined["target_nav_date"])
    half = experiment._metrics(
        combined["y_up"], np.full(len(combined), 0.5), combined["target_nav_date"]
    )
    pool = pooled["candidates"][0]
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
            k: provenance[k + "_sha256"] for k in ("source_result", "pooled_result", "nav")
        },
        "provenance": provenance,
        "protocol": deepcopy(protocol),
        "versions": {
            name: version(name) for name in ("scikit-learn", "pandas", "numpy", "filelock")
        },
        "source_experiment_id": previous["experiment_id"],
        "point_in_time_status": previous.get(
            "point_in_time_status", "historical_assumptions_unverified"
        ),
        "usage_restriction": protocol["evaluation"]["usage_restriction"],
        "source_context": {
            k: previous[k]
            for k in ("point_in_time_status", "usage_restriction", "sentiment_time_mode")
            if k in previous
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
                "name": "fund_recent120_prior",
                "status": "completed",
                "feedback_status": "completed",
                "feature_columns": [],
                "group_by": "fund_code",
                "estimator": "sklearn.dummy.DummyClassifier",
                "estimator_parameters": {"strategy": "prior"},
                "recent_target_dates": WINDOW,
                "fund_training_folds": fitted_windows,
                "folds": fold_metrics,
                "oof_predictions": cases,
                "validation_metrics": overall,
                "validation_brier_score": overall["brier_score"],
                "per_fund_validation_metrics": {
                    fund: experiment._metrics(
                        combined.loc[combined["fund_code"] == fund, "y_up"],
                        all_p[(combined["fund_code"] == fund).to_numpy()],
                        combined.loc[combined["fund_code"] == fund, "target_nav_date"],
                    )
                    for fund in FUNDS
                },
            }
        ],
        "references": {
            "pooled_recent120_prior": {
                "overall": deepcopy(pool["validation_metrics"]),
                "folds": deepcopy(pool["folds"]),
            },
            "original_expanding_train_up_frequency": {
                "overall": deepcopy(previous["validation_baseline_metrics"]),
                "folds": [deepcopy(x["baseline"]) for x in previous["validation_folds"]],
            },
            "constant_half": {"overall": half, "folds": half_folds},
        },
        "comparison": {
            "brier_minus_pooled_recent120": overall["brier_score"]
            - pool["validation_metrics"]["brier_score"],
            "brier_minus_original_frequency": overall["brier_score"]
            - previous["validation_baseline_brier_score"],
            "brier_minus_constant_half": overall["brier_score"] - half["brier_score"],
            "supports_specific_fund_separation_on_development": overall["brier_score"]
            < pool["validation_metrics"]["brier_score"],
            "independent_evidence": False,
            "auto_adoption": False,
            "interpretation": "逐基金先验仅检验本窗口的分组差异；样本方差、零收益比例或资产组成均可能影响结果，不构成舆情价值或前向有效性证据。",
        },
    }
    checked = feedback.summarize_development_cases(result)
    require(checked["status"] == "completed" and not checked["partial"], "新反馈不完整")
    return json.loads(prior.json_bytes(result))


def main(project: Path | None = None) -> None:
    """文件锁内完成不可重复的研究；无冻结或任何失败均保留失败记录。"""
    project = project or Path(__file__).resolve().parents[2]
    run = project / RUN_REL
    output, failure = run / "fund-prior-development.json", run / "fund-prior-failure.json"
    with FileLock(str(run / "fund-prior-run.lock"), timeout=0):
        require(not output.exists() and not failure.exists(), "研究结果或失败已存在，拒绝重跑")
        stage, provenance = "freeze_and_inputs", None
        try:
            protocol, previous, pooled, nav, provenance = load_frozen_inputs(project)
            stage = "reconstruct_all_folds"
            folds = prior.reconstruct_folds(nav, previous, protocol)
            stage = "verify_windows_and_fit_fund_priors"
            result = evaluate_fund_prior(folds, previous, pooled, protocol, provenance)
            stage = "persist_result"
            prior.write_exclusive(output, result)
        except Exception as error:
            prior.write_exclusive(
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
