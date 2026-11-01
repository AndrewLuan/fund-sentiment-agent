"""固定词典数值对照的薄入口，复用 text_baseline 的全部拟合与评分循环。

load_samples 核对冻结文件、708原样本、词典特征及三折身份；不下载或重算特征。
main 独占写入开始/结果/失败记录，逐候选保存已完成OOF，使用既有硬时限与文件锁。
data_dir 可指向新的冻结运行目录；特征从 preflight 的 features_path 读取，必须在
冻结清单中，默认沿用原目录。估计器由 freeze 与 preflight 一致声明，HGB 直接复用
experiment 的固定参数；不另写树训练、日期切分或评分。不改旧运行目录或历史结果。
仅档案开发，词典历史可用性未证实；不评分留出、不导出模型、不自动晋升。
"""

import json
import time
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import pandas as pd
import run_text_baseline_research as shared
from filelock import FileLock

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/research/lexicon-holdings"
OLD = ROOT / "data/research/cmin-holdings-subset24"
CANDIDATES = {
    "price_only": (),
    "price_plus_volume": ("lex_log_titles", "lex_log_tokens"),
    "price_plus_volume_and_polarity": (
        "lex_log_titles",
        "lex_log_tokens",
        "lex_balance",
        "lex_hit_rate",
    ),
}


def load_samples(*, data_dir: Path | None = None):
    data = (DATA if data_dir is None else Path(data_dir)).resolve()
    freeze = json.loads((data / "run-freeze.json").read_text())
    for name, expected in freeze["files"].items():
        shared.require(
            sha256((ROOT / name).read_bytes()).hexdigest() == expected, f"冻结文件改变: {name}"
        )
    preflight = json.loads((data / "evaluation-preflight.json").read_text())
    estimator = freeze.get("estimator", "logistic")
    shared.prototype._check_estimator(estimator, False)
    shared.require(preflight.get("estimator", "logistic") == estimator, "估计器声明不一致")
    if estimator == "hist_gradient_boosting":
        shared.require(preflight["classifier"] == shared.experiment.TREE_PARAMETERS, "树参数改变")
    feature_path = (
        ROOT / preflight.get("features_path", str((data / "features.json").relative_to(ROOT)))
    ).resolve()
    for required in [feature_path, data / "evaluation-preflight.json", OLD / "samples.json"]:
        shared.require(str(required.relative_to(ROOT)) in freeze["files"], "缺少输入冻结绑定")
    shared.require(
        preflight["candidates"] == {n: list(c) for n, c in CANDIDATES.items()}, "候选改变"
    )
    base = shared.prototype.validate_samples(
        pd.DataFrame(json.loads((OLD / "samples.json").read_text()))
    )
    shared.require(
        shared.experiment._frame_hash(base)
        == "677a8f08c3adeaa4d6760074ad101edbd10ad674a7b725c69e51220d56e28c20",
        "原价格/标签/文本样本改变",
    )
    features = pd.DataFrame(json.loads(feature_path.read_text()))
    features.base_nav_date = pd.to_datetime(features.base_nav_date)
    samples = base.merge(
        features,
        on=["fund_code", "base_nav_date"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    shared.require(samples["_merge"].eq("both").all() and len(samples) == 708, "特征缺失或样本改变")
    columns = CANDIDATES["price_plus_volume_and_polarity"]
    samples = shared.prototype.validate_samples(samples, extra_numeric_columns=columns)
    shared.require(
        shared.experiment._frame_hash(samples) == preflight["model_samples_sha256"], "模型输入改变"
    )
    folds = shared.prototype.make_folds(
        samples, n_splits=3, min_train_dates=120, extra_numeric_columns=columns
    )
    for (train, val), expected in zip(folds, preflight["folds"], strict=True):
        for key, part in [("train", train), ("validation", val)]:
            shared.require(
                shared.experiment._frame_hash(part) == expected[key + "_sha256"], "折身份改变"
            )
    return samples, freeze


def main(*, data_dir: Path | None = None):
    data = (DATA if data_dir is None else Path(data_dir)).resolve()
    result = {
        "status": "running",
        "evaluation_mode": "development_only",
        "evaluation_status": "development_reuse",
        "usage_restriction": "retrospective_lexicon_archive_only",
        "independent_test": False,
        "auto_adoption": False,
        "heldout_scored": False,
        "candidates": [],
    }
    with FileLock(str(data / "fit.lock"), timeout=0):
        shared.require(
            not any(
                (data / n).exists()
                for n in ["fit-started.json", "fit-result.json", "fit-failure.json"]
            ),
            "已有拟合记录，拒绝重跑",
        )
        samples, freeze = load_samples(data_dir=data)
        started = time.monotonic()
        result["method_id"] = freeze["method_id"]
        result["estimator"] = freeze.get("estimator", "logistic")
        shared.prior.write_exclusive(
            data / "fit-started.json",
            {
                "at": datetime.now(timezone.utc).isoformat(),
                "freeze_sha256": sha256((data / "run-freeze.json").read_bytes()).hexdigest(),
            },
        )
        try:
            with shared.collection.hard_deadline(started + 1200):
                for name, columns in CANDIDATES.items():
                    output = shared.prototype.evaluate_development(
                        samples,
                        n_splits=3,
                        min_train_dates=120,
                        include_text=False,
                        extra_numeric_columns=columns,
                        estimator=result["estimator"],
                    )
                    output["name"] = name
                    result["candidates"].append(output)
                    shared.require(
                        output["status"] == "completed", f"{name}失败: {output['error']}"
                    )
                keys = [
                    "fund_code",
                    "base_nav_date",
                    "target_nav_date",
                    "y_up",
                    "target_return",
                    "fold_id",
                ]
                identities = [
                    [[r[k] for k in keys] for r in c["oof_predictions"]]
                    for c in result["candidates"]
                ]
                shared.require(
                    len(identities[0]) == 531 and all(x == identities[0] for x in identities),
                    "案例身份改变",
                )
            result.update(status="completed", elapsed_seconds=time.monotonic() - started)
            shared.prior.write_exclusive(data / "fit-result.json", result)
        except Exception as error:
            result.update(
                status="failed", error=str(error), elapsed_seconds=time.monotonic() - started
            )
            shared.prior.write_exclusive(data / "fit-failure.json", result)
            raise
    return result


if __name__ == "__main__":
    result = main()
    print(
        json.dumps(
            {c["name"]: c["validation_metrics"] for c in result["candidates"]}, ensure_ascii=False
        )
    )
