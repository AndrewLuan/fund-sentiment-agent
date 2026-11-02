"""短窗口舆情方向演练：复用现有价格模型、评分函数与一次性研究运行器。

load_samples 先核对冻结文件和当前 Codex 已封存的资料判断，再读取历史净值，
按固定日期构造训练与评估数据。训练标签严格早于窗口首日，不以缺失舆情填零。
evaluate 使用同一价格模型概率，加减预先固定的0.1倍日均方向；概率裁剪使用numpy。
仅在共同日期比较，另报完整窗口价格成绩与舆情覆盖。引用报道和推广内容不代表
独立投资者恐慌。当前下载的旧文和非盲标注只用于开发演练，不导出或晋升模型。
输入为本批冻结JSON、证据和NAV；输出沿用运行器的独占结果、硬时限和失败记录。
不联网、不调用LLM、不改写旧预测；历史当时能否取得同版资料仍未核验。
"""

import json
import warnings
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import run_attitude_research as runner
import run_recent_prior_research as prior
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from fund_research import experiment

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/research/small-window-sentiment"


def load_samples():
    freeze = prior.strict_json((DATA / "run-freeze.json").read_bytes())
    files = {
        name: prior.checked_bytes(ROOT / name, digest) for name, digest in freeze["files"].items()
    }
    protocol_path = str((DATA / "protocol.json").relative_to(ROOT))
    labels_path = str((DATA / "labels.json").relative_to(ROOT))
    required = {
        protocol_path,
        labels_path,
        str(Path(__file__).resolve().relative_to(ROOT)),
        "src/fund_research/experiment.py",
        "autoresearch/classic-261028-2237/run_attitude_research.py",
        "autoresearch/classic-261028-2237/run_recent_prior_research.py",
        "autoresearch/classic-261028-2237/run_text_baseline_research.py",
        "autoresearch/classic-261028-2237/zenodo-collection-plan/driver.py",
    }
    prior.require(required <= files.keys(), "缺少来源或代码冻结")
    protocol = json.loads(files[protocol_path])
    review = json.loads(files[labels_path])
    prior.require(review["selection_closed"] is True, "语义判断尚未封存")
    prior.require(protocol["fund_code"] == "161725", "固定研究基金改变")
    prior.require(protocol["max_compute_seconds"] == 120, "计算预算改变")
    prior.require(freeze["files"][protocol["nav_path"]] == protocol["nav_sha256"], "NAV绑定改变")
    labels = [item for item in review["labels"] if item["label"] is not None]
    evidence_prefix = str(DATA.relative_to(ROOT)) + "/evidence-"
    evidence = {
        item["evidence_id"]: item
        for name, raw in files.items()
        if name.startswith(evidence_prefix) and name.endswith(".json")
        for item in [json.loads(raw)]
    }
    prior.require(len({item["evidence_id"] for item in labels}) == len(labels), "同一标注重复")
    for item in labels:
        prior.require(type(item["label"]) is int and item["label"] in {-1, 0, 1}, "方向非法")
        prior.require(item["base_date"] in protocol["base_dates"], "标注日期不在固定窗口")
        source = evidence[item["evidence_id"]]
        prior.require(
            sha256(source["content"].encode()).hexdigest() == item["content_sha256"]
            and item["support"] in source["content"]
            and item["source_time"] in [x["text"] for x in source["provenance"]["source_times"]],
            "标注的原文、支持片段或日期不符",
        )
        source_time = pd.Timestamp(item["source_time"])
        prior.require(
            source_time.tzinfo is None
            and source_time.strftime("%Y-%m-%d") == item["base_date"]
            and source_time <= pd.Timestamp(item["base_date"] + " 23:00:00"),
            "源声明时间晚于截止或日期不符",
        )
    means = (
        pd.DataFrame(labels).groupby("base_date")["label"].mean()
        if labels
        else pd.Series(dtype=float)
    )
    history = pd.read_csv(BytesIO(files[protocol["nav_path"]]), dtype={"fund_code": str})
    history = history.loc[
        history.fund_code.eq(protocol["fund_code"])
        & history.nav_date.le(protocol["nav_last_date_allowed"])
    ].copy()
    samples = experiment.build_features(history)
    dates = pd.to_datetime(protocol["base_dates"])
    train = samples.loc[samples.target_nav_date.lt(dates.min())].copy()
    test = samples.loc[samples.base_nav_date.isin(dates)].copy()
    prior.require(test.base_nav_date.tolist() == dates.tolist(), "固定五日NAV缺失或乱序")
    prior.require(train.y_up.nunique() == 2, "训练缺少标签类别")
    prior.require(train.target_nav_date.max() < test.base_nav_date.min(), "训练跨界")
    test["mean_label"] = test.base_nav_date.dt.strftime("%Y-%m-%d").map(means)
    return (train, test, protocol, review), freeze


def evaluate(inputs):
    train, test, protocol, review = inputs
    model = experiment._pipeline()
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(train[experiment.PRICE_FEATURES], train.y_up)
        test = test.copy()
        test["price_only"] = model.predict_proba(test[experiment.PRICE_FEATURES])[:, 1]
    test["training_up_frequency"] = float(train.y_up.mean())
    test["constant_half"] = 0.5
    common = test.loc[test.mean_label.notna()].copy()
    common["price_plus_directional"] = np.clip(common.price_only + 0.1 * common.mean_label, 0, 1)
    common["price_plus_contrarian"] = np.clip(common.price_only - 0.1 * common.mean_label, 0, 1)
    metrics = (
        {
            name: experiment._metrics(common.y_up, common[name].to_numpy(), common.target_nav_date)
            for name in [
                "price_only",
                "price_plus_directional",
                "price_plus_contrarian",
                "training_up_frequency",
                "constant_half",
            ]
        }
        if len(common)
        else {}
    )
    columns = ["base_nav_date", "target_nav_date"]
    for frame in [test, common]:
        for name in columns:
            frame[name] = frame[name].dt.strftime("%Y-%m-%d")
    return {
        "status": "completed",
        "evaluation_status": "development_reuse",
        "point_in_time_status": "historical_archive_assumption",
        "blindness": review["blindness"],
        "source_scope": review["source_scope"],
        "fund_code": protocol["fund_code"],
        "training_rows": len(train),
        "training_first_base": str(train.base_nav_date.min().date()),
        "training_last_target": str(train.target_nav_date.max().date()),
        "window_dates": len(test),
        "common_dates": len(common),
        "sentiment_coverage": len(common) / len(test),
        "common_metrics": metrics,
        "price_only_full_window": experiment._metrics(
            test.y_up, test.price_only.to_numpy(), test.target_nav_date
        ),
        "development_predictions": json.loads(common.to_json(orient="records")),
        "full_window_price_predictions": json.loads(test.to_json(orient="records")),
        "decision": "No promotion: tiny retrospective window, incomplete coverage, uncalibrated probability step and non-blind source reading.",
        "model_exported": False,
    }


if __name__ == "__main__":
    runner.main(
        data_dir=DATA,
        loader=load_samples,
        evaluator=evaluate,
        task_name="short_window_sentiment_direction_probe",
        max_seconds=120,
    )
