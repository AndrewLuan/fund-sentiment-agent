"""对已准备的单基金持仓标题做固定档案实验，复用现有训练与评分代码。

load_contract 检查冻结输入、模型样本及逐折价格身份；不下载、重新映射或选样本。
main 用现有 filelock、硬期限和独占 JSON 写入保留开始、完成或失败及部分 OOF。
只消费显式24文件方案；不运行旧来源入口，不调用 LLM，不保存可部署模型。
"""

import json
import time
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import pandas as pd
import run_text_baseline_research as generic
from filelock import FileLock

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
DATA = PROJECT / "data/research/cmin-holdings-subset24"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_contract():
    contract = json.loads((DATA / "run-freeze.json").read_text())
    for name, expected in contract["frozen_sha256"].items():
        generic.require(digest(PROJECT / name) == expected, f"冻结输入改变: {name}")
    frame = generic.prototype.validate_samples(
        pd.DataFrame(json.loads((DATA / "samples.json").read_text()))
    )
    generic.require(set(frame.fund_code) == {"000001"} and len(frame) == 708, "基金或样本数量变化")
    generic.require(frame.target_nav_date.le(pd.Timestamp("2021-03-17")).all(), "目标越过开发边界")
    generic.require(
        generic.experiment._frame_hash(frame) == contract["model_samples_sha256"], "模型样本改变"
    )
    nav = pd.read_csv(PROJECT / contract["protocol"]["cohort"]["nav"], dtype={"fund_code": str})
    dates = generic.experiment._date_column(nav.nav_date, "nav_date")
    generic.require((dates < pd.Timestamp("2026-01-01")).all(), "净值包含保留年份")
    nav = nav.loc[
        nav.fund_code.eq("000001") & dates.le("2021-03-17"), generic.experiment.HISTORY_COLUMNS
    ]
    prices = generic.experiment.build_features(nav)
    prices = prices.loc[prices.base_nav_date.between("2018-04-23", "2021-03-16")].reset_index(
        drop=True
    )
    for column in generic.prototype.REQUIRED:
        if column in prices:
            generic.require(frame[column].equals(prices[column]), f"模型与价格输入不同: {column}")
    preflight = contract["preflight"]
    generic.require(
        generic.experiment._frame_hash(prices) == preflight["samples_sha256"], "价格样本改变"
    )
    folds = generic.prototype.make_folds(frame, n_splits=3, min_train_dates=120)
    for (train, validation), saved in zip(folds, preflight["folds"], strict=True):
        for key, part in (("train", train), ("validation", validation)):
            generic.require(
                generic.experiment._frame_hash(prices.loc[part.index, generic.PRICE_COLUMNS])
                == saved[key + "_sha256"],
                "折身份改变",
            )
    return frame, contract


def main():
    result = {}
    with FileLock(str(DATA / "run.lock"), timeout=0):
        generic.require(
            not any(
                (DATA / name).exists() for name in ("started.json", "result.json", "failure.json")
            ),
            "已有运行记录，拒绝重跑",
        )
        samples, contract = load_contract()
        began = time.monotonic()
        generic.prior.write_exclusive(
            DATA / "started.json",
            {
                "started_at": datetime.now(timezone.utc).isoformat(),
                "freeze_sha256": digest(DATA / "run-freeze.json"),
            },
        )
        try:
            with generic.collection.hard_deadline(began + 1800):
                generic.evaluate(samples, contract, began + 1800, result_state=result)
                generic.require(result["status"] == "completed", str(result.get("error")))
            result["elapsed_seconds"] = time.monotonic() - began
            generic.prior.write_exclusive(DATA / "result.json", result)
        except Exception as error:
            generic.prior.write_exclusive(
                DATA / "failure.json",
                {
                    "status": "failed",
                    "error": str(error),
                    "partial_result": result,
                    "elapsed_seconds": time.monotonic() - began,
                },
            )
            raise
    return result


if __name__ == "__main__":
    completed = main()
    print(
        json.dumps(
            {"status": completed["status"], "comparison": completed["comparison"]},
            ensure_ascii=False,
        )
    )
