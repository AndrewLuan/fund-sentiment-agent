"""固定人工态度分类研究入口：核对来源、代码及折行号后仅运行一次。

load_samples 读取新目录的 freeze 与 preflight，用原 checked_bytes 核对每个文件，
再检查固定 train.csv 和分折身份。main 复用 FileLock、write_exclusive 与既有硬时限，
调用 attitude.evaluate_development；失败保留已完成候选，不重试、不导出模型。
main 可接收显式 data_dir/loader/evaluator，使官方测试入口复用相同独占写入、时限
与失败留存；默认参数仍执行原开发研究，运行目录不得复用已存在的拟合记录。
max_seconds 可为短窗口研究设置更短的计算硬时限；默认1200秒不变，非法预算在
读取输入或保存开始记录前拒绝。预算及实际耗时分别留存，不自动重试超时研究。
task_name 可为新的分类适配器声明任务名，确保计算入口抛错前的失败记录也不会
误标成原发布者态度任务；缺省保持原名，不改变现有来源或训练行为。
无下载或 LLM；默认分类语料没有日期，非时间验证。显式注入的档案研究加载器与
评价器也可复用运行外壳，输入时间和评分目标由调用方核验；不产生正式预测或结算。
"""

import json
import math
import time
import tomllib
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pandas as pd
import run_recent_prior_research as prior
import run_text_baseline_research as shared
from filelock import FileLock

from fund_research import attitude

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/research/attitude-classification"
SOURCE = Path("data/research/investor-dataset-discovery/guba-title/train.csv")


def load_samples():
    freeze = prior.strict_json((DATA / "run-freeze.json").read_bytes())
    snapshots = {
        name: prior.checked_bytes(ROOT / name, digest) for name, digest in freeze["files"].items()
    }
    for required in [
        SOURCE,
        Path("src/fund_research/attitude.py"),
        Path("config/attitude-research-protocol.toml"),
        (DATA / "preflight.json").relative_to(ROOT),
    ]:
        prior.require(str(required) in freeze["files"], "缺少分类输入冻结绑定")
    preflight = prior.strict_json((DATA / "preflight.json").read_bytes())
    protocol = tomllib.loads(snapshots["config/attitude-research-protocol.toml"].decode())
    prior.require(
        protocol["source"]["path"] == str(SOURCE)
        and sha256(snapshots[str(SOURCE)]).hexdigest() == protocol["source"]["sha256"],
        "语料与协议来源不一致",
    )
    prior.require(
        preflight["text_parameters"] == json.loads(json.dumps(attitude.TEXT_PARAMETERS))
        and preflight["classifier_parameters"] == attitude.CLASSIFIER_PARAMETERS,
        "分类参数改变",
    )
    samples = pd.read_csv(BytesIO(snapshots[str(SOURCE)]), keep_default_na=False)
    prior.require(
        list(samples.columns) == ["title", "label"] and len(samples) == 8516, "语料范围改变"
    )
    samples = attitude.validate_samples(samples)
    folds = [
        {"train_rows": t.tolist(), "validation_rows": v.tolist()}
        for t, v in attitude.make_folds(samples)
    ]
    prior.require(folds == preflight["folds"], "分类折身份改变")
    return samples, freeze


def main(
    *,
    data_dir=None,
    loader=None,
    evaluator=None,
    task_name="publisher_attitude_label_classification",
    max_seconds=1200,
):
    prior.require(
        not isinstance(max_seconds, bool)
        and isinstance(max_seconds, (int, float))
        and math.isfinite(max_seconds)
        and max_seconds > 0,
        "计算预算必须为有限正数秒数",
    )
    data = DATA if data_dir is None else Path(data_dir)
    load = load_samples if loader is None else loader
    evaluate = attitude.evaluate_development if evaluator is None else evaluator
    with FileLock(str(data / "fit.lock"), timeout=0):
        prior.require(
            not any(
                (data / name).exists()
                for name in ["fit-started.json", "fit-result.json", "fit-failure.json"]
            ),
            "已有分类拟合记录，拒绝重跑",
        )
        samples, freeze = load()
        prior.write_exclusive(
            data / "fit-started.json",
            {"at": datetime.now(timezone.utc).isoformat(), "method_id": freeze["method_id"]},
        )
        result = {
            "task": task_name,
            "method_id": freeze["method_id"],
            "max_seconds": max_seconds,
        }
        started = time.monotonic()
        try:
            with shared.collection.hard_deadline(started + max_seconds):
                result.update(evaluate(samples))
            prior.require(result["status"] == "completed", "情绪分类候选未全部完成")
            result["elapsed_seconds"] = time.monotonic() - started
            prior.write_exclusive(data / "fit-result.json", result)
        except Exception as error:
            result.update(
                status="failed", error=str(error), elapsed_seconds=time.monotonic() - started
            )
            prior.write_exclusive(data / "fit-failure.json", result)
            raise
    return result


if __name__ == "__main__":
    print(json.dumps({c["name"]: c["metrics"] for c in main()["candidates"]}, ensure_ascii=False))
