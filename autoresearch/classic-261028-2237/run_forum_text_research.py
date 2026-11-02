"""固定论坛文本对照的薄研究入口，复用现有文本训练与完整结果汇总。

build_samples 从已准备的 daily.jsonl 和固定净值重建同日四基金样本；只用显式
开发日期和已有 build_features，不补空舆情日。load_contract 验证协议、源准备
结果、代码和模型样本/日期折哈希，检查真实来源判断仍为 unverified。
分折数和最少训练日期从冻结协议读取，计划与既有评估入口使用同一参数。
main 复用 filelock、hard_deadline、evaluate 与独占结果写入，保存失败及部分 OOF。
调用前需在独立数据目录保存 run-freeze.json；本入口不下载、不自行冻结、筛选
候选或改变模型参数。原归档由 forum_archive 完整审计后准备，原文不进入 Git。
没有网络、LLM、正式预测或模型导出，既有历史资料只形成 development_reuse 结果。
protocol_path 可显式指定新的冻结协议，默认保留原文本协议；新目录和新协议须一起
传入，协议路径也必须在冻结清单中，避免为新的候选范围复制整个训练入口。
main 的 contract_loader 可显式注入另一来源的冻结核验器；默认仍用V2EX核验。
共享锁、独占输出、失败保留和评价器不变，调用者不能省略其来源身份核验。
"""

import json
import time
import tomllib
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import pandas as pd
import run_text_baseline_research as shared
from filelock import FileLock

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/research/v2ex-text"
PROTOCOL = "config/v2ex-text-research-protocol.toml"


def build_samples(data: Path, protocol: dict) -> pd.DataFrame:
    """精确内连接，不按后续收益、词频或样本表现改变日期集合。"""
    cohort = protocol["cohort"]
    raw = (ROOT / cohort["nav"]).read_bytes()
    shared.require(sha256(raw).hexdigest() == cohort["nav_sha256"], "净值身份改变")
    nav = pd.read_csv(ROOT / cohort["nav"], dtype={"fund_code": str})
    dates = shared.experiment._date_column(nav.nav_date, "nav_date")
    shared.require(dates.lt(cohort["reserved_from"]).all(), "含保留年份净值")
    nav = nav.loc[dates.le(cohort["last_target_date"]) & nav.fund_code.isin(cohort["fund_codes"])]
    prices = shared.experiment.build_features(nav)
    prices = prices.loc[
        prices.base_nav_date.between(cohort["first_base_date"], cohort["last_base_date"])
    ]
    daily = pd.read_json(data / "daily.jsonl", lines=True, convert_dates=False)
    daily["base_nav_date"] = pd.to_datetime(daily.base_nav_date)
    availability = pd.to_datetime(daily.assumed_available_at, utc=True)
    cutoff = (daily.base_nav_date + pd.Timedelta(hours=23)).dt.tz_localize("Asia/Shanghai")
    shared.require(availability.le(cutoff).all(), "日频文本晚于截止")
    joined = prices.merge(daily, on="base_nav_date", how="inner", validate="many_to_one")
    complete = (
        joined.groupby("base_nav_date").fund_code.transform("nunique").eq(len(cohort["fund_codes"]))
    )
    return shared.prototype.validate_samples(joined.loc[complete])


def load_contract(data: Path = DATA, *, protocol_path: str = PROTOCOL):
    contract = json.loads((data / "run-freeze.json").read_text())
    required = {
        protocol_path,
        str(Path(__file__).resolve().relative_to(ROOT)),
        "src/fund_research/forum_archive.py",
        "src/fund_research/experiment.py",
        "src/fund_research/feedback.py",
        "src/fund_research/models.py",
        "autoresearch/classic-261028-2237/text_baseline.py",
        "autoresearch/classic-261028-2237/run_text_baseline_research.py",
        "autoresearch/classic-261028-2237/run_recent_prior_research.py",
        "autoresearch/classic-261028-2237/zenodo-collection-plan/driver.py",
        "data/research/v2ex-topic-archive/assessment.json",
        *(
            str((data / p).relative_to(ROOT))
            for p in (
                "daily.jsonl",
                "events.jsonl",
                "preparation-result.json",
                "preparation-freeze.json",
            )
        ),
    }
    shared.require(required <= contract["frozen_sha256"].keys(), "冻结缺少关键来源或代码")
    for name, expected in contract["frozen_sha256"].items():
        shared.require(
            sha256((ROOT / name).read_bytes()).hexdigest() == expected, f"冻结输入改变: {name}"
        )
    protocol = tomllib.loads((ROOT / protocol_path).read_text())
    # 既有汇总器的保留边界字段别名；值取新协议，未沿用旧新闻实验的日期。
    protocol["cohort"]["existing_reserved_first_base_date"] = protocol["cohort"]["reserved_from"]
    shared.require(protocol == contract["protocol"], "协议与冻结不一致")
    source = json.loads((ROOT / "data/research/v2ex-topic-archive/assessment.json").read_text())
    shared.require(source["temporal_integrity"]["status"] == "unverified", "来源判断不允许研究")
    prepared = json.loads((data / "preparation-result.json").read_text())
    shared.require(
        prepared["status"] == "prepared_no_fit" and prepared["audit"]["complete_stream"] is True,
        "来源准备不完整",
    )
    shared.require(
        prepared["audit"]["source_sha256"] == protocol["source"]["sha256"], "准备来源身份不符"
    )
    for name, expected in prepared["outputs"].items():
        shared.require(sha256((data / name).read_bytes()).hexdigest() == expected, "准备产物改变")
    samples = build_samples(data, protocol)
    shared.require(
        shared.experiment._frame_hash(samples) == contract["model_samples_sha256"], "模型样本改变"
    )
    folds = shared.prototype.make_folds(
        samples,
        n_splits=protocol["evaluation"]["n_splits"],
        min_train_dates=protocol["evaluation"]["min_train_dates"],
    )
    for (train, val), expected in zip(folds, contract["preflight"]["folds"], strict=True):
        for key, frame in (("train", train), ("validation", val)):
            shared.require(
                shared.experiment._frame_hash(frame) == expected[key + "_sha256"], "日期折改变"
            )
    return samples, contract


def main(data: Path = DATA, *, protocol_path: str = PROTOCOL, contract_loader=None):
    result = {}
    with FileLock(str(data / "run.lock"), timeout=0):
        shared.require(
            not any((data / p).exists() for p in ("started.json", "result.json", "failure.json")),
            "已有运行记录",
        )
        loader = load_contract if contract_loader is None else contract_loader
        samples, contract = loader(data, protocol_path=protocol_path)
        began = time.monotonic()
        shared.prior.write_exclusive(
            data / "started.json",
            {
                "started_at": datetime.now(timezone.utc).isoformat(),
                "freeze_sha256": sha256((data / "run-freeze.json").read_bytes()).hexdigest(),
            },
        )
        try:
            with shared.collection.hard_deadline(began + 1800):
                shared.evaluate(samples, contract, began + 1800, result_state=result)
                shared.require(result["status"] == "completed", str(result.get("error")))
            result["elapsed_seconds"] = time.monotonic() - began
            shared.prior.write_exclusive(data / "result.json", result)
        except Exception as error:
            shared.prior.write_exclusive(
                data / "failure.json",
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
    result = main()
    print(json.dumps({"status": result["status"], "comparison": result["comparison"]}))
