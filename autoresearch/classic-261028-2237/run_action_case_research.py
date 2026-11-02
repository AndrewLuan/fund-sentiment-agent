"""将单条已封存的基金买卖自述接入现有价格对照，支持显式基金与目标日期。

ActionCase 用 Pydantic 保存人工动作判断、原文哈希和日期；prepare_case 核对证据
关联及来源时间，复用 experiment.build_features，仅用基准日前已完成标签训练。
_source_timestamp 复用标准库解析明确到分钟或秒的本地日期，不补缺失时刻。
首发须同日且一致，所有明确修改须在首发至截止之间；未知角色不能作首发。
动作方向不是情绪或恐慌标签，字符串支持检查也不认证作者成交或历史可用性。
load_samples 复用原哈希读取器；evaluate 复用原价格模型、固定概率修正及评分器。
既有独占运行器负责预算和失败留存；本入口不联网、不调用LLM、不导出模型。
旧白酒窗口源码及其冻结不变。仅支持2026年前档案开发，截止固定为23:00的研究假设。
"""

import json
from datetime import date, datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Literal
from uuid import UUID

import pandas as pd
import run_recent_prior_research as prior
import run_small_window_sentiment as probe

from fund_research import experiment
from fund_research.models import Evidence, FundCode, Nonempty, Record

ROOT = Path(__file__).resolve().parents[2]


class ActionCase(Record):
    fund_code: FundCode
    base_date: date
    target_date: date
    evidence_id: UUID
    content_sha256: Nonempty
    source_time: Nonempty
    support: Nonempty
    action: Literal["buy", "sell"]


def _source_timestamp(text: str) -> pd.Timestamp:
    """仅解析研究协议支持的无时区绝对时刻，不推断相对时间或午夜。"""
    for separator in (" ", "T"):
        for clock in ("%H:%M:%S", "%H:%M"):
            try:
                return pd.Timestamp(datetime.strptime(text, "%Y-%m-%d" + separator + clock))
            except ValueError:
                continue
    raise ValueError("来源时间不完整或格式不支持，无法核对截止")


def prepare_case(history: pd.DataFrame, evidence: dict, case: dict):
    """校验单例后返回原评分器需要的训练、目标帧；不拟合或推断文本含义。"""
    case = ActionCase.model_validate(case)
    evidence = Evidence.model_validate(evidence)
    prior.require(case.base_date < case.target_date < date(2026, 1, 1), "目标日期范围非法")
    prior.require(
        str(case.evidence_id) == evidence.evidence_id
        and case.fund_code in evidence.related_funds
        and sha256(evidence.content.encode()).hexdigest() == case.content_sha256
        and case.support in evidence.content,
        "证据、基金或原文绑定不符",
    )
    prior.require(
        evidence.provenance is not None
        and evidence.provenance.content_scope == "excerpt"
        and evidence.source_kind != "search_snippet",
        "缺少已读原文或原始时间绑定",
    )
    publication_times = [
        x.text for x in evidence.provenance.source_times if x.role == "publication"
    ]
    prior.require(case.source_time in publication_times, "缺少明确首发时间绑定")
    source_time = _source_timestamp(case.source_time)
    cutoff = pd.Timestamp(str(case.base_date) + " 23:00:00")
    prior.require(
        source_time.date() == case.base_date and source_time <= cutoff,
        "来源日期不符或晚于截止",
    )
    for text in publication_times:
        prior.require(_source_timestamp(text) == source_time, "首发时间存在冲突")
    for item in evidence.provenance.source_times:
        if item.role == "modification":
            prior.require(
                source_time <= _source_timestamp(item.text) <= cutoff,
                "修改时间早于首发或晚于截止",
            )
    selected = history.loc[
        history.fund_code.eq(case.fund_code)
        & pd.to_datetime(history.nav_date).le(pd.Timestamp(case.target_date))
    ].copy()
    samples = experiment.build_features(selected)
    train = samples.loc[samples.target_nav_date.lt(pd.Timestamp(case.base_date))].copy()
    test = samples.loc[samples.base_nav_date.eq(pd.Timestamp(case.base_date))].copy()
    prior.require(
        len(test) == 1 and test.target_nav_date.iloc[0] == pd.Timestamp(case.target_date),
        "目标不是该基金下一条净值或缺少基准日",
    )
    prior.require(train.y_up.nunique() == 2, "训练标签不足两类")
    test["mean_label"] = -1 if case.action == "sell" else 1
    return train, test


def load_samples(data_dir):
    data = Path(data_dir).resolve()
    freeze = prior.strict_json((data / "run-freeze.json").read_bytes())
    files = {name: prior.checked_bytes(ROOT / name, h) for name, h in freeze["files"].items()}
    protocol_path = str((data / "protocol.json").relative_to(ROOT))
    case_path = str((data / "case.json").relative_to(ROOT))
    required = {
        protocol_path,
        case_path,
        str(Path(__file__).resolve().relative_to(ROOT)),
        "src/fund_research/experiment.py",
        "src/fund_research/models.py",
        "autoresearch/classic-261028-2237/run_small_window_sentiment.py",
        "autoresearch/classic-261028-2237/run_attitude_research.py",
        "autoresearch/classic-261028-2237/run_recent_prior_research.py",
        "autoresearch/classic-261028-2237/run_text_baseline_research.py",
        "autoresearch/classic-261028-2237/zenodo-collection-plan/driver.py",
    }
    prior.require(required <= files.keys(), "缺少来源或代码冻结")
    protocol, case = json.loads(files[protocol_path]), json.loads(files[case_path])
    prior.require(
        protocol["selection_closed"] is True
        and protocol["max_compute_seconds"] == 120
        and protocol["probability_step"] == 0.1
        and protocol["signal_kind"] == "self_reported_action",
        "协议未封存或候选参数改变",
    )
    prior.require({protocol["nav_path"], protocol["evidence_path"]} <= files.keys(), "缺少数据冻结")
    evidence = json.loads(files[protocol["evidence_path"]])
    history = pd.read_csv(BytesIO(files[protocol["nav_path"]]), dtype={"fund_code": str})
    train, test = prepare_case(history, evidence, case)
    return (train, test, {**protocol, "fund_code": case["fund_code"]}, protocol), freeze


def evaluate(inputs):
    """原样复用训练及评分，补充动作口径，避免把动作方向误称为情绪判断。"""
    result = probe.evaluate(inputs)
    result["signal_kind"] = "self_reported_action"
    result["decision"] = (
        "No promotion: one retrospectively selected self-reported action, not a sentiment or "
        "panic label; uncalibrated probability step and nonblind archive assumptions."
    )
    return result
