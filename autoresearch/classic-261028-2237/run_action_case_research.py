"""将单条已封存的买卖自述接入现有价格对照，区分基金交易与行业股票代理。

ActionCase 用 Pydantic 保存人工动作判断、原文哈希和日期；validate_case_evidence 核对证据
关联及来源时间；prepare_case复用experiment.build_features，用基准日前已完成标签训练。
ActionCase.context 交接动作对象、基金关联依据和时间口径，行业代理必须显式填写；
指数代理使用tracked_index_proxy，关联依据说明实际ETF与研究基金的共同指数。
cutoff_date显式保存观察截止所属日，默认采用基准日；周末等间隔要求基准日≤
截止日<目标日，历史净值仍须为相邻两条，训练目标严格早于基准日。
它不认证证券当前持仓或成交。原基金案例仍默认fund_product及严格首发口径。
_source_timestamp 复用标准库解析明确到分钟或秒的本地日期，不补缺失时刻。
默认首发须同日且一致，所有明确修改须在源时刻至截止之间；未知角色不能作首发。
仅显式displayed_time_archive_assumption可采用unspecified的显示时间，仍保持其
未知角色；协议与案例须同选该口径，结果披露假设，不将unknown或修改时间当首发。
动作方向不是情绪或恐慌标签，字符串支持检查也不认证作者成交或历史可用性。
load_samples 复用原哈希读取器；evaluate 复用原价格模型、固定概率修正及评分器。
load_samples首先检查冻结清单的非空字符串method_id，再读取绑定的数据字节；
标识用于共享运行器的开始及结果记录，账本登记状态由研究记录另行说明。
协议的blindness及source_scope说明在解析行情前检查，供原评价器构建结果使用。
load_inputs集中读取冻结字节并校验证据；preflight输出身份、哈希和已检查范围，
预检阶段止于字节及元数据检查。load_samples随后解析净值并检查相邻日期及训练标签。
main用argparse提供preflight/run命令；run直接复用既有独占运行器的预算和失败留存。
旧白酒窗口源码及其冻结不变。仅支持2026年前档案开发，截止固定为23:00的研究假设。
"""

import argparse
import json
from datetime import date, datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Literal, Self
from uuid import UUID

import pandas as pd
import run_recent_prior_research as prior
import run_small_window_sentiment as probe
from pydantic import Field, model_validator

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
    action_scope: Literal["fund_product", "sector_stock_proxy", "tracked_index_proxy"] = (
        "fund_product"
    )
    cutoff_date: date | None = None
    action_target: Nonempty | None = None
    relation_basis: list[Nonempty] = Field(default_factory=list)
    timestamp_policy: Literal["publication_required", "displayed_time_archive_assumption"] = (
        "publication_required"
    )

    @model_validator(mode="after")
    def declared_proxy(self) -> Self:
        if self.action_target is not None and not self.action_target.strip():
            raise ValueError("动作对象不能仅为空白")
        if any(not item.strip() for item in self.relation_basis):
            raise ValueError("关联依据不能仅为空白")
        if self.action_scope != "fund_product" and (
            self.action_target is None or not self.relation_basis
        ):
            raise ValueError("动作代理须声明实际动作对象及基金关联依据")
        return self

    def context(self) -> dict:
        """返回报告需要的范围及时间口径，不更改证据中的原始时间角色。"""
        return self.model_dump(
            mode="json",
            include={
                "action",
                "action_scope",
                "action_target",
                "relation_basis",
                "timestamp_policy",
                "cutoff_date",
            },
        )


def _source_timestamp(text: str) -> pd.Timestamp:
    """仅解析研究协议支持的无时区绝对时刻，不推断相对时间或午夜。"""
    for separator in (" ", "T"):
        for clock in ("%H:%M:%S", "%H:%M"):
            try:
                return pd.Timestamp(datetime.strptime(text, "%Y-%m-%d" + separator + clock))
            except ValueError:
                continue
    raise ValueError("来源时间不完整或格式不支持，无法核对截止")


def validate_case_evidence(evidence: dict | Evidence, case: dict | ActionCase) -> ActionCase:
    """校验证据绑定、原文及日期时间，返回规范化案例。"""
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
    selected_times = publication_times
    if case.timestamp_policy == "displayed_time_archive_assumption":
        selected_times = [
            x.text for x in evidence.provenance.source_times if x.role == "unspecified"
        ]
    prior.require(
        case.source_time in selected_times,
        "缺少明确首发时间绑定"
        if case.timestamp_policy == "publication_required"
        else "缺少显式档案假设所绑定的unspecified显示时间",
    )
    source_time = _source_timestamp(case.source_time)
    cutoff_day = case.cutoff_date or case.base_date
    prior.require(
        case.base_date <= cutoff_day < case.target_date,
        "观察截止日须位于基准日（含）至目标日（前）",
    )
    cutoff = pd.Timestamp(str(cutoff_day) + " 23:00:00")
    prior.require(
        source_time.date() == cutoff_day and source_time <= cutoff,
        "来源日期不符或晚于截止",
    )
    for text in publication_times + selected_times:
        prior.require(_source_timestamp(text) == source_time, "来源或首发时间存在冲突")
    for item in evidence.provenance.source_times:
        if item.role == "modification":
            prior.require(
                source_time <= _source_timestamp(item.text) <= cutoff,
                "修改时间早于首发或晚于截止",
            )
    return case


def prepare_case(history: pd.DataFrame, evidence: dict | Evidence, case: dict | ActionCase):
    """校验单例后通过现有特征模块返回训练、目标帧。"""
    case = validate_case_evidence(evidence, case)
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


def load_inputs(data_dir):
    """读取冻结字节，校验协议和证据，交接净值字节及规范化案例。"""
    data = Path(data_dir).resolve()
    freeze = prior.strict_json((data / "run-freeze.json").read_bytes())
    prior.require(
        isinstance(freeze, dict)
        and isinstance(freeze.get("method_id"), str)
        and bool(freeze["method_id"].strip()),
        "冻结清单须包含非空字符串method_id",
    )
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
        all(
            isinstance(protocol.get(field), str) and bool(protocol[field].strip())
            for field in ("blindness", "source_scope")
        ),
        "协议须填写非空字符串blindness及source_scope研究说明",
    )
    case = ActionCase.model_validate(case)
    context = case.context()
    prior.require(
        protocol.get("action_scope", "fund_product") == context["action_scope"]
        and protocol.get("timestamp_policy", "publication_required") == context["timestamp_policy"]
        and protocol.get("cutoff_date") == context["cutoff_date"],
        "协议与案例的动作范围或时间口径不一致",
    )
    prior.require(
        protocol["selection_closed"] is True
        and protocol["max_compute_seconds"] == 120
        and protocol["probability_step"] == 0.1
        and protocol["signal_kind"] == "self_reported_action",
        "协议未封存或候选参数改变",
    )
    prior.require({protocol["nav_path"], protocol["evidence_path"]} <= files.keys(), "缺少数据冻结")
    evidence = Evidence.model_validate_json(files[protocol["evidence_path"]])
    validate_case_evidence(evidence, case)
    protocol = {**protocol, "fund_code": case.fund_code, "action_context": context}
    return files[protocol["nav_path"]], evidence, case, protocol, freeze


def preflight(data_dir):
    """返回冻结身份及元数据检查结果；净值样本检查由load_samples完成。"""
    _, evidence, case, protocol, freeze = load_inputs(data_dir)
    return {
        "status": "inputs_validated",
        "method_id": freeze["method_id"],
        "case": case.model_dump(mode="json"),
        "evidence_id": evidence.evidence_id,
        "files": freeze["files"],
        "blindness": protocol["blindness"],
        "source_scope": protocol["source_scope"],
        "checks_completed": ["file_hashes", "protocol", "evidence_binding", "source_times"],
        "checks_pending": ["nav_schema", "adjacent_nav_dates", "training_labels"],
    }


def load_samples(data_dir):
    nav, evidence, case, protocol, freeze = load_inputs(data_dir)
    history = pd.read_csv(BytesIO(nav), dtype={"fund_code": str})
    train, test = prepare_case(history, evidence, case)
    return (train, test, protocol, protocol), freeze


def evaluate(inputs):
    """原样复用训练及评分，补充动作口径，避免把动作方向误称为情绪判断。"""
    result = probe.evaluate(inputs)
    result["signal_kind"] = "self_reported_action"
    result["action_context"] = inputs[2]["action_context"]
    if result["action_context"]["timestamp_policy"] == "displayed_time_archive_assumption":
        result["point_in_time_status"] = "displayed_time_archive_assumption"
    result["declared_source_time_role"] = (
        "publication"
        if result["action_context"]["timestamp_policy"] == "publication_required"
        else "unspecified"
    )
    result["historical_availability_verified"] = False
    result["decision"] = (
        "No promotion: one retrospectively selected self-reported action, not a sentiment or "
        "panic label; uncalibrated probability step and nonblind archive assumptions."
    )
    return result


def main(argv=None):
    """解析标准库CLI；预检输出JSON，运行结果由共享运行器独占保存。"""
    parser = argparse.ArgumentParser(description="冻结动作案例预检与研究运行")
    parser.add_argument("command", choices=("preflight", "run"))
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "preflight":
        result = preflight(args.data_dir)
    else:
        result = probe.runner.main(
            data_dir=args.data_dir,
            loader=lambda: load_samples(args.data_dir),
            evaluator=evaluate,
            task_name="self_reported_action_case",
            max_seconds=120,
        )
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return result


if __name__ == "__main__":
    main()
