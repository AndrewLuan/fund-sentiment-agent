"""将单条已封存的买卖自述或观点标注接入现有价格对照。

EvidenceCase保存共同基金、证据和日期字段；ActionCase保存buy/sell与动作代理。
OutlookCase复用sentiment.AnnotationInput保存观点方向和逐段语境，核对基金、证据
及原句绑定。观点运行只消费polarity，其他标注字段随outlook_context保留。
协议signal_kind选择self_reported_action或annotated_outlook，两种结构分别校验。
中文年月日与ISO日期均使用标准库按明确格式解析，来源字符串保持原样。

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
ArchiveCaseWindow复用共享模型固定目标上限；默认2026年前，显式上限最多2026-10-01。
gold_asset_proxy保存具体ETF未知的黄金资产关联，原对象与依据随结果保存。
净值以字符串读取并在转数值前裁至目标日。截止固定为23:00的研究假设。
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
from fund_research.models import ArchiveCaseWindow, Evidence, FundCode, Nonempty
from fund_research.sentiment import AnnotationInput

ROOT = Path(__file__).resolve().parents[2]


class EvidenceCase(ArchiveCaseWindow):
    fund_code: FundCode
    evidence_id: UUID
    content_sha256: Nonempty
    source_time: Nonempty
    support: Nonempty
    cutoff_date: date | None = None
    timestamp_policy: Literal["publication_required", "displayed_time_archive_assumption"] = (
        "publication_required"
    )


class ActionCase(EvidenceCase):
    action: Literal["buy", "sell"]
    action_scope: Literal[
        "fund_product", "sector_stock_proxy", "tracked_index_proxy", "gold_asset_proxy"
    ] = "fund_product"
    action_target: Nonempty | None = None
    relation_basis: list[Nonempty] = Field(default_factory=list)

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


class OutlookCase(EvidenceCase):
    annotation: AnnotationInput
    outlook_scope: Literal[
        "fund_product", "sector_stock_proxy", "tracked_index_proxy", "gold_asset_proxy"
    ]
    relation_basis: list[Nonempty] = Field(min_length=1)

    @model_validator(mode="after")
    def declared_outlook(self) -> Self:
        prior.require(
            self.annotation.evidence_id == str(self.evidence_id)
            and self.annotation.fund_code == self.fund_code,
            "观点标注的基金及证据须与案例一致",
        )
        prior.require(self.annotation.polarity is not None, "观点方向须已知；中性使用0")
        prior.require(
            self.annotation.contexts
            and all(context.target is not None for context in self.annotation.contexts),
            "观点标注须包含原句及明确对象的语境",
        )
        prior.require(
            all(item.strip() for item in self.relation_basis)
            and self.annotation.method_id.strip()
            and self.annotation.rationale.strip(),
            "观点方法、理由及关联依据须含有效文字",
        )
        return self

    def context(self) -> dict:
        """交接完整标注、关联范围与档案时间假设。"""
        return self.model_dump(
            mode="json",
            include={
                "annotation",
                "outlook_scope",
                "relation_basis",
                "timestamp_policy",
                "cutoff_date",
            },
        )


def _source_timestamp(text: str) -> pd.Timestamp:
    """仅解析研究协议支持的无时区绝对时刻，不推断相对时间或午夜。"""
    for date_format in ("%Y-%m-%d ", "%Y-%m-%dT", "%Y年%m月%d日 "):
        for clock in ("%H:%M:%S", "%H:%M"):
            try:
                return pd.Timestamp(datetime.strptime(text, date_format + clock))
            except ValueError:
                continue
    raise ValueError("来源时间不完整或格式不支持，无法核对截止")


def validate_case_evidence(
    evidence: dict | Evidence, case: dict | ActionCase | OutlookCase
) -> ActionCase | OutlookCase:
    """校验证据绑定、原文及日期时间，返回规范化案例。"""
    if isinstance(case, dict):
        model = OutlookCase if "annotation" in case else ActionCase
        case = model.model_validate(case)
    else:
        prior.require(isinstance(case, (ActionCase, OutlookCase)), "案例类型须为动作或观点")
        case = type(case).model_validate(case.model_dump())
    evidence = Evidence.model_validate(evidence)
    if isinstance(case, OutlookCase):
        case.annotation.validate_contexts(evidence.content)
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


def prepare_case(
    history: pd.DataFrame, evidence: dict | Evidence, case: dict | ActionCase | OutlookCase
):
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
    test["mean_label"] = (
        case.annotation.polarity
        if isinstance(case, OutlookCase)
        else (-1 if case.action == "sell" else 1)
    )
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
    signal_kind = protocol.get("signal_kind")
    prior.require(
        signal_kind in {"self_reported_action", "annotated_outlook"}, "协议须声明动作或观点信号"
    )
    if signal_kind == "annotated_outlook":
        prior.require("src/fund_research/sentiment.py" in files, "观点标注须冻结sentiment.py")
        case = OutlookCase.model_validate(case)
        scope_key, context_key = "outlook_scope", "outlook_context"
    else:
        case = ActionCase.model_validate(case)
        scope_key, context_key = "action_scope", "action_context"
    context = case.context()
    prior.require(
        protocol.get("development_target_before", "2026-01-01")
        == case.development_target_before.isoformat(),
        "协议与案例开发日期上限不一致",
    )
    prior.require(
        protocol.get(scope_key, "fund_product" if isinstance(case, ActionCase) else None)
        == context[scope_key]
        and protocol.get("timestamp_policy", "publication_required") == context["timestamp_policy"]
        and protocol.get("cutoff_date") == context["cutoff_date"],
        "协议与案例的信号范围或时间口径不一致",
    )
    prior.require(
        protocol["selection_closed"] is True
        and protocol["max_compute_seconds"] == 120
        and protocol["probability_step"] == 0.1,
        "协议未封存或候选参数改变",
    )
    prior.require({protocol["nav_path"], protocol["evidence_path"]} <= files.keys(), "缺少数据冻结")
    evidence = Evidence.model_validate_json(files[protocol["evidence_path"]])
    validate_case_evidence(evidence, case)
    protocol = {
        **protocol,
        "fund_code": case.fund_code,
        context_key: context,
        "development_target_before": case.development_target_before.isoformat(),
    }
    return files[protocol["nav_path"]], evidence, case, protocol, freeze


def preflight(data_dir):
    """返回冻结身份及元数据检查结果；净值样本检查由load_samples完成。"""
    _, evidence, case, protocol, freeze = load_inputs(data_dir)
    return {
        "status": "inputs_validated",
        "method_id": freeze["method_id"],
        "signal_kind": protocol["signal_kind"],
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
    history = pd.read_csv(BytesIO(nav), dtype=str)
    train, test = prepare_case(history, evidence, case)
    return (train, test, protocol, protocol), freeze


def evaluate(inputs):
    """复用原训练及评分，分别交接动作语境或观点标注。"""
    result = probe.evaluate(inputs)
    result["signal_kind"] = inputs[2].get("signal_kind", "self_reported_action")
    context_key = (
        "outlook_context" if result["signal_kind"] == "annotated_outlook" else "action_context"
    )
    context = inputs[2][context_key]
    result[context_key] = context
    if context["timestamp_policy"] == "displayed_time_archive_assumption":
        result["point_in_time_status"] = "displayed_time_archive_assumption"
    result["declared_source_time_role"] = (
        "publication" if context["timestamp_policy"] == "publication_required" else "unspecified"
    )
    result["historical_availability_verified"] = False
    result["development_target_before"] = inputs[2].get("development_target_before", "2026-01-01")
    result["decision"] = (
        "No promotion: one retrospectively selected self-reported action, not a sentiment or "
        "panic label; uncalibrated probability step and nonblind archive assumptions."
    )
    if context_key == "outlook_context":
        result["annotation_field_used"] = "polarity"
        result["annotation_method_status"] = "caller_supplied_reference"
        result["decision"] = (
            "Single retrospectively selected outlook under explicit archive assumptions. "
            "The fixed probability adjustment is a development candidate; adoption awaits broader evidence."
        )
    return result


def main(argv=None):
    """解析标准库CLI；预检输出JSON，运行结果由共享运行器独占保存。"""
    parser = argparse.ArgumentParser(description="冻结动作或观点案例预检与研究运行")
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
            task_name="investment_signal_case",
            max_seconds=120,
        )
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return result


if __name__ == "__main__":
    main()
