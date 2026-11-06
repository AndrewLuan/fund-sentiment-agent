"""检查已审阅消息与各基金的关系，保留范围限定的风险标签和缺失。

FundRelation 保存产品、跟踪指数、披露持仓子集、行业范围、一般市场、无关或未知关系；
明确关系必须提供依据和原句，风险标签仅描述该对象，不自动继承整篇风险标签。
sector_scope只声明经引用依据支持的证券行业范围，不认证当前持仓或组合权重；
一般股票投资范围不能据此映射全部个股，实际语义仍由调用者审阅。
MappedRiskMessage 复用 ReviewedCase 保留原文本、原标签和可空日期，复用
AnnotationContext 保存逐段说话者、对象与期限，并检查引用逐字存在。
FundRiskRequest 要求每条消息显式覆盖全部请求基金，拒绝身份冲突和遗漏；
不同ID的重复文本仍保留，不做去重或按方向选样。
summarize_fund_risk 复用Pydantic校验和pandas分组，返回逐基金日期的已知比例、
关联/标签覆盖及完整输入。一般市场、未知、无关及未知日期不变成零风险。
该入口只检查人工交接结构和语义覆盖，不认证来源、关系依据、历史可用性或
短期预测期限；输出明确限于语义审阅，不能直接作为历史或前向特征。
cli的fund-risk-coverage只读JSON并显示此报告；没有网络、训练或账本副作用。
"""

import json
from hashlib import sha256
from typing import Literal, Self

import pandas as pd
from pydantic import Field, field_validator, model_validator

from .market_risk_cases import ReviewedCase
from .models import FundCode, Nonempty, Record
from .sentiment import AnnotationContext

SPECIFIC_RELATIONS = frozenset({"product", "tracked_index", "disclosed_holding", "sector_scope"})


class FundRelation(Record):
    """调用者审阅的一条基金关系；一般市场与未知关系不提供基金风险数值。"""

    fund_code: FundCode
    relation: Literal[
        "product",
        "tracked_index",
        "disclosed_holding",
        "sector_scope",
        "general_market",
        "unrelated",
        "unresolved",
    ]
    risk_label: Literal["present", "absent", "unresolved"]
    rationale: Nonempty
    basis_refs: list[Nonempty] = Field(default_factory=list)
    contexts: list[AnnotationContext] = Field(default_factory=list)

    @field_validator("rationale")
    @classmethod
    def nonblank_reason(cls, value):
        if not value.strip():
            raise ValueError("关联理由不能仅为空白")
        return value

    @field_validator("basis_refs")
    @classmethod
    def nonblank_basis(cls, values):
        if any(not value.strip() for value in values):
            raise ValueError("关联依据引用不能仅为空白")
        return values

    @model_validator(mode="after")
    def scope(self) -> Self:
        if self.relation in SPECIFIC_RELATIONS:
            if not self.contexts or not self.basis_refs:
                raise ValueError("明确基金关系须包含原句语境及关系依据引用")
            if any(context.target is None for context in self.contexts):
                raise ValueError("明确基金关系的语境须写明讨论对象")
        elif self.risk_label != "unresolved":
            raise ValueError("一般市场、无关或未知关系的基金风险标签须为unresolved")
        return self


class MappedRiskMessage(Record):
    """同一原文保留原广义风险标签，逐基金判断另存，不覆盖或复制原标签。"""

    case: ReviewedCase
    source_ref: Nonempty
    relations: list[FundRelation]

    @field_validator("source_ref")
    @classmethod
    def nonblank_source(cls, value):
        if not value.strip():
            raise ValueError("原消息引用不能仅为空白")
        return value

    @model_validator(mode="after")
    def quotes(self) -> Self:
        if any(
            context.quote not in self.case.text
            for relation in self.relations
            for context in relation.contexts
        ):
            raise ValueError("关系语境的quote须逐字出现在该消息原文中")
        return self


class FundRiskRequest(Record):
    """一份明确选择的审阅集合，完整逐基金矩阵避免把遗漏当作不相关。"""

    review_ref: Nonempty
    fund_codes: list[FundCode] = Field(min_length=1)
    messages: list[MappedRiskMessage]

    @field_validator("review_ref")
    @classmethod
    def nonblank_review(cls, value):
        if not value.strip():
            raise ValueError("审阅方案引用不能仅为空白")
        return value

    @model_validator(mode="after")
    def identities(self) -> Self:
        if len(set(self.fund_codes)) != len(self.fund_codes):
            raise ValueError("请求基金代码不能重复")
        identities = [message.case.case_id for message in self.messages]
        if len(set(identities)) != len(identities):
            raise ValueError("消息case_id不能重复；不同身份的重复文本继续保留")
        for message in self.messages:
            funds = [relation.fund_code for relation in message.relations]
            if len(funds) != len(self.fund_codes) or set(funds) != set(self.fund_codes):
                raise ValueError("每条消息须且仅须声明一次全部请求基金关系；未知须显式保存")
        return self


def summarize_fund_risk(request: FundRiskRequest | dict) -> dict:
    """返回语义覆盖报告；日期分组是源日期声明，不构造净值日或历史可用时间。"""
    request = FundRiskRequest.model_validate(request)
    normalized = request.model_dump(mode="json")
    digest = sha256(
        json.dumps(normalized, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()
    frame = pd.DataFrame(
        [
            {
                "case_id": message.case.case_id,
                "source_date": message.case.source_date,
                "fund_code": relation.fund_code,
                "relation": relation.relation,
                "risk_label": relation.risk_label,
            }
            for message in request.messages
            for relation in message.relations
        ],
        columns=["case_id", "source_date", "fund_code", "relation", "risk_label"],
    )

    def coverage(rows):
        specific = rows.loc[rows.relation.isin(SPECIFIC_RELATIONS)]
        resolved = specific.loc[specific.risk_label != "unresolved"]
        return {
            "messages": len(rows),
            "relations": {key: int(count) for key, count in rows.relation.value_counts().items()},
            "specific_messages": len(specific),
            "resolved_specific_messages": len(resolved),
            "unresolved_specific_messages": len(specific) - len(resolved),
            "present_specific_messages": int(resolved.risk_label.eq("present").sum()),
            "resolved_case_ids": resolved.case_id.tolist(),
        }

    dates = []
    for (fund, day), rows in frame.groupby(["fund_code", "source_date"], dropna=False, sort=True):
        stats = coverage(rows)
        known_date = pd.notna(day)
        denominator = stats["resolved_specific_messages"]
        dates.append(
            {
                "fund_code": fund,
                "source_date": day if known_date else None,
                **stats,
                "risk_share": (
                    stats["present_specific_messages"] / denominator
                    if known_date and denominator
                    else None
                ),
            }
        )
    return {
        "task": "fund_scoped_risk_coverage",
        "usage": "semantic_review_only",
        "historical_availability_verified": False,
        "forecast_feature_ready": False,
        "automatic_entity_verification": False,
        "input_sha256": digest,
        "input": normalized,
        "message_count": len(request.messages),
        "by_fund": [
            {"fund_code": fund, **coverage(frame.loc[frame.fund_code == fund])}
            for fund in request.fund_codes
        ],
        "by_fund_source_date": dates,
        "note": "比例仅描述有明确关系且标签已知的所选消息；不代表独立人数、市场总体或次日预测。关系依据、历史版本和期限仍需另行核验。",
    }
