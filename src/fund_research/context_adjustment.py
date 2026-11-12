"""核验显式声明有界调整策略的方法，复用已登记基线及Pydantic输入契约。

ContextPolicy保存方法允许的步长、截断区间与基线方法名；read_policy从方法文件中
读取唯一的context-adjustment-policy.json，并核对方法内容身份。命名候选
codex_context_bounded_adjustment的新预测及订单交接须绑定该策略；其它方法通过
策略文件显式选择此契约。旧记录读取及重复登记沿用原账本行为。
adjusted_probability执行固定加法和区间截断；validate_adjustment核对基线身份、
基金、日期、快照、期限及实际可用时间，再验证支持声明、步长和结果概率。
Ledger在追加新预测前调用，LiveSession在生成应用记录和订单前复用同一校验。
调用者负责原文语义判断，support字段保存其声明；本模块核验数值和记录关系，
输出不认证语义或预测效果。全部函数只读输入，无网络、模型调用或持久化副作用。
"""

from math import isclose
from pathlib import PurePosixPath
from typing import Annotated, Literal, Self

from pydantic import Field, field_validator, model_validator

from .models import (
    Forecast,
    ForecastInput,
    Method,
    Nonempty,
    Probability,
    Record,
    method_content_id,
)

POLICY_FILENAME = "context-adjustment-policy.json"
BOUNDED_METHOD_NAME = "codex_context_bounded_adjustment"


class ContextPolicy(Record):
    kind: Literal["bounded_context_adjustment"]
    version: Literal[1]
    baseline_method_name: Nonempty
    allowed_deltas: Annotated[
        list[Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False, strict=True)]],
        Field(min_length=1),
    ]
    probability_floor: Annotated[Probability, Field(strict=True)]
    probability_ceiling: Annotated[Probability, Field(strict=True)]

    @field_validator("version", mode="before")
    @classmethod
    def integer_version(cls, value):
        if type(value) is not int:
            raise ValueError("策略版本须为整数")
        return value

    @model_validator(mode="after")
    def valid_policy(self) -> Self:
        if (
            len(set(self.allowed_deltas)) != len(self.allowed_deltas)
            or 0 not in self.allowed_deltas
        ):
            raise ValueError("有界调整步长须唯一并包含0")
        if self.probability_floor >= self.probability_ceiling:
            raise ValueError("概率截断下界须小于上界")
        return self


def read_policy(method: Method) -> ContextPolicy | None:
    sources = [
        text for name, text in method.files.items() if PurePosixPath(name).name == POLICY_FILENAME
    ]
    if not sources:
        return None
    if len(sources) != 1:
        raise ValueError("方法须绑定唯一的context-adjustment-policy.json")
    identity = method.model_dump(include={"name", "hypothesis", "files", "parent_method_id"})
    if method_content_id(**identity) != method.method_id:
        raise ValueError("有界调整方法内容与身份哈希不一致")
    return ContextPolicy.model_validate_json(sources[0])


def adjusted_probability(base_probability: float, delta: float, policy: ContextPolicy) -> float:
    """按已冻结策略计算概率；步长及基线记录由消费入口核验。"""
    return min(policy.probability_ceiling, max(policy.probability_floor, base_probability + delta))


def validate_adjustment(
    request: ForecastInput,
    *,
    methods: dict[str, Method],
    baselines: list[Forecast],
) -> None:
    request = ForecastInput.model_validate(
        request.model_dump(include=set(ForecastInput.model_fields))
    )
    policy = read_policy(methods[request.method_id])
    adjustment = request.context_adjustment
    if policy is None:
        if methods[request.method_id].name == BOUNDED_METHOD_NAME:
            raise ValueError("命名有界候选须登记包含context-adjustment-policy.json的新方法")
        if adjustment is not None:
            raise ValueError("调整声明须引用已绑定有界策略的方法")
        return
    if adjustment is None:
        raise ValueError("有界候选须提供context_adjustment")
    if not request.evidence_ids:
        raise ValueError("有界候选须引用实际证据")
    if adjustment.delta not in policy.allowed_deltas:
        raise ValueError("概率调整幅度不在方法允许步长内")
    if adjustment.support == "insufficient" and adjustment.delta != 0:
        raise ValueError("方向支持不足时调整须为0")
    matches = [p for p in baselines if p.prediction_id == adjustment.baseline_prediction_id]
    if len(matches) != 1:
        raise ValueError("有界候选须引用唯一的已登记基线预测")
    baseline = matches[0]
    if baseline.context_adjustment is not None or baseline.method_id == request.method_id:
        raise ValueError("有界候选基线须为独立的基础方法预测")
    if baseline.method_id not in methods:
        raise ValueError("基线方法未登记")
    baseline_method = methods[baseline.method_id]
    identity = baseline_method.model_dump(
        include={"name", "hypothesis", "files", "parent_method_id"}
    )
    if method_content_id(**identity) != baseline.method_id:
        raise ValueError("基线方法内容与身份哈希不一致")
    if baseline_method.name != policy.baseline_method_name:
        raise ValueError("引用的基线方法与有界策略不一致")
    fields = (
        "fund_code",
        "base_nav_date",
        "target_nav_date",
        "deadline",
        "data_snapshot_sha256",
        "mode",
    )
    if any(getattr(baseline, key) != getattr(request, key) for key in fields):
        raise ValueError("有界候选与基线的基金、日期、期限、快照或模式不一致")
    if (
        baseline.late
        or baseline.issued_at > request.information_cutoff
        or baseline.information_cutoff > baseline.issued_at
        or baseline_method.recorded_at > baseline.information_cutoff
    ):
        raise ValueError("基线预测须准时且在候选信息截止前可用")
    expected = adjusted_probability(baseline.p_up, adjustment.delta, policy)
    if not isclose(request.p_up, expected, rel_tol=0, abs_tol=1e-12):
        raise ValueError("候选概率与基线、调整及截断策略不一致")
