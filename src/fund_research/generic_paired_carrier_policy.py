"""无旧模型依赖的版本化配对载体策略。

固定模拟账户的 NAV 方法、基金预算与规则、阈值、未来窗口及评价门槛。
模型和策略证明由独立固定期限策略处理，preplan 身份由注册事件引用。
v3 冻结本金、等权上限、顺序满额买入轨迹和现金余数；parse_generic_policy 按声明版本分派，
返回已验证模型，供注册、账户存储及评价入口使用。
"""

from datetime import date
from decimal import Decimal, localcontext
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictFloat, model_validator

from . import main_strategy_sizing_v2 as sizing
from . import paired_action_rules
from .paired_portfolio_protocol import EvaluationThresholds, FundProtocol
from .paper import ALLOCATION_CONTEXT, _instant


class GenericPairedCarrierPolicy(BaseModel):
    """固定通用配对模拟载体的基金、规则、期限及方法。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal["generic_paired_carrier_v2"] = "generic_paired_carrier_v2"
    fixed_template_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    nav_method_id: str = Field(pattern=r"^\S+$")
    frozen_at: AwareDatetime
    start_at: AwareDatetime
    end_date: date
    timezone: Literal["Asia/Shanghai"] = "Asia/Shanghai"
    funds: dict[str, FundProtocol] = Field(min_length=1)
    buy_threshold: StrictFloat = Field(ge=0, le=1, allow_inf_nan=False)
    sell_threshold: StrictFloat = Field(ge=0, le=1, allow_inf_nan=False)
    evaluation: EvaluationThresholds

    @model_validator(mode="after")
    def validate_scope(self):
        paired_action_rules.nav_intent(
            0.5, buy_threshold=self.buy_threshold, sell_threshold=self.sell_threshold
        )
        if (
            any(len(code) != 6 or not code.isascii() or not code.isdigit() for code in self.funds)
            or _instant(self.frozen_at) >= _instant(self.start_at)
            or self.start_at.astimezone(ZoneInfo(self.timezone)).date() > self.end_date
        ):
            raise ValueError("invalid generic paired carrier scope")
        return self


class GenericPairedCarrierPolicyV3(GenericPairedCarrierPolicy):
    """冻结初始本金与实际买入额度，并保留未分配现金。"""

    schema_version: Literal["generic_paired_carrier_v3"] = "generic_paired_carrier_v3"
    initial_cash: Decimal = Field(gt=0, allow_inf_nan=False)
    equal_sleeve_cap: Decimal = Field(gt=0, allow_inf_nan=False)
    cash_reserve: Decimal = Field(ge=0, allow_inf_nan=False)
    sizing_rule: Literal["exact_equal_sleeve_cash_floor_v1"] = sizing.RULE

    @model_validator(mode="after")
    def validate_cash(self):
        amounts = [fund.initial_budget for fund in self.funds.values()]
        values = [self.initial_cash, self.equal_sleeve_cap, self.cash_reserve, *amounts]
        precision = max(
            28, sum(len(x.as_tuple().digits) + abs(x.as_tuple().exponent) for x in values) + 5
        )
        with localcontext() as context:
            context.prec = precision
            if any(value != value.quantize(Decimal("0.01")) for value in values):
                raise ValueError("carrier cash amounts must use whole cents")
            if sum(amounts, self.cash_reserve) != self.initial_cash:
                raise ValueError("carrier cash allocation does not equal initial cash")
        with localcontext(ALLOCATION_CONTEXT):
            cap = sizing.equal_sleeve_cap(self.initial_cash, len(amounts))
            if self.equal_sleeve_cap != cap:
                raise ValueError("carrier equal sleeve cap differs from live allocation")
            cash = self.initial_cash
            for code in sorted(self.funds):
                amount = sizing.exact_order_amount(cap, cash)
                if self.funds[code].initial_budget != amount:
                    raise ValueError("carrier fund amounts differ from sequential allocation")
                cash -= amount
            if cash != self.cash_reserve:
                raise ValueError("carrier cash reserve differs from sequential allocation")
        return self


def parse_generic_policy(value):
    """按固定 schema 解析通用载体，未知版本明确拒绝。"""
    version = (
        value.get("schema_version")
        if isinstance(value, dict)
        else getattr(value, "schema_version", None)
    )
    if version in (None, "generic_paired_carrier_v2"):
        return GenericPairedCarrierPolicy.model_validate(value)
    if version == "generic_paired_carrier_v3":
        return GenericPairedCarrierPolicyV3.model_validate(value)
    raise ValueError("unknown generic carrier schema")


def is_generic_schema(version):
    """判断显式 schema 是否为受支持的通用载体。"""
    return version in ("generic_paired_carrier_v2", "generic_paired_carrier_v3")
