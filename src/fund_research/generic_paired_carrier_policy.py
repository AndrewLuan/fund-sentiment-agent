"""无旧模型依赖的版本化配对载体策略。

固定模拟账户的 NAV 方法、基金预算与规则、阈值、未来窗口及评价门槛。
模型和策略证明由独立固定期限策略处理，preplan 身份由注册事件引用。
"""

from datetime import date
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictFloat, model_validator

from . import paired_action_rules
from .paired_portfolio_protocol import EvaluationThresholds, FundProtocol
from .paper import _instant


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
