"""计算舆情模拟账本暂定胜率门槛，不发送通知或修改数据。

decide_provisional_win_rate 接收调用方提供的 audit_proven_workflow 输出，验证账户、
来源状态、逐买入批次身份、状态组合及现有汇总，并以 Decimal 判断净盈利。
每个已结清且关联的买入批次计一次，多次部分赎回保留在同一关联内；零利计分母。
买入预测唯一；共享 FIFO 卖单的基金、预测、方法、周期与证明身份须一致。
同一基金、周期的所有关联须指向同一个动作和订单。
周期先后未知的关联批次单独排除；证明时点晚于审计观察或买卖身份冲突直接拒绝。
持有、待到账、未解决和已完成但关联未知分别计数；20 笔后且严格超过半数才达到暂定门槛。
输入缺失、重复、冲突或汇总不一致直接报错；本函数不读取账本，结果真实性取决于调用方
提供的审计结果。来源、公司行为、账户总额、订单落盘时序及独立时间仍待核验；
净额沿用现有模拟账本的 Decimal 舍入口径；正式 alert_authorized 始终为 false。
"""

import re
from collections import Counter
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)


class _BoundOrder(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    prediction_id: StrictStr = Field(min_length=1)
    method_id: StrictStr = Field(min_length=1)
    cycle_id: StrictStr = Field(min_length=1)
    proof_completed_at: AwareDatetime = Field(strict=False)
    cycle_order_authentication: Literal["recorded_before", "unknown"]
    decision_source: Literal["nav_baseline", "fixed_horizon_signal"] | None = None

    @field_validator("prediction_id", "method_id", "cycle_id")
    @classmethod
    def nonblank_id(cls, value):
        if not value.strip() or value != value.strip():
            raise ValueError("invalid bound identity")
        return value

    @field_validator("proof_completed_at", mode="before")
    @classmethod
    def timestamp_type(cls, value):
        if not isinstance(value, (str, datetime)):
            raise ValueError("bound timestamp must be a string or datetime")
        if isinstance(value, str):
            try:
                parsed = datetime.fromisoformat(value)
            except ValueError as exc:
                raise ValueError("bound timestamp must be an ISO datetime") from exc
            if parsed.tzinfo is None or parsed.utcoffset() is None:
                raise ValueError("bound timestamp must include timezone")
        return value


class _BoundSale(_BoundOrder):
    order_id: StrictStr = Field(min_length=1)

    @field_validator("order_id")
    @classmethod
    def nonblank_sale_id(cls, value):
        if not value.strip() or value != value.strip():
            raise ValueError("invalid sale identity")
        return value


class _Identity(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    buy: _BoundOrder
    sales: list[_BoundSale] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_sales(self):
        if len({item.order_id for item in self.sales}) != len(self.sales):
            raise ValueError("duplicate sale order identity")
        return self


class _Batch(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    buy_order_id: StrictStr = Field(min_length=1)
    fund_code: StrictStr = Field(pattern=r"^[0-9]{6}$")
    status: Literal["completed", "holding", "pending_payment", "unresolved"]
    reasons: list[StrictStr]
    ledger_profit_exact: StrictStr | None
    workflow_status: Literal["associated", "unknown", "not_completed"]
    workflow_reason: StrictStr | None
    identity: _Identity | None

    @model_validator(mode="after")
    def consistent(self):
        if self.buy_order_id != self.buy_order_id.strip():
            raise ValueError("invalid buy order identity")
        if any(not reason.strip() for reason in self.reasons):
            raise ValueError("invalid ledger reason")
        if self.status == "completed":
            if self.reasons or self.ledger_profit_exact is None:
                raise ValueError("completed batch requires exact profit and no ledger errors")
            if (
                re.fullmatch(
                    r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?",
                    self.ledger_profit_exact,
                )
                is None
            ):
                raise ValueError("invalid exact ledger profit")
            try:
                value = Decimal(self.ledger_profit_exact)
            except InvalidOperation as exc:
                raise ValueError("invalid exact ledger profit") from exc
            if (
                not value.is_finite()
                or self.ledger_profit_exact != self.ledger_profit_exact.strip()
            ):
                raise ValueError("invalid exact ledger profit")
            if self.workflow_status == "associated":
                if self.identity is None or self.workflow_reason is not None:
                    raise ValueError("associated batch requires identity")
            elif self.workflow_status == "unknown":
                if (
                    self.identity is not None
                    or not self.workflow_reason
                    or not self.workflow_reason.strip()
                ):
                    raise ValueError("unknown association requires a reason")
            else:
                raise ValueError("completed batch has invalid workflow status")
        else:
            if (
                self.ledger_profit_exact is not None
                or self.workflow_status != "not_completed"
                or self.identity is not None
                or self.workflow_reason is not None
                or (self.status == "unresolved") != bool(self.reasons)
            ):
                raise ValueError("incomplete batch has invalid ledger or workflow status")
        return self


class _Summary(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    associated_completed: StrictInt = Field(ge=0)
    profitable: StrictInt = Field(ge=0)
    identity_unknown: StrictInt = Field(ge=0)


class _Audit(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    account_id: Literal["sentiment"]
    observed_at: AwareDatetime = Field(strict=False)
    cycle_authentication: Literal["local_frozen_evidence"]
    association_authentication: Literal["local_frozen_evidence_current_account"]
    account_view_scope: Literal["sqlite_snapshot_at_observed_at"]
    application_authentication: Literal[
        "current_content_only",
        "mixed_frozen_fallback_and_current_content",
        "local_v3_and_legacy_sources",
    ]
    order_persistence_timing: Literal["unknown"]
    historical_initial_cash_authentication: Literal["unknown"]
    source_authentication: Literal["unknown"]
    inference_authentication: Literal["caller_declared"]
    alert_authorized: Literal[False]
    ledger_scope: Literal["registered_simulated_ledger"]
    corporate_action_coverage: Literal["unknown"]
    price_source_authentication: Literal["unknown"]
    payment_evidence: Literal["simulated_order_and_dividend_state"]
    account_totals_consistency: Literal["not_verified"]
    batches: list[_Batch]
    summary: _Summary

    @field_validator("observed_at", mode="before")
    @classmethod
    def timestamp_type(cls, value):
        if not isinstance(value, (str, datetime)):
            raise ValueError("audit timestamp must be a string or datetime")
        if isinstance(value, str):
            try:
                parsed = datetime.fromisoformat(value)
            except ValueError as exc:
                raise ValueError("audit timestamp must be an ISO datetime") from exc
            if parsed.tzinfo is None or parsed.utcoffset() is None:
                raise ValueError("audit timestamp must include timezone")
        return value


def decide_provisional_win_rate(audit: dict) -> dict:
    """验证模拟审计结果并返回可复核的暂定门槛与逐批排除信息。"""
    if not isinstance(audit, dict):
        raise ValueError("audit result must be an object")
    # strict 模式保留真实审计输出的 ISO 时间字符串，不接受数值时间戳。
    if not isinstance(audit.get("observed_at"), (str, datetime)):
        raise ValueError("audit observation time required")
    parsed = _Audit.model_validate(audit)
    if audit.get("alert_authorized") is not False:
        raise ValueError("formal alert must remain unauthorized")
    seen = set()
    buy_ids = {case.buy_order_id for case in parsed.batches}
    buy_predictions = set()
    buy_fund_cycles = set()
    prediction_orders = {}
    sale_orders = {}
    cycle_times = {}
    fund_cycle_actions = {}
    counts = Counter()
    reported_associated = reported_profitable = 0
    included, excluded = [], []
    for case in parsed.batches:
        if case.buy_order_id in seen:
            raise ValueError("duplicate buy order identity")
        seen.add(case.buy_order_id)
        if case.status == "completed" and case.workflow_status == "associated":
            profit = Decimal(case.ledger_profit_exact)
            reported_associated += 1
            reported_profitable += profit > 0
            buy = case.identity.buy
            if buy.prediction_id in buy_predictions:
                raise ValueError("duplicate buy prediction identity")
            if (case.fund_code, buy.cycle_id) in buy_fund_cycles:
                raise ValueError("duplicate buy fund cycle identity")
            buy_predictions.add(buy.prediction_id)
            buy_fund_cycles.add((case.fund_code, buy.cycle_id))
            for order_id, side, bound in [
                (case.buy_order_id, "buy", buy),
                *[(sale.order_id, "sell", sale) for sale in case.identity.sales],
            ]:
                if side == "sell" and order_id in buy_ids:
                    raise ValueError("buy and sell order identities overlap")
                if bound.proof_completed_at > parsed.observed_at:
                    raise ValueError("cycle proof after audit observation")
                action_identity = (side, order_id, bound.prediction_id, bound.method_id)
                prior_action = fund_cycle_actions.setdefault(
                    (case.fund_code, bound.cycle_id), action_identity
                )
                if prior_action != action_identity:
                    raise ValueError("fund cycle action identity conflict")
                prior_cycle = cycle_times.setdefault(bound.cycle_id, bound.proof_completed_at)
                if prior_cycle != bound.proof_completed_at:
                    raise ValueError("cycle proof identity conflict")
                prediction_identity = (
                    side,
                    order_id,
                    case.fund_code,
                    bound.method_id,
                    bound.cycle_id,
                )
                prior_prediction = prediction_orders.setdefault(
                    bound.prediction_id, prediction_identity
                )
                if prior_prediction != prediction_identity:
                    raise ValueError("prediction order identity conflict")
                if side == "sell":
                    sale_identity = (case.fund_code, bound)
                    prior_sale = sale_orders.setdefault(order_id, sale_identity)
                    if prior_sale != sale_identity:
                        raise ValueError("shared sale identity conflict")
            if any(
                item.cycle_order_authentication != "recorded_before"
                for item in (buy, *case.identity.sales)
            ):
                counts["completed_cycle_order_unknown"] += 1
                excluded.append(
                    dict(
                        buy_order_id=case.buy_order_id,
                        fund_code=case.fund_code,
                        category="completed_cycle_order_unknown",
                        reasons=["cycle order authentication unknown"],
                    )
                )
                continue
            counts["completed_associated"] += 1
            counts["profitable"] += profit > 0
            counts["zero_profit"] += profit == 0
            counts["negative_profit"] += profit < 0
            included.append(
                dict(
                    buy_order_id=case.buy_order_id,
                    fund_code=case.fund_code,
                    ledger_profit_exact=case.ledger_profit_exact,
                )
            )
        else:
            reason = "completed_identity_unknown" if case.status == "completed" else case.status
            counts[reason] += 1
            excluded.append(
                dict(
                    buy_order_id=case.buy_order_id,
                    fund_code=case.fund_code,
                    category=reason,
                    reasons=case.reasons if case.status != "completed" else [case.workflow_reason],
                )
            )
    expected = dict(
        associated_completed=reported_associated,
        profitable=reported_profitable,
        identity_unknown=counts["completed_identity_unknown"],
    )
    if parsed.summary.model_dump() != expected:
        raise ValueError("workflow audit summary mismatch")
    total, wins = counts["completed_associated"], counts["profitable"]
    return dict(
        schema="provisional_workflow_win_rate_v1",
        account_id=parsed.account_id,
        observed_at=parsed.observed_at.isoformat(),
        audit_input_authentication="caller_supplied",
        sample={
            key: counts[key]
            for key in (
                "completed_associated",
                "profitable",
                "zero_profit",
                "negative_profit",
                "holding",
                "pending_payment",
                "unresolved",
                "completed_identity_unknown",
                "completed_cycle_order_unknown",
            )
        },
        threshold=dict(minimum_completed=20, strictly_more_than_half=True),
        provisional_alert_eligible=total >= 20 and 2 * wins > total,
        alert_authorized=False,
        scope=parsed.ledger_scope,
        limits=dict(
            corporate_action_coverage=parsed.corporate_action_coverage,
            account_totals_consistency=parsed.account_totals_consistency,
            source_authentication=parsed.source_authentication,
            price_source_authentication=parsed.price_source_authentication,
            order_persistence_timing=parsed.order_persistence_timing,
            independent_time_authentication="unknown",
            historical_initial_cash_authentication=parsed.historical_initial_cash_authentication,
            application_authentication=parsed.application_authentication,
            inference_authentication=parsed.inference_authentication,
            payment_evidence=parsed.payment_evidence,
        ),
        included=included,
        excluded=excluded,
    )
