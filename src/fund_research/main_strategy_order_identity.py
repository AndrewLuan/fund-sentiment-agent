# 功能概述：核对模拟订单请求与订单在生命周期各阶段的冻结身份。
# 主要职责：检查申购份额和赎回金额在 PaperStore 推进前后的约定。
# 代码库关系：供主策略事务、互斥检查和只读恢复共用。
# 输入输出与副作用：只读本机记录；净值来源的独立认证由其他环节处理。

from decimal import Decimal, InvalidOperation, localcontext

from .paper import ALLOCATION_CONTEXT, FundRules

_FIELDS = ("fund_code", "side", "execution_date", "rules", "amount", "units", "prediction_id")


def _valid_pending(order):
    return all(
        key in order and order[key] is None
        for key in ("nav", "fee", "confirm_date", "payment_date")
    ) and not any(
        key in order
        for key in (
            "available_date",
            "nav_observed_at",
            "executed_recorded_at",
            "confirmed_recorded_at",
            "paid_recorded_at",
            "proceeds",
            "allocations",
            "allocation_policy",
        )
    )


def _valid_sale(payload, order):
    if payload["amount"] is not None or payload["units"] != order["units"]:
        return False
    units = Decimal(payload["units"])
    if not units.is_finite() or units <= 0:
        return False
    if order["status"] == "pending":
        return _valid_pending(order)
    if order["status"] not in {"executed", "awaiting_payment", "paid"}:
        return False
    nav, fee, proceeds = Decimal(order["nav"]), Decimal(order["fee"]), Decimal(order["proceeds"])
    if (
        not all(value.is_finite() for value in (nav, fee, proceeds))
        or nav <= 0
        or fee < 0
        or proceeds < 0
    ):
        return False
    rules = FundRules.model_validate(payload["rules"])
    allocations = order["allocations"]
    if (
        not isinstance(allocations, list)
        or not allocations
        or order["allocation_policy"] != "fifo_decimal28_half_even_v1"
    ):
        return False
    with localcontext(ALLOCATION_CONTEXT):
        total_units = total_fee = total_proceeds = Decimal(0)
        for part in allocations:
            quantity = Decimal(part["units_exact"])
            gross, part_fee, net = (
                Decimal(part[k]) for k in ("gross_exact", "fee_exact", "net_exact")
            )
            days = part["holding_days"]
            if (
                not all(value.is_finite() for value in (quantity, gross, part_fee, net))
                or quantity <= 0
                or not isinstance(days, int)
                or isinstance(days, bool)
                or days < 0
            ):
                return False
            band = next(
                b for b in rules.redemption_fee_bands if b.max_days is None or days < b.max_days
            )
            if (
                Decimal(part["fee_rate"]) != band.fee_rate
                or gross != quantity * nav
                or part_fee != gross * band.fee_rate
                or net != gross - part_fee
            ):
                return False
            total_units += quantity
            total_fee += part_fee
            total_proceeds += net
        return total_units == units and total_fee == fee and total_proceeds == proceeds


def request_matches_order(payload, order):
    """验证请求冻结字段和 PaperStore 的份额推进；异常记录返回 False。"""
    try:
        if not isinstance(payload, dict) or set(payload) != set(_FIELDS):
            return False
        if any(payload[key] != order[key] for key in _FIELDS if key != "units"):
            return False
        if payload["side"] == "sell":
            return _valid_sale(payload, order)
        if payload["side"] != "buy" or payload["units"] is not None:
            return False
        if order["status"] == "pending":
            return order["units"] is None and _valid_pending(order)
        if order["status"] not in {"executed", "confirmed"}:
            return False
        amount, nav = Decimal(payload["amount"]), Decimal(order["nav"])
        units, fee = Decimal(order["units"]), Decimal(order["fee"])
        rules = FundRules.model_validate(payload["rules"])
        if (
            not all(value.is_finite() for value in (amount, nav, units, fee))
            or amount <= 0
            or nav <= 0
        ):
            return False
        with localcontext(ALLOCATION_CONTEXT):
            net = amount / (1 + rules.purchase_fee_rate)
            return units == net / nav and fee == amount - net
    except (ValueError, KeyError, TypeError, InvalidOperation, ZeroDivisionError, StopIteration):
        return False
