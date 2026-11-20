# 功能概述：定义未来模拟账户的版本化等权买入金额规则。
# 主要职责：按冻结本金计算分位等权上限，按精确可用现金向下取分后限制买入。
# 代码库关系：可由主账户和配对载体共同调用；调用方负责事前冻结版本及身份。
# 输入输出与副作用：纯 Decimal 计算，不读取账本、写入账户或授权订单。

from decimal import ROUND_DOWN, Decimal, InvalidOperation, localcontext

from .paper import ALLOCATION_CONTEXT

RULE = "exact_equal_sleeve_cash_floor_v1"
_CENT = Decimal("0.01")


def _decimal(value):
    try:
        result = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError("invalid sizing amount") from exc
    if not result.is_finite() or result < 0:
        raise ValueError("invalid sizing amount")
    return result


def equal_sleeve_cap(initial_cash, fund_count):
    """冻结初始等权上限，沿用 half-even 的分位舍入。"""
    initial = _decimal(initial_cash)
    if initial <= 0 or type(fund_count) is not int or fund_count <= 0:
        raise ValueError("invalid equal sleeve scope")
    with localcontext(ALLOCATION_CONTEXT):
        return (initial / fund_count).quantize(_CENT)


def exact_order_amount(cap, available_cash):
    """按精确现金计算下单金额，向下取分确保不会超过真实余额。"""
    cap = _decimal(cap)
    cash = _decimal(available_cash)
    with localcontext(ALLOCATION_CONTEXT):
        if cap != cap.quantize(_CENT):
            raise ValueError("equal sleeve cap must be whole cents")
        return min(cap, cash.quantize(_CENT, rounding=ROUND_DOWN))
