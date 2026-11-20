# 功能概述：比较到账影子案例上的候选动作与原建议的逐建议净收益。
# 主要职责：compare_paid_actions 使用冻结阈值，对相同买入或卖出建议计算日期等权净收益差。
# 代码库关系：输入复用 paid_shadow_future_evaluation.evaluate 的 paired_cases；
# 买入净利及卖出相对持有差额由原到账研究入口计算。
# 输入输出与副作用：纯计算，不读取账本或更改策略；调用方负责核验政策、案例身份及时间。
# 结果用于同例研究，账户资金约束、覆盖完整性和策略采用另行核验。

from collections import defaultdict
from datetime import date
from decimal import Decimal, InvalidOperation, localcontext

_TARGETS = {"buy": "paid_buy_net_profit", "sell": "paid_sell_minus_holding_control_net_profit"}


def _decimal(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise ValueError("finite numeric value required")
    try:
        result = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("finite numeric value required") from exc
    if not result.is_finite():
        raise ValueError("finite numeric value required")
    return result


def compare_paid_actions(cases, *, action, threshold):
    """对相同已到账案例计算候选相对原建议的日期等权平均净收益差。"""
    if action not in _TARGETS or not isinstance(cases, list):
        raise ValueError("valid action and case list required")
    cutoff = _decimal(threshold)
    if not Decimal(0) <= cutoff <= Decimal(1):
        raise ValueError("probability threshold outside range")
    per_day = defaultdict(list)
    rows, seen = [], set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("case must be an object")
        identity = case.get("binding_id")
        target_date = case.get("target_date")
        if not isinstance(identity, str) or not identity or identity in seen:
            raise ValueError("invalid or duplicate binding identity")
        if (
            not isinstance(target_date, str)
            or date.fromisoformat(target_date).isoformat() != target_date
        ):
            raise ValueError("invalid target date")
        if case.get("action") != action or case.get("target") != _TARGETS[action]:
            raise ValueError("case target or action mismatch")
        probability = _decimal(case.get("model_probability"))
        if not Decimal(0) <= probability <= Decimal(1):
            raise ValueError("model probability outside range")
        value = _decimal(case.get("net_value_exact"))
        # 买入净利和卖出相对持有差额均以执行原建议为参照；改为等待的差值为其相反数。
        follow = probability >= cutoff
        difference = Decimal(0) if follow else value.copy_negate()
        rows.append(
            {
                "binding_id": identity,
                "target_date": target_date,
                "candidate_action": "follow_advice" if follow else "wait",
                "net_difference_exact": str(difference),
                "account_advice_status": case.get("account_advice_status", "unknown"),
                "source_overlap": case.get("source_overlap", "unknown"),
            }
        )
        seen.add(identity)
        per_day[target_date].append(difference)
    if not rows:
        return {"status": "waiting", "reason": "no_paired_cases", "cases": []}
    with localcontext() as context:
        context.prec = 28
        daily = {day: sum(values, Decimal(0)) / len(values) for day, values in per_day.items()}
        mean = sum(daily.values(), Decimal(0)) / len(daily)
    return {
        "status": "observed",
        "action": action,
        "target": _TARGETS[action],
        "threshold": str(cutoff),
        "case_count": len(rows),
        "date_count": len(daily),
        "net_difference_equal_date_decimal": str(mean),
        "date_net_differences_decimal": {day: str(daily[day]) for day in sorted(daily)},
        "cases": rows,
        "scope": "paired_per_advice_not_portfolio",
        "main_strategy_authorized": False,
    }
