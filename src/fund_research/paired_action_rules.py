"""计算 NAV 意图及配对研究的买入概率门控；纯函数不提交订单。"""

import math


def _probability(value):
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and 0 <= value <= 1
    )


def nav_intent(p_up, *, buy_threshold, sell_threshold):
    """按现有上下阈值返回买入、卖出或持有意图。"""
    if (
        not all(_probability(x) for x in (p_up, buy_threshold, sell_threshold))
        or sell_threshold >= buy_threshold
    ):
        raise ValueError("invalid NAV probability or thresholds")
    if p_up >= buy_threshold:
        return "buy"
    if p_up <= sell_threshold:
        return "sell"
    return "hold"


def paired_candidate_intent(p_up, q, *, buy_threshold, sell_threshold, min_net_profit_probability):
    """仅 NAV 买入意图接受条件净盈利概率门控。"""
    if not _probability(min_net_profit_probability):
        raise ValueError("invalid net profit probability threshold")
    action = nav_intent(p_up, buy_threshold=buy_threshold, sell_threshold=sell_threshold)
    if action != "buy":
        return dict(nav_action=action, action=action, reason="nav_threshold")
    if not _probability(q):
        return dict(nav_action="buy", action="unknown", reason="net_profit_probability_unavailable")
    if q < min_net_profit_probability:
        return dict(nav_action="buy", action="hold", reason="net_profit_gate_not_met")
    return dict(nav_action="buy", action="buy", reason="net_profit_gate_met")
