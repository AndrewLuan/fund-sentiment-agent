"""逐买入批次的当前账本反馈，供离线监督使用。

lot_feedback 接收 PaperStore 账户状态快照、买入订单 ID、快照获取时间、净值记录和
调用者提供的现金分红和份额折算覆盖声明；返回各项金额、订单和事件依据，以及未知原因。计算复用
paper 的 Decimal 上下文和时间解析；它不读写账户、不回溯重建过去的账本，也不验证
外部覆盖声明的真实性。暂定价格观察仅使用净值、已知赎回净额和成本，
分红、折算及剩余份额未来赎回费用仍需核实，不参与最终胜率。
"""

from datetime import timedelta, timezone
from decimal import Decimal, localcontext

from .paper import ALLOCATION_CONTEXT, _close, _day, _instant


def lot_feedback(state, buy_order_id, snapshot_at, valuation_date, nav, coverage):
    """计算当前快照中一个买入批次的价值；缺少证据时收益为 None。"""
    now = _instant(snapshot_at)
    valuation_day = _day(valuation_date)
    orders = state["orders"]
    for order in orders:
        for key in (
            "submitted_at",
            "executed_recorded_at",
            "confirmed_recorded_at",
            "paid_recorded_at",
        ):
            if order.get(key) and _instant(order[key]) > now:
                raise ValueError("snapshot predates recorded order state")
    for dividend in state.get("cash_dividends", []):
        for key in ("registered_at", "recognized_at", "paid_at"):
            if dividend.get(key) and _instant(dividend[key]) > now:
                raise ValueError("snapshot predates recorded dividend state")
    buy = next((o for o in orders if o["order_id"] == buy_order_id and o["side"] == "buy"), None)
    if buy is None:
        raise ValueError("buy order not found")
    result = {
        "account_id": state["account_id"],
        "buy_order_id": buy_order_id,
        "snapshot_at": now.isoformat(),
        "valuation_date": valuation_day.isoformat(),
        "buy_status": buy["status"],
        "nav": None,
        "sales": [],
        "dividends": [],
        "reasons": [],
        "provisional_price_profit_before_distributions_conversions_future_exit_fees_exact": None,
        "provisional_price_direction": "unknown",
        "estimated_profit_before_exit_fee_exact": None,
        "final_profit_exact": None,
    }
    reasons = result["reasons"]
    if valuation_day > now.astimezone(timezone(timedelta(hours=8))).date():
        reasons.append("valuation_date_future")
    if buy["status"] != "confirmed":
        reasons.append("buy_not_confirmed")
        return result
    if (
        not buy.get("executed_recorded_at")
        or not buy.get("confirmed_recorded_at")
        or not buy.get("execution_date")
    ):
        reasons.append("buy_time_unknown")
        return result
    lots = [lot for lot in state["lots"] if lot.get("buy_order_id") == buy_order_id]
    if len(lots) != 1:
        reasons.append("lot_identity_unknown")
        return result
    lot = lots[0]
    fund = buy["fund_code"]
    with localcontext(ALLOCATION_CONTEXT):
        remaining = Decimal(lot["units"])
        if not remaining.is_finite() or remaining < 0:
            reasons.append("lot_units_invalid")
            return result
        result["remaining_units_exact"] = str(remaining)
        cost_value = lot.get("initial_cost_exact")
        if cost_value is None or lot.get("cost_remaining_exact") is None:
            reasons.append("cost_unknown")
        else:
            initial = Decimal(cost_value)
            left_cost = Decimal(lot["cost_remaining_exact"])
            if not initial.is_finite() or not left_cost.is_finite() or initial < 0 or left_cost < 0:
                reasons.append("cost_invalid")
                cost_value = None
            else:
                result["initial_cost_exact"] = str(initial)
        sold = Decimal(0)
        receivable = Decimal(0)
        paid = Decimal(0)
        allocated_cost = Decimal(0)
        allocated_units = Decimal(0)
        for order in orders:
            if (
                order["fund_code"] != fund
                or order["side"] != "sell"
                or order["status"] == "pending"
            ):
                continue
            allocations = order.get("allocations")
            if not allocations:
                reasons.append("sale_allocation_unknown")
                continue
            try:
                if order["status"] not in ("executed", "awaiting_payment", "paid"):
                    raise ValueError("invalid sale status")
                for a in allocations:
                    for key in ("units_exact", "gross_exact", "fee_exact", "net_exact"):
                        n = Decimal(a[key])
                        if not n.is_finite() or n < 0:
                            raise ValueError("invalid allocation")
                    if a.get("allocated_cost_exact") is not None:
                        n = Decimal(a["allocated_cost_exact"])
                        if not n.is_finite() or n < 0:
                            raise ValueError("invalid allocation cost")
                if (
                    sum((Decimal(a["units_exact"]) for a in allocations), Decimal(0))
                    != Decimal(order["units"])
                    or sum((Decimal(a["fee_exact"]) for a in allocations), Decimal(0))
                    != Decimal(order["fee"])
                    or sum((Decimal(a["net_exact"]) for a in allocations), Decimal(0))
                    != Decimal(order["proceeds"])
                    or any(
                        Decimal(a["gross_exact"]) - Decimal(a["fee_exact"])
                        != Decimal(a["net_exact"])
                        for a in allocations
                    )
                ):
                    reasons.append("sale_allocation_mismatch")
                    continue
                for a in allocations:
                    if a.get("buy_order_id") == buy_order_id:
                        if not order.get("execution_date"):
                            reasons.append("sale_date_unknown")
                        elif _day(order["execution_date"]) > valuation_day:
                            reasons.append("sale_after_valuation_date")
                        sold += Decimal(a["net_exact"])
                        if order["status"] == "paid":
                            paid += Decimal(a["net_exact"])
                        else:
                            receivable += Decimal(a["net_exact"])
                        required = (
                            ["executed_recorded_at"]
                            + (
                                ["confirmed_recorded_at"]
                                if order["status"] in ("awaiting_payment", "paid")
                                else []
                            )
                            + (["paid_recorded_at"] if order["status"] == "paid" else [])
                        )
                        if any(not order.get(k) for k in required):
                            reasons.append("sale_time_unknown")
                        allocated_units += Decimal(a["units_exact"])
                        if a.get("allocated_cost_exact") is None:
                            reasons.append("sale_cost_unknown")
                        else:
                            allocated_cost += Decimal(a["allocated_cost_exact"])
                        result["sales"].append(
                            {
                                "order_id": order["order_id"],
                                "status": order["status"],
                                "allocation": dict(a),
                                "executed_recorded_at": order.get("executed_recorded_at"),
                                "confirmed_recorded_at": order.get("confirmed_recorded_at"),
                                "paid_recorded_at": order.get("paid_recorded_at"),
                            }
                        )
            except (KeyError, ValueError, ArithmeticError):
                reasons.append("sale_allocation_invalid")
        if "sale_allocation_unknown" not in reasons and "sale_allocation_invalid" not in reasons:
            if remaining + allocated_units != Decimal(buy["units"]):
                reasons.append("units_mismatch")
            if (
                cost_value is not None
                and lot.get("cost_remaining_exact") is not None
                and "sale_cost_unknown" not in reasons
            ):
                if allocated_cost + Decimal(lot["cost_remaining_exact"]) != Decimal(cost_value):
                    reasons.append("cost_mismatch")
        result["sale_net_exact"] = str(sold)
        result["sale_receivable_exact"] = str(receivable)
        result["sale_paid_exact"] = str(paid)
        price_reasons = list(reasons)
        distributions = Decimal(0)
        dividend_unpaid = False
        for dividend in state.get("cash_dividends", []):
            event = dividend["event"]
            if event["fund_code"] != fund:
                continue
            entitlement = dividend.get("lot_entitlement", {})
            if entitlement.get("status") != "known":
                reasons.append("dividend_entitlement_unknown")
                continue
            shares = sum(
                (
                    Decimal(x["units_exact"])
                    for x in entitlement["lots"]
                    if x.get("buy_order_id") == buy_order_id
                ),
                Decimal(0),
            )
            amount = shares * Decimal(event["amount_per_unit"])
            result["dividends"].append(
                {
                    "event_id": event["event_id"],
                    "status": dividend["status"],
                    "units_exact": str(shares),
                    "amount_exact": str(amount),
                    "registered_at": dividend.get("registered_at"),
                    "recognized_at": dividend.get("recognized_at"),
                    "paid_at": dividend.get("paid_at"),
                }
            )
            if not shares:
                continue
            if dividend["status"] in ("receivable", "paid"):
                if not event.get("ex_date"):
                    reasons.append("dividend_date_unknown")
                elif _day(event["ex_date"]) > valuation_day:
                    reasons.append("dividend_after_valuation_date")
                distributions += amount
                if dividend["status"] == "receivable":
                    dividend_unpaid = True
                if (
                    not dividend.get("registered_at")
                    or not dividend.get("recognized_at")
                    or (dividend["status"] == "paid" and not dividend.get("paid_at"))
                ):
                    reasons.append("dividend_time_unknown")
            elif dividend["status"] != "registered":
                reasons.append("dividend_status_unknown")
            elif not event.get("ex_date"):
                reasons.append("dividend_date_unknown")
            else:
                reasons.append("dividend_recognition_pending")
        result["dividend_recognized_exact"] = str(distributions)
        if (
            not coverage
            or coverage.get("fund_code") != fund
            or coverage.get("complete") is not True
            or not coverage.get("source")
            or not coverage.get("from_date")
            or not coverage.get("through_date")
            or not coverage.get("observed_at")
        ):
            reasons.append("event_coverage_unknown")
        elif _instant(coverage["observed_at"]) > now or (
            _day(coverage["from_date"]) > _day(buy["execution_date"])
            or _day(coverage["through_date"]) < now.astimezone(timezone(timedelta(hours=8))).date()
        ):
            reasons.append("event_coverage_incomplete")
        else:
            result["coverage"] = dict(coverage)
            if not {"cash_dividend", "share_conversion"}.issubset(
                set(coverage.get("event_types", []))
            ):
                reasons.append("event_types_coverage_incomplete")
            if coverage.get("share_conversion_verified") is not True:
                reasons.append("share_conversion_unverified")
            if coverage.get("share_conversion_unhandled") is not False:
                reasons.append("share_conversion_unhandled_or_unknown")
        nav_reason_start = len(reasons)
        value = None
        if remaining == 0:
            value = Decimal(0)
        elif not nav:
            reasons.append("nav_unknown")
        elif not nav.get("observed_at") or not nav.get("nav_date"):
            reasons.append("nav_time_unknown")
        elif (
            nav.get("fund_code") != fund
            or _instant(nav["observed_at"]) > now
            or _instant(nav["observed_at"]) < _close(valuation_day)
            or _day(nav["nav_date"]) != valuation_day
            or valuation_day < _day(buy["execution_date"])
            or _day(nav["nav_date"])
            > _instant(nav["observed_at"]).astimezone(timezone(timedelta(hours=8))).date()
        ):
            reasons.append("nav_invalid")
        else:
            price = Decimal(str(nav["nav"]))
            if not price.is_finite() or price <= 0:
                reasons.append("nav_invalid")
            else:
                value = remaining * price
                result["nav"] = dict(nav)
        result["market_value_exact"] = str(value) if value is not None else None
        price_reasons.extend(reasons[nav_reason_start:])
        if not price_reasons and value is not None and cost_value is not None:
            price_profit = value + sold - Decimal(cost_value)
            result[
                "provisional_price_profit_before_distributions_conversions_future_exit_fees_exact"
            ] = str(price_profit)
            result["provisional_price_direction"] = (
                "positive" if price_profit > 0 else "negative" if price_profit < 0 else "zero"
            )
        if not reasons and value is not None:
            profit = str(value + sold + distributions - Decimal(cost_value))
            if remaining:
                result["estimated_profit_before_exit_fee_exact"] = profit
            elif receivable or dividend_unpaid:
                result["estimated_profit_before_exit_fee_exact"] = profit
            else:
                result["final_profit_exact"] = profit
    result["reasons"] = list(dict.fromkeys(reasons))
    return result
