"""离线计算影子假设持仓的卖出价格观察。

sell_feedback 读取 ShadowStore 的当前状态、初始持仓身份、采集时间、估值日、
已观察净值及事件覆盖声明；复用 PaperStore 的时间解析和 Decimal 分配上下文。
返回卖款状态、分配、剩余市值及不含分红、折算和未来退出费用的价格观察。
声明和持仓历史由调用方提供，函数不认证来源、不写账本、不重建过去快照；
当前假设创建前的分红权益无法验证，最终收益始终保留未知。
"""

from datetime import timedelta, timezone
from decimal import Decimal, localcontext

from .paper import ALLOCATION_CONTEXT, FundRules, _close, _day, _instant, _offset


def sell_feedback(state, initial_holding_id, snapshot_at, valuation_date, nav, coverage):
    """对当前影子状态计算可追溯价格观察，缺失依据时返回原因。"""
    now, day = _instant(snapshot_at), _day(valuation_date)
    result = dict(
        account_id=state.get("account_id"),
        initial_holding_id=initial_holding_id,
        snapshot_at=now.isoformat(),
        valuation_date=day.isoformat(),
        sales=[],
        reasons=[],
        price_reasons=[],
        final_profit_exact=None,
        nav=None,
        provisional_price_direction="unknown",
        provisional_price_profit_before_distributions_conversions_future_exit_fees_exact=None,
        continue_holding_price_difference_before_distributions_conversions_exit_fees_exact=None,
    )
    reasons, price_reasons = result["reasons"], result["price_reasons"]
    if state.get("policy", {}).get("kind") != "shadow":
        raise ValueError("shadow account required")
    initial = state.get("initial_holding", {})
    if initial.get("initial_holding_id") != initial_holding_id:
        raise ValueError("initial holding identity mismatch")
    lots = [x for x in state.get("lots", []) if x.get("initial_holding_id") == initial_holding_id]
    if len(lots) != 1 or lots[0].get("fund_code") != initial.get("fund_code"):
        reasons.append("initial_lot_unknown")
        return result
    lot, fund = lots[0], initial["fund_code"]
    if day > now.astimezone(timezone(timedelta(hours=8))).date():
        price_reasons.append("valuation_date_future")
    try:
        created = _instant(initial["created_at"])
        if created > now:
            reasons.append("initial_time_unknown")
            result["price_reasons"].append("initial_time_unknown")
            return result
        if day < created.astimezone(timezone(timedelta(hours=8))).date():
            price_reasons.append("valuation_before_holding_creation")
        try:
            initial_observed = _instant(initial["observed_at"])
            initial_price = Decimal(str(initial["nav"]))
            if (
                initial.get("fund_code") != fund
                or not isinstance(initial.get("nav_source"), str)
                or not initial["nav_source"].strip()
                or not initial_price.is_finite()
                or initial_price <= 0
                or initial_observed < _close(_day(initial["nav_date"]))
                or _day(initial["nav_date"])
                > initial_observed.astimezone(timezone(timedelta(hours=8))).date()
                or initial_observed > created
            ):
                raise ValueError("invalid initial NAV")
        except (KeyError, TypeError, ValueError, ArithmeticError, AttributeError):
            price_reasons.append("initial_nav_unknown_or_invalid")
    except (KeyError, TypeError, ValueError, AttributeError):
        price_reasons.append("initial_time_unknown")
    with localcontext(ALLOCATION_CONTEXT):
        try:
            original, remaining, cost = (
                Decimal(str(x)) for x in (initial["units"], lot["units"], initial["cost"])
            )
            if (
                any(not x.is_finite() or x < 0 for x in (original, remaining, cost))
                or original <= 0
                or remaining > original
            ):
                raise ValueError("invalid initial holding")
            if (
                Decimal(str(lot["initial_units_exact"])) != original
                or Decimal(str(lot["initial_cost_exact"])) != cost
            ):
                raise ValueError("initial holding mismatch")
        except (KeyError, TypeError, ValueError, ArithmeticError):
            reasons.append("initial_amount_unknown")
            return result
        result.update(
            initial_assumption=dict(initial),
            initial_cost_exact=str(cost),
            remaining_units_exact=str(remaining),
        )
        left, net, receivable, paid, cost_left = original, Decimal(0), Decimal(0), Decimal(0), cost
        for order in state.get("orders", []):
            if order.get("fund_code") != fund or order.get("side") != "sell":
                continue
            status = order.get("status")
            if status == "pending":
                try:
                    if _instant(order["submitted_at"]) > now:
                        raise ValueError("future submission")
                    result["sales"].append(
                        dict(order_id=order["order_id"], status=status, allocations=[])
                    )
                except (KeyError, TypeError, ValueError, AttributeError):
                    price_reasons.append("sale_time_unknown")
                    result["sales"].append(
                        dict(order_id=order.get("order_id"), status="unknown", allocations=[])
                    )
                continue
            try:
                if (
                    status not in ("executed", "awaiting_payment", "paid")
                    or order.get("allocation_policy") != "fifo_decimal28_half_even_v1"
                ):
                    raise ValueError("unknown sale state or policy")
                required = (
                    ["submitted_at", "nav_observed_at", "executed_recorded_at"]
                    + (["confirmed_recorded_at"] if status in ("awaiting_payment", "paid") else [])
                    + (["paid_recorded_at"] if status == "paid" else [])
                )
                if any(not order.get(k) for k in required):
                    raise ValueError("missing sale time")
                moments = [_instant(order[k]) for k in required]
                if any(moment > now for moment in moments) or moments != sorted(moments):
                    raise ValueError("invalid sale time sequence")
                execution_day = _day(order["execution_date"])
                rules = FundRules.model_validate(order["rules"])
                if _day(order["confirm_date"]) != _offset(
                    execution_day, rules.confirmation_sessions, rules
                ):
                    raise ValueError("sale confirmation date mismatch")
                if (
                    execution_day > day
                    or _instant(order["nav_observed_at"]) < _close(execution_day)
                    or _instant(order["nav_observed_at"]) <= _instant(order["submitted_at"])
                ):
                    raise ValueError("sale observation or valuation mismatch")
                allocations = order["allocations"]
                if not allocations:
                    raise ValueError("missing allocation")
                order_left, fee_total, net_total = Decimal(order["units"]), Decimal(0), Decimal(0)
                selected = []
                for a in allocations:
                    if (
                        a.get("initial_holding_id") != initial_holding_id
                        or a.get("buy_order_id") is not None
                    ):
                        raise ValueError("unknown allocation source")
                    units, gross, fee, proceeds, rate, allocated = (
                        Decimal(str(a[k]))
                        for k in (
                            "units_exact",
                            "gross_exact",
                            "fee_exact",
                            "net_exact",
                            "fee_rate",
                            "allocated_cost_exact",
                        )
                    )
                    price = Decimal(str(order["nav"]))
                    if (
                        any(
                            not x.is_finite() or x < 0
                            for x in (units, gross, fee, proceeds, rate, allocated, price)
                        )
                        or units <= 0
                        or price <= 0
                        or rate > 1
                    ):
                        raise ValueError("invalid allocation")
                    if units * price != gross or gross * rate != fee or gross - fee != proceeds:
                        raise ValueError("allocation arithmetic mismatch")
                    days = (_day(order["confirm_date"]) - _day(initial["confirm_date"])).days
                    bands = rules.redemption_fee_bands
                    band = next(b for b in bands if b.max_days is None or days < b.max_days)
                    if a["holding_days"] != days or rate != band.fee_rate:
                        raise ValueError("holding days or fee rate mismatch")
                    left -= units
                    cost_left -= allocated
                    order_left -= units
                    if left < 0 or cost_left < 0 or order_left < 0:
                        raise ValueError("allocation exceeds holding")
                    fee_total += fee
                    net_total += proceeds
                    selected.append(dict(a))
                if (
                    order_left != 0
                    or fee_total != Decimal(order["fee"])
                    or net_total != Decimal(order["proceeds"])
                ):
                    raise ValueError("allocation totals mismatch")
                net += net_total
                if status == "paid":
                    paid += net_total
                else:
                    receivable += net_total
                result["sales"].append(
                    dict(
                        order_id=order["order_id"],
                        status=status,
                        allocations=selected,
                        nav=order.get("nav"),
                        nav_observed_at=order.get("nav_observed_at"),
                        executed_recorded_at=order.get("executed_recorded_at"),
                        confirmed_recorded_at=order.get("confirmed_recorded_at"),
                        paid_recorded_at=order.get("paid_recorded_at"),
                    )
                )
            except (KeyError, TypeError, ValueError, ArithmeticError, AttributeError):
                price_reasons.append("sale_allocation_or_time_unknown")
                result["sales"].append(
                    dict(order_id=order.get("order_id"), status="unknown", allocations=[])
                )
        try:
            lot_cost = Decimal(str(lot.get("cost_remaining_exact")))
            if (
                not lot_cost.is_finite()
                or lot_cost < 0
                or left != remaining
                or cost_left != lot_cost
            ):
                price_reasons.append("holding_conservation_unknown")
        except (ValueError, TypeError, ArithmeticError):
            price_reasons.append("holding_conservation_unknown")
        result.update(
            sale_net_exact=str(net),
            sale_receivable_exact=str(receivable),
            sale_paid_exact=str(paid),
        )
        value = None
        try:
            observed = _instant(nav["observed_at"])
            price = Decimal(str(nav["nav"]))
            if (
                nav["fund_code"] != fund
                or _day(nav["nav_date"]) != day
                or observed > now
                or observed < _close(day)
                or not price.is_finite()
                or price <= 0
            ):
                raise ValueError("invalid nav")
            result["nav"] = dict(nav)
            value = remaining * price
            result["continue_holding_price_value_exact"] = str(original * price)
        except (KeyError, TypeError, ValueError, ArithmeticError, AttributeError):
            price_reasons.append("nav_unknown_or_invalid")
        result["remaining_market_value_exact"] = str(value) if value is not None else None
        if value is not None and not price_reasons:
            profit = value + net - cost
            result[
                "provisional_price_profit_before_distributions_conversions_future_exit_fees_exact"
            ] = str(profit)
            result["provisional_price_direction"] = (
                "positive" if profit > 0 else "negative" if profit < 0 else "zero"
            )
            result[
                "continue_holding_price_difference_before_distributions_conversions_exit_fees_exact"
            ] = str(value + net - original * price)
    reasons.extend(price_reasons)
    reasons.append("pre_creation_dividend_entitlement_unknown")
    if not coverage or coverage.get("complete") is not True:
        reasons.append("event_coverage_unknown")
    result["reasons"] = list(dict.fromkeys(reasons))
    result["price_reasons"] = list(dict.fromkeys(price_reasons))
    return result
