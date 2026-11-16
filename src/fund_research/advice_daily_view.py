"""从已读取账户一致视图和报告构造逐建议日度反馈，不访问或修改账本。

调用方负责从可信一致视图读取账户、请求及经复算的报告。卖出反馈只关联 FIFO
分配来源批次；暂定价格观察、最终收益及影子假设保留原始限制与未知原因。
"""

from copy import deepcopy
from decimal import Decimal, InvalidOperation, localcontext

from .paper import ALLOCATION_CONTEXT


def _observations(entries, account_id, key, identities):
    rows = []
    for entry in entries:
        result = entry.get("result") or {}
        if entry.get("account_id") != account_id or result.get(key) not in identities:
            continue
        rows.append(deepcopy(entry))
    return rows


def _same_units(a, b):
    try:
        left, right = Decimal(str(a)), Decimal(str(b))
        return left.is_finite() and right.is_finite() and left > 0 and left == right
    except (InvalidOperation, ValueError, TypeError):
        return False


def _sell_allocations(order, orders):
    """核对已执行卖单的来源、精确份额及金额守恒。"""
    with localcontext(ALLOCATION_CONTEXT):
        try:
            units = Decimal(str(order["units"]))
            allocations = order["allocations"]
            if (
                not units.is_finite()
                or units <= 0
                or not isinstance(allocations, list)
                or not allocations
            ):
                raise ValueError("invalid sell units")
            total = Decimal(0)
            seen = set()
            for allocation in allocations:
                buy_id = allocation["buy_order_id"]
                if (
                    not isinstance(buy_id, str)
                    or not buy_id
                    or buy_id in seen
                    or allocation.get("initial_holding_id")
                ):
                    raise ValueError("invalid lot identity")
                seen.add(buy_id)
                matches = [
                    o
                    for o in orders
                    if o.get("order_id") == buy_id
                    and o.get("side") == "buy"
                    and o.get("fund_code") == order.get("fund_code")
                ]
                if len(matches) != 1:
                    raise ValueError("buy lot unavailable")
                qty, gross, fee, net = (
                    Decimal(str(allocation[k]))
                    for k in ("units_exact", "gross_exact", "fee_exact", "net_exact")
                )
                cost = allocation.get("allocated_cost_exact")
                if (
                    any(not v.is_finite() or v < 0 for v in (qty, gross, fee, net))
                    or qty == 0
                    or gross - fee != net
                ):
                    raise ValueError("invalid allocation")
                if cost is not None and (
                    not Decimal(str(cost)).is_finite() or Decimal(str(cost)) < 0
                ):
                    raise ValueError("invalid allocation cost")
                total += qty
            if total != units:
                raise ValueError("sell units mismatch")
            return deepcopy(allocations), seen
        except (KeyError, TypeError, ValueError, InvalidOperation, ArithmeticError):
            return None, set()


def build_advice_view(account_views, report):
    """输出每条策略建议及独立影子场景；输入不一致时保持未知。"""
    if not isinstance(account_views, dict) or not isinstance(report, dict):
        raise ValueError("account views and report required")
    daily = report.get("daily_supervision") or {}
    strategy, shadows = [], []
    for account_id, view in account_views.items():
        if account_id not in ("frequency", "sentiment"):
            raise ValueError("explicit strategy account required")
        state = view["state"]
        if state.get("account_id") != account_id or state.get("policy", {}).get("kind") == "shadow":
            raise ValueError("account identity mismatch")
        requests = view.get("requests", [])
        orders = state.get("orders", [])
        for advice in state.get("advices", []):
            intent = advice.get("intent") or {}
            request_id = intent.get("request_id")
            item = dict(
                account_id=account_id,
                request_id=request_id,
                prediction_id=intent.get("prediction_id"),
                fund_code=intent.get("fund_code"),
                action=intent.get("action"),
                advice_status=advice.get("status", "unknown"),
                advice_reason=advice.get("reason"),
                order=None,
                buy_lot_allocations=[],
                observations=[],
                status="unknown",
                reasons=[],
            )
            matches = [r for r in requests if r.get("request") == request_id]
            if not matches and (
                intent.get("action") == "hold" or advice.get("status") in ("blocked", "skipped")
            ):
                item["status"] = advice.get("status", "unknown")
                strategy.append(item)
                continue
            if len(matches) != 1:
                item["reasons"].append("request_unavailable_or_ambiguous")
            else:
                request = matches[0]
                matching_orders = [
                    o for o in orders if o.get("order_id") == request.get("order_id")
                ]
                if len(matching_orders) != 1:
                    item["reasons"].append("order_unavailable_or_ambiguous")
                else:
                    order = matching_orders[0]
                    payload = request.get("payload") or {}
                    if (
                        advice.get("status") != "submitted"
                        or (advice.get("result") or {}).get("status") != "submitted"
                        or (advice.get("result") or {}).get("order_id") != order.get("order_id")
                        or order.get("fund_code") != intent.get("fund_code")
                        or order.get("side") != intent.get("action")
                        or order.get("prediction_id") != intent.get("prediction_id")
                        or order.get("execution_date") != intent.get("execution_date")
                        or (
                            intent.get("action") == "sell"
                            and not _same_units(payload.get("units"), order.get("units"))
                        )
                        or any(
                            payload.get(k) != order.get(k)
                            for k in (
                                "fund_code",
                                "side",
                                "prediction_id",
                                "execution_date",
                                "rules",
                                "amount",
                            )
                        )
                    ):
                        item["reasons"].append("order_identity_mismatch")
                    else:
                        item["order"] = deepcopy(order)
                        item["status"] = order.get("status", "unknown")
                        if intent.get("action") == "buy":
                            ids = {order["order_id"]}
                        elif intent.get("action") == "sell":
                            if order.get("status") == "pending":
                                ids = set()
                                item["reasons"].append("sell_allocation_pending")
                            else:
                                allocations, ids = _sell_allocations(order, orders)
                                if allocations is None:
                                    item["order"] = None
                                    item["status"] = "unknown"
                                    item["reasons"].append("sell_allocation_unknown")
                                else:
                                    item["buy_lot_allocations"] = allocations
                        else:
                            ids = set()
                        item["observations"] = _observations(
                            daily.get("strategy", []), account_id, "buy_order_id", ids
                        )
            if not item["observations"]:
                item["reasons"].append("daily_feedback_unavailable")
            strategy.append(item)
    for scenario in (report.get("shadow") or {}).get("scenarios", []):
        scenario_id = scenario.get("id")
        assumptions = scenario.get("assumptions") or {}
        intent = assumptions.get("intent") or {}
        observations = _observations(
            daily.get("shadow", []), scenario_id, "account_id", {scenario_id}
        )
        observations += [
            deepcopy(entry)
            for entry in daily.get("shadow_sell", [])
            if entry.get("account_id") == scenario_id
        ]
        shadows.append(
            dict(
                scenario_id=scenario_id,
                account_id=scenario.get("account_id"),
                request_id=intent.get("request_id"),
                action=intent.get("action"),
                fund_code=scenario.get("fund_code"),
                status=scenario.get("status", "unknown"),
                detail=scenario.get("detail"),
                assumptions=deepcopy(assumptions),
                observations=observations,
                reasons=[] if observations else ["daily_feedback_unavailable"],
            )
        )
    return dict(
        strategy=strategy,
        shadow=shadows,
        supervision_enabled=bool(daily.get("enabled", False)),
        errors=deepcopy(daily.get("errors", [])),
    )
