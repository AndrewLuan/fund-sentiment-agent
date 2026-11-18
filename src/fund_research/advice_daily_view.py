"""从已读取账户一致视图和报告构造逐建议日度反馈，不访问或修改账本。

调用方负责从可信一致视图读取账户、请求及经复算的报告。卖出反馈只关联 FIFO
分配来源批次；暂定价格观察、最终收益及影子假设保留原始限制与未知原因。
"""

import re
from copy import deepcopy
from decimal import Decimal, InvalidOperation, localcontext

from .paper import ALLOCATION_CONTEXT
from .shadow import scenario_identity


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
    shadow_report = report.get("shadow") or {}
    missing = shadow_report.get("missing_database_diagnostics", [])
    if not isinstance(missing, list):
        raise ValueError("invalid missing shadow diagnostics")
    missing_ids = set()
    for diagnostic in missing:
        config = diagnostic["frozen_config"]
        cycle_hash = diagnostic["cycle_sha256"]
        if (
            not isinstance(cycle_hash, str)
            or not re.fullmatch(r"[0-9a-f]{64}", cycle_hash)
            or diagnostic.get("reason") != "shadow_database_unavailable"
        ):
            raise ValueError("invalid missing shadow diagnostic")
        for entry in diagnostic["intents"]:
            intent = entry["intent"]
            account = entry["account_id"]
            if entry.get("status") != "unknown":
                raise ValueError("invalid missing shadow status")
            originals = [
                a.get("intent")
                for a in account_views.get(account, {}).get("state", {}).get("advices", [])
                if (a.get("intent") or {}).get("request_id") == intent.get("request_id")
            ]
            if len(originals) != 1 or originals[0] != intent:
                raise ValueError("missing shadow frozen intent mismatch")
            identity = scenario_identity(account, intent["request_id"], config["version"])
            if identity in missing_ids:
                raise ValueError("duplicate missing shadow diagnostic")
            missing_ids.add(identity)
            matched = [
                x
                for x in strategy
                if x["account_id"] == account and x["request_id"] == intent["request_id"]
            ]
            if len(matched) != 1 or any(
                matched[0].get(k) != intent.get(k) for k in ("fund_code", "action", "prediction_id")
            ):
                raise ValueError("missing shadow diagnostic identity mismatch")
            shadows.append(
                dict(
                    scenario_id=identity,
                    account_id=account,
                    request_id=intent["request_id"],
                    action=intent["action"],
                    fund_code=intent["fund_code"],
                    status="unknown",
                    detail="shadow_database_unavailable",
                    cycle_sha256=cycle_hash,
                    source="missing_database_diagnostic",
                    assumptions={},
                    observations=[],
                    reasons=["shadow_database_unavailable"],
                )
            )
    for scenario in shadow_report.get("scenarios", []):
        scenario_id = scenario.get("id")
        if scenario_id in missing_ids:
            continue
        assumptions = scenario.get("assumptions") or {}
        intent = assumptions.get("intent") or {}
        lookup_failed = False
        if not intent:
            config = scenario.get("frozen_config") or {}
            account = scenario.get("account_id")
            candidates = []
            if isinstance(config, dict) and isinstance(config.get("version"), str):
                for advice in account_views.get(account, {}).get("state", {}).get("advices", []):
                    original = advice.get("intent") or {}
                    try:
                        if (
                            scenario_identity(account, original["request_id"], config["version"])
                            == scenario_id
                        ):
                            candidates.append(original)
                    except (KeyError, TypeError, ValueError):
                        continue
            if len(candidates) == 1 and candidates[0].get("fund_code") == scenario.get("fund_code"):
                intent = candidates[0]
            else:
                lookup_failed = True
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
                status="unknown" if lookup_failed else scenario.get("status", "unknown"),
                order_status="unknown"
                if lookup_failed
                else scenario.get("order_status", "unknown"),
                detail="shadow_intent_unavailable_or_ambiguous"
                if lookup_failed
                else scenario.get("detail"),
                assumptions=deepcopy(assumptions),
                observations=observations,
                reasons=[] if observations else ["daily_feedback_unavailable"],
            )
        )
    for item in strategy:
        matches = [
            x
            for x in shadows
            if x.get("account_id") == item["account_id"]
            and x.get("request_id") == item["request_id"]
        ]
        item["shadow_statuses"] = [
            dict(
                status=x["status"],
                detail=x.get("detail"),
                cycle_sha256=x.get("cycle_sha256"),
                order_status=x.get("order_status", "unknown"),
            )
            for x in matches
        ]
    return dict(
        strategy=strategy,
        shadow=shadows,
        supervision_enabled=bool(daily.get("enabled", False)),
        errors=deepcopy(daily.get("errors", [])),
    )
