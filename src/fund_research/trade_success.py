"""对 daily_supervision 返回的快照做离线逐买入批次盈亏统计。

summarize 接收调用方从同一数据库一致视图读取的账户状态和快照列表，核验
快照内账户、订单、时间及 policy，按采集时间、估值日期及该日版本选择最新快照。
按当前方法及冻结输入重新计算并核对指纹，只统计已完整平仓到账、无未知原因且 final_profit_exact 有限的记录；冲突、缺字段
或账户身份不一致时拒绝整个输入。此模块不读取账户数据库、不发送提醒或修改记录。
来源字段存在时纳入重算指纹；旧快照可沿用不含来源字段的指纹格式。
"""

import hashlib
from decimal import Decimal, InvalidOperation, localcontext

from . import daily_supervision, lot_feedback
from .paper import ALLOCATION_CONTEXT, _day, _instant


def _pending_payment(buy_id, buy, state):
    """严格核对当前 FIFO 分配，识别完整赎回且有款项待到账的买入批次。"""
    try:
        with localcontext(ALLOCATION_CONTEXT):
            return _pending_payment_decimal(buy_id, buy, state)
    except (KeyError, TypeError, ValueError, InvalidOperation, ArithmeticError, AttributeError):
        return False


def _pending_payment_decimal(buy_id, buy, state):
    try:
        if buy["status"] != "confirmed" or not buy.get("fund_code"):
            return False
        fund = buy["fund_code"]
        lots = [lot for lot in state["lots"] if lot.get("buy_order_id") == buy_id]
        if len(lots) != 1 or lots[0].get("fund_code") != fund:
            return False
        remaining, original = Decimal(str(lots[0]["units"])), Decimal(str(buy["units"]))
        if not remaining.is_finite() or remaining != 0 or not original.is_finite() or original <= 0:
            return False
        left = original
        unpaid = False
        for order in state["orders"]:
            if order.get("side") != "sell" or order.get("fund_code") != fund:
                continue
            status = order.get("status")
            if status == "pending":
                continue
            if status not in ("executed", "awaiting_payment", "paid"):
                return False
            times = ["executed_recorded_at"]
            if status in ("awaiting_payment", "paid"):
                times.append("confirmed_recorded_at")
            if status == "paid":
                times.append("paid_recorded_at")
            if any(not order.get(key) for key in times):
                return False
            moments = [_instant(order[key]) for key in times]
            if moments != sorted(moments):
                return False
            allocations = order.get("allocations")
            if not isinstance(allocations, list) or not allocations:
                return False
            if order.get("allocation_policy") != "fifo_decimal28_half_even_v1":
                return False
            order_left = Decimal(str(order["units"]))
            fee_sum = net_sum = Decimal(0)
            for allocation in allocations:
                source = allocation.get("buy_order_id")
                initial = allocation.get("initial_holding_id")
                if (not isinstance(source, str) or not source) and (
                    not isinstance(initial, str) or not initial
                ):
                    return False
                if source and initial:
                    return False
                if source:
                    candidates = [
                        o
                        for o in state["orders"]
                        if o.get("order_id") == source
                        and o.get("side") == "buy"
                        and o.get("fund_code") == fund
                        and o.get("status") == "confirmed"
                    ]
                    if len(candidates) != 1:
                        return False
                else:
                    candidates = [
                        lot
                        for lot in state["lots"]
                        if lot.get("initial_holding_id") == initial and lot.get("fund_code") == fund
                    ]
                    if len(candidates) != 1:
                        return False
                values = [
                    Decimal(str(allocation[key]))
                    for key in ("units_exact", "gross_exact", "fee_exact", "net_exact")
                ]
                if any(not value.is_finite() or value < 0 for value in values) or values[0] <= 0:
                    return False
                units, gross, fee, net = values
                nav = Decimal(str(order["nav"]))
                rate = Decimal(str(allocation["fee_rate"]))
                if not nav.is_finite() or nav <= 0 or not rate.is_finite() or not 0 <= rate <= 1:
                    return False
                if units * nav != gross or gross * rate != fee or gross - fee != net:
                    return False
                if allocation.get("allocated_cost_exact") is not None:
                    cost = Decimal(str(allocation["allocated_cost_exact"]))
                    if not cost.is_finite() or cost < 0:
                        return False
                order_left -= units
                if order_left < 0:
                    return False
                fee_sum += fee
                net_sum += net
                if source == buy_id:
                    left -= units
                    if left < 0:
                        return False
                    if status != "paid":
                        unpaid = True
            expected = [Decimal(str(order[key])) for key in ("units", "fee", "proceeds")]
            if (
                any(not x.is_finite() or x < 0 for x in expected)
                or order_left != 0
                or (fee_sum, net_sum) != tuple(expected[1:])
            ):
                return False
        return unpaid and left == remaining
    except (KeyError, TypeError, ValueError, InvalidOperation, ArithmeticError, AttributeError):
        return False


def summarize(account_id, records, current_state):
    """返回完成数、盈利数、待核实数、采集时间范围和是否满足提醒阈值。"""
    if not isinstance(account_id, str) or not account_id.strip():
        raise ValueError("explicit account identity required")
    try:
        if current_state["account_id"] != account_id:
            raise ValueError("current account identity mismatch")
        policy = current_state["policy"]
        if not isinstance(policy, dict) or policy.get("kind") == "shadow":
            raise ValueError("shadow or invalid current policy")
        current_orders = current_state["orders"]
        if not isinstance(current_orders, list) or not isinstance(current_state["lots"], list):
            raise ValueError("invalid current ledger")
        ids = [o["order_id"] for o in current_orders]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate current order identity")
        buys = {o["order_id"]: o for o in current_orders if o["side"] == "buy"}
    except (KeyError, TypeError) as exc:
        raise ValueError("invalid current account state") from exc
    latest = {}
    seen = {}
    for record in records:
        try:
            result, state = record["result"], record["inputs"]["state"]
            captured = _instant(record["captured_at"])
            snapshot = _instant(result["snapshot_at"])
            buy_id = result["buy_order_id"]
            policy = state["policy"]
            if not isinstance(policy, dict) or policy.get("kind") == "shadow":
                raise ValueError("shadow or invalid policy")
            if state["account_id"] != account_id or result["account_id"] != account_id:
                raise ValueError("account identity mismatch")
            if not isinstance(buy_id, str) or not buy_id.strip() or captured != snapshot:
                raise ValueError("invalid identity or snapshot time")
            orders = [
                o for o in state["orders"] if o.get("order_id") == buy_id and o.get("side") == "buy"
            ]
            if len(orders) != 1 or buy_id not in buys:
                raise ValueError("buy order identity mismatch")
            if not isinstance(result["reasons"], list):
                raise ValueError("invalid reasons")
            if result["final_profit_exact"] is not None:
                profit = Decimal(str(result["final_profit_exact"]))
                if not profit.is_finite():
                    raise ValueError("nonfinite profit")
            valuation = result["valuation_date"]
            if not isinstance(valuation, str) or _day(valuation).isoformat() != valuation:
                raise ValueError("invalid valuation date")
            version = record["version"]
            if not isinstance(version, int) or isinstance(version, bool) or version < 1:
                raise ValueError("invalid supervision version")
            key = (buy_id, captured, valuation, version)
            content = {k: v for k, v in record.items() if k != "created"}
            if key in seen and seen[key] != content:
                raise ValueError("conflicting records at same capture time")
            seen[key] = content
            prior = latest.get(buy_id)
            if prior is None or (captured, valuation, version) > (
                prior[0],
                prior[1]["result"]["valuation_date"],
                prior[1]["version"],
            ):
                latest[buy_id] = (captured, record)
        except (KeyError, TypeError, InvalidOperation, AttributeError) as exc:
            raise ValueError("invalid supervision record") from exc
    holding = set()
    for buy_id, buy in buys.items():
        if buy.get("status") in ("pending", "executed"):
            holding.add(buy_id)
        elif buy.get("status") == "confirmed":
            lots = [lot for lot in current_state["lots"] if lot.get("buy_order_id") == buy_id]
            if len(lots) == 1:
                try:
                    remaining = Decimal(str(lots[0]["units"]))
                    original = Decimal(str(buy["units"]))
                    if (
                        remaining.is_finite()
                        and original.is_finite()
                        and 0 < remaining <= original
                        and lots[0].get("fund_code") == buy.get("fund_code")
                    ):
                        holding.add(buy_id)
                except (KeyError, ValueError, InvalidOperation):
                    pass
    pending_payment = {
        buy_id for buy_id, buy in buys.items() if _pending_payment(buy_id, buy, current_state)
    }
    completed = wins = 0
    missing = set(buys) - set(latest)
    stale = set()

    def relevant(state, fund):
        return (
            state["policy"],
            [o for o in state["orders"] if o.get("fund_code") == fund],
            [lot for lot in state["lots"] if lot.get("fund_code") == fund],
            [
                d
                for d in state.get("cash_dividends", [])
                if d.get("event", {}).get("fund_code") == fund
            ],
        )

    for buy_id, (_, record) in latest.items():
        snapshot_state = record["inputs"]["state"]
        if buy_id in holding or buy_id in pending_payment:
            continue
        try:
            fund = buys[buy_id]["fund_code"]
            if (
                not isinstance(fund, str)
                or not fund
                or relevant(snapshot_state, fund) != relevant(current_state, fund)
            ):
                stale.add(buy_id)
                continue
        except (KeyError, TypeError, AttributeError):
            stale.add(buy_id)
            continue
        result = record["result"]
        try:
            method = record["method_sha256"]
            if (
                method != daily_supervision._LOADED_METHOD_SHA256
                or daily_supervision._method_hash() != method
            ):
                continue
            inputs = record["inputs"]
            recomputed = lot_feedback.lot_feedback(
                inputs["state"],
                result["buy_order_id"],
                record["captured_at"],
                result["valuation_date"],
                inputs["nav"],
                inputs["coverage"],
            )
            if daily_supervision._json(recomputed) != daily_supervision._json(result):
                continue
            comparable = dict(recomputed)
            comparable.pop("snapshot_at", None)
            content = dict(
                state=inputs["state"],
                nav=inputs["nav"],
                coverage=inputs["coverage"],
                method_sha256=method,
                result=comparable,
            )
            if "source" in inputs:
                content["source"] = inputs["source"]
            fingerprint = hashlib.sha256(
                daily_supervision._json(content).encode("utf-8")
            ).hexdigest()
            if fingerprint != record["fingerprint"]:
                continue
        except (KeyError, TypeError, ValueError, InvalidOperation):
            continue
        if result["final_profit_exact"] is None or result["reasons"]:
            continue
        completed += 1
        wins += Decimal(str(result["final_profit_exact"])) > 0
    times = [value[0] for value in latest.values()]
    return dict(
        account_id=account_id,
        completed=completed,
        profitable=wins,
        unresolved=len(buys) - completed - len(holding) - len(pending_payment),
        pending_payment_count=len(pending_payment),
        holding_count=len(holding),
        missing_snapshot_count=len(missing),
        stale_snapshot_count=len(stale),
        threshold_met=(
            len(buys) - completed - len(holding) - len(pending_payment) == 0
            and completed >= 20
            and wins * 2 > completed
        ),
        captured_from=min(times).isoformat() if times else None,
        captured_to=max(times).isoformat() if times else None,
    )
