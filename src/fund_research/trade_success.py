"""对 daily_supervision 返回的快照做离线逐买入批次盈亏统计。

summarize 接收调用方从同一数据库一致视图读取的账户状态和快照列表，核验
快照内账户、订单、时间及 policy，按每个买入订单的实际采集时间选择最新版本。
按当前方法及冻结输入重新计算并核对指纹，只统计已完整平仓到账、无未知原因且 final_profit_exact 有限的记录；冲突、缺字段
或账户身份不一致时拒绝整个输入。此模块不读取账户数据库、不发送提醒或修改记录。
"""

import hashlib
from decimal import Decimal, InvalidOperation

from . import daily_supervision, lot_feedback
from .paper import _instant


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
            key = (buy_id, captured)
            content = {k: v for k, v in record.items() if k != "created"}
            if key in seen and seen[key] != content:
                raise ValueError("conflicting records at same capture time")
            seen[key] = content
            prior = latest.get(buy_id)
            if prior is None or captured > prior[0]:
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
        if buy_id in holding:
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
        unresolved=len(buys) - completed - len(holding),
        holding_count=len(holding),
        missing_snapshot_count=len(missing),
        stale_snapshot_count=len(stale),
        threshold_met=(
            len(buys) - completed - len(holding) == 0 and completed >= 20 and wins * 2 > completed
        ),
        captured_from=min(times).isoformat() if times else None,
        captured_to=max(times).isoformat() if times else None,
    )
