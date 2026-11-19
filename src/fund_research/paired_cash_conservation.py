"""审计配对模拟账户的现金和费用守恒。

复用批次审计验证 FIFO、费用、确认与分红，再按订单提交和模拟到账时间
重放现金。调用方负责验证账户初始身份、订单请求、净值来源和写后观察。
"""

from decimal import Decimal, localcontext
from itertools import groupby

from . import ledger_net_audit as audit
from .paper import ALLOCATION_CONTEXT, _instant


def _replay_unambiguous(initial, events):
    """逐时刻重放；同一时刻的全部可行顺序必须给出同一个精确余额。"""
    balance = initial
    for _, group_iter in groupby(
        sorted(events, key=lambda item: item[0]), key=lambda item: item[0]
    ):
        group = list(group_iter)
        if len(group) > 8:
            raise ValueError("cash event order unavailable")
        states = {0: {balance}}
        full = (1 << len(group)) - 1
        for mask in range(full + 1):
            for current in states.get(mask, ()):
                for index, (_, delta) in enumerate(group):
                    if mask & (1 << index):
                        continue
                    after = current + delta
                    if after < 0:
                        raise ValueError("cash event order unavailable")
                    states.setdefault(mask | (1 << index), set()).add(after)
        outcomes = states.get(full, set())
        if len(outcomes) != 1:
            raise ValueError("cash event order unavailable")
        balance = next(iter(outcomes))
    return balance


def audit_cash_conservation(account_id, state, as_of):
    """核验账本内的模拟现金守恒；来源与时间的独立认证保持未知。"""
    now = _instant(as_of)
    if state.get("account_id") != account_id or state.get("policy", {}).get("kind") != "paired":
        raise ValueError("paired account identity required")
    if state.get("initial_holding"):
        raise ValueError("initial holding cash basis unavailable")
    orders, dividends = state.get("orders"), state.get("cash_dividends", [])
    if not isinstance(orders, list) or not isinstance(dividends, list):
        raise ValueError("account ledger invalid")
    ids = [order["order_id"] for order in orders]
    if len(ids) != len(set(ids)) or any(not isinstance(x, str) or not x for x in ids):
        raise ValueError("duplicate order identity")
    events, fee_events = [], []
    with localcontext(ALLOCATION_CONTEXT):
        funds = (
            {o["fund_code"] for o in orders}
            | {d["event"]["fund_code"] for d in dividends}
            | {lot["fund_code"] for lot in state.get("lots", [])}
        )
        for fund in funds:
            audit._check_fund(state, fund, now)
            # This also validates every dividend for the fund, including zero entitlements.
            audit._dividends(state, fund, "", now)
        for index, order in enumerate(orders):
            side, status = order["side"], order["status"]
            if side == "buy":
                if status not in {"pending", "executed", "confirmed"}:
                    raise ValueError("buy status invalid")
                submitted = _instant(order["submitted_at"])
                amount = audit._number(order["amount"], positive=True)
                events.append((submitted, "buy", index, -amount))
            elif side == "sell":
                if status not in {"pending", "executed", "awaiting_payment", "paid"}:
                    raise ValueError("sale status invalid")
                if status == "paid":
                    events.append(
                        (
                            _instant(order["paid_recorded_at"]),
                            "sale",
                            index,
                            audit._number(order["proceeds"]),
                        )
                    )
            else:
                raise ValueError("order side invalid")
            if status != "pending":
                fee_events.append(
                    (_instant(order["executed_recorded_at"]), index, audit._number(order["fee"]))
                )
        for index, entry in enumerate(dividends):
            if entry["status"] == "paid":
                events.append(
                    (
                        _instant(entry["paid_at"]),
                        "dividend",
                        index,
                        audit._number(entry["amount_exact"]),
                    )
                )
        if any(t > now for t, *_ in events) or any(t > now for t, *_ in fee_events):
            raise ValueError("cash event in the future")
        cash = _replay_unambiguous(
            audit._number(state["initial_cash"], positive=True),
            [(time, delta) for time, _, _, delta in events],
        )
        fees = _replay_unambiguous(Decimal(0), [(time, amount) for time, _, amount in fee_events])
        if cash != audit._number(state["cash"]) or fees != audit._number(state["fees_paid"]):
            raise ValueError("cash or accumulated fees mismatch")
    return {
        "status": "consistent_under_assumed_context",
        "cash_exact": str(cash),
        "fees_exact": str(fees),
        "price_source_authentication": "unknown",
        "independent_time_authentication": "unknown",
        "initial_account_authentication": "caller_verified",
        "cash_context_assumption": "decimal28_half_even",
        "equal_time_order_authentication": "unknown",
        "equal_time_replay_status": "all_possible_orders_have_same_outcome",
        "historical_decimal_context_authentication": "unknown",
    }
