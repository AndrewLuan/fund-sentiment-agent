"""离线审计已登记模拟账本的逐买入批次净盈亏。

audit_ledger 使用调用方提供的同一账户一致视图和真实采集时点；按基金重放 PaperStore
的 FIFO 分配，复用 FundRules、交易日、分红权益重建、lot_feedback 和 Decimal 上下文。
全部份额售出、相关赎回和已登记分红到账后，按含申购费成本和扣赎回费净额计算
ledger_profit_exact。持有、待到账及无法核对的批次单列，均不计入完成样本。
输出仅描述本地已登记模拟事件，公司行为覆盖及行情来源认证均为 unknown；不读写账户、
账户总现金和累计费用的守恒未核验；不构造覆盖声明、不改变已有 final_profit
认证口径，也不发送提醒。

_audit_paired_ledger 为已由配对适配器核验身份的专库账户复用相同审计核心；
_audit_shadow_ledger 为已由影子适配器核验身份的专库账户复用相同审计核心；
公开的 audit_ledger 继续只接受普通策略账户，不改变账户胜率的统计范围。
"""

from datetime import datetime, timedelta, timezone
from decimal import Decimal, localcontext

from .lot_feedback import lot_feedback
from .paper import (
    ALLOCATION_CONTEXT,
    CashDividend,
    FundRules,
    PaperStore,
    _close,
    _day,
    _instant,
    _offset,
)
from .trade_success import _pending_payment

_TZ = timezone(timedelta(hours=8))
_PENDING_EXECUTION_FIELDS = (
    "nav",
    "fee",
    "confirm_date",
    "payment_date",
    "available_date",
    "nav_observed_at",
    "executed_recorded_at",
    "confirmed_recorded_at",
    "paid_recorded_at",
    "proceeds",
    "allocations",
    "allocation_policy",
)


def _number(value, *, positive=False):
    amount = Decimal(str(value))
    if not amount.is_finite() or amount < 0 or (positive and amount == 0):
        raise ValueError("invalid decimal amount")
    return amount


def _order_rules(order):
    """核对订单方向与冻结规则许可。"""
    rules = FundRules.model_validate(order["rules"])
    if order["side"] == "buy" and not rules.subscription_allowed:
        raise ValueError("subscription disallowed by frozen rules")
    if order["side"] == "sell" and not rules.redemption_allowed:
        raise ValueError("redemption disallowed by frozen rules")
    return rules


def _order_times(order, now):
    """核对模拟订单时序和规则派生日期，返回冻结规则。"""
    rules = _order_rules(order)
    execution = _day(order["execution_date"])
    submitted = _instant(order["submitted_at"])
    if execution != _offset(submitted.astimezone(_TZ).date(), 1, rules):
        raise ValueError("execution date mismatch")
    observed = _instant(order["nav_observed_at"])
    executed = _instant(order["executed_recorded_at"])
    if not submitted < observed <= executed <= now or observed < _close(execution):
        raise ValueError("execution time mismatch")
    for field, sessions in (
        ("confirm_date", rules.confirmation_sessions),
        ("available_date", rules.redemption_available_sessions),
        ("payment_date", rules.redemption_payment_sessions),
    ):
        if _day(order[field]) != _offset(execution, sessions, rules):
            raise ValueError("order settlement date mismatch")
    if order["status"] in ("confirmed", "awaiting_payment", "paid"):
        confirmed = _instant(order["confirmed_recorded_at"])
        if not executed <= confirmed <= now or confirmed.astimezone(_TZ).date() < _day(
            order["confirm_date"]
        ):
            raise ValueError("confirmation time mismatch")
    if order["status"] == "paid":
        paid = _instant(order["paid_recorded_at"])
        if not confirmed <= paid <= now or paid.astimezone(_TZ).date() < _day(
            order["payment_date"]
        ):
            raise ValueError("payment time mismatch")
    return rules


def _check_open_buy(state, order, now):
    """区分有效的未成交或待确认买入与损坏的订单状态。"""
    rules = _order_rules(order)
    submitted = _instant(order["submitted_at"])
    if submitted > now or _day(order["execution_date"]) != _offset(
        submitted.astimezone(_TZ).date(), 1, rules
    ):
        raise ValueError("open buy time mismatch")
    amount = _number(order["amount"], positive=True)
    if any(lot.get("buy_order_id") == order["order_id"] for lot in state["lots"]):
        raise ValueError("unconfirmed buy already has lot")
    if order["status"] == "pending":
        if any(order.get(key) is not None for key in (*_PENDING_EXECUTION_FIELDS, "units")):
            raise ValueError("pending buy contains executed values")
    else:
        _order_times(order, now)
        nav = _number(order["nav"], positive=True)
        net = amount / (1 + rules.purchase_fee_rate)
        if (
            _number(order["fee"]) != amount - net
            or _number(order["units"], positive=True) != net / nav
        ):
            raise ValueError("executed buy fee or units mismatch")


def _check_fund(state, fund, now):
    """重放该基金全部已执行卖单，验证 FIFO、费用及批次余额。"""
    orders = state["orders"]
    buys = {o["order_id"]: o for o in orders if o["side"] == "buy" and o["fund_code"] == fund}
    lots = [lot for lot in state["lots"] if lot["fund_code"] == fund]
    fund_orders = [o for o in orders if o["fund_code"] == fund]
    active = [o for o in fund_orders if o.get("status") not in ("confirmed", "paid")]
    if len(active) > 1:
        raise ValueError("multiple active orders for fund")
    for previous, following in zip(fund_orders, fund_orders[1:]):
        field = "confirmed_recorded_at" if previous["side"] == "buy" else "paid_recorded_at"
        if previous["status"] != ("confirmed" if previous["side"] == "buy" else "paid") or _instant(
            previous[field]
        ) > _instant(following["submitted_at"]):
            raise ValueError("prior order not settled before next submission")
    for buy in buys.values():
        if buy.get("status") in ("pending", "executed"):
            _check_open_buy(state, buy, now)
        elif buy.get("status") != "confirmed":
            raise ValueError("invalid fund buy status")
    if state.get("initial_holding", {}).get("fund_code") == fund:
        raise ValueError("initial holding basis unavailable")
    balances = {}
    for lot in lots:
        buy_id = lot.get("buy_order_id")
        if not buy_id or buy_id in balances or buy_id not in buys or lot.get("initial_holding_id"):
            raise ValueError("invalid lot identity")
        buy = buys[buy_id]
        if buy["status"] != "confirmed":
            raise ValueError("lot buy not confirmed")
        rules = _order_times(buy, now)
        amount = _number(buy["amount"], positive=True)
        nav = _number(buy["nav"], positive=True)
        net = amount / (1 + rules.purchase_fee_rate)
        units = net / nav
        if (
            _number(buy["fee"]) != amount - net
            or _number(buy["units"], positive=True) != units
            or _number(lot["initial_units_exact"], positive=True) != units
            or _number(lot["initial_cost_exact"], positive=True) != amount
            or lot["confirm_date"] != buy["confirm_date"]
            or lot["available_date"] != buy["available_date"]
        ):
            raise ValueError("buy fee or lot basis mismatch")
        balances[buy_id] = [units, amount, lot, buy]
    if any(o["status"] == "confirmed" and bid not in balances for bid, o in buys.items()):
        raise ValueError("confirmed buy missing lot")
    indexed = [
        (i, o) for i, o in enumerate(orders) if o["fund_code"] == fund and o["side"] == "sell"
    ]
    executed, pending = [], []
    for index, order in indexed:
        if order["status"] == "pending":
            rules = _order_rules(order)
            submitted = _instant(order["submitted_at"])
            if (
                submitted > now
                or _day(order["execution_date"])
                != _offset(submitted.astimezone(_TZ).date(), 1, rules)
                or order.get("amount") is not None
                or any(order.get(field) is not None for field in _PENDING_EXECUTION_FIELDS)
            ):
                raise ValueError("invalid pending sale")
            _number(order["units"], positive=True)
            pending.append(order)
            continue
        if order["status"] not in ("executed", "awaiting_payment", "paid"):
            raise ValueError("invalid sale status")
        executed.append((index, order))
    executed.sort(key=lambda item: (_instant(item[1]["executed_recorded_at"]), item[0]))
    for _, order in executed:
        rules = _order_times(order, now)
        if order.get("allocation_policy") != "fifo_decimal28_half_even_v1":
            raise ValueError("sale allocation policy mismatch")
        allocations = order["allocations"]
        if not isinstance(allocations, list) or not allocations:
            raise ValueError("sale allocations unavailable")
        remaining = _number(order["units"], positive=True)
        nav = _number(order["nav"], positive=True)
        submitted = _instant(order["submitted_at"])
        index = 0
        fee_sum = net_sum = Decimal(0)
        for lot in lots:
            buy_id = lot["buy_order_id"]
            units, cost, _, buy = balances[buy_id]
            if remaining == 0:
                break
            if (
                units == 0
                or _instant(buy["confirmed_recorded_at"]) > submitted
                or _day(lot["available_date"]) > submitted.astimezone(_TZ).date()
            ):
                continue
            if index >= len(allocations):
                raise ValueError("incomplete FIFO allocation")
            item = allocations[index]
            take = min(units, remaining)
            allocated_cost = cost if take == units else cost * take / units
            days = (_day(order["confirm_date"]) - _day(lot["confirm_date"])).days
            if days < 0:
                raise ValueError("negative holding period")
            band = next(
                b for b in rules.redemption_fee_bands if b.max_days is None or days < b.max_days
            )
            gross = take * nav
            fee = gross * band.fee_rate
            net = gross - fee
            if (
                item.get("buy_order_id") != buy_id
                or item.get("initial_holding_id") is not None
                or _number(item["units_exact"], positive=True) != take
                or _number(item["allocated_cost_exact"]) != allocated_cost
                or _number(item["gross_exact"]) != gross
                or _number(item["fee_exact"]) != fee
                or _number(item["net_exact"]) != net
                or _number(item["fee_rate"]) != band.fee_rate
                or item["holding_days"] != days
                or Decimal(str(item["price_pnl_before_distributions_exact"]))
                != net - allocated_cost
            ):
                raise ValueError("sale FIFO allocation or fee mismatch")
            balances[buy_id][0] -= take
            balances[buy_id][1] -= allocated_cost
            remaining -= take
            fee_sum += fee
            net_sum += net
            index += 1
        if (
            remaining != 0
            or index != len(allocations)
            or _number(order["fee"]) != fee_sum
            or _number(order["proceeds"]) != net_sum
        ):
            raise ValueError("sale total mismatch")
    for units, cost, lot, _ in balances.values():
        if _number(lot["units"]) != units or _number(lot["cost_remaining_exact"]) != cost:
            raise ValueError("lot balance mismatch")
    if pending:
        order = pending[0]
        submitted = _instant(order["submitted_at"])
        if fund_orders[-1] is not order:
            raise ValueError("pending sale is not last fund order")
        available = sum(
            (
                units
                for units, _, lot, buy in balances.values()
                if _instant(buy["confirmed_recorded_at"]) <= submitted
                and _day(lot["available_date"]) <= submitted.astimezone(_TZ).date()
            ),
            Decimal(0),
        )
        if _number(order["units"], positive=True) > available:
            raise ValueError("pending sale exceeds available units")
    return balances


def _dividends(state, fund, buy_id, now):
    """复用 PaperStore 重建已登记现金分红归属，检查模拟确认及到账。"""
    total = Decimal(0)
    pending = False
    seen = set()
    for entry in state.get("cash_dividends", []):
        raw = entry["event"]
        if raw["fund_code"] != fund:
            continue
        event = CashDividend.model_validate(raw)
        if event.event_id in seen:
            raise ValueError("duplicate dividend identity")
        seen.add(event.event_id)
        entitlement = PaperStore._confirmed_units(state, fund, event.record_date, now)
        old, current = dict(entry["entitlement"]), dict(entitlement)
        old.pop("calculated_at", None)
        current.pop("calculated_at", None)
        if old != current:
            raise ValueError("dividend entitlement mismatch")
        lots = PaperStore._dividend_lot_entitlement(state, entitlement)
        if lots.get("status") != "known" or lots != entry["lot_entitlement"]:
            raise ValueError("dividend lot entitlement mismatch")
        matching = [lot for lot in lots["lots"] if lot.get("buy_order_id") == buy_id]
        if len(matching) > 1:
            raise ValueError("ambiguous dividend lot")
        units = _number(matching[0]["units_exact"]) if matching else Decimal(0)
        amount = units * event.amount_per_unit
        if (
            _number(entry["amount_exact"])
            != _number(entitlement["units_exact"]) * event.amount_per_unit
        ):
            raise ValueError("dividend total mismatch")
        registered = _instant(entry["registered_at"])
        if not _instant(event.observed_at) <= registered <= now:
            raise ValueError("dividend registration time mismatch")
        recognized = _instant(entry["recognized_at"]) if entry.get("recognized_at") else None
        paid = _instant(entry["paid_at"]) if entry.get("paid_at") else None
        status = entry["status"]
        if status == "registered" and recognized is None and paid is None:
            pass
        elif status == "receivable" and recognized and paid is None:
            if not max(registered, _close(event.ex_date)) <= recognized <= now:
                raise ValueError("dividend recognition time mismatch")
        elif status == "paid" and recognized and paid:
            if not max(
                registered, _close(event.ex_date)
            ) <= recognized <= paid <= now or paid < _close(event.payment_date):
                raise ValueError("dividend payment time mismatch")
        else:
            raise ValueError("invalid dividend state")
        if units:
            if status == "paid":
                total += amount
            else:
                pending = True
    return total, pending


def audit_ledger(account_id, state, as_of):
    """返回单账户逐批次状态和仅基于可核对已结清样本的暂定统计。"""
    return _audit_ledger(account_id, state, as_of, paired=False)


def _audit_paired_ledger(account_id, state, as_of):
    """对调用方已验证专库身份的配对账户复用逐批审计。"""
    return _audit_ledger(account_id, state, as_of, paired=True)


def _audit_shadow_ledger(account_id, state, as_of):
    """对调用方已验证专库身份的影子账户复用逐批审计。"""
    return _audit_ledger(account_id, state, as_of, paired=False, shadow=True)


def _audit_ledger(account_id, state, as_of, *, paired, shadow=False):
    """按要求的账户种类运行共享 FIFO、费用及到账核验。"""
    if not isinstance(as_of, (str, datetime)):
        raise ValueError("invalid audit timestamp")
    now = _instant(as_of)
    if (
        not isinstance(state, dict)
        or not isinstance(account_id, str)
        or not account_id
        or state.get("account_id") != account_id
    ):
        raise ValueError("account identity mismatch")
    policy = state.get("policy")
    if not isinstance(policy, dict) or (
        policy.get("kind") != "shadow"
        if shadow
        else policy.get("kind") != "paired"
        if paired
        else policy.get("kind") in ("shadow", "paired")
    ):
        raise ValueError("strategy account required")
    try:
        _number(state["initial_cash"], positive=True)
        _number(state["cash"])
        _number(state["fees_paid"])
    except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
        raise ValueError("invalid account cash or fees") from exc
    orders, lots = state.get("orders"), state.get("lots")
    if (
        not isinstance(orders, list)
        or not isinstance(lots, list)
        or not all(isinstance(o, dict) for o in orders)
    ):
        raise ValueError("invalid account ledger")
    identities = [o.get("order_id") for o in orders]
    if any(not isinstance(i, str) or not i for i in identities) or len(set(identities)) != len(
        identities
    ):
        raise ValueError("invalid or duplicate order identity")
    if any(
        o.get("side") not in ("buy", "sell")
        or not isinstance(o.get("fund_code"), str)
        or not o["fund_code"]
        for o in orders
    ):
        raise ValueError("invalid order fund or side")
    buys = [o for o in orders if o["side"] == "buy"]
    checks = {}
    cases = []
    with localcontext(ALLOCATION_CONTEXT):
        for buy in buys:
            buy_id, fund = buy["order_id"], buy["fund_code"]
            case = dict(
                buy_order_id=buy_id,
                fund_code=fund,
                status="unresolved",
                reasons=[],
                ledger_profit_exact=None,
            )
            try:
                if buy["status"] not in ("pending", "executed", "confirmed"):
                    raise ValueError("invalid buy status")
                if fund not in checks:
                    try:
                        checks[fund] = _check_fund(state, fund, now)
                    except (
                        KeyError,
                        TypeError,
                        ValueError,
                        ArithmeticError,
                        AttributeError,
                        StopIteration,
                    ) as exc:
                        checks[fund] = str(exc) or type(exc).__name__
                balances = checks[fund]
                if not isinstance(balances, dict):
                    raise ValueError(balances)
                if buy["status"] in ("pending", "executed"):
                    case["status"] = "holding"
                    cases.append(case)
                    continue
                remaining = balances[buy_id][0]
                if remaining > 0:
                    case["status"] = "holding"
                    cases.append(case)
                    continue
                feedback = lot_feedback(state, buy_id, now, now.astimezone(_TZ).date(), None, None)
                allowed = {"event_coverage_unknown", "dividend_recognition_pending"}
                if set(feedback["reasons"]) - allowed:
                    raise ValueError("feedback incomplete: " + ", ".join(feedback["reasons"]))
                sale_pending = any(s["status"] != "paid" for s in feedback["sales"])
                if sale_pending and not _pending_payment(buy_id, buy, state):
                    raise ValueError("pending payment cannot be verified")
                dividend, dividend_pending = _dividends(state, fund, buy_id, now)
                if sale_pending or dividend_pending:
                    case["status"] = "pending_payment"
                else:
                    paid = _number(feedback["sale_paid_exact"])
                    cost = _number(feedback["initial_cost_exact"], positive=True)
                    case.update(status="completed", ledger_profit_exact=str(paid + dividend - cost))
            except (
                KeyError,
                TypeError,
                ValueError,
                ArithmeticError,
                AttributeError,
                StopIteration,
            ) as exc:
                case["reasons"] = [str(exc) or type(exc).__name__]
            cases.append(case)
    completed = [c for c in cases if c["status"] == "completed"]
    wins = sum(Decimal(c["ledger_profit_exact"]) > 0 for c in completed)
    return dict(
        account_id=account_id,
        as_of=now.isoformat(),
        scope="registered_simulated_ledger",
        corporate_action_coverage="unknown",
        price_source_authentication="unknown",
        payment_evidence="simulated_order_and_dividend_state",
        account_totals_consistency="not_verified",
        batches=cases,
        summary=dict(
            completed=len(completed),
            profitable=wins,
            holding=sum(c["status"] == "holding" for c in cases),
            pending_payment=sum(c["status"] == "pending_payment" for c in cases),
            unresolved=sum(c["status"] == "unresolved" for c in cases),
        ),
    )
