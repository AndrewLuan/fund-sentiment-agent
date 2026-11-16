"""只读对账审阅过的公司行为与模拟账户批次；覆盖始终未知。

审阅内容和来源时间是调用方声明，核对结果描述本地记录，不认证公告语义。
持周期锁与账本锁，前后重读账户及原件；外部文件仍由调用方控制。
"""

from decimal import Decimal, InvalidOperation, localcontext

from . import corporate_action_review as reviews
from .daily_supervision import read_account_snapshots
from .paper import ALLOCATION_CONTEXT, CashDividend, PaperStore, _close, _day, _instant


def _digest(value):
    return reviews._digest(value)


def _check_dividend(state, buy_id, content, now):
    """对单一审阅声明核对登记、权益和模拟到账。"""
    event = content["event"]
    expected_keys = {
        "type",
        "event_id",
        "record_date",
        "ex_date",
        "payment_date",
        "amount_per_unit",
    }
    if set(event) != expected_keys or event["type"] != "cash_dividend":
        raise ValueError("unsupported dividend review fields")
    scope = content["scope"]
    expected = CashDividend.model_validate(
        dict(
            event_id=event["event_id"],
            fund_code=scope["fund_code"],
            source_url=content["announcement"]["url"],
            source_sha256=content["announcement"]["file"]["sha256"],
            observed_at=content["announcement"]["observed_at"],
            record_date=event["record_date"],
            ex_date=event["ex_date"],
            payment_date=event["payment_date"],
            amount_per_unit=event["amount_per_unit"],
            entitlement_basis="confirmation_date_no_share_conversions",
            payment_basis="simulated_payment_date_close",
            rounding_basis="exact_decimal_no_channel_rounding",
        )
    )
    if not _day(scope["from_date"]) <= expected.record_date <= _day(scope["through_date"]):
        raise ValueError("dividend outside review scope")
    found = [
        d
        for d in state.get("cash_dividends", [])
        if d.get("event", {}).get("fund_code") == scope["fund_code"]
        and d.get("event", {}).get("event_id") == event["event_id"]
    ]
    if len(found) != 1:
        raise ValueError("dividend registration missing or ambiguous")
    entry = found[0]
    actual = CashDividend.model_validate(entry["event"])
    if actual != expected:
        raise ValueError("dividend registration mismatch")
    entitlement = PaperStore._confirmed_units(state, scope["fund_code"], expected.record_date, now)
    old = dict(entry["entitlement"])
    old.pop("calculated_at", None)
    current = dict(entitlement)
    current.pop("calculated_at", None)
    if old != current:
        raise ValueError("entitlement reconstruction mismatch")
    lots = PaperStore._dividend_lot_entitlement(state, entitlement)
    if lots.get("status") != "known" or lots != entry["lot_entitlement"]:
        raise ValueError("lot entitlement unavailable or changed")
    matches = [x for x in lots["lots"] if x.get("buy_order_id") == buy_id]
    if len(matches) > 1:
        raise ValueError("ambiguous lot entitlement")
    units = Decimal(matches[0]["units_exact"]) if matches else Decimal(0)
    if not units.is_finite() or units < 0:
        raise ValueError("invalid lot units")
    with localcontext(ALLOCATION_CONTEXT):
        amount = units * expected.amount_per_unit
        total = Decimal(entitlement["units_exact"]) * expected.amount_per_unit
    if total != Decimal(entry["amount_exact"]):
        raise ValueError("dividend amount mismatch")
    registered = _instant(entry["registered_at"])
    if registered > now or registered < _instant(expected.observed_at):
        raise ValueError("invalid registration time")
    status = entry["status"]
    recognized, paid = entry.get("recognized_at"), entry.get("paid_at")
    if recognized and _instant(recognized) < _close(expected.ex_date):
        raise ValueError("recognition before ex date close")
    if paid and _instant(paid) < _close(expected.payment_date):
        raise ValueError("payment before payment date close")
    if status == "registered" and recognized is None and paid is None:
        payment = "pending"
    elif (
        status == "receivable"
        and recognized
        and paid is None
        and registered <= _instant(recognized) <= now
    ):
        payment = "pending"
    elif (
        status == "paid"
        and recognized
        and paid
        and registered <= _instant(recognized) <= _instant(paid) <= now
    ):
        payment = "paid"
    else:
        raise ValueError("invalid dividend status or timing")
    return dict(status=payment, units_exact=str(units), amount_exact=str(amount))


def reconcile_batch(live_session, account_id, buy_order_id):
    """只读对账；发现任一视图变化时拒绝整次结果。"""
    if (
        account_id not in ("frequency", "sentiment")
        or not isinstance(buy_order_id, str)
        or not buy_order_id
    ):
        raise ValueError("explicit strategy batch required")
    with live_session.lock:
        with live_session.ledger.lock:
            now = _instant(live_session.clock())
            first = reviews.replay_reviews(live_session.ledger)
            state = read_account_snapshots(live_session.paper.path, account_id)["state"]
            if (
                state.get("account_id") != account_id
                or state.get("policy", {}).get("kind") == "shadow"
            ):
                raise ValueError("invalid account identity")
            buys = [
                o
                for o in state["orders"]
                if o.get("order_id") == buy_order_id and o.get("side") == "buy"
            ]
            if len(buys) != 1:
                raise ValueError("buy order missing or ambiguous")
            fund = buys[0]["fund_code"]
            events = {e["event_id"]: e for e in first["events"]}
            related = [
                events[r["event_id"]]
                for r in first["reviews"]
                if events[r["event_id"]]["content"]["scope"]["account_id"] == account_id
                and events[r["event_id"]]["content"]["scope"]["fund_code"] == fund
            ]
            claims = [
                e["content"]["event"].get("event_id")
                for e in related
                if e["action"] == "review" and e["content"]["event"].get("type") == "cash_dividend"
            ]
            conversion_present = any(
                e["content"]["scope"]["fund_code"] == fund
                and e["content"]["event"].get("type") == "share_conversion"
                for e in (events[r["event_id"]] for r in first["reviews"])
            )
            output = []
            for reference in first["reviews"]:
                item = events[reference["event_id"]]
                content = item["content"]
                scope = content["scope"]
                if scope["account_id"] != account_id or scope["fund_code"] != fund:
                    continue
                row = dict(
                    review_id=item["review_id"],
                    event_id=item["event_id"],
                    status="unknown",
                    reason=reference["reason"],
                )
                if reference["reason"] == "review_replayed_coverage_unverified":
                    try:
                        kind = content["event"].get("type")
                        if kind == "share_conversion":
                            row["reason"] = "share_conversion_unhandled"
                        elif kind == "cash_dividend":
                            if conversion_present:
                                raise ValueError("share conversion impact unknown")
                            if claims.count(content["event"].get("event_id")) != 1:
                                raise ValueError("ambiguous dividend reviews")
                            row.update(
                                _check_dividend(state, buy_order_id, content, now), reason=None
                            )
                        else:
                            row["reason"] = "event_type_unknown"
                    except (
                        KeyError,
                        TypeError,
                        ValueError,
                        InvalidOperation,
                        AttributeError,
                    ) as exc:
                        row["reason"] = f"{type(exc).__name__}: {exc}"
                output.append(row)
            unreviewed = [
                d.get("event", {}).get("event_id")
                for d in state.get("cash_dividends", [])
                if d.get("event", {}).get("fund_code") == fund
                and d.get("event", {}).get("event_id") not in claims
            ]
            second = reviews.replay_reviews(live_session.ledger)
            state_after = read_account_snapshots(live_session.paper.path, account_id)["state"]
            finished = _instant(live_session.clock())
            if (
                finished < now
                or _digest(first) != _digest(second)
                or _digest(state) != _digest(state_after)
            ):
                raise ValueError("account, review, source or clock changed during reconciliation")
            return dict(
                account_id=account_id,
                buy_order_id=buy_order_id,
                fund_code=fund,
                generated_at=finished.isoformat(),
                events=output,
                unreviewed_dividend_event_ids=unreviewed,
                overall_coverage="unknown",
            )
