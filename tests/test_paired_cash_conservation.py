"""在临时模拟账户核对现金、费用和状态篡改。"""

import json
import socket
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Context, Decimal, localcontext

import pytest

from fund_research.paired_cash_conservation import _replay_unambiguous, audit_cash_conservation
from fund_research.paper import ALLOCATION_CONTEXT, PaperStore


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic test attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


def state(store):
    with store._connect() as db:
        return json.loads(db.execute("SELECT state FROM accounts WHERE id='a'").fetchone()[0])


def test_buy_confirmation_sale_and_payment_conserve_cash(tmp_path):
    now = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "paper.db", clock=lambda: now[0])
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0.01",
        redemption_fee_bands=[dict(fee_rate="0.015")],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=2,
    )
    store.create_account("a", "A", "101", {"kind": "paired"})
    store.submit_order("a", "buy", "f", "buy", "2026-11-04", rules, amount="101")
    assert audit_cash_conservation("a", state(store), now[0])["cash_exact"] == "0"
    now[0] = datetime(2026, 11, 4, 13, tzinfo=timezone.utc)
    history = [dict(fund_code="f", nav_date="2026-11-04", nav="1", observed_at=now[0].isoformat())]
    store.advance(history)
    assert audit_cash_conservation("a", state(store), now[0])["fees_exact"] == "1"
    now[0] = datetime(2026, 11, 5, 13, tzinfo=timezone.utc)
    store.advance(history)
    audit_cash_conservation("a", state(store), now[0])
    store.submit_order("a", "sell", "f", "sell", "2026-11-06", rules, units="100")
    now[0] = datetime(2026, 11, 6, 13, tzinfo=timezone.utc)
    history.append(
        dict(fund_code="f", nav_date="2026-11-06", nav="1", observed_at=now[0].isoformat())
    )
    store.advance(history)
    assert audit_cash_conservation("a", state(store), now[0])["cash_exact"] == "0"
    now[0] = datetime(2026, 11, 10, 13, tzinfo=timezone.utc)
    store.advance(history)
    final = state(store)
    result = audit_cash_conservation("a", final, now[0])
    assert Decimal(result["cash_exact"]) == Decimal("98.5") and Decimal(
        result["fees_exact"]
    ) == Decimal("2.5")
    for field in ("cash", "fees_paid"):
        damaged = deepcopy(final)
        damaged[field] = "9"
        with pytest.raises(ValueError, match="cash or accumulated fees mismatch"):
            audit_cash_conservation("a", damaged, now[0])
    damaged = deepcopy(final)
    damaged["lots"][0]["units"] = "5"
    with pytest.raises(ValueError, match="lot balance mismatch"):
        audit_cash_conservation("a", damaged, now[0])
    damaged = deepcopy(final)
    damaged["orders"][1]["fee"] = "0"
    with pytest.raises(ValueError, match="sale total mismatch"):
        audit_cash_conservation("a", damaged, now[0])


def test_paid_dividend_and_unavailable_event_order(tmp_path):
    now = [datetime(2026, 11, 3, 13, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "paper.db", clock=lambda: now[0])
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0",
        redemption_fee_bands=[dict(fee_rate="0")],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=2,
    )
    store.create_account("a", "A", 100, {"kind": "paired", "distribution_mode": "cash"})
    store.submit_order("a", "buy", "f", "buy", "2026-11-04", rules, amount=100)
    now[0] = datetime(2026, 11, 5, 13, tzinfo=timezone.utc)
    history = [dict(fund_code="f", nav_date="2026-11-04", nav="1", observed_at=now[0].isoformat())]
    store.advance(history)
    event = dict(
        event_id="synthetic",
        fund_code="f",
        source_url="https://example.org/a",
        source_sha256="a" * 64,
        observed_at=now[0].isoformat(),
        record_date="2026-11-05",
        ex_date="2026-11-06",
        payment_date="2026-11-10",
        amount_per_unit="0.1",
        entitlement_basis="confirmation_date_no_share_conversions",
        payment_basis="simulated_payment_date_close",
        rounding_basis="exact_decimal_no_channel_rounding",
    )
    store.register_cash_dividend("a", event)
    now[0] = datetime(2026, 11, 6, 13, tzinfo=timezone.utc)
    store.advance(history)
    assert Decimal(audit_cash_conservation("a", state(store), now[0])["cash_exact"]) == 0
    now[0] = datetime(2026, 11, 10, 13, tzinfo=timezone.utc)
    store.advance(history)
    saved = state(store)
    assert Decimal(audit_cash_conservation("a", saved, now[0])["cash_exact"]) == 10
    damaged = deepcopy(saved)
    damaged["cash_dividends"][0]["amount_exact"] = "20"
    with pytest.raises(ValueError, match="dividend total mismatch"):
        audit_cash_conservation("a", damaged, now[0])
    damaged = deepcopy(saved)
    damaged["cash_dividends"][0]["paid_at"] = damaged["orders"][0]["submitted_at"]
    with pytest.raises(ValueError):
        audit_cash_conservation("a", damaged, now[0])


def test_different_payment_precision_fails_decimal28_replay(tmp_path):
    now = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "paper.db", clock=lambda: now[0])
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0",
        redemption_fee_bands=[dict(fee_rate="0")],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=2,
    )
    store.create_account("a", "A", "100000", {"kind": "paired"})
    store.submit_order("a", "buy", "f", "buy", "2026-11-04", rules, amount="50000")
    now[0] = datetime(2026, 11, 5, 13, tzinfo=timezone.utc)
    history = [
        dict(fund_code="f", nav_date="2026-11-04", nav="1.87", observed_at=now[0].isoformat())
    ]
    store.advance(history)
    units = state(store)["lots"][0]["units"]
    store.submit_order("a", "sell", "f", "sell", "2026-11-06", rules, units=units)
    now[0] = datetime(2026, 11, 6, 13, tzinfo=timezone.utc)
    history.append(
        dict(
            fund_code="f",
            nav_date="2026-11-06",
            nav="2.8449999999999998",
            observed_at=now[0].isoformat(),
        )
    )
    store.advance(history)
    now[0] = datetime(2026, 11, 10, 13, tzinfo=timezone.utc)
    with localcontext(Context(prec=10)):
        store.advance(history)
    with pytest.raises(ValueError, match="cash or accumulated fees mismatch"):
        audit_cash_conservation("a", state(store), now[0])


def test_equal_time_sales_accept_only_if_every_order_has_same_decimal_outcome(tmp_path):
    from datetime import timedelta

    now = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "paper.db", clock=lambda: now[0])
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0",
        redemption_fee_bands=[dict(fee_rate="0")],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=2,
    )
    store.create_account("a", "A", "100000", {"kind": "paired"})
    store.submit_order("a", "buy-f", "f", "buy", "2026-11-04", rules, amount="50000")
    now[0] += timedelta(seconds=1)
    store.submit_order("a", "buy-g", "g", "buy", "2026-11-04", rules, amount="50000")
    now[0] = datetime(2026, 11, 5, 13, tzinfo=timezone.utc)
    history = [
        dict(fund_code=code, nav_date="2026-11-04", nav=price, observed_at=now[0].isoformat())
        for code, price in (("f", "1.87"), ("g", "0.61"))
    ]
    store.advance(history)
    for lot in state(store)["lots"]:
        store.submit_order(
            "a",
            f"sell-{lot['fund_code']}",
            lot["fund_code"],
            "sell",
            "2026-11-06",
            rules,
            units=lot["units"],
        )
        now[0] += timedelta(seconds=1)
    now[0] = datetime(2026, 11, 6, 13, tzinfo=timezone.utc)
    history.extend(
        dict(fund_code=code, nav_date="2026-11-06", nav=price, observed_at=now[0].isoformat())
        for code, price in (("f", "1.90"), ("g", "0.58"))
    )
    store.advance(history)
    now[0] = datetime(2026, 11, 10, 13, tzinfo=timezone.utc)
    store.advance(history)
    result = state(store)
    sales = [order for order in result["orders"] if order["side"] == "sell"]
    assert len(sales) == 2 and all(order["status"] == "paid" for order in sales)
    assert sales[0]["paid_recorded_at"] == sales[1]["paid_recorded_at"]
    proof = audit_cash_conservation("a", result, now[0])
    assert proof["cash_exact"] == result["cash"]
    assert proof["equal_time_order_authentication"] == "unknown"
    assert proof["equal_time_replay_status"] == "all_possible_orders_have_same_outcome"

    # 每种顺序都有效，但不同顺序产生不同的 28 位舍入结果。
    with localcontext(ALLOCATION_CONTEXT):
        with pytest.raises(ValueError, match="cash event order unavailable"):
            _replay_unambiguous(
                Decimal("0"),
                [(now[0], Decimal("1e28")), (now[0], Decimal("6")), (now[0], Decimal("6"))],
            )
        with pytest.raises(ValueError, match="cash event order unavailable"):
            _replay_unambiguous(Decimal("0"), [(now[0], Decimal("1"))] * 9)
