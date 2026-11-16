"""用合成净值验证 PaperStore 现金分红的资金守恒、幂等与事务边界。

fixture 创建临时 SQLite 账户和可控时钟，不读取真实账户或访问网络。
测试覆盖公告输入拒绝、未决份额、卖出后的登记权益、旧净值阻断、
除息应收、模拟到账、重开数据库以及跨账户失败回滚。
"""

import json
import sqlite3
from datetime import datetime, timezone
from decimal import localcontext

import pytest

from fund_research.paper import PaperStore


@pytest.fixture
def scenario(tmp_path):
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
    store.create_account("a", "A", 100, {"distribution_mode": "cash"})
    store.submit_order("a", "buy", "f", "buy", "2026-11-04", rules, amount=100)
    now[0] = datetime(2026, 11, 5, 13, tzinfo=timezone.utc)
    history = [dict(fund_code="f", nav_date="2026-11-04", nav="1", observed_at=now[0].isoformat())]
    store.advance(history)
    event = dict(
        event_id="manager-announcement-1",
        fund_code="f",
        source_url="https://example.org/announcement.pdf",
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
    return store, now, history, event, rules


def test_dividend_conserves_equity_and_survives_restart(scenario):
    store, now, history, event, _ = scenario
    registered = store.register_cash_dividend("a", event)
    assert registered["entitlement"]["units_exact"] == "100"
    assert registered["lot_entitlement"]["status"] == "known"
    assert registered["lot_entitlement"]["lots"][0]["units_exact"] == "100"
    assert registered["amount_exact"] == "10.0"
    assert store.register_cash_dividend("a", event) == registered
    assert store.report("a", history)["dividend_receivable"] == 0
    prior_curve = list(store.report("a", history)["equity_curve"])
    now[0] = datetime(2026, 11, 6, 6, tzinfo=timezone.utc)
    store.advance(history)
    assert store.report("a", history)["cash_dividends"][0]["status"] == "registered"
    now[0] = datetime(2026, 11, 6, 13, tzinfo=timezone.utc)
    store.advance(history)
    stale = store.report("a", history)
    assert stale["equity"] is None
    assert stale["total_return"] is None
    assert stale["equity_curve"] == prior_curve
    assert stale["dividend_receivable"] == 10
    assert stale["cash"] == 0
    history.append(
        dict(fund_code="f", nav_date="2026-11-06", nav="0.9", observed_at=now[0].isoformat())
    )
    store.advance(history)
    assert store.report("a", history)["equity"] == 100
    assert store.report("a", history)["total_return"] == 0
    store = PaperStore(store.path, clock=lambda: now[0])
    now[0] = datetime(2026, 11, 10, 6, tzinfo=timezone.utc)
    store.advance(history)
    assert store.report("a", history)["cash"] == 0
    now[0] = datetime(2026, 11, 10, 13, tzinfo=timezone.utc)
    store.advance(history)
    paid = store.report("a", history)
    assert paid["cash"] == 10
    assert paid["dividend_receivable"] == 0
    assert paid["equity"] == 100
    assert paid["cash_dividends"][0]["status"] == "paid"
    store.advance(history)
    registered = store.register_cash_dividend("a", event)
    assert registered["lot_entitlement"]["lots"][0]["units_exact"] == "100"
    assert store.report("a", history) == paid
    assert paid["provisional"]


def test_late_registration_retains_sold_entitlement_and_old_curve(scenario):
    store, now, history, event, rules = scenario
    store.submit_order("a", "sell", "f", "sell", "2026-11-06", rules, units=100)
    now[0] = datetime(2026, 11, 6, 13, tzinfo=timezone.utc)
    history.append(
        dict(fund_code="f", nav_date="2026-11-06", nav="0.9", observed_at=now[0].isoformat())
    )
    store.advance(history)
    assert not store.report("a", history)["positions"]
    old_curve = list(store.report("a", history)["equity_curve"])
    now[0] = datetime(2026, 11, 10, 13, tzinfo=timezone.utc)
    event["observed_at"] = now[0].isoformat()
    store.register_cash_dividend("a", event)
    store.advance(history)
    report = store.report("a", history)
    assert report["cash"] == 100
    assert report["equity"] == 100
    assert report["equity_curve"][: len(old_curve)] == old_curve
    assert report["cash_dividends"][0]["entitlement"]["units_exact"] == "100"


def test_dividend_lot_entitlement_after_partial_sale_and_legacy_sale(scenario):
    store, now, history, event, rules = scenario
    store.submit_order("a", "sell", "f", "sell", "2026-11-06", rules, units=40)
    now[0] = datetime(2026, 11, 6, 13, tzinfo=timezone.utc)
    history.append(
        dict(fund_code="f", nav_date="2026-11-06", nav="1", observed_at=now[0].isoformat())
    )
    store.advance(history)
    now[0] = datetime(2026, 11, 10, 13, tzinfo=timezone.utc)
    store.advance(history)
    event.update(
        record_date="2026-11-09",
        ex_date="2026-11-10",
        payment_date="2026-11-11",
        observed_at=now[0].isoformat(),
    )
    registered = store.register_cash_dividend("a", event)
    assert registered["entitlement"]["units_exact"] == "60"
    assert registered["lot_entitlement"]["lots"][0]["units_exact"] == "60"
    with sqlite3.connect(store.path) as db:
        state = json.loads(db.execute("SELECT state FROM accounts WHERE id='a'").fetchone()[0])
        next(order for order in state["orders"] if order["side"] == "sell").pop("allocations")
        db.execute("UPDATE accounts SET state=? WHERE id='a'", (json.dumps(state),))
    event["event_id"] = "second-reviewed-announcement"
    event["amount_per_unit"] = "0.2"
    legacy = store.register_cash_dividend("a", event)
    assert legacy["amount_exact"] == "12.0"
    assert legacy["lot_entitlement"] == {"status": "unknown", "reason": "missing_sale_allocations"}


def test_dividend_registration_uses_stable_decimal_context(scenario):
    store, _, _, event, _ = scenario
    event["amount_per_unit"] = "0.123456"
    with localcontext() as ctx:
        ctx.prec = 3
        registered = store.register_cash_dividend("a", event)
    assert registered["amount_exact"] == "12.345600"
    assert registered["lot_entitlement"]["status"] == "known"


def test_dividend_tracks_multiple_lots_after_fifo_sale(tmp_path):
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
    store.create_account("a", "A", 200, {"distribution_mode": "cash"})
    first = store.submit_order("a", "buy-1", "f", "buy", "2026-11-04", rules, amount=100)
    now[0] = datetime(2026, 11, 5, 13, tzinfo=timezone.utc)
    history = [dict(fund_code="f", nav_date="2026-11-04", nav="1", observed_at=now[0].isoformat())]
    store.advance(history)
    second = store.submit_order("a", "buy-2", "f", "buy", "2026-11-06", rules, amount=100)
    now[0] = datetime(2026, 11, 9, 13, tzinfo=timezone.utc)
    history.append(
        dict(fund_code="f", nav_date="2026-11-06", nav="2", observed_at=now[0].isoformat())
    )
    store.advance(history)
    store.submit_order("a", "sell", "f", "sell", "2026-11-10", rules, units=120)
    now[0] = datetime(2026, 11, 11, 13, tzinfo=timezone.utc)
    history.append(
        dict(fund_code="f", nav_date="2026-11-10", nav="1", observed_at=now[0].isoformat())
    )
    store.advance(history)
    event = dict(
        event_id="multi-lot",
        fund_code="f",
        source_url="https://example.org/announcement.pdf",
        source_sha256="a" * 64,
        observed_at=now[0].isoformat(),
        record_date="2026-11-11",
        ex_date="2026-11-12",
        payment_date="2026-11-13",
        amount_per_unit="0.1",
        entitlement_basis="confirmation_date_no_share_conversions",
        payment_basis="simulated_payment_date_close",
        rounding_basis="exact_decimal_no_channel_rounding",
    )
    registered = store.register_cash_dividend("a", event)
    assert registered["entitlement"]["units_exact"] == "30"
    assert registered["lot_entitlement"]["lots"] == [
        {"buy_order_id": second["order_id"], "units_exact": "30"}
    ]
    assert first["order_id"] != second["order_id"]
    assert registered["amount_exact"] == "3.0"


@pytest.mark.parametrize(
    "change",
    [
        {"amount_per_unit": "NaN"},
        {"amount_per_unit": "0"},
        {"source_sha256": "fake"},
        {"payment_date": "2026-11-04"},
        {"observed_at": "2026-11-05T13:00:00"},
        {"observed_at": "2026-11-06T13:00:00+00:00"},
        {"record_date": "2026-11-06"},
        {"entitlement_basis": "guess"},
    ],
)
def test_invalid_event_does_not_mutate_account(scenario, change):
    store, _, history, event, _ = scenario
    before = store.report("a", history)
    with pytest.raises(ValueError):
        store.register_cash_dividend("a", dict(event, **change))
    assert store.report("a", history) == before


def test_policy_identity_and_unresolved_orders(scenario):
    store, now, history, event, rules = scenario
    store.create_account("legacy", "Legacy", 100)
    with pytest.raises(ValueError, match="explicit cash"):
        store.register_cash_dividend("legacy", event)
    store.register_cash_dividend("a", event)
    before = store.report("a", history)
    with pytest.raises(ValueError, match="identity reused"):
        store.register_cash_dividend("a", dict(event, amount_per_unit="0.2"))
    assert store.report("a", history) == before
    store.create_account("b", "B", 100, {"distribution_mode": "cash"})
    store.submit_order("b", "buy", "f", "buy", "2026-11-06", rules, amount=100)
    now[0] = datetime(2026, 11, 9, 13, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="unresolved order"):
        store.register_cash_dividend(
            "b", dict(event, record_date="2026-11-09", ex_date="2026-11-09")
        )
    assert store.report("b", history)["cash_dividends"] == []


def test_payment_rollback_across_accounts(scenario, monkeypatch):
    store, now, history, event, _ = scenario
    store.register_cash_dividend("a", event)
    store.create_account("b", "B", 100, {"distribution_mode": "cash"})
    zero = store.register_cash_dividend("b", event)
    assert zero["amount_exact"] == "0.0"
    now[0] = datetime(2026, 11, 10, 13, tzinfo=timezone.utc)
    original = PaperStore._report_state
    before = {key: store.report(key, history) for key in store.accounts()}

    def fail_second(state, rows, clock):
        if state["account_id"] == "b":
            raise RuntimeError("injected report failure")
        return original(state, rows, clock)

    monkeypatch.setattr(PaperStore, "_report_state", staticmethod(fail_second))
    with pytest.raises(RuntimeError, match="injected"):
        store.advance(history)
    monkeypatch.setattr(PaperStore, "_report_state", staticmethod(original))
    assert {key: store.report(key, history) for key in store.accounts()} == before
    store.advance(history)
    assert store.report("a", history)["cash"] == 10
    assert store.report("b", history)["cash"] == 100


def test_unconfirmed_purchase_also_requires_ex_dividend_nav(scenario):
    store, now, history, event, rules = scenario
    store.create_account("b", "B", 100, {"distribution_mode": "cash"})
    rules.update(
        confirmation_sessions=3, redemption_available_sessions=3, redemption_payment_sessions=3
    )
    store.submit_order("b", "buy", "f", "buy", "2026-11-06", rules, amount=100)
    now[0] = datetime(2026, 11, 6, 13, tzinfo=timezone.utc)
    history.append(
        dict(fund_code="f", nav_date="2026-11-06", nav="1", observed_at=now[0].isoformat())
    )
    store.advance(history)
    now[0] = datetime(2026, 11, 10, 13, tzinfo=timezone.utc)
    store.register_cash_dividend("b", dict(event, record_date="2026-11-09", ex_date="2026-11-10"))
    store.advance(history)
    report = store.report("b", history)
    assert report["orders"][0]["status"] == "executed"
    assert not report["positions"]
    assert report["cash_dividends"][0]["entitlement"]["units_exact"] == "0"
    assert report["equity"] is None
    history.append(
        dict(fund_code="f", nav_date="2026-11-10", nav="0.9", observed_at=now[0].isoformat())
    )
    store.advance(history)
    assert store.report("b", history)["equity"] == 90
