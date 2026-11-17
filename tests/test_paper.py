"""用临时 SQLite 和合成净值验证 PaperStore，不访问真实账户或网络。

覆盖未知价成交、幂等、确认与到账边界、历史确认份额和失败事务回滚；
报告估值需排除尚未发生的净值日期，不能因 observed_at 被提前填写而使用未来价格。
"""

from datetime import datetime, timezone
from pathlib import Path

import pytest

from fund_research.paper import PaperStore


def test_cash_curve_records_new_nav_days_without_duplicate_refreshes(tmp_path):
    now = [datetime(2026, 11, 3, 13, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "paper.db", clock=lambda: now[0])
    store.create_account("cash", "Cash", 100)
    rows = [dict(fund_code="f", nav_date="2026-11-03", nav=1, observed_at=now[0].isoformat())]
    store.advance(rows)
    now[0] = datetime(2026, 11, 4, 13, tzinfo=timezone.utc)
    store.advance(rows)
    assert len(store.report("cash", rows)["equity_curve"]) == 1
    rows.append(dict(fund_code="f", nav_date="2026-11-04", nav=2, observed_at=now[0].isoformat()))
    store.advance(rows)
    store.advance(rows)
    curve = store.report("cash", rows)["equity_curve"]
    assert [p["valuation_date"] for p in curve] == ["2026-11-03", "2026-11-04"]
    assert [p["total_return"] for p in curve] == [0, 0]


def test_pending_confirmation_payment_and_idempotency(tmp_path):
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
    store.create_account("a", "A", "101")
    args = dict(
        account_id="a",
        request_id="r1",
        fund_code="f",
        side="buy",
        execution_date="2026-11-04",
        rules=rules,
        amount="101",
    )
    order = store.submit_order(**args)
    assert store.submit_order(**args)["order_id"] == order["order_id"]
    with pytest.raises(ValueError):
        store.submit_order(**dict(args, amount="100"))
    now[0] = datetime(2026, 11, 4, 13, tzinfo=timezone.utc)
    history = [dict(fund_code="f", nav_date="2026-11-04", nav="1", observed_at=now[0].isoformat())]
    store.advance(history)
    assert store.report("a", history)["orders"][0]["status"] == "executed"
    with pytest.raises(ValueError):
        store.submit_order("a", "r2", "f", "sell", "2026-11-05", rules, units="1")
    now[0] = datetime(2026, 11, 5, 13, tzinfo=timezone.utc)
    store.advance(history)
    assert store.report("a", history)["positions"][0]["units"] == 100
    store.submit_order("a", "r2", "f", "sell", "2026-11-06", rules, units="100")
    now[0] = datetime(2026, 11, 6, 13, tzinfo=timezone.utc)
    history.append(
        dict(fund_code="f", nav_date="2026-11-06", nav="1", observed_at=now[0].isoformat())
    )
    store.advance(history)
    assert store.report("a", history)["cash"] == 0
    now[0] = datetime(2026, 11, 10, 13, tzinfo=timezone.utc)
    store.advance(history)
    assert store.report("a", history)["cash"] == 98.5


def test_cutoff_missing_nav_and_atomic_rollback(tmp_path):
    now = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "paper.db", clock=lambda: now[0])
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0",
        redemption_fee_bands=[dict(fee_rate="0")],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=1,
    )
    store.create_account("a", "A", 100)
    with pytest.raises(ValueError):
        store.submit_order("a", "bad", "f", "buy", "2026-11-03", rules, amount=100)
    store.submit_order("a", "ok", "f", "buy", "2026-11-04", rules, amount=100)
    now[0] = datetime(2026, 11, 4, 8, tzinfo=timezone.utc)
    early = dict(
        fund_code="f", nav_date="2026-11-04", nav=1, observed_at="2026-11-04T06:00:00+00:00"
    )
    store.advance([early])
    assert store.report("a", [early])["orders"][0]["status"] == "pending"
    with pytest.raises(ValueError):
        store.advance([dict(early, nav="-1")])
    assert store.report("a", [])["orders"][0]["status"] == "pending"
    late = dict(early, observed_at="2026-11-04T07:01:00+00:00")
    store.advance([late])
    now[0] = datetime(2026, 11, 5, 8, tzinfo=timezone.utc)
    store.advance([late])
    assert store.report("a", [])["equity"] is None
    now[0] = datetime(2026, 11, 6, 8, tzinfo=timezone.utc)
    lower = dict(fund_code="f", nav_date="2026-11-06", nav="0.9", observed_at=now[0].isoformat())
    store.advance([late, lower])
    report = store.report("a", [late, lower])
    assert report["equity"] == 90
    assert report["max_drawdown"] == pytest.approx(-0.1)
    assert report["provisional"]


def test_account_idempotency_and_snapshot_deduplication(tmp_path):
    now = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "paper.db", clock=lambda: now[0])
    store.create_account("a", "A", 100, {"x": 1})
    store.create_account("a", "A", "100.0", {"x": 1})
    assert store.accounts() == ["a"]
    with pytest.raises(ValueError):
        store.create_account("a", "B", 100, {"x": 1})
    store.advance([])
    now[0] = datetime(2026, 11, 3, 13, tzinfo=timezone.utc)
    store.advance([])
    assert len(store.report("a", [])["equity_curve"]) == 1


def test_fifo_reservation_fees_and_payment(tmp_path):
    now = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "paper.db", clock=lambda: now[0])
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0.01",
        redemption_fee_bands=[dict(max_days=6, fee_rate="0.015"), dict(fee_rate="0.005")],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=2,
    )
    store.create_account("a", "A", 202)
    store.submit_order("a", "b1", "f", "buy", "2026-11-04", rules, amount=101)
    h = [dict(fund_code="f", nav_date="2026-11-04", nav=1, observed_at="2026-11-04T08:00:00+00:00")]
    now[0] = datetime(2026, 11, 4, 9, tzinfo=timezone.utc)
    store.advance(h)
    with pytest.raises(ValueError):
        store.submit_order("a", "early", "f", "sell", "2026-11-05", rules, units=1)
    now[0] = datetime(2026, 11, 5, 9, tzinfo=timezone.utc)
    store.advance(h)
    store.submit_order("a", "b2", "f", "buy", "2026-11-06", rules, amount=101)
    h.append(
        dict(fund_code="f", nav_date="2026-11-06", nav=1, observed_at="2026-11-06T08:00:00+00:00")
    )
    now[0] = datetime(2026, 11, 6, 9, tzinfo=timezone.utc)
    store.advance(h)
    now[0] = datetime(2026, 11, 9, 9, tzinfo=timezone.utc)
    store.advance(h)
    with pytest.raises(ValueError):
        store.submit_order("a", "oversell", "f", "sell", "2026-11-10", rules, units=201)
    store.submit_order("a", "sell", "f", "sell", "2026-11-10", rules, units=150)
    with pytest.raises(ValueError):
        store.submit_order("a", "sell2", "f", "sell", "2026-11-10", rules, units=50)
    h.append(
        dict(fund_code="f", nav_date="2026-11-10", nav=1, observed_at="2026-11-10T08:00:00+00:00")
    )
    now[0] = datetime(2026, 11, 10, 9, tzinfo=timezone.utc)
    store.advance(h)
    report = store.report("a", h)
    assert float(report["orders"][-1]["fee"]) == pytest.approx(1.25)
    assert report["cash"] == 0
    with pytest.raises(ValueError):
        store.submit_order("a", "no-cash", "g", "buy", "2026-11-11", rules, amount=1)
    assert report["positions"][0]["units"] == 50
    assert report["pending_cash"] == pytest.approx(148.75)


def test_nav_observation_boundaries(tmp_path):
    now = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "paper.db", clock=lambda: now[0])
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate=0,
        redemption_fee_bands=[dict(fee_rate=0)],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=1,
    )
    store.create_account("a", "A", 100)
    store.submit_order("a", "one", "f", "buy", "2026-11-04", rules, amount=100)
    with pytest.raises(ValueError):
        store.advance(
            [
                dict(
                    fund_code="f",
                    nav_date="2026-11-04",
                    nav=1,
                    observed_at="2026-11-03T10:00:00+00:00",
                )
            ]
        )
    with pytest.raises(ValueError):
        store.advance(
            [
                dict(
                    fund_code="f",
                    nav_date="2026-11-04",
                    nav=1,
                    observed_at="2026-11-04T08:00:00+00:00",
                )
            ]
        )
    now[0] = datetime(2026, 11, 4, 9, tzinfo=timezone.utc)
    store.advance(
        [dict(fund_code="f", nav_date="2026-11-03", nav=1, observed_at="2026-11-03T13:00:00+00:00")]
    )
    assert store.report("a", [])["orders"][0]["status"] == "pending"


def test_advance_rolls_back_all_accounts_on_mid_transaction_failure(tmp_path, monkeypatch):
    now = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "paper.db", clock=lambda: now[0])
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate=0,
        redemption_fee_bands=[dict(fee_rate=0)],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=1,
    )
    for account in ("a", "b"):
        store.create_account(account, account, 100)
        store.submit_order(account, "order", "f", "buy", "2026-11-04", rules, amount=100)
    now[0] = datetime(2026, 11, 4, 9, tzinfo=timezone.utc)
    history = [dict(fund_code="f", nav_date="2026-11-04", nav=1, observed_at=now[0].isoformat())]
    original = PaperStore._report_state

    def fail_second(state, history, now):
        if state["account_id"] == "b":
            raise RuntimeError("injected failure")
        return original(state, history, now)

    monkeypatch.setattr(PaperStore, "_report_state", staticmethod(fail_second))
    with pytest.raises(RuntimeError):
        store.advance(history)
    monkeypatch.setattr(PaperStore, "_report_state", staticmethod(original))
    assert all(
        store.report(account, history)["orders"][0]["status"] == "pending" for account in ("a", "b")
    )


def test_exact_units_round_trip_and_pending_unit_value(tmp_path):
    now = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "paper.db", clock=lambda: now[0])
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate=0,
        redemption_fee_bands=[dict(fee_rate=0)],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=1,
    )
    store.create_account("a", "A", 100)
    store.submit_order("a", "buy", "f", "buy", "2026-11-04", rules, amount=100)
    now[0] = datetime(2026, 11, 4, 9, tzinfo=timezone.utc)
    history = [dict(fund_code="f", nav_date="2026-11-04", nav="3", observed_at=now[0].isoformat())]
    store.advance(history)
    report = store.report("a", history)
    assert report["pending_cash"] == 0
    assert report["pending_units_value"] == pytest.approx(100)
    assert report["equity"] == pytest.approx(100)
    future_row = dict(history[0], nav_date="2026-11-05", nav="6")
    assert store.report("a", history + [future_row])["equity"] == pytest.approx(100)
    now[0] = datetime(2026, 11, 5, 9, tzinfo=timezone.utc)
    store.advance(history)
    units = store.report("a", history)["positions"][0]["units_exact"]
    store.submit_order("a", "sell", "f", "sell", "2026-11-06", rules, units=units)


def test_confirmation_and_redemption_availability_are_separate(tmp_path):
    now = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "paper.db", clock=lambda: now[0])
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate=0,
        redemption_fee_bands=[dict(max_days=7, fee_rate="0.015"), dict(fee_rate=0)],
        confirmation_sessions=1,
        redemption_payment_sessions=7,
    )
    store.create_account("a", "A", 100)
    store.submit_order("a", "b", "f", "buy", "2026-11-04", rules, amount=100)
    now[0] = datetime(2026, 11, 4, 9, tzinfo=timezone.utc)
    history = [dict(fund_code="f", nav_date="2026-11-04", nav=1, observed_at=now[0].isoformat())]
    store.advance(history)
    now[0] = datetime(2026, 11, 5, 9, tzinfo=timezone.utc)
    store.advance(history)
    position = store.report("a", history)["positions"][0]
    assert position["units_exact"] == "100"
    assert position["available_units_exact"] == "0"
    with pytest.raises(ValueError):
        store.submit_order("a", "too-early", "f", "sell", "2026-11-06", rules, units=100)
    now[0] = datetime(2026, 11, 6, 9, tzinfo=timezone.utc)
    assert store.report("a", history)["positions"][0]["available_units_exact"] == "100"
    store.submit_order("a", "sell", "f", "sell", "2026-11-09", rules, units=100)
    assert store.report("a", history)["positions"][0]["available_units_exact"] == "0"
    now[0] = datetime(2026, 11, 9, 9, tzinfo=timezone.utc)
    history.append(
        dict(fund_code="f", nav_date="2026-11-09", nav=1, observed_at=now[0].isoformat())
    )
    store.advance(history)
    assert float(store.report("a", history)["orders"][-1]["fee"]) == 1.5


def test_historical_confirmed_units_survive_later_sale(tmp_path):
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
    store.create_account("a", "A", 100)
    buy = store.submit_order("a", "buy", "f", "buy", "2026-11-04", rules, amount=100)
    now[0] = datetime(2026, 11, 5, 13, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="unresolved order"):
        store.confirmed_units_at("a", "f", "2026-11-05")
    history = [dict(fund_code="f", nav_date="2026-11-04", nav="1", observed_at=now[0].isoformat())]
    store.advance(history)
    sell = store.submit_order("a", "sell", "f", "sell", "2026-11-06", rules, units=100)
    now[0] = datetime(2026, 11, 6, 13, tzinfo=timezone.utc)
    history.append(
        dict(fund_code="f", nav_date="2026-11-06", nav="1.1", observed_at=now[0].isoformat())
    )
    store.advance(history)
    assert not store.report("a", history)["positions"]
    before = Path(store.path).read_bytes()
    on_sale = store.confirmed_units_at("a", "f", "2026-11-06")
    assert on_sale["units_exact"] == "100"
    assert on_sale["contributions"] == [{"order_id": buy["order_id"], "units_change": "100"}]
    assert store.confirmed_units_at("a", "f", "2026-11-04")["units_exact"] == "0"
    assert store.confirmed_units_at("a", "other", "2026-11-06")["units_exact"] == "0"
    with pytest.raises(ValueError, match="has not closed"):
        store.confirmed_units_at("a", "f", "2026-11-09")
    assert Path(store.path).read_bytes() == before
    now[0] = datetime(2026, 11, 9, 13, tzinfo=timezone.utc)
    result = store.confirmed_units_at("a", "f", "2026-11-09")
    assert result["units_exact"] == "0"
    assert result["contributions"][-1] == {"order_id": sell["order_id"], "units_change": "-100"}


def test_transaction_helpers_compose_and_rollback(tmp_path):
    from contextlib import closing

    now = datetime(2026, 11, 3, 12, tzinfo=timezone.utc)
    store = PaperStore(tmp_path / "paper.db", clock=lambda: now)
    for account in ("a", "b"):
        store.create_account(account, account, 100)
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0",
        redemption_fee_bands=[dict(fee_rate="0")],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=1,
    )

    def intent(request):
        return dict(
            request_id=request,
            fund_code="f",
            prediction_id="p",
            action="buy",
            execution_date="2026-11-04",
            deadline="2026-11-03T13:00:00+00:00",
            probability=0.6,
        )

    with closing(store._connect()) as db:
        before = list(db.iterdump())
        with pytest.raises(ValueError, match="active transaction"):
            store._record_advice_batch_tx(db, "a", [intent("r")])
        db.execute("BEGIN IMMEDIATE")
        store._record_advice_batch_tx(db, "a", [intent("r")])
        order = store._submit_order_tx(
            db, "a", "r", "f", "buy", "2026-11-04", rules, amount="10", prediction_id="p"
        )
        store._resolve_advice_tx(
            db, "a", "r", status="submitted", reason="order_submitted", order_id=order["order_id"]
        )
        store._record_advice_batch_tx(db, "b", [intent("r")])
        with pytest.raises(ValueError, match="insufficient cash"):
            store._submit_order_tx(
                db, "b", "r", "f", "buy", "2026-11-04", rules, amount="101", prediction_id="p"
            )
        assert db.in_transaction
        db.rollback()
        assert list(db.iterdump()) == before
        db.execute("BEGIN IMMEDIATE")
        store._record_advice_batch_tx(db, "a", [intent("r")])
        committed = store._submit_order_tx(
            db, "a", "r", "f", "buy", "2026-11-04", rules, amount="10", prediction_id="p"
        )
        store._resolve_advice_tx(
            db,
            "a",
            "r",
            status="submitted",
            reason="order_submitted",
            order_id=committed["order_id"],
        )
        db.commit()
    assert (
        store.submit_order(
            "a", "r", "f", "buy", "2026-11-04", rules, amount="10", prediction_id="p"
        )["order_id"]
        == committed["order_id"]
    )
    assert (
        store.resolve_advice(
            "a", "r", status="submitted", reason="order_submitted", order_id=committed["order_id"]
        )["status"]
        == "submitted"
    )
