"""使用隔离模拟账户验证 FIFO 批次成本、费用和旧持仓的未知状态。

可控时钟推进成交、确认、分批卖出和到账，比较 Decimal 分配与订单总额；
旧 lot 缺成本保持未知。测试不访问网络、正式账户或真实资金。
"""

import json
import sqlite3
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from fund_research.paper import PaperStore

D = Decimal


@pytest.fixture
def account(tmp_path):
    now = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "paper.db", clock=lambda: now[0])
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0.01",
        redemption_fee_bands=[dict(fee_rate="0.01")],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=2,
    )
    store.create_account("a", "A", "101")
    buy = store.submit_order(
        "a", "buy", "f", "buy", "2026-11-04", rules, amount="101", prediction_id="buy-advice"
    )
    now[0] = datetime(2026, 11, 4, 12, tzinfo=timezone.utc)
    history = [dict(fund_code="f", nav_date="2026-11-04", nav="1", observed_at=now[0].isoformat())]
    store.advance(history)
    now[0] = datetime(2026, 11, 5, 12, tzinfo=timezone.utc)
    store.advance(history)
    return store, now, rules, buy, history


def test_partial_sells_conserve_cost_and_record_fees(account):
    store, now, rules, buy, history = account
    first = store.submit_order(
        "a", "sell-1", "f", "sell", "2026-11-06", rules, units="40", prediction_id="sell-advice-1"
    )
    now[0] = datetime(2026, 11, 6, 12, tzinfo=timezone.utc)
    history.append(
        dict(fund_code="f", nav_date="2026-11-06", nav="1.2", observed_at=now[0].isoformat())
    )
    store.advance(history)
    sale = next(
        item
        for item in store.report("a", history)["orders"]
        if item["order_id"] == first["order_id"]
    )
    row = sale["allocations"][0]
    assert row["buy_order_id"] == buy["order_id"]
    assert D(row["units_exact"]) == 40 and D(row["allocated_cost_exact"]) == D("40.4")
    assert D(row["gross_exact"]) == D("48") and D(row["fee_exact"]) == D("0.48")
    assert D(row["net_exact"]) == D("47.52")
    assert D(row["price_pnl_before_distributions_exact"]) == D("7.12")
    assert sale["status"] == "executed" and "paid_recorded_at" not in sale
    assert sale["nav_observed_at"] == now[0].isoformat()
    now[0] = datetime(2026, 11, 10, 12, tzinfo=timezone.utc)
    store.advance(history)
    sale = next(
        item
        for item in store.report("a", history)["orders"]
        if item["order_id"] == first["order_id"]
    )
    assert sale["status"] == "paid" and sale["paid_recorded_at"] == now[0].isoformat()
    second = store.submit_order(
        "a", "sell-2", "f", "sell", "2026-11-11", rules, units="60", prediction_id="sell-advice-2"
    )
    now[0] = datetime(2026, 11, 11, 12, tzinfo=timezone.utc)
    history.append(
        dict(fund_code="f", nav_date="2026-11-11", nav="1.1", observed_at=now[0].isoformat())
    )
    store.advance(history)
    sale2 = next(
        item
        for item in store.report("a", history)["orders"]
        if item["order_id"] == second["order_id"]
    )
    assert D(sale2["allocations"][0]["allocated_cost_exact"]) == D("60.6")
    assert sum(
        D(row["allocated_cost_exact"]) for row in sale["allocations"] + sale2["allocations"]
    ) == D("101")
    for item in (sale, sale2):
        assert sum(D(row["fee_exact"]) for row in item["allocations"]) == D(item["fee"])
        assert sum(D(row["net_exact"]) for row in item["allocations"]) == D(item["proceeds"])
    before = store.report("a", history)["orders"]
    store.advance(history)
    assert store.report("a", history)["orders"] == before


def test_legacy_lot_does_not_invent_cost(account):
    store, now, rules, _, history = account
    with sqlite3.connect(store.path) as db:
        state = json.loads(db.execute("SELECT state FROM accounts WHERE id='a'").fetchone()[0])
        for key in (
            "buy_order_id",
            "initial_units_exact",
            "initial_cost_exact",
            "cost_remaining_exact",
        ):
            state["lots"][0].pop(key)
        db.execute("UPDATE accounts SET state=? WHERE id='a'", (json.dumps(state),))
    sale = store.submit_order("a", "legacy-sell", "f", "sell", "2026-11-06", rules, units="40")
    now[0] = datetime(2026, 11, 6, 12, tzinfo=timezone.utc)
    history.append(
        dict(fund_code="f", nav_date="2026-11-06", nav="1.2", observed_at=now[0].isoformat())
    )
    store.advance(history)
    order = next(
        item
        for item in store.report("a", history)["orders"]
        if item["order_id"] == sale["order_id"]
    )
    assert order["allocations"][0]["buy_order_id"] is None
    assert order["allocations"][0]["allocated_cost_exact"] is None
    assert order["allocations"][0]["price_pnl_before_distributions_exact"] is None
    assert D(order["proceeds"]) == D("47.52")


def test_fifo_allocation_across_two_buy_orders(tmp_path):
    now = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "paper.db", clock=lambda: now[0])
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0.01",
        redemption_fee_bands=[dict(fee_rate="0.01")],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=2,
    )
    store.create_account("a", "A", "202")
    first = store.submit_order("a", "buy-1", "f", "buy", "2026-11-04", rules, amount="101")
    now[0] = datetime(2026, 11, 4, 12, tzinfo=timezone.utc)
    history = [dict(fund_code="f", nav_date="2026-11-04", nav="1", observed_at=now[0].isoformat())]
    store.advance(history)
    now[0] = datetime(2026, 11, 5, 12, tzinfo=timezone.utc)
    store.advance(history)
    second = store.submit_order("a", "buy-2", "f", "buy", "2026-11-06", rules, amount="101")
    now[0] = datetime(2026, 11, 6, 12, tzinfo=timezone.utc)
    history.append(
        dict(fund_code="f", nav_date="2026-11-06", nav="2", observed_at=now[0].isoformat())
    )
    store.advance(history)
    now[0] = datetime(2026, 11, 9, 12, tzinfo=timezone.utc)
    store.advance(history)
    sell = store.submit_order("a", "sell", "f", "sell", "2026-11-10", rules, units="120")
    now[0] = datetime(2026, 11, 10, 12, tzinfo=timezone.utc)
    history.append(
        dict(fund_code="f", nav_date="2026-11-10", nav="1.5", observed_at=now[0].isoformat())
    )
    store.advance(history)
    order = next(
        x for x in store.report("a", history)["orders"] if x["order_id"] == sell["order_id"]
    )
    allocations = order["allocations"]
    assert [x["buy_order_id"] for x in allocations] == [first["order_id"], second["order_id"]]
    assert [D(x["units_exact"]) for x in allocations] == [D("100"), D("20")]
    assert [D(x["allocated_cost_exact"]) for x in allocations] == [D("101"), D("40.4")]
    assert sum(D(x["fee_exact"]) for x in allocations) == D(order["fee"]) == D("1.8")
    assert sum(D(x["net_exact"]) for x in allocations) == D(order["proceeds"]) == D("178.2")
    with sqlite3.connect(store.path) as db:
        state = json.loads(db.execute("SELECT state FROM accounts WHERE id='a'").fetchone()[0])
    assert D(state["lots"][1]["units"]) == 30
    assert D(state["lots"][1]["cost_remaining_exact"]) == D("60.6")


def test_high_precision_sale_proceeds_conserve_gross(tmp_path):
    now = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "paper.db", clock=lambda: now[0])
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0",
        redemption_fee_bands=[dict(fee_rate="0.674669964654198225387435748")],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=2,
    )
    store.create_account("a", "A", "1")
    store.submit_order("a", "buy", "f", "buy", "2026-11-04", rules, amount="1")
    now[0] = datetime(2026, 11, 4, 12, tzinfo=timezone.utc)
    history = [dict(fund_code="f", nav_date="2026-11-04", nav="1", observed_at=now[0].isoformat())]
    store.advance(history)
    now[0] = datetime(2026, 11, 5, 12, tzinfo=timezone.utc)
    store.advance(history)
    sale = store.submit_order("a", "sell", "f", "sell", "2026-11-06", rules, units="1")
    now[0] = datetime(2026, 11, 6, 12, tzinfo=timezone.utc)
    history.append(
        dict(
            fund_code="f",
            nav_date="2026-11-06",
            nav="2.113462439689580391357369575",
            observed_at=now[0].isoformat(),
        )
    )
    store.advance(history)
    order = next(
        x for x in store.report("a", history)["orders"] if x["order_id"] == sale["order_id"]
    )
    row = order["allocations"][0]
    assert D(row["gross_exact"]) == D(row["fee_exact"]) + D(row["net_exact"])
    assert D(order["proceeds"]) == D(row["net_exact"])
