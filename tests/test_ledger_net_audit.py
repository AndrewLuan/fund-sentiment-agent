"""用临时 PaperStore 和合成净值核验暂定账本盈亏及篡改拒绝。"""

import copy
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from fund_research.ledger_net_audit import audit_ledger
from fund_research.paper import PaperStore


@pytest.fixture
def lifecycle(tmp_path):
    now = [datetime(2026, 11, 3, 13, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "paper.db", clock=lambda: now[0])
    store.create_account("sentiment", "S", 500, {"distribution_mode": "cash"})
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0.01",
        redemption_fee_bands=[dict(fee_rate="0.02")],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=2,
    )
    first = store.submit_order("sentiment", "buy1", "f", "buy", "2026-11-04", rules, amount=101)
    now[0] = datetime(2026, 11, 5, 13, tzinfo=timezone.utc)
    history = [dict(fund_code="f", nav_date="2026-11-04", nav="1", observed_at=now[0].isoformat())]
    store.advance(history)
    second = store.submit_order("sentiment", "buy2", "f", "buy", "2026-11-06", rules, amount=101)
    now[0] = datetime(2026, 11, 9, 13, tzinfo=timezone.utc)
    history.append(
        dict(fund_code="f", nav_date="2026-11-06", nav="1", observed_at=now[0].isoformat())
    )
    store.advance(history)
    event = dict(
        event_id="dividend-1",
        fund_code="f",
        source_url="https://example.org/a.pdf",
        source_sha256="a" * 64,
        observed_at=now[0].isoformat(),
        record_date="2026-11-09",
        ex_date="2026-11-10",
        payment_date="2026-11-12",
        amount_per_unit="0.1",
        entitlement_basis="confirmation_date_no_share_conversions",
        payment_basis="simulated_payment_date_close",
        rounding_basis="exact_decimal_no_channel_rounding",
    )
    store.register_cash_dividend("sentiment", event)
    store.submit_order("sentiment", "sale1", "f", "sell", "2026-11-10", rules, units=150)
    now[0] = datetime(2026, 11, 10, 13, tzinfo=timezone.utc)
    history.append(
        dict(fund_code="f", nav_date="2026-11-10", nav="1.2", observed_at=now[0].isoformat())
    )
    store.advance(history)

    def state():
        with store._connect() as db:
            return store._load(db, "sentiment")

    early = state()
    now[0] = datetime(2026, 11, 12, 13, tzinfo=timezone.utc)
    store.advance(history)
    middle = state()
    store.submit_order("sentiment", "sale2", "f", "sell", "2026-11-13", rules, units=50)
    pending_sale = state()
    now[0] = datetime(2026, 11, 13, 13, tzinfo=timezone.utc)
    history.append(
        dict(fund_code="f", nav_date="2026-11-13", nav="1.3", observed_at=now[0].isoformat())
    )
    store.advance(history)
    before_payment = state()
    now[0] = datetime(2026, 11, 17, 13, tzinfo=timezone.utc)
    store.advance(history)
    completed = state()
    completed_at = now[0]
    store.submit_order("sentiment", "buy3", "f", "buy", "2026-11-18", rules, amount=101)
    pending_buy = state()
    now[0] = datetime(2026, 11, 18, 13, tzinfo=timezone.utc)
    history.append(
        dict(fund_code="f", nav_date="2026-11-18", nav="1", observed_at=now[0].isoformat())
    )
    store.advance(history)
    return dict(
        now=completed_at,
        early=early,
        middle=middle,
        pending_sale=pending_sale,
        before_payment=before_payment,
        completed=completed,
        pending_buy=pending_buy,
        executed_buy=state(),
        executed_buy_at=now[0],
        buys=[first["order_id"], second["order_id"]],
    )


def test_lifecycle_fifo_fees_and_registered_dividends(lifecycle):
    now = lifecycle["now"]
    early = audit_ledger("sentiment", lifecycle["early"], now)
    assert [x["status"] for x in early["batches"]] == ["pending_payment", "holding"]
    middle = audit_ledger("sentiment", lifecycle["middle"], now)
    assert [x["status"] for x in middle["batches"]] == ["completed", "holding"]
    waiting = audit_ledger("sentiment", lifecycle["before_payment"], now)
    assert [x["status"] for x in waiting["batches"]] == ["completed", "pending_payment"]
    result = audit_ledger("sentiment", lifecycle["completed"], now)
    assert result["summary"] == dict(
        completed=2, profitable=2, holding=0, pending_payment=0, unresolved=0
    )
    assert [Decimal(x["ledger_profit_exact"]) for x in result["batches"]] == [
        Decimal("26.6"),
        Decimal("31.5"),
    ]
    assert result["corporate_action_coverage"] == "unknown"
    assert result["price_source_authentication"] == "unknown"
    assert result["account_totals_consistency"] == "not_verified"
    assert all("final_profit_exact" not in batch for batch in result["batches"])


@pytest.mark.parametrize(
    "tamper",
    [
        "buy_fee",
        "buy_cost",
        "buy_units",
        "fee_rate",
        "gross",
        "sale_net",
        "cost_alloc",
        "fifo",
        "sale_time",
        "payment_time",
        "dividend_entitlement",
        "dividend_total",
        "dividend_time",
    ],
)
def test_tampered_closed_lot_never_enters_denominator(lifecycle, tamper):
    state = copy.deepcopy(lifecycle["completed"])
    buys = [o for o in state["orders"] if o["side"] == "buy"]
    sales = [o for o in state["orders"] if o["side"] == "sell"]
    first = sales[0]["allocations"][0]
    if tamper == "buy_fee":
        buys[0]["fee"] = "0"
    elif tamper == "buy_cost":
        state["lots"][0]["initial_cost_exact"] = "1"
    elif tamper == "buy_units":
        buys[0]["units"] = "99"
    elif tamper == "fee_rate":
        first["fee_rate"] = "0"
    elif tamper == "gross":
        first["gross_exact"] = "1"
    elif tamper == "sale_net":
        first["net_exact"] = "1"
    elif tamper == "cost_alloc":
        first["allocated_cost_exact"] = "1"
    elif tamper == "fifo":
        sales[0]["allocations"].reverse()
    elif tamper == "sale_time":
        sales[0]["confirmed_recorded_at"] = "2026-11-09T13:00:00+00:00"
    elif tamper == "payment_time":
        sales[0]["paid_recorded_at"] = "2026-11-10T13:00:00+00:00"
    elif tamper == "dividend_entitlement":
        state["cash_dividends"][0]["lot_entitlement"]["lots"][0]["units_exact"] = "99"
    elif tamper == "dividend_total":
        state["cash_dividends"][0]["amount_exact"] = "0"
    else:
        state["cash_dividends"][0]["paid_at"] = "2026-11-10T13:00:00+00:00"
    result = audit_ledger("sentiment", state, lifecycle["now"])
    assert result["summary"]["completed"] == 0
    assert all(batch["status"] == "unresolved" for batch in result["batches"])
    assert all(batch["ledger_profit_exact"] is None for batch in result["batches"])


def test_other_fund_held_is_excluded_from_completed_denominator(lifecycle):
    state = copy.deepcopy(lifecycle["completed"])
    pending = copy.deepcopy(state["orders"][0])
    pending.update(
        order_id="waiting",
        fund_code="g",
        status="pending",
        nav=None,
        fee=None,
        confirm_date=None,
        payment_date=None,
        units=None,
    )
    for key in (
        "available_date",
        "nav_observed_at",
        "executed_recorded_at",
        "confirmed_recorded_at",
        "paid_recorded_at",
        "proceeds",
        "allocations",
        "allocation_policy",
    ):
        pending.pop(key, None)
    state["orders"].append(pending)
    result = audit_ledger("sentiment", state, lifecycle["now"])
    assert result["summary"]["completed"] == 2
    assert result["summary"]["holding"] == 1


def test_invalid_identity_rejected(lifecycle):
    state = copy.deepcopy(lifecycle["completed"])
    state["orders"][1]["order_id"] = state["orders"][0]["order_id"]
    with pytest.raises(ValueError, match="duplicate order"):
        audit_ledger("sentiment", state, lifecycle["now"])


@pytest.mark.parametrize(
    "field,value",
    [
        ("initial_cash", "0"),
        ("initial_cash", "NaN"),
        ("cash", "-1"),
        ("cash", "Infinity"),
        ("fees_paid", "-1"),
        ("fees_paid", "NaN"),
    ],
)
def test_invalid_account_totals_are_rejected(lifecycle, field, value):
    state = copy.deepcopy(lifecycle["completed"])
    state[field] = value
    with pytest.raises(ValueError, match="invalid account cash or fees"):
        audit_ledger("sentiment", state, lifecycle["now"])


def test_pending_and_executed_buys_require_consistent_state(tmp_path):
    now = [datetime(2026, 11, 3, 13, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "open.db", clock=lambda: now[0])
    store.create_account("sentiment", "S", 100)
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0",
        redemption_fee_bands=[dict(fee_rate="0")],
        confirmation_sessions=2,
        redemption_available_sessions=2,
        redemption_payment_sessions=2,
    )
    store.submit_order("sentiment", "buy", "f", "buy", "2026-11-04", rules, amount=100)
    with store._connect() as db:
        pending = store._load(db, "sentiment")
    assert audit_ledger("sentiment", pending, now[0])["batches"][0]["status"] == "holding"
    broken = copy.deepcopy(pending)
    broken["orders"][0]["fee"] = "0"
    assert audit_ledger("sentiment", broken, now[0])["batches"][0]["status"] == "unresolved"
    now[0] = datetime(2026, 11, 4, 13, tzinfo=timezone.utc)
    store.advance(
        [dict(fund_code="f", nav_date="2026-11-04", nav="1", observed_at=now[0].isoformat())]
    )
    with store._connect() as db:
        executed = store._load(db, "sentiment")
    assert audit_ledger("sentiment", executed, now[0])["batches"][0]["status"] == "holding"
    executed["orders"][0]["units"] = "50"
    assert audit_ledger("sentiment", executed, now[0])["batches"][0]["status"] == "unresolved"


def test_clean_pending_sale_reserves_available_units(lifecycle):
    result = audit_ledger("sentiment", lifecycle["pending_sale"], lifecycle["now"])
    assert [item["status"] for item in result["batches"]] == ["completed", "holding"]
    assert result["summary"]["completed"] == 1


@pytest.mark.parametrize("status", ["pending", "executed"])
def test_new_buy_after_settlement_preserves_completed_lots(lifecycle, status):
    state = lifecycle[f"{status}_buy"]
    now = lifecycle["now"] if status == "pending" else lifecycle["executed_buy_at"]
    result = audit_ledger("sentiment", state, now)
    assert [item["status"] for item in result["batches"]] == ["completed", "completed", "holding"]
    assert result["summary"]["completed"] == 2


@pytest.mark.parametrize("status", ["pending", "executed"])
def test_buy_overlapping_settled_history_rejects_all_fund_lots(lifecycle, status):
    state = copy.deepcopy(lifecycle[f"{status}_buy"])
    now = lifecycle["now"] if status == "pending" else lifecycle["executed_buy_at"]
    state["cash_dividends"] = []
    new_buy = state["orders"][-1]
    new_buy["submitted_at"] = "2026-11-03T13:00:00+00:00"
    new_buy["execution_date"] = "2026-11-04"
    if status == "executed":
        new_buy["confirm_date"] = "2026-11-05"
        new_buy["available_date"] = "2026-11-05"
        new_buy["payment_date"] = "2026-11-06"
    result = audit_ledger("sentiment", state, now)
    assert result["summary"]["completed"] == 0
    assert all(item["status"] == "unresolved" for item in result["batches"])


def test_historical_completed_orders_must_not_overlap(lifecycle):
    state = copy.deepcopy(lifecycle["completed"])
    state["cash_dividends"] = []
    state["orders"][0]["confirmed_recorded_at"] = "2026-11-06T13:00:00+00:00"
    result = audit_ledger("sentiment", state, lifecycle["now"])
    assert result["summary"]["completed"] == 0
    assert all(item["status"] == "unresolved" for item in result["batches"])


@pytest.mark.parametrize(
    "fixture_name,side,status,permission",
    [
        ("completed", "buy", "confirmed", "subscription_allowed"),
        ("completed", "sell", "paid", "redemption_allowed"),
        ("pending_buy", "buy", "pending", "subscription_allowed"),
        ("executed_buy", "buy", "executed", "subscription_allowed"),
        ("pending_sale", "sell", "pending", "redemption_allowed"),
        ("before_payment", "sell", "executed", "redemption_allowed"),
    ],
)
def test_frozen_rules_must_allow_each_order(lifecycle, fixture_name, side, status, permission):
    state = copy.deepcopy(lifecycle[fixture_name])
    target = next(o for o in state["orders"] if o["side"] == side and o["status"] == status)
    target["rules"][permission] = False
    now = lifecycle["executed_buy_at"] if fixture_name == "executed_buy" else lifecycle["now"]
    result = audit_ledger("sentiment", state, now)
    assert result["summary"]["completed"] == 0
    assert all(item["status"] == "unresolved" for item in result["batches"])
    assert all(item["ledger_profit_exact"] is None for item in result["batches"])


@pytest.mark.parametrize(
    "tamper",
    [
        "paid_clone",
        "clean_zero_balance",
        "excess_units",
        "future_submission",
        "wrong_execution",
        "duplicate_pending",
        "pending_fee",
        "prior_payment_after_submission",
        "not_last",
        "redemption_closed",
        "amount",
    ],
)
def test_corrupt_pending_sales_block_closed_lots(lifecycle, tamper):
    if tamper in ("paid_clone", "clean_zero_balance"):
        state = copy.deepcopy(lifecycle["completed"])
        pending = copy.deepcopy(next(order for order in state["orders"] if order["side"] == "sell"))
        pending.update(order_id="tampered", status="pending")
        if tamper == "clean_zero_balance":
            pending.update(
                submitted_at=lifecycle["now"].isoformat(),
                execution_date="2026-11-18",
                units="1",
            )
            for field in (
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
            ):
                pending.pop(field, None)
        state["orders"].append(pending)
    else:
        state = copy.deepcopy(lifecycle["pending_sale"])
        pending = state["orders"][-1]
        if tamper == "excess_units":
            pending["units"] = "51"
        elif tamper == "future_submission":
            pending["submitted_at"] = "2026-11-20T13:00:00+00:00"
        elif tamper == "wrong_execution":
            pending["execution_date"] = "2026-11-16"
        elif tamper == "duplicate_pending":
            duplicate = copy.deepcopy(pending)
            duplicate["order_id"] = "second-pending"
            state["orders"].append(duplicate)
        elif tamper == "pending_fee":
            pending["fee"] = "0"
        elif tamper == "prior_payment_after_submission":
            [previous] = [
                order
                for order in state["orders"]
                if order["side"] == "sell" and order["status"] == "paid"
            ]
            previous["paid_recorded_at"] = "2026-11-13T13:00:00+00:00"
        elif tamper == "not_last":
            state["orders"].remove(pending)
            state["orders"].insert(1, pending)
        elif tamper == "redemption_closed":
            pending["rules"]["redemption_allowed"] = False
        else:
            pending["amount"] = "100"
    result = audit_ledger("sentiment", state, lifecycle["now"])
    assert result["summary"]["completed"] == 0
    assert all(batch["status"] == "unresolved" for batch in result["batches"])
    assert all(batch["ledger_profit_exact"] is None for batch in result["batches"])


def test_twenty_completed_count_zero_as_not_profitable(tmp_path):
    now = [datetime(2026, 11, 3, 13, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "twenty.db", clock=lambda: now[0])
    store.create_account("sentiment", "S", 2000)
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0",
        redemption_fee_bands=[dict(fee_rate="0")],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=1,
    )
    for i in range(20):
        store.submit_order("sentiment", f"b{i}", f"f{i}", "buy", "2026-11-04", rules, amount=100)
    now[0] = datetime(2026, 11, 5, 13, tzinfo=timezone.utc)
    history = [
        dict(fund_code=f"f{i}", nav_date="2026-11-04", nav="1", observed_at=now[0].isoformat())
        for i in range(20)
    ]
    store.advance(history)
    for i in range(20):
        store.submit_order("sentiment", f"s{i}", f"f{i}", "sell", "2026-11-06", rules, units=100)
    now[0] = datetime(2026, 11, 6, 13, tzinfo=timezone.utc)
    history.extend(
        dict(
            fund_code=f"f{i}",
            nav_date="2026-11-06",
            nav="1.1" if i < 11 else "1" if i < 15 else "0.9",
            observed_at=now[0].isoformat(),
        )
        for i in range(20)
    )
    store.advance(history)
    now[0] = datetime(2026, 11, 9, 13, tzinfo=timezone.utc)
    store.advance(history)
    with store._connect() as db:
        state = store._load(db, "sentiment")
    result = audit_ledger("sentiment", state, now[0])
    assert result["summary"] == dict(
        completed=20, profitable=11, holding=0, pending_payment=0, unresolved=0
    )
    assert sum(Decimal(batch["ledger_profit_exact"]) == 0 for batch in result["batches"]) == 4
    assert sum(Decimal(batch["ledger_profit_exact"]) < 0 for batch in result["batches"]) == 5


def test_unresolved_fund_does_not_change_other_fund_results(tmp_path):
    now = [datetime(2026, 11, 3, 13, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "two.db", clock=lambda: now[0])
    store.create_account("sentiment", "S", 200)
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0",
        redemption_fee_bands=[dict(fee_rate="0")],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=1,
    )
    for fund in ("good", "bad"):
        store.submit_order("sentiment", fund, fund, "buy", "2026-11-04", rules, amount=100)
    now[0] = datetime(2026, 11, 5, 13, tzinfo=timezone.utc)
    history = [
        dict(fund_code=fund, nav_date="2026-11-04", nav="1", observed_at=now[0].isoformat())
        for fund in ("good", "bad")
    ]
    store.advance(history)
    for fund in ("good", "bad"):
        store.submit_order(
            "sentiment", f"sell-{fund}", fund, "sell", "2026-11-06", rules, units=100
        )
    now[0] = datetime(2026, 11, 6, 13, tzinfo=timezone.utc)
    history.extend(
        dict(fund_code=fund, nav_date="2026-11-06", nav="1.1", observed_at=now[0].isoformat())
        for fund in ("good", "bad")
    )
    store.advance(history)
    now[0] = datetime(2026, 11, 9, 13, tzinfo=timezone.utc)
    store.advance(history)
    with store._connect() as db:
        state = store._load(db, "sentiment")
    [sale] = [o for o in state["orders"] if o["side"] == "sell" and o["fund_code"] == "bad"]
    sale["fee"] = "50"
    result = audit_ledger("sentiment", state, now[0])
    assert result["summary"] == dict(
        completed=1, profitable=1, holding=0, pending_payment=0, unresolved=1
    )
