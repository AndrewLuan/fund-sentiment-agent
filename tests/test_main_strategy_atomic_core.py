"""使用临时模拟账户验证单基金事务核心，不访问网络或真实账户。"""

import socket
from contextlib import closing
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from fund_research.main_strategy_atomic_core import apply_frozen_intent_tx
from fund_research.paper import PaperStore


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic transaction attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


@pytest.fixture
def setup_account(tmp_path):
    clock = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "paper.sqlite", clock=lambda: clock[0])
    store.create_account("sentiment", "Sentiment", "100000.01")
    rules = {
        "calendar": "XSHG",
        "purchase_fee_rate": "0.01",
        "redemption_fee_bands": [{"fee_rate": "0.01"}],
        "confirmation_sessions": 1,
        "redemption_available_sessions": 1,
        "redemption_payment_sessions": 1,
    }
    return store, clock, rules


def intent(
    code, *, action="buy", day="2026-11-04", deadline="2026-11-03T14:00:00+00:00", request=None
):
    return {
        "request_id": request or f"sentiment:{code}:{day}",
        "fund_code": code,
        "prediction_id": f"prediction-{code}",
        "execution_date": day,
        "deadline": deadline,
        "probability": 0.7,
        "action": action,
    }


def apply(store, db, rules, item, **values):
    return apply_frozen_intent_tx(
        store,
        db,
        account_id="sentiment",
        intent=item,
        rules=rules,
        fund_count=values.get("fund_count", 3),
        min_buy_amount=values.get("minimum", "1"),
        hold_reason=values.get("hold_reason", "fixed_horizon_gate_not_met"),
    )


def test_three_buys_use_exact_cash_and_retry_uses_original_order(setup_account):
    store, clock, rules = setup_account
    with closing(store._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        results = [apply(store, db, rules, intent(code)) for code in ("001", "002", "003")]
        assert [Decimal(row["order"]["amount"]) for row in results] == [
            Decimal("33333.34"),
            Decimal("33333.34"),
            Decimal("33333.33"),
        ]
        assert store._load(db, "sentiment")["cash"] == "0.00"
        assert all(row["execution_authorized"] is False for row in results)
        assert all(row["frozen_parameters_authentication"] == "caller_declared" for row in results)
        assert all(row["commit_status"] == "caller_managed_uncommitted" for row in results)
        db.commit()
        clock[0] += timedelta(days=2)
        db.execute("BEGIN IMMEDIATE")
        retry = apply(store, db, rules, intent("001"))
        assert not retry["created"]
        assert retry["order"]["order_id"] == results[0]["order"]["order_id"]
        assert len(store._load(db, "sentiment")["orders"]) == 3
        db.rollback()


def test_hold_and_pending_order_are_recorded_without_extra_order(setup_account):
    store, _, rules = setup_account
    with closing(store._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        first = apply(store, db, rules, intent("001"))
        pending = apply(store, db, rules, intent("001", request="other-request"))
        hold = apply(store, db, rules, intent("002", action="hold"))
        assert first["status"] == "submitted"
        assert (
            pending["status"] == "blocked"
            and pending["advice"]["result"]["reason"] == "pending_order"
        )
        assert (
            hold["status"] == "hold"
            and hold["advice"]["result"]["reason"] == "fixed_horizon_gate_not_met"
        )
        assert len(store._load(db, "sentiment")["orders"]) == 1
        db.commit()


def test_unrelated_advice_reconciliation_requires_rollback(setup_account):
    store, clock, rules = setup_account
    old = intent("other", deadline="2026-11-03T12:30:00+00:00")
    store.record_advice_batch("sentiment", [old])
    clock[0] += timedelta(hours=1)
    with closing(store._connect()) as db:
        before = deepcopy(store._load(db, "sentiment"))
        db.execute("BEGIN IMMEDIATE")
        with pytest.raises(ValueError, match="unrelated advice"):
            apply(store, db, rules, intent("001"))
        db.rollback()
        assert store._load(db, "sentiment") == before


def test_failure_after_order_is_rolled_back_by_caller(setup_account, monkeypatch):
    store, _, rules = setup_account
    with closing(store._connect()) as db:
        before = deepcopy(store._load(db, "sentiment"))
        db.execute("BEGIN IMMEDIATE")

        def interrupted(*_args, **_kwargs):
            raise RuntimeError("synthetic interruption")

        monkeypatch.setattr(store, "_resolve_advice_tx", interrupted)
        with pytest.raises(RuntimeError, match="synthetic interruption"):
            apply(store, db, rules, intent("001"))
        assert len(store._load(db, "sentiment")["orders"]) == 1
        db.rollback()
        assert store._load(db, "sentiment") == before
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 0


def test_existing_order_can_restore_advice_after_deadline_without_duplicate(setup_account):
    store, clock, rules = setup_account
    item = intent("001")
    with closing(store._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        store._record_advice_batch_tx(db, "sentiment", [item])
        order = store._submit_order_tx(
            db,
            "sentiment",
            item["request_id"],
            item["fund_code"],
            "buy",
            item["execution_date"],
            rules,
            amount="10",
            prediction_id=item["prediction_id"],
        )
        db.commit()
        clock[0] += timedelta(days=2)
        db.execute("BEGIN IMMEDIATE")
        result = apply(store, db, rules, item)
        assert result["existing_advice_reconciled"] is True
        assert result["created"] is False
        assert result["order"]["order_id"] == order["order_id"]
        assert len(store._load(db, "sentiment")["orders"]) == 1
        db.commit()


def test_deadline_crossed_after_order_rolls_back_all_changes(setup_account, monkeypatch):
    store, clock, rules = setup_account
    resolve = store._resolve_advice_tx

    def advance_after_resolve(*args, **kwargs):
        result = resolve(*args, **kwargs)
        clock[0] = datetime(2026, 11, 3, 14, 0, 1, tzinfo=timezone.utc)
        return result

    monkeypatch.setattr(store, "_resolve_advice_tx", advance_after_resolve)
    with closing(store._connect()) as db:
        before = deepcopy(store._load(db, "sentiment"))
        db.execute("BEGIN IMMEDIATE")
        with pytest.raises(ValueError, match="deadline passed during transaction"):
            apply(store, db, rules, intent("001"))
        assert len(store._load(db, "sentiment")["orders"]) == 1
        db.rollback()
        assert store._load(db, "sentiment") == before
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 0


def test_no_transaction_and_expired_new_advice_are_rejected(setup_account):
    store, clock, rules = setup_account
    with closing(store._connect()) as db:
        with pytest.raises(ValueError, match="active transaction"):
            apply(store, db, rules, intent("001"))
        clock[0] += timedelta(days=2)
        db.execute("BEGIN IMMEDIATE")
        with pytest.raises(ValueError, match="deadline"):
            apply(store, db, rules, intent("001"))
        assert store._load(db, "sentiment").get("advices", []) == []
        db.rollback()


@pytest.mark.parametrize(("availability", "expected"), [(1, "submitted"), (2, "blocked")])
def test_sell_uses_confirmed_and_available_lots(setup_account, availability, expected):
    store, clock, rules = setup_account
    rules["redemption_available_sessions"] = availability
    store.submit_order("sentiment", "seed", "001", "buy", "2026-11-04", rules, amount="101")
    clock[0] = datetime(2026, 11, 4, 9, tzinfo=timezone.utc)
    history = [
        {
            "fund_code": "001",
            "nav_date": "2026-11-04",
            "nav": "1",
            "observed_at": clock[0].isoformat(),
        }
    ]
    store.advance(history)
    clock[0] = datetime(2026, 11, 5, 9, tzinfo=timezone.utc)
    store.advance(history)
    sale = intent("001", action="sell", day="2026-11-06", deadline="2026-11-05T14:00:00+00:00")
    with closing(store._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        result = apply(store, db, rules, sale)
        assert result["status"] == expected
        if expected == "submitted":
            assert Decimal(result["order"]["units"]) == Decimal("100")
        else:
            assert result["order"] is None
            assert result["advice"]["result"]["reason"] == "no_available_units"
        db.commit()


def test_hold_identity_conflict_and_closed_fund_are_safe(setup_account):
    store, _, rules = setup_account
    with closing(store._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        action = intent("001", action="hold")
        result = apply(store, db, rules, action)
        assert result["status"] == "hold"
        assert result["frozen_parameters_authentication"] == "caller_declared"
        assert (
            apply(store, db, rules, action)["frozen_parameters_authentication"] == "caller_declared"
        )
        with pytest.raises(ValueError, match="inconsistent"):
            apply(store, db, rules, action, hold_reason="different")
        closed = {**rules, "subscription_allowed": False}
        result = apply(store, db, closed, intent("002"))
        assert result["status"] == "blocked"
        assert (
            apply(store, db, closed, intent("002"))["frozen_parameters_authentication"]
            == "caller_declared"
        )
        assert result["advice"]["result"]["reason"] == "transaction_closed"
        assert not store._load(db, "sentiment")["orders"]
        db.commit()


def test_fractional_cash_is_floored_before_buy(tmp_path, setup_account):
    _, clock, rules = setup_account
    store = PaperStore(tmp_path / "fractional.sqlite", clock=lambda: clock[0])
    store.create_account("sentiment", "Sentiment", "10.00500000000000001")
    with closing(store._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        result = apply(store, db, rules, intent("001"), fund_count=1)
        assert Decimal(result["order"]["amount"]) == Decimal("10.00")
        assert Decimal(store._load(db, "sentiment")["cash"]) == Decimal("0.00500000000000001")
        db.commit()


def test_frozen_minimum_purchase_blocks_insufficient_cash(setup_account):
    store, _, rules = setup_account
    with closing(store._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        result = apply(store, db, rules, intent("001"), minimum="40000")
        assert result["status"] == "blocked"
        assert result["advice"]["result"]["reason"] == "insufficient_cash"
        assert result["order"] is None
        assert Decimal(store._load(db, "sentiment")["cash"]) == Decimal("100000.01")
        db.rollback()


def test_existing_order_and_intent_mismatch_rejected(setup_account):
    store, _, rules = setup_account
    with closing(store._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        first = apply(store, db, rules, intent("001"))
        db.commit()
        db.execute("BEGIN IMMEDIATE")
        changed = {**intent("001"), "prediction_id": "other"}
        with pytest.raises(ValueError, match="different intent"):
            apply(store, db, rules, changed)
        altered_rules = {**rules, "purchase_fee_rate": "0.02"}
        with pytest.raises(ValueError, match="existing order differs"):
            apply(store, db, altered_rules, intent("001"))
        assert store._load(db, "sentiment")["orders"][0]["order_id"] == first["order"]["order_id"]
        db.rollback()


def test_buy_confirmed_and_sell_paid_retry_validate_original_requests(setup_account):
    store, clock, rules = setup_account
    buy = intent("001")
    with closing(store._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        original = apply(store, db, rules, buy)
        db.commit()
    clock[0] = datetime(2026, 11, 4, 9, tzinfo=timezone.utc)
    history = [
        {
            "fund_code": "001",
            "nav_date": "2026-11-04",
            "nav": "1",
            "observed_at": clock[0].isoformat(),
        }
    ]
    store.advance(history)
    clock[0] = datetime(2026, 11, 5, 9, tzinfo=timezone.utc)
    store.advance(history)
    sale = intent("001", action="sell", day="2026-11-06", deadline="2026-11-05T14:00:00+00:00")
    with closing(store._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        retried = apply(store, db, rules, buy)
        assert retried["order"]["status"] == "confirmed"
        assert retried["order"]["order_id"] == original["order"]["order_id"]
        sold = apply(store, db, rules, sale)
        db.commit()
    clock[0] = datetime(2026, 11, 6, 9, tzinfo=timezone.utc)
    sell_history = [
        {
            "fund_code": "001",
            "nav_date": "2026-11-06",
            "nav": "1.1",
            "observed_at": clock[0].isoformat(),
        }
    ]
    store.advance(sell_history)
    clock[0] = datetime(2026, 11, 9, 9, tzinfo=timezone.utc)
    store.advance(sell_history)
    with closing(store._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        retry = apply(store, db, rules, sale)
        assert retry["order"]["status"] == "paid"
        assert retry["order"]["order_id"] == sold["order"]["order_id"]
        assert len(store._load(db, "sentiment")["orders"]) == 2
        db.rollback()
