"""对独立主账户占位检查进行临时库与离线并发验证。"""

import socket
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from threading import Event

import pytest

from fund_research import main_strategy_atomic_guard as guard
from fund_research.paper import PaperStore


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic guard attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


@pytest.fixture
def store(tmp_path):
    now = datetime(2026, 11, 3, 12, tzinfo=timezone.utc)
    result = PaperStore(tmp_path / "paper.sqlite", clock=lambda: now)
    result.create_account("sentiment", "Sentiment", 100)
    return result


def create_claim(db, *, state="pending", observed="2026-11-03T13:00:00+00:00"):
    db.execute(guard._DDL)
    db.execute(
        "INSERT INTO main_strategy_atomic_claims_v1 VALUES (?,?,?,?,?,?)",
        ("sentiment", "2026-11-04", "a" * 64, "b" * 64, state, observed),
    )


def inspect(db, *, target="2026-11-04", request=None, observed="2026-11-03T14:00:00+00:00"):
    return guard.inspect_legacy_write_tx(
        db,
        account_id="sentiment",
        target_date=target,
        observed_at=observed,
        existing_request_id=request,
    )


def test_absent_claim_is_only_local_observation(store):
    with closing(store._connect()) as db:
        with pytest.raises(ValueError, match="active transaction"):
            inspect(db)
        db.execute("BEGIN IMMEDIATE")
        result = inspect(db)
        assert result["status"] == "no_local_claim"
        assert result["ledger_consistency_authentication"] == "unknown"
        assert result["execution_authorized"] is False
        assert not db.execute(
            "SELECT 1 FROM sqlite_master WHERE name=?", (guard._TABLE,)
        ).fetchall()
        db.rollback()


@pytest.mark.parametrize("state", ["pending", "active", "uncertain"])
def test_any_existing_claim_blocks_new_legacy_write(store, state):
    with closing(store._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        create_claim(db, state=state)
        with pytest.raises(ValueError, match="blocks legacy"):
            inspect(db)
        assert inspect(db, target="2026-11-05")["status"] == "no_local_claim"
        db.rollback()


@pytest.mark.parametrize("damage", ["schema", "view", "trigger", "state", "date", "hash"])
def test_corrupt_claims_fail_closed(store, damage):
    with closing(store._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        if damage == "schema":
            db.execute("CREATE TABLE main_strategy_atomic_claims_v1 (target TEXT)")
        elif damage == "view":
            db.execute("CREATE VIEW main_strategy_atomic_claims_v1 AS SELECT 'target' AS target")
        else:
            create_claim(db)
            if damage == "trigger":
                db.execute(
                    "CREATE TRIGGER guard_bad AFTER INSERT ON main_strategy_atomic_claims_v1 BEGIN SELECT 1; END"
                )
            elif damage == "state":
                db.execute("UPDATE main_strategy_atomic_claims_v1 SET state='invalid'")
            elif damage == "date":
                db.execute("UPDATE main_strategy_atomic_claims_v1 SET target_nav_date='2026-11-99'")
            elif damage == "hash":
                db.execute("UPDATE main_strategy_atomic_claims_v1 SET claim_id='not-a-digest'")
        with pytest.raises(ValueError):
            inspect(db)
        db.rollback()


def test_temporary_shadow_table_cannot_hide_main_claim(store):
    with closing(store._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        create_claim(db)
        db.execute("CREATE TEMP TABLE main_strategy_atomic_claims_v1 (target TEXT)")
        with pytest.raises(ValueError, match="blocks legacy"):
            inspect(db)
        db.rollback()


def test_only_matching_order_before_claim_can_be_reconciled(store):
    rules = {
        "calendar": "XSHG",
        "purchase_fee_rate": "0",
        "redemption_fee_bands": [{"fee_rate": "0"}],
        "confirmation_sessions": 1,
        "redemption_available_sessions": 1,
        "redemption_payment_sessions": 1,
    }
    order = store.submit_order(
        "sentiment", "request", "001", "buy", "2026-11-04", rules, amount="10", prediction_id="p"
    )
    with closing(store._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        create_claim(db)
        result = inspect(db, request="request")
        assert result["status"] == "prior_order_only"
        assert result["prior_order_id"] == order["order_id"]
        with pytest.raises(ValueError, match="prior order"):
            inspect(db, request="missing")
        db.execute(
            "UPDATE main_strategy_atomic_claims_v1 SET claimed_at=?", (order["submitted_at"],)
        )
        with pytest.raises(ValueError, match="timing"):
            inspect(db, request="request")
        db.execute(
            "UPDATE main_strategy_atomic_claims_v1 SET claimed_at=?", ("2026-11-03T15:00:00+00:00",)
        )
        with pytest.raises(ValueError, match="later than observed"):
            inspect(db, request="request")
        db.rollback()


def test_concurrent_claim_and_legacy_transaction_serialize(store):
    entered = Event()

    def competing():
        with closing(sqlite3.connect(store.path, isolation_level=None, timeout=0)) as db:
            entered.set()
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                db.execute("BEGIN IMMEDIATE")

    with closing(store._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        create_claim(db)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(competing)
            assert entered.wait(timeout=5)
            future.result(timeout=5)
        db.commit()
    with closing(store._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        with pytest.raises(ValueError, match="blocks legacy"):
            inspect(db)
        db.rollback()


@pytest.mark.parametrize("side", ["buy", "sell"])
def test_prior_order_can_be_verified_after_completion(store, side):
    now = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]
    store.clock = lambda: now[0]
    rules = {
        "calendar": "XSHG",
        "purchase_fee_rate": "0.01",
        "redemption_fee_bands": [{"fee_rate": "0.01"}],
        "confirmation_sessions": 1,
        "redemption_available_sessions": 1,
        "redemption_payment_sessions": 1,
    }
    buy = store.submit_order(
        "sentiment",
        "request-buy",
        "001",
        "buy",
        "2026-11-04",
        rules,
        amount="10",
        prediction_id="p",
    )
    now[0] = datetime(2026, 11, 4, 9, tzinfo=timezone.utc)
    history = [
        {
            "fund_code": "001",
            "nav_date": "2026-11-04",
            "nav": "1",
            "observed_at": now[0].isoformat(),
        }
    ]
    store.advance(history)
    now[0] = datetime(2026, 11, 5, 9, tzinfo=timezone.utc)
    store.advance(history)
    request, target, order, claim = "request-buy", "2026-11-04", buy, "2026-11-03T13:00:00+00:00"
    if side == "sell":
        with closing(store._connect()) as db:
            units = store._load(db, "sentiment")["lots"][0]["units"]
        order = store.submit_order(
            "sentiment",
            "request-sell",
            "001",
            "sell",
            "2026-11-06",
            rules,
            units=units,
            prediction_id="p",
        )
        request, target, claim = "request-sell", "2026-11-06", "2026-11-05T14:00:00+00:00"
        now[0] = datetime(2026, 11, 6, 9, tzinfo=timezone.utc)
        history = [
            {
                "fund_code": "001",
                "nav_date": "2026-11-06",
                "nav": "1.1",
                "observed_at": now[0].isoformat(),
            }
        ]
        store.advance(history)
        now[0] = datetime(2026, 11, 9, 9, tzinfo=timezone.utc)
        store.advance(history)
    with closing(store._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        create_claim(db, observed=claim)
        db.execute("UPDATE main_strategy_atomic_claims_v1 SET target_nav_date=?", (target,))
        result = inspect(db, target=target, request=request, observed=now[0].isoformat())
        assert result["status"] == "prior_order_only"
        assert result["prior_order_id"] == order["order_id"]
        db.rollback()
