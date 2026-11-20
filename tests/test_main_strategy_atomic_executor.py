"""对共享周期锁和单账户事务进行隔离合成验证。"""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from threading import Event

import pytest
from filelock import FileLock, Timeout

from fund_research import main_strategy_atomic_executor as executor
from fund_research import main_strategy_rolling_action as rolling
from fund_research.paper import PaperStore

pytest_plugins = ("test_main_strategy_rolling_action",)


@pytest.fixture
def configured(scenario, tmp_path, monkeypatch):
    session = scenario.session
    session.root = tmp_path
    session.lock = FileLock(str(tmp_path / "cycle.lock"), timeout=0)
    session.paper = PaperStore(tmp_path / "paper.sqlite", clock=session.clock)
    session.paper.create_account("sentiment", "Sentiment", "100")
    scenario.rule.mode = "disabled_baseline"
    scenario.spec.minimum_buy_amount = 1
    plan = rolling.plans.read_main_strategy_plan(session, "plan")
    event = {"identity": {"plan_id": "plan", "plan_proof": plan}}
    full = {"status": "eligible", "event": event}
    monkeypatch.setattr(executor.eligibility, "read_main_strategy_eligibility", lambda *_: full)
    monkeypatch.setattr(
        executor.eligibility, "inspect_eligibility_locked", lambda *_: {"event": event}
    )
    monkeypatch.setattr(executor.plans, "verify_plan_locked", lambda *_: plan)
    frozen = rolling.freeze_rolling_action(
        session, plan_id="plan", intent_id="intent", prediction_id="prediction"
    )
    assert frozen["status"] == "recorded", frozen
    return scenario, frozen["event"]["record_id"]


def apply(case):
    scenario, action_id = case
    return executor.apply_future_strategy(
        scenario.session, action_id=action_id, eligibility_id="eligibility", paired_path="synthetic"
    )


def legacy_intent(action="buy"):
    return {
        "request_id": "sentiment:001:2026-11-04",
        "fund_code": "001",
        "prediction_id": "prediction",
        "execution_date": "2026-11-04",
        "deadline": "2026-11-03T13:00:00+00:00",
        "probability": 0.7,
        "action": action,
    }


def test_new_action_is_atomic_and_retry_has_same_order(configured):
    scenario, _ = configured
    first = apply(configured)
    assert first["status"] == "recorded", first
    assert first["receipt"]["outcome"]["status"] == "submitted"
    second = apply(configured)
    assert second["status"] == "recorded" and second["created"] is False
    assert first["receipt"]["outcome"]["order_id"] == second["receipt"]["outcome"]["order_id"]
    with closing(scenario.session.paper._connect()) as db:
        state = scenario.session.paper._load(db, "sentiment")
        assert len(state["orders"]) == 1 and len(state["advices"]) == 1


def test_old_advice_first_blocks_new_transaction(configured):
    scenario, _ = configured
    with scenario.session.lock:
        scenario.session.paper.record_advice_batch("sentiment", [legacy_intent("hold")])
    result = apply(configured)
    assert result["status"] == "unknown" and "legacy advice" in result["detail"]
    with closing(scenario.session.paper._connect()) as db:
        assert not scenario.session.paper._load(db, "sentiment")["orders"]


def test_new_action_first_prevents_conflicting_old_advice(configured):
    scenario, _ = configured
    assert apply(configured)["status"] == "recorded"
    with scenario.session.lock, pytest.raises(ValueError, match="different intent"):
        scenario.session.paper.record_advice_batch("sentiment", [legacy_intent("hold")])
    with closing(scenario.session.paper._connect()) as db:
        assert len(scenario.session.paper._load(db, "sentiment")["orders"]) == 1


def test_shared_cycle_lock_blocks_competitor_and_retry_is_idempotent(configured, monkeypatch):
    scenario, _ = configured
    entered, release = Event(), Event()
    original = executor.core.apply_frozen_intent_tx

    def paused(*args, **kwargs):
        entered.set()
        if not release.wait(timeout=10):
            raise AssertionError("synthetic transaction barrier not released")
        return original(*args, **kwargs)

    monkeypatch.setattr(executor.core, "apply_frozen_intent_tx", paused)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(apply, configured)
        try:
            assert entered.wait(timeout=10)
            with pytest.raises(Timeout):
                with scenario.session.lock:
                    pass
        finally:
            release.set()
        result = future.result(timeout=10)
    assert result["status"] == "recorded", result
    assert apply(configured)["status"] == "recorded"


def test_old_unrelated_order_can_still_settle(configured):
    scenario, _ = configured
    rules = rolling.FundRules.model_validate(
        {
            "calendar": "XSHG",
            "purchase_fee_rate": "0",
            "redemption_fee_bands": [{"fee_rate": "0"}],
            "confirmation_sessions": 1,
            "redemption_available_sessions": 1,
            "redemption_payment_sessions": 1,
        }
    )
    with scenario.session.lock:
        scenario.session.paper.submit_order(
            "sentiment", "old:002:2026-11-04", "002", "buy", "2026-11-04", rules, amount="10"
        )
    assert apply(configured)["status"] == "recorded"
    now = [scenario.now + timedelta(days=1, hours=-3)]
    scenario.session.paper.clock = lambda: now[0]
    history = [
        {
            "fund_code": "002",
            "nav_date": "2026-11-04",
            "nav": "1",
            "observed_at": now[0].isoformat(),
        }
    ]
    with scenario.session.lock:
        scenario.session.paper.advance(history)
    with closing(scenario.session.paper._connect()) as db:
        orders = scenario.session.paper._load(db, "sentiment")["orders"]
        assert next(row for row in orders if row["fund_code"] == "002")["status"] == "executed"
    now[0] += timedelta(days=1)
    with scenario.session.lock:
        scenario.session.paper.advance(history)
    with closing(scenario.session.paper._connect()) as db:
        orders = scenario.session.paper._load(db, "sentiment")["orders"]
        assert next(row for row in orders if row["fund_code"] == "002")["status"] == "confirmed"


def test_missing_qualification_does_not_touch_account(configured, monkeypatch):
    scenario, _ = configured
    monkeypatch.setattr(
        executor.eligibility, "read_main_strategy_eligibility", lambda *_: {"status": "waiting"}
    )
    result = apply(configured)
    assert result["status"] == "unknown" and "qualification" in result["detail"]
    with closing(scenario.session.paper._connect()) as db:
        state = scenario.session.paper._load(db, "sentiment")
        assert not state["orders"] and not state.get("advices", [])


def test_changed_forecast_does_not_touch_account(configured):
    scenario, _ = configured
    scenario.forecast.p_up = 0.2
    result = apply(configured)
    assert result["status"] == "unknown" and "frozen action" in result["detail"]
    with closing(scenario.session.paper._connect()) as db:
        state = scenario.session.paper._load(db, "sentiment")
        assert not state["orders"] and not state.get("advices", [])


def test_lost_execution_observation_recovers_without_duplicate(configured, monkeypatch):
    scenario, _ = configured
    original = executor.proofs._save

    def interrupted(*_args, **_kwargs):
        raise OSError("synthetic lost observation")

    monkeypatch.setattr(executor.proofs, "_save", interrupted)
    first = apply(configured)
    assert first["status"] == "unknown"
    assert first["receipt"]["outcome"]["order_id"] == first["order"]["order_id"]
    with closing(scenario.session.paper._connect()) as db:
        assert len(scenario.session.paper._load(db, "sentiment")["orders"]) == 1
    monkeypatch.setattr(executor.proofs, "_save", original)
    second = apply(configured)
    assert second["status"] == "recorded", second
    with closing(scenario.session.paper._connect()) as db:
        assert len(scenario.session.paper._load(db, "sentiment")["orders"]) == 1


def test_commit_crossing_deadline_does_not_duplicate_or_backfill(configured, monkeypatch):
    scenario, _ = configured
    clock = [scenario.now]
    scenario.session.clock = lambda: clock[0]
    scenario.session.paper.clock = lambda: clock[0]

    class CrossingConnection(sqlite3.Connection):
        def commit(self):
            result = super().commit()
            clock[0] = datetime(2026, 11, 3, 13, 0, 1, tzinfo=timezone.utc)
            return result

    def connect():
        return sqlite3.connect(
            scenario.session.paper.path, isolation_level=None, factory=CrossingConnection
        )

    monkeypatch.setattr(scenario.session.paper, "_connect", connect)
    first = apply(configured)
    assert first["status"] == "unknown"
    second = apply(configured)
    assert second["status"] == "unknown"
    assert not scenario.ledger._read(executor._EVENTS)
    with closing(connect()) as db:
        assert len(scenario.session.paper._load(db, "sentiment")["orders"]) == 1


def test_changed_plan_before_commit_rolls_back_transaction(configured, monkeypatch):
    scenario, _ = configured
    original = executor.plans.verify_plan_locked
    calls = 0

    def changed(*args):
        nonlocal calls
        calls += 1
        result = original(*args)
        return result if calls == 1 else {**result, "changed": True}

    monkeypatch.setattr(executor.plans, "verify_plan_locked", changed)
    result = apply(configured)
    assert result["status"] == "unknown" and "dependencies changed" in result["detail"]
    with closing(scenario.session.paper._connect()) as db:
        state = scenario.session.paper._load(db, "sentiment")
        assert not state["orders"] and not state.get("advices", [])
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 0


def test_partial_execution_observation_is_not_backfilled(configured, monkeypatch):
    scenario, _ = configured
    original = executor.proofs._sync

    def interrupted(ledger, name, check):
        original(ledger, name, check)
        if name == executor._EVENTS:
            raise OSError("synthetic observation interruption")

    monkeypatch.setattr(executor.proofs, "_sync", interrupted)
    first = apply(configured)
    assert first["status"] == "unknown"
    monkeypatch.setattr(executor.proofs, "_sync", original)
    retry = apply(configured)
    assert retry["status"] == "unknown" and retry["reason"] == "execution_completion_unverified"
    assert retry["receipt"]["outcome"]["order_id"]
    assert len(scenario.ledger._read(executor._EVENTS)) == 1
    with closing(scenario.session.paper._connect()) as db:
        assert len(scenario.session.paper._load(db, "sentiment")["orders"]) == 1


def test_tampered_existing_request_is_not_reused(configured):
    scenario, _ = configured
    assert apply(configured)["status"] == "recorded"
    with closing(scenario.session.paper._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("UPDATE requests SET payload='{}' WHERE account='sentiment'")
        db.commit()
    result = apply(configured)
    assert result["status"] == "unknown"
    with closing(scenario.session.paper._connect()) as db:
        assert len(scenario.session.paper._load(db, "sentiment")["orders"]) == 1


def test_sync_written_then_failure_and_uncertainty_failure_stays_unknown(configured, monkeypatch):
    scenario, action_id = configured
    original_sync = executor.proofs._sync
    original_append = scenario.ledger._append

    def interrupted_sync(ledger, name, check):
        original_sync(ledger, name, check)
        if name == executor._FINALS + "_sync_observations":
            raise OSError("synthetic final sync failure")

    def interrupted_marker(name, item):
        if name == executor._FINALS + "_uncertainties":
            raise OSError("synthetic uncertainty failure")
        return original_append(name, item)

    monkeypatch.setattr(executor.proofs, "_sync", interrupted_sync)
    monkeypatch.setattr(scenario.ledger, "_append", interrupted_marker)
    assert apply(configured)["status"] == "unknown"
    assert len(scenario.ledger._read(executor._FINALS + "_sync_observations")) == 1
    monkeypatch.setattr(executor.proofs, "_sync", original_sync)
    monkeypatch.setattr(scenario.ledger, "_append", original_append)
    retry = apply(configured)
    assert retry["status"] == "unknown", retry
    assert retry["reason"] == "execution_completion_unverified"
    assert retry["order"]["order_id"] == retry["receipt"]["outcome"]["order_id"]
    executor._COMPLETED.clear()  # 模拟新进程，不借用此前进程内观察。
    observed = executor.inspect_existing_execution(scenario.session, action_id=action_id)
    assert observed["status"] == "observed"
    assert observed["original_completion_authentication"] == "unknown"
    with closing(scenario.session.paper._connect()) as db:
        assert len(scenario.session.paper._load(db, "sentiment")["orders"]) == 1


def test_read_existing_after_deadline_and_dependency_change(configured, monkeypatch):
    scenario, action_id = configured
    first = apply(configured)
    assert first["status"] == "recorded"
    executor._COMPLETED.clear()  # 新进程只作当前时刻观察。
    valuation_time = datetime(2026, 11, 4, 9, 0, tzinfo=timezone.utc)
    scenario.session.paper.clock = lambda: valuation_time
    history = [
        {
            "fund_code": "001",
            "nav_date": "2026-11-04",
            "nav": "1",
            "observed_at": valuation_time.isoformat(),
        }
    ]
    scenario.session.paper.advance(history)
    later = datetime(2026, 11, 5, 10, 0, tzinfo=timezone.utc)
    scenario.session.clock = lambda: later
    scenario.session.paper.clock = lambda: later
    scenario.session.paper.advance(history)
    scenario.session.settings.enabled = False
    monkeypatch.setattr(
        executor.rolling, "revalidate_frozen_rolling_action", lambda *_: {"status": "unknown"}
    )
    monkeypatch.setattr(
        executor.eligibility, "read_main_strategy_eligibility", lambda *_: {"status": "unknown"}
    )
    monkeypatch.setattr(executor.plans, "implementation_identity", lambda: {"source": "changed"})
    observed = executor.inspect_existing_execution(scenario.session, action_id=action_id)
    assert observed["status"] == "observed"
    assert observed["observed_at"] == later.isoformat()
    assert observed["original_completion_authentication"] == "unknown"
    assert observed["order"]["order_id"] == first["receipt"]["outcome"]["order_id"]
    assert observed["order"]["status"] == "confirmed"
    retry = apply(configured)
    assert retry["status"] == "unknown"
    assert retry["order"]["order_id"] == observed["order"]["order_id"]
    with closing(scenario.session.paper._connect()) as db:
        assert len(scenario.session.paper._load(db, "sentiment")["orders"]) == 1


def test_committed_without_event_survives_changed_dependencies_and_settlement(
    configured, monkeypatch
):
    scenario, action_id = configured

    def interrupted(*_args, **_kwargs):
        raise OSError("synthetic lost execution observation")

    monkeypatch.setattr(executor.proofs, "_save", interrupted)
    assert apply(configured)["status"] == "unknown"
    scenario.forecast.p_up = 0.2
    later = datetime(2026, 11, 4, 10, 0, tzinfo=timezone.utc)
    scenario.session.clock = lambda: later
    scenario.session.paper.clock = lambda: later
    history = [
        {"fund_code": "001", "nav_date": "2026-11-04", "nav": "1", "observed_at": later.isoformat()}
    ]
    with scenario.session.lock:
        scenario.session.paper.advance(history)
    observed = executor.inspect_existing_execution(scenario.session, action_id=action_id)
    assert observed["status"] == "observed", observed
    retry = apply(configured)
    assert retry["status"] == "unknown"
    assert retry.get("order"), retry
    assert retry["order"]["status"] == "executed"
    assert retry["original_completion_authentication"] == "unknown"
    assert retry["order"]["order_id"] == retry["receipt"]["outcome"]["order_id"]
    assert not scenario.ledger._read(executor._EVENTS)


@pytest.mark.parametrize("field", ["units", "fee"])
def test_confirmed_buy_read_rejects_changed_quantity_or_fee(configured, field):
    scenario, action_id = configured
    assert apply(configured)["status"] == "recorded"
    now = datetime(2026, 11, 4, 9, tzinfo=timezone.utc)
    scenario.session.paper.clock = lambda: now
    scenario.session.paper.advance(
        [{"fund_code": "001", "nav_date": "2026-11-04", "nav": "1", "observed_at": now.isoformat()}]
    )
    with closing(scenario.session.paper._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        state = scenario.session.paper._load(db, "sentiment")
        state["orders"][0][field] = "999999"
        db.execute("UPDATE accounts SET state=? WHERE id='sentiment'", (json.dumps(state),))
        db.commit()
    result = executor.inspect_existing_execution(scenario.session, action_id=action_id)
    assert result["status"] == "unknown"


def test_paid_sale_remains_readable_after_restart(scenario, tmp_path, monkeypatch):
    session = scenario.session
    session.root = tmp_path
    session.lock = FileLock(str(tmp_path / "cycle.lock"), timeout=0)
    clock = [datetime(2026, 10, 29, 12, tzinfo=timezone.utc)]
    session.paper = PaperStore(tmp_path / "paper.sqlite", clock=lambda: clock[0])
    session.paper.create_account("sentiment", "Sentiment", "100")
    rules = rolling.plans.read_main_strategy_plan(session, "plan")["event"]["identity"]["account"][
        "policy"
    ]["rules"]["001"]
    session.paper.submit_order("sentiment", "seed", "001", "buy", "2026-10-30", rules, amount="10")
    clock[0] = datetime(2026, 10, 30, 9, tzinfo=timezone.utc)
    seed_nav = [
        {
            "fund_code": "001",
            "nav_date": "2026-10-30",
            "nav": "1",
            "observed_at": clock[0].isoformat(),
        }
    ]
    session.paper.advance(seed_nav)
    clock[0] = datetime(2026, 11, 2, 9, tzinfo=timezone.utc)
    session.paper.advance(seed_nav)
    clock[0] = scenario.now
    scenario.forecast.p_up = 0.2
    scenario.rule.mode = "disabled_baseline"
    scenario.spec.minimum_buy_amount = 1
    plan = rolling.plans.read_main_strategy_plan(session, "plan")
    event = {"identity": {"plan_id": "plan", "plan_proof": plan}}
    monkeypatch.setattr(
        executor.eligibility,
        "read_main_strategy_eligibility",
        lambda *_: {"status": "eligible", "event": event},
    )
    monkeypatch.setattr(
        executor.eligibility, "inspect_eligibility_locked", lambda *_: {"event": event}
    )
    monkeypatch.setattr(executor.plans, "verify_plan_locked", lambda *_: plan)
    frozen = rolling.freeze_rolling_action(
        session, plan_id="plan", intent_id="intent", prediction_id="prediction"
    )
    action_id = frozen["event"]["record_id"]
    result = executor.apply_future_strategy(
        session, action_id=action_id, eligibility_id="eligibility", paired_path="synthetic"
    )
    assert result["status"] == "recorded", result
    clock[0] = datetime(2026, 11, 4, 9, tzinfo=timezone.utc)
    sell_nav = [
        {
            "fund_code": "001",
            "nav_date": "2026-11-04",
            "nav": "1.1",
            "observed_at": clock[0].isoformat(),
        }
    ]
    session.paper.advance(sell_nav)
    clock[0] = datetime(2026, 11, 5, 9, tzinfo=timezone.utc)
    session.paper.advance(sell_nav)
    executor._COMPLETED.clear()
    session.clock = lambda: clock[0]
    reviewed = executor.inspect_existing_execution(session, action_id=action_id)
    assert reviewed["status"] == "observed", reviewed
    assert reviewed["order"]["status"] == "paid"
    assert reviewed["order"]["order_id"] == result["receipt"]["outcome"]["order_id"]
    assert reviewed["original_completion_authentication"] == "unknown"
    with closing(session.paper._connect()) as db:
        pristine = session.paper._load(db, "sentiment")
        for field, value in (("status", "impossible"), ("fee", "-99"), ("proceeds", "999999")):
            changed = json.loads(json.dumps(pristine))
            order = next(row for row in changed["orders"] if row["side"] == "sell")
            order[field] = value
            db.execute("BEGIN IMMEDIATE")
            db.execute("UPDATE accounts SET state=? WHERE id='sentiment'", (json.dumps(changed),))
            db.commit()
            assert (
                executor.inspect_existing_execution(session, action_id=action_id)["status"]
                == "unknown"
            )
