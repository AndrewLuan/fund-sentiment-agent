"""V3 历史来源读取的临时账户合成验证。"""

from contextlib import closing
from datetime import timedelta

import pytest
from filelock import FileLock
from test_main_strategy_atomic_executor import apply
from test_main_strategy_rolling_action import add_plan, signal_report

from fund_research import main_strategy_atomic_executor as executor
from fund_research import main_strategy_v3_history as history
from fund_research import paired_portfolio_protocol as directories
from fund_research.paper import AdviceIntent, PaperStore

pytest_plugins = ("test_main_strategy_atomic_executor",)


def _advance_clock(scenario):
    scenario.session.clock = lambda: scenario.now + timedelta(seconds=1)
    scenario.session.paper.clock = scenario.session.clock


def _stub_plan(monkeypatch, scenario, event):
    event["identity"]["implementation_identity"]["history_contract"] = {
        "schema": history.history_contract._SCHEMA
    }
    monkeypatch.setattr(
        history.history_contract, "verify_contract", lambda *_: {"status": "supported"}
    )
    monkeypatch.setattr(history.plans, "_records", lambda *_: ({"event": event}, {}, {"event": {}}))
    original = scenario.session.ledger._read

    def read(name):
        if name == history.plans._FINALS + "_sync_observations":
            return [
                {
                    "event_id": "event",
                    "observed_at": (scenario.now - timedelta(hours=1)).isoformat(),
                }
            ]
        return original(name)

    monkeypatch.setattr(scenario.session.ledger, "_read", read)
    monkeypatch.setattr(history.plans, "_source", lambda: "source")
    monkeypatch.setattr(
        history.plans, "implementation_identity", lambda: {"implementation": "fixture"}
    )


def test_local_v3_action_receipt_recovery_after_restart(configured, monkeypatch):
    scenario, action_id = configured
    _advance_clock(scenario)
    result = apply(configured)
    assert result["status"] == "recorded"
    plan_event = {
        "event_id": "event",
        "record_id": "plan",
        "identity": {
            "source_sha256": "source",
            "implementation_identity": {"implementation": "fixture"},
            "plan": {},
            "account": history.plans.read_main_strategy_plan(scenario.session, "plan")["event"][
                "identity"
            ]["account"],
        },
    }
    _stub_plan(monkeypatch, scenario, plan_event)
    executor._COMPLETED.clear()
    with (
        scenario.session.lock,
        scenario.session.ledger.lock,
        closing(scenario.session.paper._connect()) as db,
    ):
        db.execute("BEGIN")
        state = scenario.session.paper._load(db, "sentiment")
        intent = AdviceIntent.model_validate(result["receipt"]["intent"])
        proof = history.verify_v3_trade_locked(
            scenario.session,
            db,
            prediction=scenario.forecast,
            intent=intent,
            order=state["orders"][0],
        )
        assert proof["status"] == "local_records_verified"
        assert proof["action_id"] == action_id
        assert proof["original_completion_authentication"] == "unknown"
        assert proof["profit_authentication"] == "requires_trade_audit"
        original_read = scenario.session.ledger._read

        def late_sync(name):
            rows = original_read(name)
            if name == history.rolling._FINALS + "_sync_observations":
                rows = [dict(item) for item in rows]
                rows[0]["observed_at"] = (scenario.now + timedelta(seconds=1)).isoformat()
                rows[0]["sync_observation_sha256"] = directories._digest(
                    {k: v for k, v in rows[0].items() if k != "sync_observation_sha256"}
                )
            return rows

        scenario.session.clock = lambda: scenario.now + timedelta(seconds=2)
        monkeypatch.setattr(scenario.session.ledger, "_read", late_sync)
        with pytest.raises(ValueError, match="forecast or order timing"):
            history.verify_v3_trade_locked(
                scenario.session,
                db,
                prediction=scenario.forecast,
                intent=intent,
                order=state["orders"][0],
            )
        monkeypatch.setattr(scenario.session.ledger, "_read", original_read)
        scenario.forecast.p_up = 0.71
        with pytest.raises(ValueError, match="forecast or order timing"):
            history.verify_v3_trade_locked(
                scenario.session,
                db,
                prediction=scenario.forecast,
                intent=intent,
                order=state["orders"][0],
            )
        scenario.forecast.p_up = 0.7
        scenario.forecast.deadline += timedelta(seconds=1)
        with pytest.raises(ValueError, match="forecast or order timing"):
            history.verify_v3_trade_locked(
                scenario.session,
                db,
                prediction=scenario.forecast,
                intent=intent,
                order=state["orders"][0],
            )
        scenario.forecast.deadline -= timedelta(seconds=1)

        def simultaneous_plan_sync(name):
            if name == history.plans._FINALS + "_sync_observations":
                return [{"event_id": "event", "observed_at": scenario.now.isoformat()}]
            return original_read(name)

        monkeypatch.setattr(scenario.session.ledger, "_read", simultaneous_plan_sync)
        with pytest.raises(ValueError, match="plan final sync timing"):
            history.verify_v3_trade_locked(
                scenario.session,
                db,
                prediction=scenario.forecast,
                intent=intent,
                order=state["orders"][0],
            )
        monkeypatch.setattr(scenario.session.ledger, "_read", original_read)
        scenario.rule.mode = "rolling_exact_model_v1"
        add_plan(scenario, "candidate", "a" * 64, scenario.now - timedelta(hours=1))
        with pytest.raises(ValueError, match="evaluation selection changed"):
            history.verify_v3_trade_locked(
                scenario.session,
                db,
                prediction=scenario.forecast,
                intent=intent,
                order=state["orders"][0],
            )
        scenario.rule.mode = "disabled_baseline"
        changed = {**state["orders"][0], "amount": "999"}
        with pytest.raises(ValueError, match="order or advice changed"):
            history.verify_v3_trade_locked(
                scenario.session, db, prediction=scenario.forecast, intent=intent, order=changed
            )
        db.rollback()


def test_v3_signal_history_checks_model_binding(scenario, tmp_path, monkeypatch):
    session = scenario.session
    session.root = tmp_path
    session.lock = FileLock(str(tmp_path / "cycle.lock"), timeout=0)
    session.paper = PaperStore(tmp_path / "paper.sqlite", clock=session.clock)
    session.paper.create_account("sentiment", "Sentiment", "100")
    scenario.spec.minimum_buy_amount = 1
    add_plan(scenario, "candidate", "a" * 64, scenario.now - timedelta(hours=1))
    signal = signal_report("a" * 64, probability=0.8)
    signal.update(
        opportunity_receipt={"fixture": True},
        result_event={"fixture": True},
        result_receipt={"fixture": True},
        completion={"fixture": True},
    )
    scenario.reports.append(signal)
    plan = history.plans.read_main_strategy_plan(session, "plan")
    full = {"identity": {"plan_id": "plan", "plan_proof": plan}}
    monkeypatch.setattr(
        executor.eligibility,
        "read_main_strategy_eligibility",
        lambda *_: {"status": "eligible", "event": full},
    )
    monkeypatch.setattr(
        executor.eligibility, "inspect_eligibility_locked", lambda *_: {"event": full}
    )
    monkeypatch.setattr(executor.plans, "verify_plan_locked", lambda *_: plan)
    frozen = history.rolling.freeze_rolling_action(
        session, plan_id="plan", intent_id="intent", prediction_id="prediction"
    )
    assert frozen["status"] == "recorded", frozen
    _advance_clock(scenario)
    saved = executor.apply_future_strategy(
        session,
        action_id=frozen["event"]["record_id"],
        eligibility_id="eligible",
        paired_path="synthetic",
    )
    assert saved["status"] == "recorded", saved
    event = {
        "event_id": "event",
        "record_id": "plan",
        "identity": {
            "source_sha256": "source",
            "implementation_identity": {"implementation": "fixture"},
            **plan["event"]["identity"],
        },
    }
    _stub_plan(monkeypatch, scenario, event)
    with session.lock, session.ledger.lock, closing(session.paper._connect()) as db:
        db.execute("BEGIN")
        order = session.paper._load(db, "sentiment")["orders"][0]
        intent = AdviceIntent.model_validate(saved["receipt"]["intent"])
        verified = history.verify_v3_trade_locked(
            session, db, prediction=scenario.forecast, intent=intent, order=order
        )
        assert verified["decision_source"] == "fixed_horizon_signal"
        scenario.reports[0]["result_event"] = None
        with pytest.raises(ValueError, match="signal proof changed"):
            history.verify_v3_trade_locked(
                session, db, prediction=scenario.forecast, intent=intent, order=order
            )
        scenario.reports[0]["result_event"] = {"fixture": True}
        scenario.reports[0]["result"]["fixed_horizon_net_profit_probability"] = 0.2
        with pytest.raises(ValueError, match="signal proof changed"):
            history.verify_v3_trade_locked(
                session, db, prediction=scenario.forecast, intent=intent, order=order
            )
        db.rollback()


def test_blocked_v3_advice_can_be_verified_without_order(configured, monkeypatch):
    scenario, _ = configured
    scenario.spec.minimum_buy_amount = 1000
    _advance_clock(scenario)
    saved = apply(configured)
    assert saved["status"] == "recorded" and saved["receipt"]["outcome"]["status"] == "blocked"
    plan = history.plans.read_main_strategy_plan(scenario.session, "plan")
    event = {
        "event_id": "event",
        "record_id": "plan",
        "identity": {
            "source_sha256": "source",
            "implementation_identity": {"implementation": "fixture"},
            **plan["event"]["identity"],
        },
    }
    _stub_plan(monkeypatch, scenario, event)
    with (
        scenario.session.lock,
        scenario.session.ledger.lock,
        closing(scenario.session.paper._connect()) as db,
    ):
        db.execute("BEGIN")
        intent = AdviceIntent.model_validate(saved["receipt"]["intent"])
        proof = history.verify_v3_trade_locked(
            scenario.session, db, prediction=scenario.forecast, intent=intent, order=None
        )
        assert proof["receipt"]["outcome"]["status"] == "blocked"
        assert proof["action_event"]["record_id"] == proof["action_id"]
        db.rollback()
