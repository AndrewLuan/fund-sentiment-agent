"""验证基线回退在真实临时配对库中的冻结与执行。"""

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from test_paid_shadow_adoption_carrier_plan import rig
from test_paid_shadow_adoption_executor import setup_execution
from test_provisional_comparison_policy import forecast

from fund_research import paid_shadow_adoption_carrier as carrier
from fund_research import paid_shadow_adoption_carrier_plan as plans
from fund_research import paid_shadow_adoption_executor as executor
from fund_research import paid_shadow_adoption_fallback as fallback


def setup_fallback(tmp_path, monkeypatch, probability):
    session, clock, bound, _, prediction = setup_execution(tmp_path, monkeypatch)
    prediction["p_up"] = probability
    monkeypatch.setattr(session.ledger, "validate_forecast_dependencies", lambda _: None)
    return session, clock, bound, prediction


@pytest.mark.parametrize(("probability", "expected"), [(0.4, "sell"), (0.5, "hold")])
def test_freeze_execute_retry_and_historical_read(tmp_path, monkeypatch, probability, expected):
    session, clock, bound, _ = setup_fallback(tmp_path, monkeypatch, probability)
    frozen = fallback.freeze_action(session, bound["binding_id"], "prediction")
    assert frozen["status"] == "locally_recorded", frozen
    assert frozen["event"]["identity"]["baseline_action"] == expected
    assert (
        fallback.freeze_action(session, bound["binding_id"], "prediction")["action_id"]
        == frozen["action_id"]
    )
    result = executor.apply_action(session, bound["binding_id"], frozen["action_id"])
    assert result["status"] == "observed", result
    assert result["created"] is True
    assert all(
        arm["advice"]["intent"]["action"] == expected for arm in result["receipt"]["arms"].values()
    )
    with sqlite3.connect(bound["account_path"]) as db:
        states = [json.loads(row[0]) for row in db.execute("SELECT state FROM accounts")]
    assert all(len(state["advices"]) == 1 for state in states)
    clock[0] = datetime(2026, 1, 5, tzinfo=timezone.utc)
    retry = executor.apply_action(session, bound["binding_id"], frozen["action_id"])
    assert retry["status"] == "observed", retry
    assert retry["created"] is False
    assert retry["receipt"] == result["receipt"]


def test_selected_direction_cannot_bypass_archive(tmp_path, monkeypatch):
    session, _, bound, _ = setup_fallback(tmp_path, monkeypatch, 0.7)
    result = fallback.freeze_action(session, bound["binding_id"], "prediction")
    assert result["status"] == "unknown"
    assert "direction_has_selected_archive" in result["detail"]


def test_unselected_buy_creates_orders_in_both_arms(tmp_path, monkeypatch):
    session, clock, generic, archive = rig(tmp_path, monkeypatch)
    session.root = tmp_path
    session.settings = SimpleNamespace(enabled=True)
    generic["protocol"]["frozen_at"] = "2025-12-31T20:00:00+08:00"
    archive["event"]["identity"]["fund_code"] = "sell"
    policy_reader = plans.policies.read_policy

    def sell_policy(*args):
        result = policy_reader(*args)
        result["event"]["identity"]["plan"].update(
            action="sell", target="paid_sell_minus_holding_control_net_profit"
        )
        return result

    monkeypatch.setattr(plans.policies, "read_policy", sell_policy)
    plan = plans.register_plan(session, "a" * 64, {"buy": None, "sell": "archive"})
    assert plan["status"] == "locally_recorded", plan
    clock[0] += timedelta(seconds=1)
    bound = carrier.initialize(session, plan["plan_id"])
    assert bound["status"] == "locally_recorded", bound
    clock[0] = datetime(2026, 1, 4, tzinfo=timezone.utc)
    prediction = forecast(0.7)
    prediction.update(
        prediction_id="prediction",
        information_cutoff="2026-01-03T23:00:00+00:00",
        issued_at="2026-01-03T23:01:00+00:00",
        deadline="2026-01-04T12:45:00+00:00",
    )
    records = session.ledger.records
    monkeypatch.setattr(
        session.ledger,
        "records",
        lambda key: [prediction] if key == "predictions" else records(key),
    )
    monkeypatch.setattr(session.ledger, "validate_forecast_dependencies", lambda _: None)
    frozen = fallback.freeze_action(session, bound["binding_id"], "prediction")
    assert frozen["status"] == "locally_recorded", frozen
    result = executor.apply_action(session, bound["binding_id"], frozen["action_id"])
    assert result["status"] == "observed", result
    assert all(arm["advice"]["status"] == "submitted" for arm in result["receipt"]["arms"].values())


def test_changed_prediction_and_expired_action_are_rejected(tmp_path, monkeypatch):
    session, clock, bound, prediction = setup_fallback(tmp_path, monkeypatch, 0.5)
    frozen = fallback.freeze_action(session, bound["binding_id"], "prediction")
    assert frozen["status"] == "locally_recorded"
    prediction["p_up"] = 0.4
    assert (
        executor.apply_action(session, bound["binding_id"], frozen["action_id"])["status"]
        == "unknown"
    )
    prediction["p_up"] = 0.5
    clock[0] = datetime(2026, 1, 5, tzinfo=timezone.utc)
    result = executor.apply_action(session, bound["binding_id"], frozen["action_id"])
    assert result["status"] == "waiting", result


def test_second_prediction_for_same_fund_and_day_conflicts(tmp_path, monkeypatch):
    session, _, bound, prediction = setup_fallback(tmp_path, monkeypatch, 0.5)
    first = fallback.freeze_action(session, bound["binding_id"], "prediction")
    assert first["status"] == "locally_recorded"
    prediction["prediction_id"] = "second-prediction"
    result = fallback.freeze_action(session, bound["binding_id"], "second-prediction")
    assert result["status"] == "unknown"
    assert "fallback_action_conflict" in result["detail"]
