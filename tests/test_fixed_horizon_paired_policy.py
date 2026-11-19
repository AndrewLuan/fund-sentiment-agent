"""用合成前向记录验证固定期限门控、回退和时间边界。"""

import socket
from copy import deepcopy
from datetime import timedelta

import pytest
from test_provisional_candidate_selection import completed_run as completed_run
from test_shadow_counterfactual_evaluation_signal import prepared as prepared
from test_shadow_counterfactual_future_signal import available as available
from test_shadow_counterfactual_scenario import cold_setup as cold_setup

from fund_research import fixed_horizon_paired_policy as paired
from fund_research import shadow_counterfactual_evaluation_signal as signals
from fund_research.paper import _instant


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic fixed-horizon paired policy attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


@pytest.fixture
def inputs(prepared):
    live, _, args, _, _ = prepared
    report = signals.record_evaluation_signal(live, **args)
    assert report["status"] == "predicted", report
    event = report["opportunity"]
    context, identity = event["dependencies"], event["identity"]
    binding, protocol = context["evaluation"], context["protocol"]
    policy = {
        "policy_name": "synthetic_fixed_horizon",
        "shadow_plan_id": identity["plan_id"],
        "evaluation_plan_id": identity["evaluation_plan_id"],
        "model_id": identity["model_id"],
        "model_sha256": binding["model_sha256"],
        "nav_method_id": context["forecast"]["method_id"],
        "frozen_at": (_instant(binding["completed_at"]) + timedelta(microseconds=1)).isoformat(),
        "start_at": binding["protocol"]["start_at"],
        "end_date": binding["protocol"]["end_target_date"],
        "observation_cutoff": protocol["observation_cutoff"],
        "funds": {
            code: {"initial_budget": fund["amount"], "rules": fund["rules"]}
            for code, fund in protocol["funds"].items()
        },
        "holding_sessions": protocol["holding_sessions"],
        "buy_threshold": protocol["buy_threshold"],
        "sell_threshold": 0.45,
        "min_fixed_horizon_probability": 0.6,
        "unavailable_buy_fallback": "nav_baseline",
    }
    model = {
        "status": "available",
        "model_id": identity["model_id"],
        "model_sha256": binding["model_sha256"],
        "target": paired.shadow_plans._SHADOW_TARGET,
    }
    return live, policy, context["forecast"], identity["intent_id"], report, model


def decide(inputs, *, policy=None, forecast=None, report=..., model=None, now=None):
    live, saved_policy, saved_forecast, intent_id, saved_report, saved_model = inputs
    return paired.compare_fixed_horizon_actions(
        policy or saved_policy,
        forecast or saved_forecast,
        intent_id=intent_id,
        signal=saved_report if report is ... else report,
        model_status=saved_model if model is None else model,
        observed_at=now or live.clock(),
    )


def test_fixed_horizon_gate_preserves_baseline_and_target(inputs):
    original = deepcopy(inputs[1:])
    accepted = decide(inputs)
    assert accepted["baseline_action"] == accepted["candidate_action"] == "buy"
    assert accepted["fixed_horizon_net_profit_probability"] == 0.7
    assert accepted["probability_target"] == paired.shadow_plans._SHADOW_TARGET
    assert accepted["candidate_mapping"] == "fixed_horizon_probability_buy_gate_experimental"
    assert accepted["input_authentication"] == "caller_declared"
    assert accepted["strategy_improvement_validated"] is False
    stricter = {**inputs[1], "min_fixed_horizon_probability": 0.8}
    blocked = decide(inputs, policy=stricter)
    assert blocked["baseline_action"] == "buy" and blocked["candidate_action"] == "hold"
    assert blocked["candidate_reason"] == "fixed_horizon_gate_not_met"
    assert inputs[1:] == original


@pytest.mark.parametrize("p_up, action", [(0.45, "sell"), (0.5, "hold")])
def test_sell_and_hold_ignore_missing_signal(inputs, p_up, action):
    forecast = {**inputs[2], "p_up": p_up}
    result = decide(inputs, forecast=forecast, report=None)
    assert result["baseline_action"] == result["candidate_action"] == action
    assert result["candidate_reason"] == "nav_threshold"


@pytest.mark.parametrize("fallback, expected", [("nav_baseline", "buy"), ("hold", "hold")])
def test_missing_signal_uses_frozen_fallback(inputs, fallback, expected):
    policy = {**inputs[1], "unavailable_buy_fallback": fallback}
    result = decide(inputs, policy=policy, report=None)
    assert result["baseline_action"] == "buy" and result["candidate_action"] == expected
    assert result["signal_status"] == "signal_missing"


@pytest.mark.parametrize(
    "kind",
    ["wrong_target", "wrong_model", "missing_receipt", "tampered_q", "same_time", "wrong_intent"],
)
def test_unavailable_or_mismatched_signal_falls_back(inputs, kind):
    report, model, now = deepcopy(inputs[4]), deepcopy(inputs[5]), None
    if kind == "wrong_target":
        model["target"] = "positive_final_net_profit_among_completed_nonzero_cases"
    elif kind == "wrong_model":
        model["model_id"] = "f" * 64
    elif kind == "missing_receipt":
        report["completion"] = None
    elif kind == "tampered_q":
        report["result"]["fixed_horizon_net_profit_probability"] = 0.99
    elif kind == "same_time":
        now = _instant(report["completion"]["observed_at"])
    else:
        report["opportunity"]["identity"]["intent_id"] = "different"
    result = decide(inputs, report=report, model=model, now=now)
    assert result["baseline_action"] == result["candidate_action"] == "buy"
    assert result["fixed_horizon_net_profit_probability"] is None
    assert result["signal_status"] != "signal_available"


@pytest.mark.parametrize(
    "kind", ["late", "wrong_fund", "wrong_method", "wrong_target", "policy_cutoff"]
)
def test_forecast_scope_and_actual_deadline_rejected(inputs, kind):
    live, policy, forecast, *_ = inputs
    forecast, policy = deepcopy(forecast), deepcopy(policy)
    now = live.clock()
    if kind == "late":
        now = _instant(forecast["deadline"]) + timedelta(microseconds=1)
    elif kind == "wrong_fund":
        forecast["fund_code"] = "999999"
    elif kind == "wrong_method":
        forecast["method_id"] = "other"
    elif kind == "wrong_target":
        forecast["target_nav_date"] = "2026-05-20"
    else:
        policy["observation_cutoff"] = "20:30:00"
    with pytest.raises(ValueError):
        decide(inputs, forecast=forecast, policy=policy, now=now)


def test_model_and_evaluation_must_precede_policy_freeze(inputs):
    report = inputs[4]
    same_time = report["opportunity"]["dependencies"]["evaluation"]["completed_at"]
    policy = {**inputs[1], "frozen_at": same_time}
    result = decide(inputs, policy=policy)
    assert result["candidate_action"] == "buy" and result["signal_status"] == "signal_invalid"


def test_policy_hash_includes_fixed_horizon_and_fallback(inputs):
    first = decide(inputs)
    changed = decide(
        inputs, policy={**inputs[1], "holding_sessions": inputs[1]["holding_sessions"] + 1}
    )
    assert first["policy_sha256"] != changed["policy_sha256"]
    assert changed["signal_status"] == "signal_invalid"
