"""离线验证固定期限策略的受控载体、事前观察与中断边界。"""

import socket
from contextlib import contextmanager
from copy import deepcopy
from datetime import timedelta

import pytest
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_policy import forecast
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_liquidation_terms import controlled as controlled
from test_provisional_paired_control import ticking_prepared as ticking_prepared
from test_shadow_counterfactual_evaluation_signal import prepared as shadow_prepared  # noqa: F401
from test_shadow_counterfactual_future_signal import available as available
from test_shadow_counterfactual_scenario import cold_setup as cold_setup

from fund_research import fixed_horizon_paired_evidence as evidence
from fund_research import provisional_paired_lot_liquidation as lot_liquidation
from fund_research import provisional_trade_cases as cases
from fund_research import trusted_model_bytes
from fund_research.models import Forecast
from fund_research.paper import _instant


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic test attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


@pytest.fixture
def fixed(controlled, monkeypatch):
    live, clock, initialized = controlled
    lot_liquidation.register_lot_terms(live, initialized["protocol"]["protocol_id"])
    synthetic_executor = {
        "schema": "fixed_horizon_paired_executor_v1",
        "modules": {"synthetic-executor.py": "d" * 64},
        "runtime": {"scope": "offline_fixture"},
    }
    monkeypatch.setattr(evidence.guard, "executor_identity", lambda: deepcopy(synthetic_executor))
    carrier = initialized["protocol"]["protocol"]
    (live.root / "shadow-counterfactual-models").mkdir()
    model_hash = trusted_model_bytes.put_bytes(
        live.root / "shadow-counterfactual-models", b"fixture-model"
    )
    policy = {
        "policy_name": "fixture",
        "shadow_plan_id": "a" * 64,
        "evaluation_plan_id": "b" * 64,
        "model_id": "c" * 64,
        "model_sha256": model_hash,
        "nav_method_id": carrier["nav_method_id"],
        "frozen_at": live.clock().isoformat(),
        "start_at": (_instant(carrier["start_at"]) + timedelta(seconds=1)).isoformat(),
        "end_date": carrier["end_date"],
        "observation_cutoff": "20:30:00",
        "funds": carrier["funds"],
        "holding_sessions": 3,
        "buy_threshold": carrier["buy_threshold"],
        "sell_threshold": carrier["sell_threshold"],
        "min_fixed_horizon_probability": 0.6,
        "unavailable_buy_fallback": "nav_baseline",
    }
    binding = {"model_sha256": model_hash, "fixture": True}
    monkeypatch.setattr(
        evidence.evaluation, "read_future_evaluation", lambda *_: {"status": "registered"}
    )
    monkeypatch.setattr(evidence, "_fixed_binding", lambda *_: binding)
    monkeypatch.setattr(evidence, "_model_event", lambda *_: {"evaluation": {}})

    @contextmanager
    def reserve(session, _model):
        with cases._reserve_account(session) as path:
            yield path, lambda: None

    monkeypatch.setattr(evidence, "_reserve", reserve)
    return live, clock, initialized, policy


def register(fixed, policy=None):
    live, _, initialized, original = fixed
    return evidence.register_policy(
        live,
        initialized["paired_path"],
        carrier_protocol_id=initialized["protocol"]["protocol_id"],
        policy=original if policy is None else policy,
    )


def test_registration_uses_bound_empty_carrier_and_retries(fixed):
    first = register(fixed)
    second = register(fixed)
    assert first["status"] == second["status"] == "observed"
    assert first["created"] and not second["created"]
    assert not first["execution_authorized"]
    assert first["event"]["identity"]["carrier_model_role"] == "legacy_storage_identity_only"
    assert (
        first["event"]["identity"]["policy"]["model_id"]
        != fixed[2]["protocol"]["protocol"]["candidate_model_id"]
    )
    assert first["final_observation"] == second["final_observation"]


def test_registration_rejects_mismatched_carrier_and_disabled(fixed):
    live, _, _, policy = fixed
    wrong = {**policy, "buy_threshold": 0.99}
    with pytest.raises(ValueError, match="carrier and fixed policy differ"):
        register(fixed, wrong)
    live.settings = live.settings.model_copy(update={"enabled": False})
    with pytest.raises(ValueError, match="disabled"):
        register(fixed)
    assert not live.ledger._read(evidence._POLICIES)


def test_interrupted_observation_never_recreates_completion(fixed, monkeypatch):
    live, _, _, _ = fixed
    original = evidence.control._sync

    def interrupted(ledger, name, check):
        original(ledger, name, check)
        if name == evidence._POLICY_OBSERVATIONS:
            raise OSError("interrupted")

    monkeypatch.setattr(evidence.control, "_sync", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        register(fixed)
    monkeypatch.setattr(evidence.control, "_sync", original)
    retry = register(fixed)
    assert retry["status"] == "unknown" and not retry["created"]
    assert not live.ledger._read(evidence._POLICY_FINALS)


@pytest.mark.parametrize("failure", ["sync_error", "cross_start"])
def test_final_sync_failure_or_crossing_is_uncertain(fixed, monkeypatch, failure):
    live, clock, _, policy = fixed
    original = evidence.control._sync

    def interrupted(ledger, name, check):
        original(ledger, name, check)
        if name == evidence._POLICY_FINALS:
            if failure == "sync_error":
                raise OSError("final sync interrupted")
            clock[0] = _instant(policy["start_at"])

    monkeypatch.setattr(evidence.control, "_sync", interrupted)
    if failure == "sync_error":
        with pytest.raises(OSError, match="final sync interrupted"):
            register(fixed)
    else:
        assert register(fixed)["status"] == "unknown"
    events, _, finals = evidence._records(
        live.ledger,
        _instant(live.clock()),
        evidence._POLICIES,
        evidence._POLICY_OBSERVATIONS,
        evidence._POLICY_FINALS,
    )
    assert len(events) == 1 and not finals


def test_backwards_clock_event_is_rejected(fixed):
    live, _, _, _ = fixed
    first = register(fixed)
    event = dict(first["event"])
    event["recorded_at"] = (
        _instant(event["identity"]["policy"]["frozen_at"]) - timedelta(seconds=1)
    ).isoformat()
    event["event_sha256"] = evidence.directories._digest(
        {k: v for k, v in event.items() if k != "event_sha256"}
    )

    class Ledger:
        def _read(self, name):
            return [event] if name == evidence._POLICIES else []

    with pytest.raises(ValueError, match="event invalid"):
        evidence._records(
            Ledger(),
            _instant(live.clock()),
            evidence._POLICIES,
            evidence._POLICY_OBSERVATIONS,
            evidence._POLICY_FINALS,
        )


def test_evaluation_binding_checks_actual_shadow_scope(shadow_prepared):  # noqa: F811
    live, _, args, _, _ = shadow_prepared
    report = evidence.signal.record_evaluation_signal(live, **args)
    context = report["opportunity"]["dependencies"]
    binding = context["evaluation"]
    shadow = context["protocol"]
    policy = evidence.mapping.FixedHorizonPairedPolicy.model_validate(
        {
            "policy_name": "fixture",
            "shadow_plan_id": binding["protocol"]["plan_id"],
            "evaluation_plan_id": args["evaluation_plan_id"],
            "model_id": binding["protocol"]["model_id"],
            "model_sha256": binding["model_sha256"],
            "nav_method_id": shadow["nav_method_id"],
            "frozen_at": (
                _instant(binding["completed_at"]) + timedelta(microseconds=1)
            ).isoformat(),
            "start_at": binding["protocol"]["start_at"],
            "end_date": binding["protocol"]["end_target_date"],
            "observation_cutoff": shadow["observation_cutoff"],
            "funds": {
                code: {"initial_budget": fund["amount"], "rules": fund["rules"]}
                for code, fund in shadow["funds"].items()
            },
            "holding_sessions": shadow["holding_sessions"],
            "buy_threshold": shadow["buy_threshold"],
            "sell_threshold": 0.45,
            "min_fixed_horizon_probability": 0.6,
            "unavailable_buy_fallback": "hold",
        }
    )
    with evidence.directories._pinned_root(live.ledger) as check:
        assert evidence._fixed_binding(live, policy, _instant(live.clock()), check) == binding
        mismatch = policy.model_copy(update={"holding_sessions": policy.holding_sessions + 1})
        with pytest.raises(ValueError, match="strategy policy differ"):
            evidence._fixed_binding(live, mismatch, _instant(live.clock()), check)


@pytest.mark.parametrize("lookup_error", [False, True])
def test_missing_or_broken_signal_freezes_fallback_and_is_idempotent(
    fixed, monkeypatch, lookup_error
):
    live, clock, initialized, policy = fixed
    registered = register(fixed)
    clock[0] = _instant("2026-04-27T20:11:00+08:00")
    fund = next(iter(policy["funds"]))
    value = forecast()
    value.update(
        fund_code=fund,
        method_id=policy["nav_method_id"],
        base_nav_date="2026-04-27",
        target_nav_date="2026-04-28",
        information_cutoff="2026-04-27T20:09:00+08:00",
        issued_at="2026-04-27T20:10:00+08:00",
        deadline="2026-04-27T20:20:00+08:00",
    )
    prediction = Forecast.model_validate(value)
    verified = {
        "prediction": prediction,
        "persistence_observation": {
            "proof_sha256": "f" * 64,
            "observed_at": "2026-04-27T20:10:30+08:00",
        },
        "prediction_persistence_status": "within_deadline",
        "authenticated_timing_score_eligibility": "eligible_if_other_checks_pass",
    }
    monkeypatch.setattr(
        evidence.forecasts, "verify_forecast_prediction", lambda *_a, **_k: verified
    )

    def read_signals(_session):
        if lookup_error:
            raise ValueError("broken signal proof")
        return []

    monkeypatch.setattr(evidence.signal, "read_evaluation_signals", read_signals)
    monkeypatch.setattr(
        evidence.model_load, "inspect_counterfactual_model", lambda *_: {"status": "unavailable"}
    )

    def action():
        return evidence.freeze_action(
            live,
            initialized["paired_path"],
            policy_id=registered["event"]["record_id"],
            intent_id="intent-1",
            prediction_id=prediction.prediction_id,
        )

    first, second = action(), action()
    decision = first["event"]["identity"]["decision"]
    assert first["status"] == "observed" and not second["created"]
    assert decision["baseline_action"] == decision["candidate_action"] == "buy"
    assert decision["signal_status"] == "signal_missing"
    assert first["event"]["identity"]["signal_lookup_status"] == (
        "unavailable" if lookup_error else "available"
    )
    assert first["execution_authorized"] is False


def test_carrier_end_must_equal_fixed_policy_end(fixed):
    policy = {**fixed[3], "end_date": "2026-05-01"}
    assert policy["end_date"] < fixed[2]["protocol"]["protocol"]["end_date"]
    with pytest.raises(ValueError, match="carrier and fixed policy differ"):
        register(fixed, policy)
    assert not fixed[0].ledger._read(evidence._POLICIES)


def test_policy_requires_existing_confirmed_v2_liquidation_terms(fixed):
    live, _, _, _ = fixed
    receipt_file = live.ledger.root / f"{lot_liquidation._RECEIPTS}.jsonl"
    receipt_file.unlink()
    with pytest.raises(ValueError, match="precommitted v2 liquidation terms unavailable"):
        register(fixed)
    assert not live.ledger._read(evidence._POLICIES)


def test_policy_final_sync_and_uncertainty_append_failure_stays_unknown(fixed, monkeypatch):
    live, _, _, _ = fixed
    original_sync, original_append = evidence.control._sync, live.ledger._append

    def fail_sync(ledger, name, check):
        if name == evidence._POLICY_FINALS:
            raise OSError("synthetic final sync failure")
        return original_sync(ledger, name, check)

    def fail_uncertainty(name, value):
        if name == evidence._POLICY_FINALS + "_uncertainties":
            raise OSError("synthetic uncertainty append failure")
        return original_append(name, value)

    monkeypatch.setattr(evidence.control, "_sync", fail_sync)
    monkeypatch.setattr(live.ledger, "_append", fail_uncertainty)
    with pytest.raises(OSError, match="uncertainty append failure"):
        register(fixed)
    monkeypatch.setattr(evidence.control, "_sync", original_sync)
    monkeypatch.setattr(live.ledger, "_append", original_append)
    assert len(live.ledger._read(evidence._POLICY_FINALS)) == 1
    assert not live.ledger._read(evidence._POLICY_FINALS + "_sync_observations")
    retry = register(fixed)
    assert retry["status"] == "unknown"
    assert retry["final_observation"] is None
    assert retry["execution_authorized"] is False


def _prepare_action(fixed, monkeypatch):
    live, clock, initialized, policy = fixed
    registered = register(fixed)
    clock[0] = _instant("2026-04-27T20:11:00+08:00")
    value = forecast()
    value.update(
        fund_code=next(iter(policy["funds"])),
        method_id=policy["nav_method_id"],
        base_nav_date="2026-04-27",
        target_nav_date="2026-04-28",
        information_cutoff="2026-04-27T20:09:00+08:00",
        issued_at="2026-04-27T20:10:00+08:00",
        deadline="2026-04-27T20:20:00+08:00",
    )
    prediction = Forecast.model_validate(value)
    verified = {
        "prediction": prediction,
        "persistence_observation": {
            "proof_sha256": "f" * 64,
            "observed_at": "2026-04-27T20:10:30+08:00",
        },
        "prediction_persistence_status": "within_deadline",
        "authenticated_timing_score_eligibility": "eligible_if_other_checks_pass",
    }
    monkeypatch.setattr(
        evidence.forecasts, "verify_forecast_prediction", lambda *_a, **_k: verified
    )
    monkeypatch.setattr(evidence.signal, "read_evaluation_signals", lambda *_: [])
    monkeypatch.setattr(
        evidence.model_load, "inspect_counterfactual_model", lambda *_: {"status": "unavailable"}
    )

    def action():
        return evidence.freeze_action(
            live,
            initialized["paired_path"],
            policy_id=registered["event"]["record_id"],
            intent_id="intent-1",
            prediction_id=prediction.prediction_id,
        )

    return live, clock, action


def test_action_final_sync_and_uncertainty_append_failure_stays_unknown(fixed, monkeypatch):
    live, _, action = _prepare_action(fixed, monkeypatch)
    original_sync, original_append = evidence.control._sync, live.ledger._append

    def fail_sync(ledger, name, check):
        if name == evidence._ACTION_FINALS:
            raise OSError("synthetic action final sync failure")
        return original_sync(ledger, name, check)

    def fail_uncertainty(name, value):
        if name == evidence._ACTION_FINALS + "_uncertainties":
            raise OSError("synthetic action uncertainty append failure")
        return original_append(name, value)

    monkeypatch.setattr(evidence.control, "_sync", fail_sync)
    monkeypatch.setattr(live.ledger, "_append", fail_uncertainty)
    with pytest.raises(OSError, match="action uncertainty append failure"):
        action()
    monkeypatch.setattr(evidence.control, "_sync", original_sync)
    monkeypatch.setattr(live.ledger, "_append", original_append)
    assert len(live.ledger._read(evidence._ACTION_FINALS)) == 1
    assert not live.ledger._read(evidence._ACTION_FINALS + "_sync_observations")
    retry = action()
    assert retry["status"] == "unknown"
    assert retry["final_observation"] is None
    assert retry["execution_authorized"] is False


def test_legacy_v1_liquidation_cannot_satisfy_fixed_v2_terms(fixed):
    from fund_research import provisional_liquidation_terms as old_terms

    live, _, initialized, _ = fixed
    for name in (lot_liquidation._EVENTS, lot_liquidation._RECEIPTS):
        (live.ledger.root / f"{name}.jsonl").unlink()
    old_terms.register_liquidation_terms(live, initialized["protocol"]["protocol_id"], {})
    with pytest.raises(ValueError, match="precommitted v2 liquidation terms unavailable"):
        register(fixed)
    assert not live.ledger._read(evidence._POLICIES)


def test_action_rejects_v2_liquidation_receipt_removed_after_policy(fixed, monkeypatch):
    live, _, action = _prepare_action(fixed, monkeypatch)
    (live.ledger.root / f"{lot_liquidation._RECEIPTS}.jsonl").unlink()
    with pytest.raises(ValueError, match="precommitted v2 liquidation terms unavailable"):
        action()
    assert not live.ledger._read(evidence._ACTIONS)


def test_policy_and_action_final_sync_observation_is_read_after_final(fixed, monkeypatch):
    live, _, action = _prepare_action(fixed, monkeypatch)
    result = action()
    assert result["status"] == "observed"
    assert (
        result["final_sync_observation"]["final_sha256"]
        == result["final_observation"]["final_sha256"]
    )
    assert _instant(result["final_observation"]["observed_at"]) <= _instant(
        result["final_sync_observation"]["observed_at"]
    )
    policy_observation = live.ledger._read(evidence._POLICY_FINALS + "_sync_observations")
    assert len(policy_observation) == 1
    assert result["execution_authorized"] is False


def test_v2_liquidation_must_be_observed_before_policy_freeze(fixed):
    live, _, _, policy = fixed
    receipt = live.ledger._read(lot_liquidation._RECEIPTS)[0]
    same_time = {**policy, "frozen_at": receipt["observed_at"]}
    with pytest.raises(ValueError, match="precommitted v2 liquidation terms unavailable"):
        register(fixed, same_time)
    assert not live.ledger._read(evidence._POLICIES)


def test_old_policy_without_sync_observation_stays_unknown(fixed):
    live, _, _, _ = fixed
    first = register(fixed)
    assert first["status"] == "observed"
    (live.ledger.root / f"{evidence._POLICY_FINALS}_sync_observations.jsonl").unlink()
    retry = register(fixed)
    assert retry["status"] == "unknown"
    assert retry["final_observation"] is None
    assert not live.ledger._read(evidence._POLICY_FINALS + "_sync_observations")


def test_missing_executor_keeps_carrier_unclaimed_and_strategy_waiting(fixed, monkeypatch):
    def unavailable():
        raise ValueError("fixed executor identity unavailable")

    monkeypatch.setattr(evidence.guard, "executor_identity", unavailable)
    result = register(fixed)
    assert result == {
        "status": "waiting",
        "reason": "fixed_executor_identity_unavailable",
        "execution_authorized": False,
    }
    assert not fixed[0].ledger._read(evidence.guard._CLAIMS)
    assert not fixed[0].ledger._read(evidence._POLICIES)


def test_action_requires_active_carrier_observation(fixed, monkeypatch):
    live, _, action = _prepare_action(fixed, monkeypatch)
    (live.ledger.root / f"{evidence.guard._ACTIVATIONS}.jsonl").unlink()
    with pytest.raises(ValueError, match="fixed carrier activation unavailable"):
        action()
    assert not live.ledger._read(evidence._ACTIONS)


def test_executor_identity_change_prevents_action(fixed, monkeypatch):
    live, _, action = _prepare_action(fixed, monkeypatch)
    monkeypatch.setattr(evidence.guard, "executor_identity", lambda: {"schema": "changed"})
    with pytest.raises(ValueError, match="fixed executor identity unavailable or changed"):
        action()
    assert not live.ledger._read(evidence._ACTIONS)


def test_activation_failure_keeps_proof_unknown(fixed, monkeypatch):
    live, _, _, _ = fixed

    def unavailable(*_args, **_kwargs):
        raise ValueError("synthetic activation failure")

    monkeypatch.setattr(evidence.guard, "activate_fixed_carrier", unavailable)
    result = register(fixed)
    assert result["status"] == "unknown"
    assert result["reason"] == "carrier_activation_unavailable"
    assert result["execution_authorized"] is False
    assert len(live.ledger._read(evidence.guard._CLAIMS)) == 1
    assert len(live.ledger._read(evidence._POLICIES)) == 1
