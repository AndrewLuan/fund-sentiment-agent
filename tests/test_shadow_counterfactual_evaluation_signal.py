"""全合成核验事前评价绑定信号及 v1/v2 互斥。"""

import socket
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from threading import Barrier
from types import SimpleNamespace
from uuid import uuid4

import pytest
from filelock import Timeout
from test_provisional_candidate_selection import completed_run as completed_run
from test_shadow_counterfactual_future_signal import available as available
from test_shadow_counterfactual_scenario import cold_setup as cold_setup
from test_shadow_counterfactual_training import POLICY, samples

from fund_research import paired_portfolio_protocol as directories
from fund_research import sentiment_forecast_intent as forecasts
from fund_research import shadow_counterfactual_evaluation_plan as evaluation
from fund_research import shadow_counterfactual_evaluation_signal as signal
from fund_research import shadow_counterfactual_future_signal as legacy
from fund_research import shadow_counterfactual_model_registry as models
from fund_research import shadow_counterfactual_training as training


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic evaluation signal attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


@pytest.fixture
def prepared(cold_setup, available):
    live, _, plan, _, intent, prediction = cold_setup
    model_id, model_event, model_completion = available
    model_event["event_sha256"] = "d" * 64
    cutoff = prediction.information_cutoff
    start = cutoff - timedelta(microseconds=1300000)
    policy = evaluation.FutureEvaluationProtocol(
        plan_id=plan["plan_id"],
        model_id=model_id,
        start_at=start,
        end_target_date=__import__("datetime").date.fromisoformat(plan["protocol"]["end_date"]),
    ).model_dump(mode="json")
    if plan["protocol"]["schema_version"] == "shadow_counterfactual_protocol_v3":
        completion = live.ledger._read(legacy.plans._AUTOMATIC_COMPLETIONS)[0]
        plan_completion_sha256 = completion["completion_sha256"]
        plan_completed_at = completion["observed_at"]
    else:
        plan_completion_sha256 = plan["confirmation"]["confirmation_sha256"]
        plan_completed_at = plan["confirmation"]["confirmed_at"]
    deps = {
        "plan_protocol": plan["protocol"],
        "plan_event_sha256": plan["event_sha256"],
        "plan_confirmation_sha256": plan["confirmation"]["confirmation_sha256"],
        "plan_completion_sha256": plan_completion_sha256,
        "plan_completed_at": plan_completed_at,
        "model_event_id": model_event["event_id"],
        "model_event_sha256": model_event["event_sha256"],
        "model_sha256": model_event["model_sha256"],
        "model_completion_sha256": model_completion["completion_sha256"],
        "model_completed_at": model_completion["observed_at"],
        "baseline": {
            "probability": 0.75,
            "sample_sha256": legacy._hash(model_event["evaluation"]["samples"]),
        },
    }
    identity = {
        "protocol": policy,
        "dependencies": deps,
        "source_identity": evaluation._LOADED_SOURCE,
    }
    event = {
        "plan_id": legacy._hash(identity),
        "event_id": str(uuid4()),
        "identity": identity,
        "recorded_at": (cutoff - timedelta(microseconds=1800000)).isoformat(),
    }
    event["event_sha256"] = legacy._hash(event)
    receipt = {
        "event_id": event["event_id"],
        "event_sha256": event["event_sha256"],
        "observed_at": (cutoff - timedelta(microseconds=1700000)).isoformat(),
    }
    receipt["receipt_sha256"] = legacy._hash(receipt)
    completion = {
        "event_id": event["event_id"],
        "event_sha256": event["event_sha256"],
        "receipt_sha256": receipt["receipt_sha256"],
        "observed_at": (cutoff - timedelta(microseconds=1600000)).isoformat(),
    }
    completion["completion_sha256"] = legacy._hash(completion)
    final = {
        "event_id": event["event_id"],
        "event_sha256": event["event_sha256"],
        "completion_sha256": completion["completion_sha256"],
        "observed_at": (cutoff - timedelta(microseconds=1500000)).isoformat(),
    }
    final["finalization_sha256"] = legacy._hash(final)
    sync = {
        "event_id": event["event_id"],
        "event_sha256": event["event_sha256"],
        "finalization_sha256": final["finalization_sha256"],
        "observed_at": (cutoff - timedelta(microseconds=1400000)).isoformat(),
    }
    sync["observation_sha256"] = legacy._hash(sync)
    for name, item in (
        (evaluation._EVENTS, event),
        (evaluation._RECEIPTS, receipt),
        (evaluation._COMPLETIONS, completion),
        (evaluation._FINALIZATIONS, final),
        (evaluation._SYNC_OBSERVATIONS, sync),
    ):
        live.ledger._append(name, item)
    args = {
        "evaluation_plan_id": event["plan_id"],
        "intent_id": intent["event"]["intent_id"],
        "prediction_id": prediction.prediction_id,
    }
    return live, cold_setup, args, event, sync


def test_same_partial_historical_policies_are_checked_against_registered_shadow(monkeypatch):
    from fund_research.paper import FundRules

    def rules(calendar):
        return FundRules(
            calendar=calendar,
            purchase_fee_rate=0,
            redemption_fee_bands=[{"max_days": None, "fee_rate": 0}],
            confirmation_sessions=1,
            redemption_available_sessions=1,
            redemption_payment_sessions=2,
        ).model_dump(mode="json")

    partial = {"observation_cutoff": "20:45:00", "funds": {"000001": {"rules": rules("XSHG")}}}
    full = deepcopy(partial)
    full["funds"]["000002"] = {"rules": rules("XNYS")}
    old = {
        "plan_id": "p",
        "model_id": "m",
        "start_at": "2025-02-05T20:30:00+08:00",
        "end_target_date": "2025-04-05",
    }
    new = {**old, "start_at": "2025-04-03T20:30:00+08:00", "end_target_date": "2025-06-01"}
    first = {
        "plan_id": "first",
        "event_id": "one",
        "identity": {"protocol": old, "dependencies": {"plan_protocol": partial}},
    }
    second = {
        "plan_id": "second",
        "event_id": "two",
        "identity": {"protocol": new, "dependencies": {"plan_protocol": partial}},
    }
    monkeypatch.setattr(
        evaluation,
        "_records",
        lambda *_: ({"one": first, "two": second}, {"one": {}}, {"one": {}}, set()),
    )
    monkeypatch.setattr(
        legacy.plans,
        "_records",
        lambda *_: (
            {"p": {"event_id": "shadow", "identity": {"policy": full}}},
            {},
            {"shadow": {}},
        ),
    )
    session = SimpleNamespace(ledger=object())
    with pytest.raises(ValueError, match="overlapping evaluation window"):
        signal._binding(session, "first", datetime(2025, 2, 1, tzinfo=timezone.utc), lambda: None)


def test_signal_binding_rejects_partial_policy_even_without_other_plan(prepared, monkeypatch):
    live, _, args, event, _ = prepared
    original = evaluation._records

    def partial(*a, **kw):
        records = original(*a, **kw)
        records[0][event["event_id"]]["identity"]["dependencies"]["plan_protocol"] = {}
        return records

    monkeypatch.setattr(evaluation, "_records", partial)
    with pytest.raises(ValueError, match="shadow plan completion changed"):
        signal.record_evaluation_signal(live, **args)


@pytest.fixture
def v3_prepared(completed_run, monkeypatch):
    original = legacy.plans.register_plan

    def automatic(session, policy, **_kwargs):
        return original(
            session,
            dict(policy, schema_version="shadow_counterfactual_protocol_v3"),
            _automatic_guard=lambda _reserved: None,
        )

    monkeypatch.setattr(legacy.plans, "register_plan", automatic)
    cold = cold_setup.__wrapped__(completed_run)
    model = available.__wrapped__(cold, monkeypatch)
    return prepared.__wrapped__(cold, model)


def test_evaluation_plan_fixed_model_and_baseline(prepared):
    live, _, args, event, _ = prepared
    first = signal.record_evaluation_signal(live, **args)
    assert first["status"] == "predicted", first
    assert first["opportunity"]["identity"]["model_id"] == event["identity"]["protocol"]["model_id"]
    assert first["result"]["baseline_probability"] == 0.75
    assert (
        first["opportunity"]["dependencies"]["evaluation"]["evaluation_plan_id"]
        == args["evaluation_plan_id"]
    )
    assert signal.read_evaluation_signals(live)[0]["status"] == "predicted"
    assert signal.record_evaluation_signal(live, **args) == first


def test_v3_completion_identity_must_match_frozen_evaluation(v3_prepared, monkeypatch):
    live, _, args, _, _ = v3_prepared
    original = live.ledger._read
    reads = []

    def changed(name):
        result = deepcopy(original(name))
        if name == legacy.plans._AUTOMATIC_COMPLETIONS:
            reads.append(1)
            if len(reads) == 2:
                result[0]["completion_sha256"] = "f" * 64
        return result

    monkeypatch.setattr(live.ledger, "_read", changed)
    with pytest.raises(ValueError, match="shadow plan completion changed"):
        signal.record_evaluation_signal(live, **args)
    assert live.ledger._read(signal._OPPORTUNITIES) == []


def test_v3_plan_completion_loss_downgrades_saved_signal(v3_prepared):
    live, _, args, _, _ = v3_prepared
    assert signal.record_evaluation_signal(live, **args)["status"] == "predicted"
    (live.ledger.root / f"{legacy.plans._AUTOMATIC_COMPLETIONS}.jsonl").unlink()
    result = signal.read_evaluation_signals(live)[0]
    assert result["status"] == "unknown" and result["result"] is None


def test_legacy_then_v2_cannot_rebind(prepared):
    live, cold, args, _, _ = prepared
    _, _, plan, _, intent, prediction = cold
    legacy.record_future_signal(
        live,
        plan_id=plan["plan_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    with pytest.raises(ValueError, match="legacy signal opportunity already fixed"):
        signal.record_evaluation_signal(live, **args)
    assert not live.ledger._read(signal._OPPORTUNITIES)


def test_v2_then_legacy_cannot_change_identity(prepared):
    live, cold, args, _, _ = prepared
    first = signal.record_evaluation_signal(live, **args)
    assert first["status"] == "predicted"
    _, _, plan, _, intent, prediction = cold
    with pytest.raises(ValueError, match="evaluation signal opportunity already fixed"):
        legacy.record_future_signal(
            live,
            plan_id=plan["plan_id"],
            intent_id=intent["event"]["intent_id"],
            prediction_id=prediction.prediction_id,
        )
    assert not live.ledger._read(legacy._OPPORTUNITIES)


def test_concurrent_v1_and_v2_leave_only_one_opportunity(prepared):
    live, cold, args, _, _ = prepared
    _, _, plan, _, intent, prediction = cold
    barrier = Barrier(2)

    def legacy_attempt():
        barrier.wait(timeout=10)
        return legacy.record_future_signal(
            live,
            plan_id=plan["plan_id"],
            intent_id=intent["event"]["intent_id"],
            prediction_id=prediction.prediction_id,
        )

    def v2_attempt():
        barrier.wait(timeout=10)
        return signal.record_evaluation_signal(live, **args)

    with ThreadPoolExecutor(max_workers=2) as executor:
        attempts = [executor.submit(legacy_attempt), executor.submit(v2_attempt)]
        outcomes = []
        for attempt in attempts:
            try:
                outcomes.append(attempt.result(timeout=20)["status"])
            except ValueError as exc:
                assert "opportunity already fixed" in str(exc)
                outcomes.append("conflict")
            except Timeout:
                outcomes.append("busy")
    assert sum(item in {"conflict", "busy"} for item in outcomes) == 1
    assert (
        len(live.ledger._read(legacy._OPPORTUNITIES))
        + len(live.ledger._read(signal._OPPORTUNITIES))
        == 1
    )
    if "busy" in outcomes:
        with pytest.raises(ValueError, match="opportunity already fixed"):
            if outcomes.index("busy") == 0:
                legacy.record_future_signal(
                    live,
                    plan_id=plan["plan_id"],
                    intent_id=intent["event"]["intent_id"],
                    prediction_id=prediction.prediction_id,
                )
            else:
                signal.record_evaluation_signal(live, **args)


def test_same_prediction_cannot_bind_second_evaluation(prepared, monkeypatch):
    live, _, args, _, _ = prepared
    assert signal.record_evaluation_signal(live, **args)["status"] == "predicted"
    original = signal._binding

    def other_binding(session, identity, now, check):
        result = original(session, args["evaluation_plan_id"], now, check)
        result["evaluation_plan_id"] = identity
        return result

    monkeypatch.setattr(signal, "_binding", other_binding)
    with pytest.raises(ValueError, match="evaluation signal opportunity already fixed"):
        signal.record_evaluation_signal(live, **{**args, "evaluation_plan_id": "e" * 64})


def test_evaluation_sync_observation_required(prepared):
    live, _, args, _, _ = prepared
    (live.ledger.root / f"{evaluation._SYNC_OBSERVATIONS}.jsonl").unlink()
    with pytest.raises(ValueError, match="evaluation completion unavailable"):
        signal.record_evaluation_signal(live, **args)
    assert not live.ledger._read(signal._OPPORTUNITIES)


def test_evaluation_baseline_must_match_frozen_training_samples(prepared, available):
    live, _, args, _, _ = prepared
    available[1]["evaluation"]["samples"][0]["label"] = 0
    with pytest.raises(ValueError, match="evaluation baseline or model changed"):
        signal.record_evaluation_signal(live, **args)
    assert signal.read_evaluation_signals(live)[0]["status"] == "unknown"


def test_unavailable_result_still_rechecks_evaluation_before_completion(prepared, monkeypatch):
    live, _, args, _, _ = prepared
    monkeypatch.setattr(
        legacy.loader,
        "load_counterfactual_model",
        lambda *_a, **_k: {"status": "unavailable", "reason": "synthetic_unavailable"},
    )
    original = signal._binding
    calls = []

    def changed(*args):
        result = original(*args)
        calls.append(1)
        if len(calls) >= 3:
            result["baseline"]["probability"] = 0.4
        return result

    monkeypatch.setattr(signal, "_binding", changed)
    with pytest.raises(ValueError, match="evaluation binding changed before completion"):
        signal.record_evaluation_signal(live, **args)
    assert live.ledger._read(signal._COMPLETIONS) == []


def test_bound_model_unavailable_retains_identity(prepared, monkeypatch):
    live, _, args, event, _ = prepared
    monkeypatch.setattr(
        legacy.loader,
        "load_counterfactual_model",
        lambda *_a, **_k: {"status": "unavailable", "reason": "synthetic_unavailable"},
    )
    result = signal.record_evaluation_signal(live, **args)
    assert result["status"] == "model_unavailable" and result["reason"] == "synthetic_unavailable"
    assert (
        result["opportunity"]["identity"]["model_id"] == event["identity"]["protocol"]["model_id"]
    )
    assert signal.record_evaluation_signal(live, **args) == result


def test_completion_interruption_remains_unknown(prepared, monkeypatch):
    live, _, args, _, _ = prepared
    original = live.ledger._append

    def interrupted(name, value):
        if name == signal._COMPLETIONS:
            raise OSError("synthetic interruption")
        return original(name, value)

    monkeypatch.setattr(live.ledger, "_append", interrupted)
    with pytest.raises(OSError, match="synthetic interruption"):
        signal.record_evaluation_signal(live, **args)
    monkeypatch.setattr(live.ledger, "_append", original)
    result = signal.read_evaluation_signals(live)[0]
    assert result["status"] == "unknown" and result["result"] is None
    assert signal.record_evaluation_signal(live, **args)["status"] == "unknown"


def test_completion_sync_failure_preserves_unknown(prepared, monkeypatch):
    live, _, args, _, _ = prepared
    original = signal.registry._sync

    def interrupted(ledger, name, check):
        if name == signal._COMPLETIONS:
            raise OSError("synthetic completion sync failure")
        return original(ledger, name, check)

    monkeypatch.setattr(signal.registry, "_sync", interrupted)
    with pytest.raises(OSError, match="synthetic completion sync failure"):
        signal.record_evaluation_signal(live, **args)
    assert live.ledger._read(signal._COMPLETIONS)
    assert live.ledger._read(signal._COMPLETION_OBSERVATIONS) == []
    monkeypatch.setattr(signal.registry, "_sync", original)
    result = signal.read_evaluation_signals(live)[0]
    assert result["status"] == "unknown" and result["result"] is None
    assert signal.record_evaluation_signal(live, **args)["status"] == "unknown"


def test_completion_sync_crosses_deadline_preserves_unknown(prepared, monkeypatch):
    live, cold, args, _, _ = prepared
    clock, prediction = cold[1], cold[-1]
    original = signal.registry._sync

    def cross(ledger, name, check):
        original(ledger, name, check)
        if name == signal._COMPLETIONS:
            clock[0] = prediction.deadline + timedelta(microseconds=1)

    monkeypatch.setattr(signal.registry, "_sync", cross)
    result = signal.record_evaluation_signal(live, **args)
    assert result["status"] == "unknown" and result["result"] is None
    assert live.ledger._read(signal._COMPLETION_OBSERVATIONS) == []
    monkeypatch.setattr(signal.registry, "_sync", original)
    assert signal.read_evaluation_signals(live)[0]["status"] == "unknown"
    assert signal.record_evaluation_signal(live, **args)["status"] == "unknown"


def test_old_evaluation_signal_without_completion_observation_is_unknown(prepared):
    live, _, args, _, _ = prepared
    assert signal.record_evaluation_signal(live, **args)["status"] == "predicted"
    (live.ledger.root / f"{signal._COMPLETION_OBSERVATIONS}.jsonl").unlink()
    result = signal.read_evaluation_signals(live)[0]
    assert result["status"] == "unknown" and result["result"] is None


def test_clock_rollback_after_final_verification_does_not_complete(prepared, monkeypatch):
    live, cold, args, _, _ = prepared
    clock = cold[1]
    original = signal._records
    calls = []

    def rewind(*args):
        result = original(*args)
        calls.append(1)
        if len(calls) == 2:
            clock[0] -= timedelta(seconds=1)
        return result

    monkeypatch.setattr(signal, "_records", rewind)
    with pytest.raises(ValueError, match="completion clock moved backwards"):
        signal.record_evaluation_signal(live, **args)
    assert live.ledger._read(signal._COMPLETIONS) == []


def test_disabled_during_inference_does_not_complete(prepared, monkeypatch):
    live, _, args, _, _ = prepared
    original = legacy.existing_signal._probability

    def disable(model, captured):
        value = original(model, captured)
        live.settings = live.settings.model_copy(update={"enabled": False})
        return value

    monkeypatch.setattr(legacy.existing_signal, "_probability", disable)
    with pytest.raises(ValueError, match="forward disabled before evaluation signal completion"):
        signal.record_evaluation_signal(live, **args)
    assert live.ledger._read(signal._COMPLETIONS) == []


@pytest.mark.parametrize("field", ["completed_at", "model_completed_at"])
def test_binding_equal_cutoff_is_not_eligible(prepared, monkeypatch, field):
    live, cold, args, _, _ = prepared
    original = signal._binding
    cutoff = cold[-1].information_cutoff.isoformat()

    def altered(*a):
        result = original(*a)
        result[field] = cutoff
        return result

    monkeypatch.setattr(signal, "_binding", altered)
    with pytest.raises(ValueError, match="evaluation binding not available before forecast cutoff"):
        signal.record_evaluation_signal(live, **args)
    assert not live.ledger._read(signal._OPPORTUNITIES)


def test_real_model_and_predeclared_evaluation_complete_future_signal(completed_run, monkeypatch):
    """实际登记合成训练模型及事前评价，仅训练账户使用受控替身。"""
    live, clock, _, _ = completed_run
    snapshot = {"samples": samples()}
    created = []
    original = forecasts.freeze_forecast_intent

    @contextmanager
    def reserve(_session, _evaluation):
        yield lambda: None

    monkeypatch.setattr(models, "_reserve_training", reserve)
    monkeypatch.setattr(training, "_snapshot", lambda *_args: deepcopy(snapshot))

    def freeze(*args, **kwargs):
        if not created:
            events, _, _ = legacy.plans._records(live.ledger, live.clock())
            plan_id = next(iter(events))
            result = training._evaluate(snapshot, POLICY, 2, 4)
            result.update(
                samples=deepcopy(snapshot["samples"]),
                label_target=training._TARGET,
                label_quality=training._QUALITY,
                training_cutoff=(clock[0] - timedelta(days=1)).isoformat(),
                input_sha256=directories._digest(snapshot),
                status="completed",
                evaluation_mode="development_only",
                formal_model_authorization=False,
                plan_id=plan_id,
                runtime_identity=training._runtime_identity(),
                selection_policy=deepcopy(POLICY),
                selection_policy_sha256=directories._digest(POLICY),
            )
            monkeypatch.setattr(
                training, "evaluate_counterfactual_candidates", lambda *_a, **_k: deepcopy(result)
            )
            model = models.publish_counterfactual_model(
                live,
                evaluation=result,
                policy=POLICY,
                plan_id=plan_id,
                training_cutoff=result["training_cutoff"],
            )
            assert model["status"] == "confirmed"
            request = {
                "plan_id": plan_id,
                "model_id": model["event"]["model_id"],
                "start_at": (clock[0] + timedelta(seconds=2)).isoformat(),
                "end_target_date": events[plan_id]["identity"]["policy"]["end_date"],
            }
            plan = evaluation.register_future_evaluation(live, request)
            assert plan["status"] == "registered", plan
            created.append(plan["event"]["plan_id"])
        return original(*args, **kwargs)

    monkeypatch.setattr(forecasts, "freeze_forecast_intent", freeze)
    context = cold_setup.__wrapped__(completed_run)
    live, _, _, _, intent, prediction = context
    result = signal.record_evaluation_signal(
        live,
        evaluation_plan_id=created[0],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    assert result["status"] == "predicted", result
    assert signal.read_evaluation_signals(live)[0]["status"] == "predicted"
