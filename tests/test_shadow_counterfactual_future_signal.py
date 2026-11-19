"""在合成共同影子账本验证固定期限前向信号的机会、截止与证据状态。"""

from contextlib import contextmanager
from copy import deepcopy
from datetime import timedelta

import numpy as np
import pytest
from test_provisional_candidate_selection import completed_run as completed_run
from test_shadow_counterfactual_scenario import cold_setup as cold_setup
from test_shadow_counterfactual_training import POLICY, samples

from fund_research import paired_portfolio_protocol as directories
from fund_research import sentiment_forecast_intent as forecasts
from fund_research import shadow_counterfactual_future_signal as future
from fund_research import shadow_counterfactual_model_registry as models
from fund_research import shadow_counterfactual_training as training


def _args(cold_setup, model_id=None):
    _, _, plan, _, intent, prediction = cold_setup
    return dict(
        plan_id=plan["plan_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
        model_id=model_id,
    )


@pytest.fixture
def available(cold_setup, monkeypatch):
    live, _, plan, _, _, prediction = cold_setup
    model_id = "a" * 64

    class SyntheticModel:
        def predict_proba(self, _features):
            return np.asarray([[0.3, 0.7]])

    rows = [
        {
            "case_id": "case-1",
            "label": 1,
            "target_nav_date": "2026-05-01",
            "label_available_at": "2026-05-10T00:00:00+08:00",
            "source_urls": ["https://example.org/cold-synthetic"],
        },
        {
            "case_id": "case-2",
            "label": 0,
            "target_nav_date": "2026-05-02",
            "label_available_at": "2026-05-10T00:00:00+08:00",
            "source_urls": [],
        },
        {
            "case_id": "case-3",
            "label": 1,
            "target_nav_date": "2026-05-02",
            "label_available_at": "2026-05-10T00:00:00+08:00",
            "source_urls": [],
        },
    ]
    event = {
        "event_id": "model-event",
        "model_id": model_id,
        "identity": {"candidate": "numeric_logistic"},
        "model_sha256": "b" * 64,
        "evaluation": {"samples": rows},
    }
    completed_at = (prediction.information_cutoff - timedelta(seconds=2)).isoformat()
    completion = {"completion_sha256": "c" * 64, "observed_at": completed_at}

    def load(session, identity, *, information_cutoff):
        assert session is live and identity == model_id
        assert information_cutoff == prediction.information_cutoff.isoformat()
        return {
            "status": "available",
            "plan_id": plan["plan_id"],
            "target": training._TARGET,
            "event_id": "model-event",
            "candidate": "numeric_logistic",
            "model_sha256": "b" * 64,
            "model_completed_at": completed_at,
            "model": SyntheticModel(),
        }

    monkeypatch.setattr(future.loader, "load_counterfactual_model", load)
    monkeypatch.setattr(
        models,
        "_records",
        lambda *_args: ({"model-event": event}, {}, {}, {"model-event": completion}, set()),
    )
    return model_id, event, completion


def test_missing_model_is_durable_and_identity_cannot_be_retroactively_changed(cold_setup):
    live, *_ = cold_setup
    first = future.record_future_signal(live, **_args(cold_setup))
    assert first["status"] == "model_unavailable" and first["reason"] == "model_not_selected"
    assert first["opportunity_timing"] == "within_deadline"
    assert future.read_future_signals(live)[0]["status"] == "model_unavailable"
    assert future.record_future_signal(live, **_args(cold_setup)) == first
    with pytest.raises(ValueError, match="already fixed"):
        future.record_future_signal(live, **_args(cold_setup, "a" * 64))


def test_config_change_does_not_erase_historical_opportunity(cold_setup):
    live, *_ = cold_setup
    first = future.record_future_signal(live, **_args(cold_setup))
    live.settings = live.settings.model_copy(update={"buy_threshold": 0.7, "enabled": False})
    report = future.read_future_signals(live)[0]
    assert report["opportunity"]["opportunity_id"] == first["opportunity"]["opportunity_id"]
    assert report["status"] == "model_unavailable"


def test_fixed_target_signal_has_timely_observation_and_date_weighted_baseline(
    cold_setup, available
):
    live, _, _, _, _, _ = cold_setup
    model_id, _, _ = available
    result = future.record_future_signal(live, **_args(cold_setup, model_id))
    assert result["status"] == "predicted", result
    assert result["result"]["probability_target"] == training._TARGET
    assert result["result"]["fixed_horizon_net_profit_probability"] == 0.7
    assert result["result"]["baseline_probability"] == 0.75
    assert result["result"]["overlap_source_urls"] == ["https://example.org/cold-synthetic"]
    assert result["result_receipt"] and result["completion"]
    identity = result["opportunity"]["dependencies"]["source_identity"]
    assert {
        "probability_adapter",
        "feature_projection",
        "model_loader",
        "forecast_verification",
    } <= set(identity["files"])
    assert identity["model_registry_and_environment"]["runtime"]["environment"]["libraries"]
    assert result["runtime_source_equivalence"] == "unknown"
    assert result["concurrent_write_authentication"] == "unknown"
    assert future.read_future_signals(live)[0]["status"] == "predicted"


def test_late_attempt_is_recorded_without_prediction(cold_setup, available):
    live, clock, _, _, _, prediction = cold_setup
    clock[0] = prediction.deadline + timedelta(minutes=1)
    result = future.record_future_signal(live, **_args(cold_setup, available[0]))
    assert result["status"] == "late" and result["result"] is None
    assert result["opportunity_timing"] == "late"


def test_interrupted_completion_never_becomes_predicted(cold_setup, available, monkeypatch):
    live, *_ = cold_setup
    append = live.ledger._append

    def interrupt(name, value):
        if name == future._COMPLETIONS:
            raise OSError("synthetic interruption")
        return append(name, value)

    monkeypatch.setattr(live.ledger, "_append", interrupt)
    with pytest.raises(OSError, match="synthetic interruption"):
        future.record_future_signal(live, **_args(cold_setup, available[0]))
    result = future.read_future_signals(live)[0]
    assert result["status"] == "unknown" and result["result"] is None


def test_changed_model_proof_invalidates_read(cold_setup, available):
    live, *_ = cold_setup
    result = future.record_future_signal(live, **_args(cold_setup, available[0]))
    assert result["status"] == "predicted"
    available[2]["completion_sha256"] = "d" * 64
    reread = future.read_future_signals(live)[0]
    assert reread["status"] == "unknown" and reread["result"] is None
    retry = future.record_future_signal(live, **_args(cold_setup, available[0]))
    assert retry["status"] == "unknown" and retry["result"] is None


def test_unavailable_loader_records_reason(cold_setup, available, monkeypatch):
    live, *_ = cold_setup
    monkeypatch.setattr(
        future.loader,
        "load_counterfactual_model",
        lambda *_args, **_kwargs: {"status": "unavailable", "reason": "model_confirmation_unknown"},
    )
    result = future.record_future_signal(live, **_args(cold_setup, available[0]))
    assert result["status"] == "model_unavailable"
    assert result["reason"] == "model_confirmation_unknown"


def test_model_change_during_inference_keeps_opportunity_unknown(
    cold_setup, available, monkeypatch
):
    live, *_ = cold_setup
    probability = future.existing_signal._probability

    def mutate_model(model, captured):
        result = probability(model, captured)
        available[2]["completion_sha256"] = "d" * 64
        return result

    monkeypatch.setattr(future.existing_signal, "_probability", mutate_model)
    with pytest.raises(ValueError, match="model dependencies changed"):
        future.record_future_signal(live, **_args(cold_setup, available[0]))
    result = future.read_future_signals(live)[0]
    assert result["status"] == "unknown" and result["result"] is None


@pytest.mark.parametrize(
    "module_name", ["existing_signal", "trade_learning", "loader", "forecasts"]
)
def test_inference_dependency_source_change_never_completes_signal(
    cold_setup, available, monkeypatch, tmp_path, module_name
):
    live, *_ = cold_setup
    module = getattr(future, module_name)
    from pathlib import Path

    original_source = Path(module.__file__).read_bytes()
    stand_in = tmp_path / f"{module_name}.py"
    stand_in.write_bytes(original_source)
    monkeypatch.setattr(module, "__file__", str(stand_in))
    assert future._source_hash() == future._LOADED_SOURCE
    original_probability = future.existing_signal._probability

    def change_source(model, captured):
        probability = original_probability(model, captured)
        stand_in.write_bytes(original_source + b"\n# synthetic source change\n")
        return probability

    monkeypatch.setattr(future.existing_signal, "_probability", change_source)
    with pytest.raises(ValueError, match="signal source changed after inference"):
        future.record_future_signal(live, **_args(cold_setup, available[0]))
    assert live.ledger._read(future._COMPLETIONS) == []
    assert future.read_future_signals(live)[0]["status"] == "unknown"


def test_runtime_version_change_rejects_new_opportunity(cold_setup, monkeypatch):
    live, *_ = cold_setup
    altered = deepcopy(future.models._source_identity())
    altered["runtime"]["environment"]["libraries"]["scikit-learn"] = "changed"
    monkeypatch.setattr(future.models, "_source_identity", lambda: altered)
    with pytest.raises(ValueError, match="signal source changed"):
        future.record_future_signal(live, **_args(cold_setup))
    assert live.ledger._read(future._OPPORTUNITIES) == []


@pytest.mark.parametrize("change_at", [1, 3])
def test_dependency_change_at_load_or_final_recheck_blocks_completion(
    cold_setup, available, monkeypatch, tmp_path, change_at
):
    from pathlib import Path

    live, *_ = cold_setup
    module = future.existing_signal
    original_source = Path(module.__file__).read_bytes()
    stand_in = tmp_path / "adapter.py"
    stand_in.write_bytes(original_source)
    monkeypatch.setattr(module, "__file__", str(stand_in))
    original = future._model_and_inputs
    calls = []

    def change_after_load(*args):
        value = original(*args)
        calls.append(1)
        if len(calls) == change_at:
            stand_in.write_bytes(original_source + b"\n# synthetic change\n")
        return value

    monkeypatch.setattr(future, "_model_and_inputs", change_after_load)
    if change_at == 1:
        with pytest.raises(ValueError, match="source changed before inference"):
            future.record_future_signal(live, **_args(cold_setup, available[0]))
    else:
        result = future.record_future_signal(live, **_args(cold_setup, available[0]))
        assert result["status"] == "unknown" and result["result"] is None
    assert live.ledger._read(future._COMPLETIONS) == []


def test_clock_rollback_before_opportunity_does_not_create_signal(
    cold_setup, available, monkeypatch
):
    live, clock, *_ = cold_setup
    original = future._context

    def rewind(*args, **kwargs):
        context = original(*args, **kwargs)
        observed = future._instant(context["forecast_observation"]["observed_at"])
        clock[0] = observed - timedelta(seconds=1)
        return context

    monkeypatch.setattr(future, "_context", rewind)
    with pytest.raises(ValueError, match="opportunity clock predates verified forecast"):
        future.record_future_signal(live, **_args(cold_setup, available[0]))
    assert live.ledger._read(future._OPPORTUNITIES) == []


def test_read_rejects_rehashed_opportunity_predating_forecast(cold_setup, monkeypatch):
    live, *_ = cold_setup
    future.record_future_signal(live, **_args(cold_setup))
    original = live.ledger._read
    event = deepcopy(original(future._OPPORTUNITIES)[0])
    event["recorded_at"] = event["dependencies"]["forecast_observation"]["observed_at"]
    event["event_sha256"] = future._hash({k: v for k, v in event.items() if k != "event_sha256"})
    monkeypatch.setattr(
        live.ledger,
        "_read",
        lambda name: [event] if name == future._OPPORTUNITIES else original(name),
    )
    with pytest.raises(ValueError, match="invalid fixed-horizon signal opportunity"):
        future.read_future_signals(live)


def test_clock_rollback_before_inference_preserves_unknown(cold_setup, monkeypatch):
    live, clock, *_ = cold_setup
    original = future._append

    def rewind(ledger, name, value, check):
        original(ledger, name, value, check)
        if name == future._OPPORTUNITY_RECEIPTS:
            clock[0] -= timedelta(seconds=1)

    monkeypatch.setattr(future, "_append", rewind)
    with pytest.raises(ValueError, match="signal start clock moved backwards"):
        future.record_future_signal(live, **_args(cold_setup))
    assert live.ledger._read(future._RESULTS) == []
    clock[0] += timedelta(seconds=2)
    assert future.read_future_signals(live)[0]["status"] == "unknown"


def test_clock_rollback_before_result_observation_preserves_unknown(cold_setup, monkeypatch):
    live, clock, *_ = cold_setup
    original = future._append

    def rewind(ledger, name, value, check):
        original(ledger, name, value, check)
        if name == future._RESULTS:
            clock[0] -= timedelta(seconds=1)

    monkeypatch.setattr(future, "_append", rewind)
    with pytest.raises(ValueError, match="result observation clock moved backwards"):
        future.record_future_signal(live, **_args(cold_setup))
    assert live.ledger._read(future._RESULT_RECEIPTS) == []
    clock[0] += timedelta(seconds=2)
    result = future.read_future_signals(live)[0]
    assert result["status"] == "unknown" and result["result"] is None


def test_registered_sklearn_model_is_loaded_for_actual_future_forecast(completed_run, monkeypatch):
    """复用真实登记、字节加载和预测账本；训练案例使用明确的合成替身。"""
    live, clock, _, _ = completed_run
    actual_freeze = forecasts.freeze_forecast_intent
    created = []
    snapshot = {"samples": samples()}

    @contextmanager
    def reserve(_session, _evaluation):
        yield lambda: None

    monkeypatch.setattr(models, "_reserve_training", reserve)
    monkeypatch.setattr(training, "_snapshot", lambda *_args: deepcopy(snapshot))

    def freeze(*args, **kwargs):
        if not created:
            events, _, _ = future.plans._records(live.ledger, live.clock())
            plan_id = next(iter(events))
            evaluation = training._evaluate(snapshot, POLICY, 2, 4)
            evaluation.update(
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
                training,
                "evaluate_counterfactual_candidates",
                lambda *_a, **_k: deepcopy(evaluation),
            )
            result = models.publish_counterfactual_model(
                live,
                evaluation=evaluation,
                policy=POLICY,
                plan_id=plan_id,
                training_cutoff=evaluation["training_cutoff"],
            )
            assert result["status"] == "confirmed"
            created.append(result)
        return actual_freeze(*args, **kwargs)

    monkeypatch.setattr(forecasts, "freeze_forecast_intent", freeze)
    context = cold_setup.__wrapped__(completed_run)
    result = future.record_future_signal(live, **_args(context, created[0]["event"]["model_id"]))
    assert result["status"] == "predicted", result
    assert result["model_selection_time_authentication"] == "unknown"
    assert result["formal_forward_superiority_eligible"] is False
    assert future.read_future_signals(live)[0]["status"] == "predicted"
