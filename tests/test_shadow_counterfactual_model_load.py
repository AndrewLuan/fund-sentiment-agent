"""固定期限暂定模型的只读核验和后续信号加载测试。"""

from copy import deepcopy
from datetime import timedelta

import pytest
from test_shadow_counterfactual_model_registry import prepared as prepared
from test_shadow_counterfactual_model_registry import publish

from fund_research import paired_portfolio_protocol as directories
from fund_research import shadow_counterfactual_model_load as loader
from fund_research import shadow_counterfactual_model_registry as registry
from fund_research import shadow_counterfactual_training as training


@pytest.fixture
def registered(prepared, monkeypatch):
    session, evaluation = prepared
    snapshot = {"samples": deepcopy(evaluation["samples"])}
    evaluation.update(
        {
            "status": "completed",
            "evaluation_mode": "development_only",
            "formal_model_authorization": False,
            "plan_id": "a" * 64,
            "runtime_identity": training._runtime_identity(),
            "selection_policy": deepcopy(__import__("test_shadow_counterfactual_training").POLICY),
        }
    )
    evaluation["selection_policy_sha256"] = directories._digest(evaluation["selection_policy"])
    evaluation["input_sha256"] = directories._digest(snapshot)
    monkeypatch.setattr(training, "_snapshot", lambda *args: deepcopy(snapshot))
    old_clock = session.clock
    ticks = [0]

    def advancing_clock():
        ticks[0] += 1
        return old_clock() + timedelta(seconds=ticks[0])

    session.clock = advancing_clock
    created = publish(prepared)
    assert created["status"] == "confirmed"
    last_observed = advancing_clock()
    session.clock = lambda: last_observed + timedelta(seconds=10)
    return session, created, snapshot


def test_confirmed_model_requires_post_confirmation_cutoff(registered):
    session, created, _ = registered
    identity = created["event"]["model_id"]
    status = loader.inspect_counterfactual_model(session, identity)
    assert status["status"] == "available", status
    assert status["training_snapshot_observation_scope"] == "local_observation_non_atomic"
    assert loader._instant(status["inspection_completed_at"]) <= loader._instant(session.clock())
    assert status["target"] == training._TARGET
    assert status["formal_model_authorization"] is False
    exact = created["completion"]["observed_at"]
    assert (
        loader.load_counterfactual_model(session, identity, information_cutoff=exact)["reason"]
        == "completion_not_before_information_cutoff"
    )
    between = loader._instant(created["confirmation"]["observed_at"]) + timedelta(microseconds=1)
    assert (
        loader.load_counterfactual_model(session, identity, information_cutoff=between)["reason"]
        == "completion_not_before_information_cutoff"
    )
    cutoff = session.clock() - timedelta(seconds=1)
    result = loader.load_counterfactual_model(session, identity, information_cutoff=cutoff)
    assert result["status"] == "available", result
    assert result["training_snapshot_observation_scope"] == "local_observation_non_atomic"
    assert list(result["model"].classes_) == [0, 1]


def test_revised_training_snapshot_revokes_model(registered, monkeypatch):
    session, created, snapshot = registered
    snapshot["samples"][0]["label"] = 1 - snapshot["samples"][0]["label"]
    monkeypatch.setattr(training, "_snapshot", lambda *args: deepcopy(snapshot))
    result = loader.inspect_counterfactual_model(session, created["event"]["model_id"])
    assert result == {"status": "unavailable", "reason": "training_input_changed"}


def test_snapshot_changed_on_model_read_revokes_load(registered, monkeypatch):
    session, created, snapshot = registered
    original = loader.trusted_model_bytes.read_bytes

    def read(*args, **kwargs):
        result = original(*args, **kwargs)
        snapshot["samples"][0]["label"] = 1
        return result

    monkeypatch.setattr(loader.trusted_model_bytes, "read_bytes", read)
    result = loader.load_counterfactual_model(
        session,
        created["event"]["model_id"],
        information_cutoff=session.clock() - timedelta(seconds=1),
    )
    assert result["status"] == "unavailable"
    assert "model" not in result


def test_changed_artifact_and_environment_are_unavailable(registered, monkeypatch):
    session, created, _ = registered
    identity = created["event"]["model_id"]
    source = registry._source_identity()
    altered = deepcopy(source)
    altered["runtime"]["environment"]["libraries"]["scikit-learn"] = "changed"
    monkeypatch.setattr(registry, "_source_identity", lambda: altered)
    assert (
        loader.inspect_counterfactual_model(session, identity)["reason"]
        == "source_or_environment_changed"
    )
    monkeypatch.setattr(registry, "_source_identity", lambda: source)
    artifact = (
        session.root / "shadow-counterfactual-models" / (created["event"]["model_sha256"] + ".bin")
    )
    artifact.write_bytes(b"modified")
    assert loader.inspect_counterfactual_model(session, identity)["status"] == "unavailable"


def test_bytes_changed_during_loading_do_not_return_model(registered, monkeypatch):
    session, created, _ = registered
    artifact = (
        session.root / "shadow-counterfactual-models" / (created["event"]["model_sha256"] + ".bin")
    )
    original = loader.joblib.load

    def corrupt(*args, **kwargs):
        model = original(*args, **kwargs)
        artifact.write_bytes(b"modified during load")
        return model

    monkeypatch.setattr(loader.joblib, "load", corrupt)
    result = loader.load_counterfactual_model(
        session,
        created["event"]["model_id"],
        information_cutoff=session.clock() - timedelta(seconds=1),
    )
    assert result["status"] == "unavailable"
    assert "model" not in result


def test_uncertain_confirmation_does_not_authorize_load(registered):
    session, created, _ = registered
    event = created["event"]
    uncertainty = {"event_id": event["event_id"], "event_sha256": event["event_sha256"]}
    uncertainty["uncertainty_sha256"] = directories._digest(uncertainty)
    with session.ledger.lock:
        session.ledger._append(registry._UNCERTAINTIES, uncertainty)
    result = loader.inspect_counterfactual_model(session, event["model_id"])
    assert result == {"status": "unavailable", "reason": "model_confirmation_unknown"}
