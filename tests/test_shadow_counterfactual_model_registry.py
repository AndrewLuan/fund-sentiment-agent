"""固定期限本地候选登记的离线身份与写后回执测试。"""

import json
import sqlite3
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from filelock import FileLock
from test_shadow_counterfactual_training import POLICY, samples

from fund_research import shadow_counterfactual_model_registry as registry
from fund_research import shadow_counterfactual_training as training
from fund_research.ledger import Ledger

_RESERVE_TRAINING = registry._reserve_training


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    now = datetime(2025, 2, 1, tzinfo=timezone.utc)
    ledger = Ledger(tmp_path / "ledger", clock=lambda: now)
    session = SimpleNamespace(
        root=tmp_path, ledger=ledger, clock=lambda: now, lock=FileLock(tmp_path / "session.lock")
    )
    evaluation = training._evaluate({"samples": samples()}, POLICY, 2, 4)
    assert evaluation["selected"] != "baseline"
    evaluation.update(
        {
            "samples": samples(),
            "label_target": training._TARGET,
            "label_quality": training._QUALITY,
            "training_cutoff": "2025-01-01T00:00:00+00:00",
            "input_sha256": "a" * 64,
        }
    )
    monkeypatch.setattr(
        training, "evaluate_counterfactual_candidates", lambda *args, **kwargs: deepcopy(evaluation)
    )

    @contextmanager
    def reservation(*args):
        yield lambda: None

    monkeypatch.setattr(registry, "_reserve_training", reservation)
    return session, evaluation


def publish(prepared):
    session, evaluation = prepared
    return registry.publish_counterfactual_model(
        session,
        evaluation=evaluation,
        policy=POLICY,
        plan_id="a" * 64,
        training_cutoff=evaluation["training_cutoff"],
    )


def _assert_boundaries(result):
    assert result["completion_durability_authentication"] == "unknown"
    assert result["independent_time_authentication"] == "unknown"
    assert result["formal_model_authorization"] is False
    assert result["training_snapshot_observation_scope"] == "local_observation_non_atomic"


def test_fit_register_and_retry_are_bound_to_fixed_target(prepared):
    first = publish(prepared)
    assert first["status"] == "confirmed"
    _assert_boundaries(first)
    assert first["created"] is True
    event = first["event"]
    assert event["identity"]["target"] == training._TARGET
    assert event["identity"]["formal_model_authorization"] is False
    assert first["receipt"]["event_sha256"] == event["event_sha256"]
    assert first["confirmation"]["receipt_sha256"] == first["receipt"]["receipt_sha256"]
    assert (
        first["completion"]["confirmation_sha256"] == first["confirmation"]["confirmation_sha256"]
    )
    data = registry.trusted_model_bytes.read_bytes(
        prepared[0].root / "shadow-counterfactual-models", event["model_sha256"]
    )
    assert data
    retry = publish(prepared)
    assert retry["status"] == "confirmed"
    _assert_boundaries(retry)
    assert retry["created"] is False
    assert retry["event"] == event
    assert len(prepared[0].ledger._read(registry._EVENTS)) == 1


def test_changed_evaluation_or_baseline_does_not_write(prepared, monkeypatch):
    session, evaluation = prepared
    modified = deepcopy(evaluation)
    modified["selected"] = "baseline"
    monkeypatch.setattr(
        training, "evaluate_counterfactual_candidates", lambda *args, **kwargs: deepcopy(modified)
    )
    assert publish(prepared)["reason"] == "evaluation_changed"
    result = registry.publish_counterfactual_model(
        session,
        evaluation=modified,
        policy=POLICY,
        plan_id="a" * 64,
        training_cutoff=modified["training_cutoff"],
    )
    assert result["status"] == "waiting" and result["reason"] == "eligible_candidate_unavailable"
    _assert_boundaries(result)
    assert session.ledger._read(registry._EVENTS) == []


def test_fit_then_input_change_blocks_publication(prepared, monkeypatch):
    session, evaluation = prepared
    changed = deepcopy(evaluation)
    changed["input_sha256"] = "b" * 64
    calls = iter([deepcopy(evaluation), changed])
    monkeypatch.setattr(
        training, "evaluate_counterfactual_candidates", lambda *args, **kwargs: next(calls)
    )
    result = publish(prepared)
    assert result["status"] == "unknown" and result["reason"] == "training_input_or_source_changed"
    _assert_boundaries(result)
    assert session.ledger._read(registry._EVENTS) == []


def test_receipt_interrupted_stays_unknown_on_retry(prepared, monkeypatch):
    original = registry.registry._sync

    def sync(ledger, name, check):
        if name == registry._RECEIPTS:
            raise OSError("synthetic interruption")
        return original(ledger, name, check)

    monkeypatch.setattr(registry.registry, "_sync", sync)
    with pytest.raises(OSError, match="synthetic interruption"):
        publish(prepared)
    monkeypatch.setattr(registry.registry, "_sync", original)
    retry = publish(prepared)
    assert retry["status"] == "unknown"
    _assert_boundaries(retry)
    assert retry["confirmation"] is None
    assert len(prepared[0].ledger._read(registry._EVENTS)) == 1


def test_confirmation_interrupted_stays_unknown_on_retry(prepared, monkeypatch):
    original = registry.registry._sync

    def sync(ledger, name, check):
        if name == registry._CONFIRMATIONS:
            raise OSError("synthetic confirmation interruption")
        return original(ledger, name, check)

    monkeypatch.setattr(registry.registry, "_sync", sync)
    with pytest.raises(OSError, match="synthetic confirmation interruption"):
        publish(prepared)
    monkeypatch.setattr(registry.registry, "_sync", original)
    retry = publish(prepared)
    assert retry["status"] == "unknown"
    assert retry["confirmation"] is not None
    assert len(prepared[0].ledger._read(registry._UNCERTAINTIES)) == 1


def test_confirmation_and_uncertainty_both_fail_still_unknown(prepared, monkeypatch):
    session, _ = prepared
    original_sync, original_append = registry.registry._sync, session.ledger._append

    def sync(ledger, name, check):
        if name == registry._CONFIRMATIONS:
            raise OSError("confirmation sync failed")
        return original_sync(ledger, name, check)

    def append(name, row):
        if name == registry._UNCERTAINTIES:
            raise OSError("uncertainty append failed")
        return original_append(name, row)

    monkeypatch.setattr(registry.registry, "_sync", sync)
    monkeypatch.setattr(session.ledger, "_append", append)
    with pytest.raises(OSError, match="uncertainty append failed"):
        publish(prepared)
    monkeypatch.setattr(registry.registry, "_sync", original_sync)
    monkeypatch.setattr(session.ledger, "_append", original_append)
    assert session.ledger._read(registry._CONFIRMATIONS)
    assert session.ledger._read(registry._COMPLETIONS) == []
    assert publish(prepared)["status"] == "unknown"
    from fund_research import shadow_counterfactual_model_load as loader

    event = session.ledger._read(registry._EVENTS)[0]
    inspected = loader.inspect_counterfactual_model(session, event["model_id"])
    assert inspected == {"status": "unavailable", "reason": "model_confirmation_unknown"}


def test_interruption_after_confirmation_sync_has_no_completion(prepared, monkeypatch):
    original_sync = registry.registry._sync

    def sync(ledger, name, check):
        original_sync(ledger, name, check)
        if name == registry._CONFIRMATIONS:
            raise KeyboardInterrupt()

    monkeypatch.setattr(registry.registry, "_sync", sync)
    with pytest.raises(KeyboardInterrupt):
        publish(prepared)
    monkeypatch.setattr(registry.registry, "_sync", original_sync)
    assert publish(prepared)["status"] == "unknown"
    assert prepared[0].ledger._read(registry._COMPLETIONS) == []


def test_model_change_after_confirmation_blocks_completion(prepared, monkeypatch):
    session, _ = prepared
    original_sync = registry.registry._sync

    def sync(ledger, name, check):
        original_sync(ledger, name, check)
        if name == registry._CONFIRMATIONS:
            artifact = next((session.root / "shadow-counterfactual-models").glob("*.bin"))
            artifact.write_bytes(b"changed after confirmation")

    monkeypatch.setattr(registry.registry, "_sync", sync)
    with pytest.raises(ValueError):
        publish(prepared)
    assert session.ledger._read(registry._COMPLETIONS) == []


def test_training_change_after_confirmation_blocks_completion(prepared, monkeypatch):
    changed = [False]
    original_sync = registry.registry._sync

    @contextmanager
    def reservation(*args):
        def check():
            if changed[0]:
                raise ValueError("training store changed")

        yield check

    def sync(ledger, name, check):
        original_sync(ledger, name, check)
        if name == registry._CONFIRMATIONS:
            changed[0] = True

    monkeypatch.setattr(registry, "_reserve_training", reservation)
    monkeypatch.setattr(registry.registry, "_sync", sync)
    with pytest.raises(ValueError, match="training store changed"):
        publish(prepared)
    assert prepared[0].ledger._read(registry._COMPLETIONS) == []


def test_reserved_training_rechecks_same_database_snapshot(prepared, monkeypatch):
    session, _ = prepared
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE accounts (id TEXT, state TEXT)")
    db.execute("CREATE TABLE state_fingerprint (value TEXT)")
    db.execute("INSERT INTO accounts VALUES (?, ?)", ("scenario", json.dumps({"cash": "100"})))
    db.execute("INSERT INTO state_fingerprint VALUES ('before')")
    case = {
        "scenario_key": "scenario-key",
        "scenario_event_sha256": "scenario-event",
        "state_sha256": registry.directories._digest({"cash": "100"}),
        "store_sha256": "before",
    }
    event = {"event_id": "case-id", "case_sha256": "case-hash", "case": case}
    receipt = {"receipt_sha256": "receipt-hash"}
    confirmation = {
        "confirmation_sha256": "confirmation-hash",
        "confirmed_at": "2024-01-01T00:00:00Z",
    }
    evaluation = {
        "training_cutoff": "2025-01-01T00:00:00Z",
        "samples": [
            {
                "case_id": "case-id",
                "case_sha256": "case-hash",
                "receipt_sha256": "receipt-hash",
                "confirmation_sha256": "confirmation-hash",
            }
        ],
    }

    @contextmanager
    def reservation(*args, **kwargs):
        yield None

    @contextmanager
    def database(*args, **kwargs):
        yield db, lambda: None

    monkeypatch.setattr(registry.cases, "_reserve_account", reservation)
    monkeypatch.setattr(
        registry.archive,
        "_records",
        lambda *args: ({"k": event}, {"case-id": receipt}, {"case-id": confirmation}),
    )
    monkeypatch.setattr(
        registry.archive.scenarios,
        "_read",
        lambda *args: (
            {"scenario-key": {"event_sha256": "scenario-event", "scenario_id": "scenario"}},
            {},
            {"scenario-key": {}},
            {},
            {},
        ),
    )
    monkeypatch.setattr(registry.archive.scenarios, "_bound_database", database)
    monkeypatch.setattr(registry.archive, "_verify_sources", lambda *args: None)
    monkeypatch.setattr(
        registry.archive.audit,
        "_store_fingerprint",
        lambda db, _: db.execute("SELECT value FROM state_fingerprint").fetchone()[0],
    )
    with _RESERVE_TRAINING(session, evaluation) as check:
        check()
        db.execute("UPDATE state_fingerprint SET value='changed'")
        with pytest.raises(ValueError, match="training store changed"):
            check()
        db.execute("UPDATE state_fingerprint SET value='before'")
    db.close()
