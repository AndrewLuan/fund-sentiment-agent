"""离线验证缺证回退政策的事前登记和账户身份。"""

from datetime import timedelta

import pytest
import test_live

from fund_research import sentiment_missing_policy as missing


@pytest.fixture
def configured(tmp_path):
    live, clock, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    start = clock[0] + timedelta(hours=1)
    spec = {"start_at": start.isoformat(), "end_at": (start + timedelta(days=30)).isoformat()}
    return live, clock, spec


def test_default_baseline_is_frozen_before_window_and_idempotent(configured):
    live, _, spec = configured
    first = missing.register_missing_policy(live, spec)
    assert first["status"] == "observed"
    assert first["event"]["identity"]["spec"]["action"] == "baseline"
    assert first["execution_authorized"] is False
    second = missing.register_missing_policy(live, spec)
    assert not second["created"]
    assert second["event"] == first["event"]
    loaded = missing.read_missing_policy(live, first["event"]["record_id"])
    assert loaded["status"] == "registered"
    assert loaded["independent_time_authentication"] == "unknown"


def test_hold_is_explicit_and_overlapping_policies_rejected(configured):
    live, clock, spec = configured
    hold = missing.register_missing_policy(live, {**spec, "action": "hold"})
    assert hold["event"]["identity"]["spec"]["action"] == "hold"
    overlap = {
        "start_at": (clock[0] + timedelta(hours=2)).isoformat(),
        "end_at": (clock[0] + timedelta(days=32)).isoformat(),
    }
    with pytest.raises(ValueError, match="overlapping"):
        missing.register_missing_policy(live, overlap)


def test_registration_after_start_cannot_backdate(configured):
    live, clock, spec = configured
    clock[0] = clock[0] + timedelta(hours=1)
    with pytest.raises(ValueError, match="precede"):
        missing.register_missing_policy(live, spec)
    assert not live.ledger._read(missing._EVENTS)


def test_changed_policy_or_account_fails_closed(configured):
    live, _, spec = configured
    event = missing.register_missing_policy(live, spec)["event"]
    live.settings = live.settings.model_copy(update={"buy_threshold": 0.99})
    with pytest.raises(ValueError, match="account policy"):
        missing.read_missing_policy(live, event["record_id"])


def test_partial_record_is_unknown_without_backfilled_final(configured, monkeypatch):
    live, _, spec = configured
    original = live.ledger._append

    def interrupted(name, item):
        original(name, item)
        if name == missing._OBSERVATIONS:
            raise OSError("synthetic interruption")

    monkeypatch.setattr(live.ledger, "_append", interrupted)
    with pytest.raises(OSError, match="synthetic interruption"):
        missing.register_missing_policy(live, spec)
    monkeypatch.setattr(live.ledger, "_append", original)
    retry = missing.register_missing_policy(live, spec)
    assert retry["status"] == "unknown"
    assert not retry["created"]
    assert not live.ledger._read(missing._FINALS)


def test_loaded_proof_function_mismatch_is_rejected(configured, monkeypatch):
    live, _, spec = configured
    monkeypatch.setattr(missing.proofs, "_save", lambda *_args, **_kwargs: None)
    with pytest.raises(ValueError, match="loaded dependency differs"):
        missing.register_missing_policy(live, spec)
    assert not live.ledger._read(missing._EVENTS)


def test_dot_runtime_preserves_1edad51_policy_and_new_registration(configured):
    """Model dependency frozen by 1edad51 before the Dot host migration."""
    from pathlib import Path

    from fund_research.project_settings import load_settings

    live, clock, spec = configured
    deployment = load_settings(Path(__file__).resolve().parents[1] / "config/project.toml")
    assert deployment.runtime.host == "dot"
    assert deployment.runtime.llm_execution == "current_dot_session"
    old_models_hash = "5ac92f36be75728128a051d75423b4102339f79c4fb0f64b3c74bb890c83c241"
    original = missing.register_missing_policy(live, spec)["event"]
    assert (
        original["identity"]["dependencies"]["direct_source_sha256"]["models.py"] == old_models_hash
    )
    clock[0] += timedelta(hours=2)
    assert missing.read_missing_policy(live, original["record_id"])["event"] == original
    next_spec = {"start_at": spec["end_at"], "end_at": (clock[0] + timedelta(days=40)).isoformat()}
    next_event = missing.register_missing_policy(live, next_spec)["event"]
    assert next_event["record_id"] != original["record_id"]
    assert missing.read_missing_policy(live, next_event["record_id"])["status"] == "registered"


def test_changed_baseline_lookback_cannot_reuse_frozen_policy(configured):
    live, _, spec = configured
    original = missing.register_missing_policy(live, spec)["event"]
    live.settings = live.settings.model_copy(
        update={"lookback_dates": live.settings.lookback_dates + 1}
    )
    with pytest.raises(ValueError, match="missing-evidence policy dependencies changed"):
        missing.read_missing_policy(live, original["record_id"])
    with pytest.raises(ValueError, match="missing-evidence policy dependencies changed"):
        missing.register_missing_policy(live, spec)
    assert live.ledger._read(missing._EVENTS) == [original]
