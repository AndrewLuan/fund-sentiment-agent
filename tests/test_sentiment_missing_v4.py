"""离线验证缺证 v4 源码归档、历史兼容和缺项拒绝。"""

import copy
from datetime import timedelta
from pathlib import Path

import pytest
from test_sentiment_missing_decision import _make_rig
from test_sentiment_missing_history import _rewrite_chain

from fund_research import sentiment_missing_decision as decisions
from fund_research import sentiment_missing_history as history
from fund_research import sentiment_missing_source_contract as source_contract
from fund_research import trusted_model_bytes


@pytest.fixture
def recorded(tmp_path):
    live, clock, _, ids = _make_rig(tmp_path, ticking=True)
    clock[0] += timedelta(minutes=5)
    result = decisions.freeze_missing_decision(live, **ids)
    assert result["status"] == "observed"
    return live, ids, result["event"]


def test_v4_history_reuses_archived_sources(recorded):
    live, ids, event = recorded
    assert event["identity"]["proof_contract"] == "sentiment_missing_proof_v4"
    result = history.read_historical_missing_decision(live, event["record_id"])
    assert result["status"] == "recorded" and result["proof_contract"] == history._CONTRACT_V4
    assert result["execution_authorized"] is False
    repeated = decisions.freeze_missing_decision(live, **ids)
    assert repeated["created"] is False and repeated["event"] == event


def test_missing_archived_source_is_not_reconstructed(recorded):
    live, ids, event = recorded
    digest = event["identity"]["source_manifest"]["files"]["live.py"]
    artifact = live.ledger.root / "missing-source-artifacts-v4" / f"{digest}.bin"
    artifact.unlink()
    with pytest.raises(ValueError, match="source or runtime binding unavailable"):
        history.read_historical_missing_decision(live, event["record_id"])
    with pytest.raises(ValueError, match="source archive or runtime binding unavailable"):
        decisions.freeze_missing_decision(live, **ids)
    assert not artifact.exists()


def test_v4_rejects_claimed_source_with_unreviewed_bytes(recorded):
    live, _, event = recorded
    archive = live.ledger.root / "missing-source-artifacts-v4"
    digest = trusted_model_bytes.put_bytes(archive, b"def fake_source():\n    return True\n")
    identity = copy.deepcopy(event["identity"])
    identity["source_manifest"]["files"]["live.py"] = digest
    identity["decision_source_sha256"]["live.py"] = digest
    rewritten, _, _ = _rewrite_chain(
        live.ledger, decisions._EVENTS, decisions._OBSERVATIONS, decisions._FINALS, identity
    )
    with pytest.raises(ValueError, match="source or runtime binding unavailable"):
        history.read_historical_missing_decision(live, rewritten["record_id"])


def test_v4_incomplete_declared_source_set_is_unknown(recorded):
    live, _, event = recorded
    identity = copy.deepcopy(event["identity"])
    identity["decision_source_sha256"] = {}
    rewritten, _, _ = _rewrite_chain(
        live.ledger, decisions._EVENTS, decisions._OBSERVATIONS, decisions._FINALS, identity
    )
    with pytest.raises(ValueError, match="v4 policy proof contract unavailable"):
        history.read_historical_missing_decision(live, rewritten["record_id"])


def test_v4_unrelated_live_method_does_not_invalidate_archived_semantics(recorded):
    live, _, event = recorded
    archive = live.ledger.root / "missing-source-artifacts-v4"
    current = Path(__import__("fund_research.live", fromlist=["__file__"]).__file__).read_bytes()
    altered = current + b"\n    def _unrelated_upgrade(self):\n        return 42\n"
    digest = trusted_model_bytes.put_bytes(archive, altered)
    identity = copy.deepcopy(event["identity"])
    identity["source_manifest"]["files"]["live.py"] = digest
    identity["decision_source_sha256"]["live.py"] = digest
    rewritten, _, _ = _rewrite_chain(
        live.ledger, decisions._EVENTS, decisions._OBSERVATIONS, decisions._FINALS, identity
    )
    result = history.read_historical_missing_decision(live, rewritten["record_id"])
    assert result["status"] == "recorded" and result["independent_time_authentication"] == "unknown"


def test_v4_runtime_global_replacement_is_not_certified(recorded, monkeypatch):
    from fund_research import sentiment_missing_apply as apply

    live, _, event = recorded
    monkeypatch.setattr(apply, "Forecast", object)
    with pytest.raises(ValueError, match="source or runtime binding unavailable"):
        history.read_historical_missing_decision(live, event["record_id"])


@pytest.mark.parametrize("entrypoint", ["verify_sources", "verify_loaded_bindings"])
def test_v4_missing_archive_cannot_be_certified_by_replaced_entrypoint(
    recorded, monkeypatch, entrypoint
):
    live, ids, event = recorded
    artifact = (
        live.ledger.root
        / "missing-source-artifacts-v4"
        / (event["identity"]["source_manifest"]["files"]["live.py"] + ".bin")
    )
    artifact.unlink()
    forged = {
        "verify_sources": lambda *_args, **_kwargs: {"static_source_scope": "matched"},
        "verify_loaded_bindings": lambda *_args, **_kwargs: {
            "runtime_binding_scope": "matched_for_listed_functions_and_globals"
        },
    }
    monkeypatch.setattr(source_contract, entrypoint, forged[entrypoint])
    with pytest.raises(ValueError, match="source.*(binding|implementation|unavailable)"):
        history.read_historical_missing_decision(live, event["record_id"])
    with pytest.raises(ValueError, match="source.*(binding|implementation|unavailable)"):
        decisions.freeze_missing_decision(live, **ids)
    assert not artifact.exists()


def test_v4_replaced_runtime_checker_is_rejected_even_when_archive_exists(recorded, monkeypatch):
    live, ids, event = recorded
    monkeypatch.setattr(
        source_contract,
        "verify_loaded_bindings",
        lambda *_args, **_kwargs: {
            "runtime_binding_scope": "matched_for_listed_functions_and_globals"
        },
    )
    with pytest.raises(ValueError, match="source.*(binding|implementation|unavailable)"):
        history.read_historical_missing_decision(live, event["record_id"])
    with pytest.raises(ValueError, match="source.*(binding|implementation|unavailable)"):
        decisions.freeze_missing_decision(live, **ids)
