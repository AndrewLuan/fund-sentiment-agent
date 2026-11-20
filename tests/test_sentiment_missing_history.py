"""用离线合成证明检查历史版本、升级与不可验证状态。"""

import ast
import copy
import json
from datetime import timedelta

import pytest
from test_sentiment_missing_decision import _make_rig

from fund_research import sentiment_missing_decision as decisions
from fund_research import sentiment_missing_history as history
from fund_research import sentiment_missing_policy as policies
from fund_research.paired_portfolio_protocol import _digest


def test_semantic_digest_preserves_behavioral_differences():
    def digest(text):
        return history._semantic_digest(ast.parse(text))

    original = "def predict(x=1):\n    return x + 1\n"
    assert digest(original) == digest("# comment\ndef predict(x = 1):\n return x+1\n")
    for changed in (
        "def predict(x=2):\n    return x + 1\n",
        "def predict(x=1):\n    return x - 1\n",
        "def predict(x=1):\n    return x + 2\n",
        "def predict(x):\n    return x + 1\n",
        "def predict(x=1):\n    return x + 1\n    pass\n",
    ):
        assert digest(changed) != digest(original)


def _save_rows(ledger, name, rows):
    (ledger.root / f"{name}.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


def _rewrite_chain(ledger, events_name, observations_name, finals_name, identity):
    events = ledger._read(events_name)
    observations = ledger._read(observations_name)
    finals = ledger._read(finals_name)
    syncs = ledger._read(finals_name + "_sync_observations")
    assert len(events) == len(observations) == len(finals) == len(syncs) == 1
    event = events[0]
    event["identity"] = identity
    event["record_id"] = _digest(identity)
    event["event_sha256"] = _digest(
        {key: value for key, value in event.items() if key != "event_sha256"}
    )
    observations[0]["event_sha256"] = event["event_sha256"]
    observations[0]["observation_sha256"] = _digest(
        {key: value for key, value in observations[0].items() if key != "observation_sha256"}
    )
    finals[0]["observation_sha256"] = observations[0]["observation_sha256"]
    finals[0]["final_sha256"] = _digest(
        {key: value for key, value in finals[0].items() if key != "final_sha256"}
    )
    syncs[0]["final_sha256"] = finals[0]["final_sha256"]
    syncs[0]["sync_observation_sha256"] = _digest(
        {key: value for key, value in syncs[0].items() if key != "sync_observation_sha256"}
    )
    for name, rows in (
        (events_name, events),
        (observations_name, observations),
        (finals_name, finals),
        (finals_name + "_sync_observations", syncs),
    ):
        _save_rows(ledger, name, rows)
    return event, finals[0], syncs[0]


def _legacy_record(live, decision_id, source_bundle):
    old_policy = live.ledger._read(policies._EVENTS)[0]
    policy_identity = copy.deepcopy(old_policy["identity"])
    policy_identity.pop("proof_contract")
    policy_identity["dependencies"]["direct_source_sha256"] = copy.deepcopy(
        history._V1_POLICY_SOURCES
    )
    policy, final, sync = _rewrite_chain(
        live.ledger, policies._EVENTS, policies._OBSERVATIONS, policies._FINALS, policy_identity
    )
    old_decision = live.ledger._read(decisions._EVENTS)[0]
    assert old_decision["record_id"] == decision_id
    identity = copy.deepcopy(old_decision["identity"])
    identity.pop("proof_contract")
    identity.pop("capture_declarations", None)
    identity.pop("source_manifest", None)
    identity.update(
        policy_id=policy["record_id"],
        policy_event_sha256=policy["event_sha256"],
        policy_final_sha256=final["final_sha256"],
        policy_final_sync_sha256=sync["sync_observation_sha256"],
        decision_source_sha256=copy.deepcopy(source_bundle),
    )
    review = identity["collection"]["material_review"]
    review.pop("capture_review")
    review["assessment"] = "caller_declared_no_usable_evidence"
    saved, _, _ = _rewrite_chain(
        live.ledger, decisions._EVENTS, decisions._OBSERVATIONS, decisions._FINALS, identity
    )
    return saved["record_id"]


@pytest.mark.parametrize(
    ("bundle", "version"),
    [
        (history._V1_DECISION_SOURCES, "sentiment_missing_proof_v1_known_12f9fa3"),
        (history._V1_DECISION_SOURCES_23, "sentiment_missing_proof_v1_known_23d82df"),
    ],
)
def test_known_v1_chains_are_verified_from_original_records(tmp_path, bundle, version):
    live, clock, _, ids = _make_rig(tmp_path, ticking=True)
    clock[0] += timedelta(minutes=5)
    event = decisions.freeze_missing_decision(live, **ids)["event"]
    legacy_id = _legacy_record(live, event["record_id"], bundle)
    result = history.read_historical_missing_decision(live, legacy_id)
    assert result["status"] == "recorded" and result["proof_contract"] == version


def test_unknown_writers_and_changed_runtime_remain_unavailable(tmp_path, monkeypatch):
    live, clock, _, ids = _make_rig(tmp_path, ticking=True)
    clock[0] += timedelta(minutes=5)
    event = decisions.freeze_missing_decision(live, **ids)["event"]
    legacy_id = _legacy_record(live, event["record_id"], history._V1_DECISION_SOURCES)
    monkeypatch.setattr(decisions.actions, "nav_intent", lambda *args, **kwargs: "hold")
    with pytest.raises(ValueError, match="loaded dependency"):
        history.read_historical_missing_decision(live, legacy_id)
    forged = copy.deepcopy(history._V2_DECISION_SOURCES)
    forged["live.py"] = "a" * 64
    with pytest.raises(ValueError, match="contract unavailable"):
        history._contract(
            {
                "proof_contract": history._CONTRACT,
                "dependencies": {"direct_source_sha256": history._V2_POLICY_SOURCES},
            },
            {"proof_contract": history._CONTRACT, "decision_source_sha256": forged},
        )
    forged = copy.deepcopy(history._V3_DECISION_SOURCES)
    forged["sentiment_missing_decision.py"] = "b" * 64
    with pytest.raises(ValueError, match="contract unavailable"):
        history._contract(
            {
                "proof_contract": history._CONTRACT,
                "dependencies": {"direct_source_sha256": history._V2_POLICY_SOURCES},
            },
            {"proof_contract": history._CONTRACT_V3, "decision_source_sha256": forged},
        )


def test_published_v2_records_remain_historically_readable(tmp_path, monkeypatch):
    live, clock, _, ids = _make_rig(tmp_path, ticking=True)
    clock[0] += timedelta(minutes=5)
    event = decisions.freeze_missing_decision(live, **ids)["event"]
    identity = copy.deepcopy(event["identity"])
    identity.pop("capture_declarations")
    identity.pop("source_manifest")
    identity["proof_contract"] = history._CONTRACT
    identity["decision_source_sha256"] = copy.deepcopy(history._V2_DECISION_SOURCES)
    saved, _, _ = _rewrite_chain(
        live.ledger, decisions._EVENTS, decisions._OBSERVATIONS, decisions._FINALS, identity
    )
    result = history.read_historical_missing_decision(live, saved["record_id"])
    assert result["status"] == "recorded" and result["proof_contract"] == history._CONTRACT
    with pytest.raises(ValueError, match="policy changed"):
        decisions.read_missing_decision(live, saved["record_id"])
    monkeypatch.setattr(decisions, "_verify_capture_declarations", lambda *args: None)
    assert (
        history.read_historical_missing_decision(live, saved["record_id"])["status"] == "recorded"
    )


def _capture(live, clock, ids, folder):
    from fund_research import collection_dispatch
    from fund_research.models import SearchRunInput
    from fund_research.terra_handoff import record_capture

    plan = collection_dispatch._read_plan(live.ledger, ids["dispatch_id"])
    folder.mkdir(parents=True, exist_ok=True)
    raw = folder / "capture.txt"
    raw.write_text("synthetic original capture")
    run = live.ledger.add_search_run(
        SearchRunInput(
            provider="synthetic",
            query="capture fixture",
            started_at=clock[0],
            completed_at=clock[0],
            outcome="completed",
            results=[{"url": "https://fixture.invalid/capture"}],
        )
    )
    record_capture(
        live.ledger,
        plan_id=plan["handoff_plan_id"],
        kind="search",
        search_run_id=run.search_run_id,
        path=raw,
    )
    return str(run.search_run_id), raw


def test_v2_capture_remains_unknown_and_original_contract_still_verifies(tmp_path):
    live, clock, _, ids = _make_rig(tmp_path, ticking=True)
    run_id, _ = _capture(live, clock, ids, tmp_path / "collection" / "web")
    clock[0] += timedelta(minutes=5)
    event = decisions.freeze_missing_decision(live, **ids)["event"]
    identity = copy.deepcopy(event["identity"])
    identity.pop("capture_declarations")
    identity.pop("source_manifest")
    identity["proof_contract"] = history._CONTRACT
    identity["decision_source_sha256"] = copy.deepcopy(history._V2_DECISION_SOURCES)
    saved, _, _ = _rewrite_chain(
        live.ledger, decisions._EVENTS, decisions._OBSERVATIONS, decisions._FINALS, identity
    )
    result = history.read_historical_missing_decision(live, saved["record_id"])
    review = result["event"]["identity"]["collection"]["material_review"]["capture_review"]
    assert review[0]["search_run_id"] == run_id and review[0]["review_status"] == "unknown"


def test_v3_forged_capture_declaration_stays_unknown(tmp_path):
    live, clock, _, ids = _make_rig(tmp_path, ticking=True)
    run_id, _ = _capture(live, clock, ids, tmp_path / "collection" / "web")
    clock[0] += timedelta(minutes=5)
    event = decisions.freeze_missing_decision(
        live,
        **ids,
        capture_reviews={run_id: {"status": "reviewed", "detail": "fixture review"}},
    )["event"]
    identity = copy.deepcopy(event["identity"])
    identity["capture_declarations"][0]["source_sha256"] = "a" * 64
    saved, _, _ = _rewrite_chain(
        live.ledger, decisions._EVENTS, decisions._OBSERVATIONS, decisions._FINALS, identity
    )
    with pytest.raises(ValueError, match="frozen capture review changed"):
        history.read_historical_missing_decision(live, saved["record_id"])


def test_v3_capture_verifier_change_stays_unknown(tmp_path, monkeypatch):
    live, clock, _, ids = _make_rig(tmp_path, ticking=True)
    clock[0] += timedelta(minutes=5)
    event = decisions.freeze_missing_decision(live, **ids)["event"]
    monkeypatch.setattr(decisions, "_verify_capture_declarations", lambda *args: None)
    with pytest.raises(ValueError, match="loaded dependency"):
        history.read_historical_missing_decision(live, event["record_id"])


@pytest.mark.parametrize("dependency", ["_cycle_baseline", "_verify_collection"])
def test_changed_historical_semantics_are_not_used(tmp_path, monkeypatch, dependency):
    live, clock, _, ids = _make_rig(tmp_path, ticking=True)
    clock[0] += timedelta(minutes=5)
    event = decisions.freeze_missing_decision(live, **ids)["event"]
    monkeypatch.setattr(decisions, dependency, lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="loaded dependency"):
        history.read_historical_missing_decision(live, event["record_id"])


@pytest.mark.parametrize("change", ["model", "validator", "verifier", "contracts"])
def test_replaced_model_validator_or_verifier_stays_unknown(tmp_path, monkeypatch, change):
    live, clock, _, ids = _make_rig(tmp_path, ticking=True)
    clock[0] += timedelta(minutes=5)
    event = decisions.freeze_missing_decision(live, **ids)["event"]
    if change == "model":
        monkeypatch.setattr(policies, "MissingPolicyRequest", object)
    elif change == "validator":
        monkeypatch.setattr(policies.MissingPolicyRequest, "valid_window", lambda self: self)
    elif change == "verifier":
        monkeypatch.setattr(history, "_contract", lambda *args: history._CONTRACT)
    else:
        monkeypatch.setitem(history._V2_POLICY_SOURCES, "forward.py", "a" * 64)
    with pytest.raises(ValueError, match="historical verifier"):
        history.read_historical_missing_decision(live, event["record_id"])


def test_original_snapshot_damage_does_not_become_historical_evidence(tmp_path):
    live, clock, _, ids = _make_rig(tmp_path, ticking=True)
    clock[0] += timedelta(minutes=5)
    event = decisions.freeze_missing_decision(live, **ids)["event"]
    manifest = json.loads((live.root / "cycle-latest.json").read_text())
    from pathlib import Path

    Path(manifest["snapshot"]).write_text("damaged fixture")
    with pytest.raises(ValueError):
        history.read_historical_missing_decision(live, event["record_id"])


def test_v1_unreviewed_capture_is_not_upgraded_to_verified(tmp_path):
    from fund_research import collection_dispatch
    from fund_research.models import SearchRunInput
    from fund_research.terra_handoff import record_capture

    live, clock, _, ids = _make_rig(tmp_path, ticking=True)
    plan = collection_dispatch._read_plan(live.ledger, ids["dispatch_id"])
    folder = tmp_path / "collection" / "web"
    folder.mkdir(parents=True, exist_ok=True)
    raw = folder / "unreviewed.txt"
    raw.write_text("unreviewed market text")
    run = live.ledger.add_search_run(
        SearchRunInput(
            provider="synthetic",
            query="market",
            started_at=clock[0],
            completed_at=clock[0],
            outcome="completed",
            results=[{"url": "https://fixture.invalid/unreviewed"}],
        )
    )
    record_capture(
        live.ledger,
        plan_id=plan["handoff_plan_id"],
        kind="search",
        search_run_id=run.search_run_id,
        path=raw,
    )
    clock[0] += timedelta(minutes=5)
    event = decisions.freeze_missing_decision(live, **ids)["event"]
    legacy_id = _legacy_record(live, event["record_id"], history._V1_DECISION_SOURCES_23)
    with pytest.raises(ValueError, match="capture semantic review unavailable"):
        history.read_historical_missing_decision(live, legacy_id)
