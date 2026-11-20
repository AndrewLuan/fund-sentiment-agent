"""验证未来载体的事前评价匹配和独立账户准备。"""

from copy import deepcopy
from datetime import timedelta
from pathlib import Path

from test_paid_shadow_adoption_carrier_plan import rig

from fund_research import paid_shadow_adoption_prepare as prepare


def setup_preparation(tmp_path, monkeypatch):
    session, clock, carrier, _ = rig(tmp_path, monkeypatch)
    session.root = tmp_path
    carrier["protocol"]["frozen_at"] = "2025-12-31T20:00:00+08:00"
    old_plan = prepare.policies.read_policy(session, "policy")["event"]["identity"]["plan"]
    generic_event = {"protocol_id": "a" * 64, "identity": {"policy": carrier["protocol"]}}
    monkeypatch.setattr(
        prepare.generic, "_records", lambda *_: ({"generic": generic_event}, {}, {})
    )
    original = prepare.proofs._records
    policy_event = {
        "event_id": "policy-event",
        "record_id": "policy",
        "identity": {"plan": old_plan, "policy_id": "old-future"},
    }

    def records(ledger, now, *names, **kwargs):
        if names == prepare.policies._NAMES:
            return {"policy-event": policy_event}, {}, {"policy-event": {}}
        return original(ledger, now, *names, **kwargs)

    monkeypatch.setattr(prepare.proofs, "_records", records)
    monkeypatch.setattr(
        prepare.archives,
        "freeze_assessment",
        lambda *_args, **_kwargs: {"status": "locally_recorded", "assessment_id": "archive"},
    )
    monkeypatch.setattr(
        prepare, "_compatible_future_plan", lambda *_: {"status": "ready", "plan_id": "new-future"}
    )
    assessed = {
        "items": [
            {
                "policy_id": "policy",
                "result": {"status": "observed", "outcome": "research_threshold_reached"},
            }
        ]
    }
    return session, clock, assessed, policy_event


def test_unique_assessment_initializes_actual_independent_account(tmp_path, monkeypatch):
    session, clock, assessed, _ = setup_preparation(tmp_path, monkeypatch)
    first = prepare.prepare(session, assessed)
    assert first["status"] == "waiting", first
    clock[0] += timedelta(seconds=1)
    result = prepare.prepare(session, assessed)
    assert result["status"] == "observed", result
    binding = result["items"][0]["result"]
    assert binding["status"] == "locally_recorded"
    assert Path(binding["account_path"]).is_file()
    again = prepare.prepare(session, assessed)
    assert again["items"][0]["result"]["binding_id"] == binding["binding_id"]


def test_unresolved_assessment_prevents_selection(tmp_path, monkeypatch):
    session, _, assessed, _ = setup_preparation(tmp_path, monkeypatch)
    assessed["items"][0]["result"] = {"status": "waiting"}
    result = prepare.prepare(session, assessed)
    assert result["status"] == "waiting"
    assert result["items"][0]["reason"] == "assessment_ambiguous_or_unavailable"
    assert not (tmp_path / "paid-adoption-paired").exists()


def test_multiple_qualifying_policies_do_not_choose_winner(tmp_path, monkeypatch):
    session, _, assessed, policy = setup_preparation(tmp_path, monkeypatch)
    original = prepare.proofs._records
    other = deepcopy(policy)
    other["event_id"] = "other-event"
    other["record_id"] = "other-policy"

    def records(ledger, now, *names, **kwargs):
        if names == prepare.policies._NAMES:
            return (
                {policy["event_id"]: policy, other["event_id"]: other},
                {},
                {policy["event_id"]: {}, other["event_id"]: {}},
            )
        return original(ledger, now, *names, **kwargs)

    monkeypatch.setattr(prepare.proofs, "_records", records)
    assessed["items"].append(
        {
            "policy_id": "other-policy",
            "result": {"status": "observed", "outcome": "research_threshold_reached"},
        }
    )
    result = prepare.prepare(session, assessed)
    assert result["status"] == "waiting"
    assert result["items"][0]["reason"] == "assessment_ambiguous_or_unavailable"
    assert not (tmp_path / "paid-adoption-paired").exists()


def test_expired_carrier_never_creates_account(tmp_path, monkeypatch):
    session, clock, assessed, _ = setup_preparation(tmp_path, monkeypatch)
    clock[0] += timedelta(days=3)
    assert prepare.prepare(session, assessed)["items"] == []
    assert not (tmp_path / "paid-adoption-paired").exists()


def test_missing_matching_future_plan_keeps_carrier_unbound(tmp_path, monkeypatch):
    session, _, assessed, _ = setup_preparation(tmp_path, monkeypatch)
    monkeypatch.setattr(
        prepare,
        "_compatible_future_plan",
        lambda *_: {
            "status": "waiting",
            "reason": "future_signal_plan_unavailable_or_ambiguous",
            "plan_ids": [],
        },
    )
    result = prepare.prepare(session, assessed)
    assert result["status"] == "waiting"
    assert (
        result["items"][0]["unresolved"][0]["future_plan"]["reason"]
        == "future_signal_plan_unavailable_or_ambiguous"
    )
    assert not (tmp_path / "paid-adoption-paired").exists()


def test_latest_window_is_selected_before_observing_its_outcome(tmp_path, monkeypatch):
    session, _, assessed, old = setup_preparation(tmp_path, monkeypatch)
    newer = deepcopy(old)
    newer["event_id"] = "new-event"
    newer["record_id"] = "new-policy"
    newer["identity"]["plan"]["end_at"] = "2025-12-03T12:00:00Z"
    original = prepare.proofs._records

    def records(ledger, now, *names, **kwargs):
        if names == prepare.policies._NAMES:
            return (
                {old["event_id"]: old, newer["event_id"]: newer},
                {},
                {old["event_id"]: {}, newer["event_id"]: {}},
            )
        return original(ledger, now, *names, **kwargs)

    monkeypatch.setattr(prepare.proofs, "_records", records)
    assessed["items"].append(
        {
            "policy_id": "new-policy",
            "result": {"status": "observed", "outcome": "research_threshold_not_reached"},
        }
    )
    result = prepare.prepare(session, assessed)
    assert result["status"] == "waiting", result
    assert result["items"][0]["reason"] == "no_eligible_assessment"
    assert not (tmp_path / "paid-adoption-paired").exists()


def test_future_signal_compatibility_binds_model_horizon_and_window(tmp_path, monkeypatch):
    original = prepare._compatible_future_plan
    session, _, _, event = setup_preparation(tmp_path, monkeypatch)
    old = prepare.future.FuturePlan.model_validate(event["identity"]["plan"])
    horizon = {
        "schema_version": "synthetic",
        "start_at": "2025-12-01T00:00:00Z",
        "end_date": "2025-12-30",
        "funds": {"003096": {}},
        "holding_sessions": 5,
        "exit_submission_cutoff": "20:30",
    }
    candidate = old.model_dump(mode="json")
    candidate.update(start_at="2026-01-02T00:00:00+08:00", end_at="2026-01-30T00:00:00+08:00")
    new_event = {
        "event_id": "new-event",
        "record_id": "new-future",
        "identity": {"plan": candidate},
    }
    checked = {"status": "locally_recorded", "event": {"identity": {"horizon_policy": horizon}}}
    monkeypatch.setattr(prepare.future, "read_plan", lambda *_: deepcopy(checked))
    start = prepare._instant("2026-01-02T00:00:00+08:00")
    result = original(
        session, "old-future", old, start, "2026-01-31", {"new-event": new_event}, {"new-event": {}}
    )
    assert result == {"status": "ready", "plan_id": "new-future"}
    result = original(session, "old-future", old, start, "2026-01-31", {"new-event": new_event}, {})
    assert result["status"] == "unknown" and result["plan_ids"] == ["new-future"]
    different = deepcopy(checked)
    different["event"]["identity"]["horizon_policy"]["holding_sessions"] = 7
    monkeypatch.setattr(
        prepare.future,
        "read_plan",
        lambda _session, key: deepcopy(checked if key == "old-future" else different),
    )
    result = original(
        session, "old-future", old, start, "2026-01-31", {"new-event": new_event}, {"new-event": {}}
    )
    assert result["status"] == "waiting" and result["plan_ids"] == []
    new_event["identity"]["plan"]["model_id"] = "f" * 64
    result = original(
        session, "old-future", old, start, "2026-01-31", {"new-event": new_event}, {"new-event": {}}
    )
    assert result["status"] == "waiting" and result["plan_ids"] == []
