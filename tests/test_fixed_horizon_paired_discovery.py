"""固定配对发现的禁网、只读与 unknown 测试。"""

import json
import socket
from datetime import timedelta
from pathlib import Path

import pytest
from test_fixed_horizon_paired_cases import completed as completed
from test_fixed_horizon_paired_evidence import fixed as fixed
from test_fixed_horizon_paired_evidence import register
from test_fixed_horizon_paired_executor import execution as execution
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_liquidation_terms import controlled as controlled
from test_provisional_paired_control import ticking_prepared as ticking_prepared

from fund_research import fixed_horizon_paired_discovery as discovery
from fund_research import fixed_horizon_paired_guard as guard
from fund_research.paper import _instant


@pytest.fixture(autouse=True)
def isolation(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic discovery attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(
        guard,
        "executor_identity",
        lambda: {"schema": "synthetic-executor-identity", "fixture": "discovery"},
    )


def test_empty_discovery_does_not_create_carrier(completed_run):
    live, _, _, _ = completed_run
    before = set(Path(live.root).rglob("*.sqlite3"))
    result = discovery.discover_fixed_paired(live)
    assert result["registry_status"] == "verified" and result["carriers"] == []
    assert set(Path(live.root).rglob("*.sqlite3")) == before
    json.dumps(result)


def test_pending_then_active_and_disabled_still_discoverable(fixed):
    live, clock, initialized, policy = fixed
    carrier = initialized["protocol"]["protocol_id"]
    claimed = guard.claim_fixed_carrier(
        live,
        initialized["paired_path"],
        carrier_protocol_id=carrier,
        policy=policy,
        executor_identity=guard.executor_identity(),
    )
    assert claimed["status"] == "pending"
    pending = discovery.discover_fixed_paired(live)
    assert len(pending["carriers"]) == 1 and pending["carriers"][0]["state"] == "pending"
    assert pending["carriers"][0]["window_status"] == "before_start"
    assert pending["carriers"][0]["settlement_status"] == "clear"
    registered = register(fixed)
    assert registered["status"] == "observed"
    active = discovery.discover_fixed_paired(live)
    entry = active["carriers"][0]
    assert entry["state"] == "active" and entry["policy_id"] == registered["event"]["record_id"]
    assert entry["funds"] == sorted(policy["funds"])
    assert (
        entry["model_id"] == policy["model_id"]
        and entry["nav_method_id"] == policy["nav_method_id"]
    )
    live.settings = live.settings.model_copy(update={"enabled": False})
    clock[0] = _instant(policy["start_at"]) + timedelta(seconds=1)
    disabled = discovery.discover_fixed_paired(live)
    assert disabled["forward_enabled"] is False and len(disabled["carriers"]) == 1
    assert disabled["carriers"][0]["state"] == "active"
    assert disabled["carriers"][0]["window_status"] == "active"
    json.dumps(disabled)


def test_missing_carrier_and_missing_activation_are_unknown(fixed):
    live, _, initialized, _ = fixed
    assert register(fixed)["status"] == "observed"
    ledger = live.ledger.root / f"{guard._ACTIVATIONS}.jsonl"
    ledger.unlink()
    result = discovery.discover_fixed_paired(live)
    assert result["carriers"][0]["state"] == "unknown"
    assert any("activation" in value for value in result["carriers"][0]["errors"])
    Path(initialized["paired_path"]).unlink()
    missing = discovery.discover_fixed_paired(live)
    assert missing["carriers"][0]["state"] == "unknown"
    assert missing["carriers"][0]["errors"]


def test_observed_action_is_pending_then_expired(fixed, monkeypatch):
    from test_fixed_horizon_paired_evidence import _prepare_action

    register(fixed)
    live, clock, create = _prepare_action(fixed, monkeypatch)
    frozen = create()
    assert frozen["status"] == "observed"
    result = discovery.discover_fixed_paired(live)
    entry = result["carriers"][0]
    assert entry["activity"]["pending_actions"] == 1
    assert entry["activity"]["actions"][0]["action_id"] == frozen["event"]["record_id"]
    clock[0] = _instant(frozen["event"]["identity"]["decision"]["deadline"]) + timedelta(seconds=1)
    expired = discovery.discover_fixed_paired(live)["carriers"][0]["activity"]["actions"][0]
    assert expired["status"] == "expired"


def test_discovery_keeps_database_bytes_unchanged(fixed):
    import hashlib

    live, _, initialized, _ = fixed
    register(fixed)
    path = Path(initialized["paired_path"])
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    discovery.discover_fixed_paired(live)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_activity_requires_result_completion(completed):
    import sqlite3

    from fund_research import fixed_horizon_paired_evidence as evidence
    from fund_research import fixed_horizon_paired_executor as executor

    live, path = completed
    with discovery._reader(path, live.clock) as (db, view, _):
        now = _instant(live.clock())
        actions = evidence._records(live.ledger, now, evidence._ACTIONS, "", "")
        activity = discovery._activity(
            db,
            view,
            guard._read(db, now),
            "policy",
            actions,
            ({}, {}, {}),
            now,
            liquidation={},
            ledger=live.ledger,
        )
        assert activity["applied_actions"] == 1 and activity["unknown_actions"] == 0
    with sqlite3.connect(path) as db:
        db.execute(f"DELETE FROM {executor._COMPLETIONS}")
    with discovery._reader(path, live.clock) as (db, view, _):
        now = _instant(live.clock())
        actions = evidence._records(live.ledger, now, evidence._ACTIONS, "", "")
        activity = discovery._activity(
            db,
            view,
            guard._read(db, now),
            "policy",
            actions,
            ({}, {}, {}),
            now,
            liquidation={},
            ledger=live.ledger,
        )
        assert activity["applied_actions"] == 0 and activity["unknown_actions"] == 1


def test_foreign_skip_and_action_are_unknown():
    import sqlite3

    now = _instant("2026-04-27T20:11:00+08:00")
    guard_state = {
        "identity": {"carrier_protocol_id": "carrier"},
        "policy_event_sha256": "policy-hash",
        "policy_final_sha256": "policy-final",
    }
    action = {
        "record_id": "action",
        "event_id": "action-event",
        "identity": {
            "policy_id": "policy",
            "carrier_protocol_id": "other-carrier",
            "fund_code": "003096",
            "target_date": "2026-04-28",
            "policy_event_sha256": "policy-hash",
            "policy_final_sha256": "policy-final",
            "decision": {
                "fund_code": "003096",
                "target_nav_date": "2026-04-28",
                "deadline": "2026-04-27T20:20:00+08:00",
            },
        },
    }
    skipped = {
        "record_id": "skip",
        "event_id": "skip-event",
        "identity": {
            "policy_id": "policy",
            "carrier_protocol_id": "other-carrier",
            "fund_code": "003096",
            "target_date": "2026-04-28",
            "policy_event_sha256": "policy-hash",
            "policy_final_sha256": "policy-final",
            "decision": {"reason": "synthetic"},
        },
    }
    view = {"accounts": {}}
    with sqlite3.connect(":memory:") as db:
        result = discovery._activity(
            db,
            view,
            guard_state,
            "policy",
            ({"action-event": action}, {}, {"action-event": {}}),
            ({"skip-event": skipped}, {}, {"skip-event": {}}),
            now,
            liquidation={},
            ledger=None,
        )
    assert result["actions"][0]["status"] == "unknown"
    assert result["skips"][0]["observation_status"] == "unknown"
    assert result["skips"][0]["error"] == "skip_policy_or_carrier_mismatch"
