"""固定期限 skip 的禁网合成账本与故障边界。"""

import json
import socket

import pytest
from test_fixed_horizon_paired_evidence import fixed as fixed
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_liquidation_terms import controlled as controlled
from test_provisional_paired_control import ticking_prepared as ticking_prepared

from fund_research import fixed_horizon_paired_skip as skip
from fund_research.paper import _instant


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic test attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


@pytest.fixture
def setup_skip(fixed, monkeypatch):
    live, clock, initialized, policy = fixed
    clock[0] = _instant("2026-04-27T20:11:00+08:00")
    cycle = {
        "registry": {"cycle_id": "synthetic-cycle"},
        "target_nav_date": "2026-04-28",
        "deadline": "2026-04-27T20:20:00+08:00",
    }
    (live.root / "cycle-latest.json").write_text(json.dumps(cycle))
    cycle_event = {
        "context": {"target_nav_date": cycle["target_nav_date"], "deadline": cycle["deadline"]}
    }
    monkeypatch.setattr(skip.cycles, "read_cycle", lambda *_: cycle_event)
    event = {
        "event_id": "policy-event",
        "record_id": "policy",
        "event_sha256": "event-hash",
        "identity": {
            "policy": policy,
            "carrier_protocol_id": initialized["protocol"]["protocol_id"],
            "source_identity": skip.evidence._LOADED_SOURCE,
            "evaluation": {"fixture": True},
        },
    }
    policies = (
        {"policy-event": event},
        {"policy-event": {}},
        {"policy-event": {"final_sha256": "final-hash"}},
    )
    actions = {}
    original_records = skip.evidence._records

    def records(ledger, now, name, *args):
        if name == skip.evidence._POLICIES:
            return policies
        if name == skip.evidence._ACTIONS:
            return actions, {}, {}
        return original_records(ledger, now, name, *args)

    monkeypatch.setattr(skip.evidence, "_records", records)
    monkeypatch.setattr(skip.evidence, "_source_identity", lambda: skip.evidence._LOADED_SOURCE)
    monkeypatch.setattr(skip.evidence, "_fixed_binding", lambda *_: {"fixture": True})
    from fund_research import provisional_paired_store as paired

    store_hash = paired.inspect(initialized["paired_path"], clock=live.clock)["identity_sha256"]
    g = {
        "state": "active",
        "policy_record_id": "policy",
        "policy_event_sha256": "event-hash",
        "policy_final_sha256": "final-hash",
        "identity": {
            "store_sha256": store_hash,
            "executor_identity": "fixture",
            "carrier_binding_sha256": "binding",
        },
    }
    monkeypatch.setattr(skip.guard, "_read", lambda *_: g)
    monkeypatch.setattr(
        skip.guard, "_claims", lambda *_: {event["identity"]["carrier_protocol_id"]: {}}
    )
    monkeypatch.setattr(skip.guard, "_claim_matches", lambda *_: None)
    monkeypatch.setattr(skip.guard, "_activation", lambda *_: {"observation": True})
    monkeypatch.setattr(skip.guard, "executor_identity", lambda: "fixture")
    monkeypatch.setattr(skip.guard, "_binding", lambda *_: {"binding": {"sha256": "binding"}})
    return live, clock, initialized["paired_path"], sorted(policy["funds"])[0], actions


def test_skip_observed_idempotent_and_blocks_action(setup_skip):
    live, _, path, fund, _ = setup_skip
    first = skip.freeze_skip(
        live,
        path,
        policy_id="policy",
        fund_code=fund,
        target_date="2026-04-28",
        reason="no evidence",
    )
    again = skip.freeze_skip(
        live,
        path,
        policy_id="policy",
        fund_code=fund,
        target_date="2026-04-28",
        reason="no evidence",
    )
    assert first["status"] == again["status"] == "observed"
    assert first["created"] and not again["created"]
    with pytest.raises(ValueError, match="conflicts with action"):
        skip.require_no_skip(
            live.ledger,
            _instant(live.clock()),
            policy_id="policy",
            fund_code=fund,
            target_date="2026-04-28",
        )


def test_existing_action_blocks_skip(setup_skip):
    live, _, path, fund, actions = setup_skip
    actions["existing"] = {
        "identity": {"policy_id": "policy", "fund_code": fund, "target_date": "2026-04-28"}
    }
    with pytest.raises(ValueError, match="action conflicts with skip"):
        skip.freeze_skip(
            live,
            path,
            policy_id="policy",
            fund_code=fund,
            target_date="2026-04-28",
            reason="no evidence",
        )


def test_skip_sync_failure_cannot_be_recovered_as_observed(setup_skip, monkeypatch):
    live, _, path, fund, _ = setup_skip
    sync = skip.evidence.control._sync

    def fail(ledger, name, check):
        sync(ledger, name, check)
        if name == skip._OBSERVATIONS:
            raise OSError("synthetic interruption")

    monkeypatch.setattr(skip.evidence.control, "_sync", fail)
    with pytest.raises(OSError, match="synthetic interruption"):
        skip.freeze_skip(
            live,
            path,
            policy_id="policy",
            fund_code=fund,
            target_date="2026-04-28",
            reason="no evidence",
        )
    monkeypatch.setattr(skip.evidence.control, "_sync", sync)
    again = skip.freeze_skip(
        live,
        path,
        policy_id="policy",
        fund_code=fund,
        target_date="2026-04-28",
        reason="no evidence",
    )
    assert again["status"] == "unknown" and not again["created"]


def test_skip_crossing_deadline_stays_unknown(setup_skip, monkeypatch):
    live, clock, path, fund, _ = setup_skip
    sync = skip.evidence.control._sync

    def cross(ledger, name, check):
        sync(ledger, name, check)
        if name == skip._FINALS:
            clock[0] = _instant("2026-04-27T20:20:00+08:00")

    monkeypatch.setattr(skip.evidence.control, "_sync", cross)
    result = skip.freeze_skip(
        live,
        path,
        policy_id="policy",
        fund_code=fund,
        target_date="2026-04-28",
        reason="no evidence",
    )
    assert result["status"] == "unknown"
    events, _, finals = skip.records(live.ledger, _instant(live.clock()))
    assert len(events) == 1 and not finals
    with pytest.raises(ValueError, match="outside current cycle"):
        skip.freeze_skip(
            live,
            path,
            policy_id="policy",
            fund_code=fund,
            target_date="2026-04-28",
            reason="no evidence",
        )
