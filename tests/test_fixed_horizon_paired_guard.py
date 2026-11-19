"""禁网测试固定策略载体 guard 的并发、持久化和旧入口隔离条件。"""

import json
import socket
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import timedelta
from threading import Barrier
from uuid import uuid4

import pytest
from filelock import Timeout
from test_fixed_horizon_paired_evidence import fixed as fixed
from test_fixed_horizon_paired_evidence import register
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_liquidation_terms import controlled as controlled
from test_provisional_paired_control import ticking_prepared as ticking_prepared

from fund_research import fixed_horizon_paired_guard as guard
from fund_research import provisional_paired_daily as daily
from fund_research.fixed_horizon_paired_guard import executor_identity as inspect_executor_identity
from fund_research.paper import _instant


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic guard test attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


@pytest.fixture(autouse=True)
def synthetic_executor_identity(monkeypatch):
    identity = {"schema": "synthetic-executor-identity", "fixture": "guard-isolation"}
    monkeypatch.setattr(guard, "executor_identity", lambda: deepcopy(identity))


def claim(fixed, policy=None):
    live, _, initialized, original = fixed
    return guard.claim_fixed_carrier(
        live,
        initialized["paired_path"],
        carrier_protocol_id=initialized["protocol"]["protocol_id"],
        policy=original if policy is None else policy,
        executor_identity=guard.executor_identity(),
    )


def activate(fixed):
    live, _, initialized, policy = fixed
    return guard.activate_fixed_carrier(
        live,
        initialized["paired_path"],
        carrier_protocol_id=initialized["protocol"]["protocol_id"],
        policy=policy,
        executor_identity=guard.executor_identity(),
    )


def legacy_check(fixed):
    live, _, initialized, _ = fixed
    with daily._paired_database(initialized["paired_path"], live.clock) as (db, _, _):
        guard.require_legacy_carrier(live, db, initialized["protocol"]["protocol_id"])


def test_real_executor_identity_requires_ready_source_and_matching_loaded_bytes(
    tmp_path, monkeypatch
):
    source = tmp_path / "fixed_horizon_paired_executor.py"
    monkeypatch.setattr(guard, "__file__", str(tmp_path / "fixed_horizon_paired_guard.py"))
    monkeypatch.setattr(guard, "_EXECUTOR_MODULES", (source.name,))
    with pytest.raises(ValueError, match="identity unavailable"):
        guard._current_executor_identity()
    source.write_text("def apply_fixed_action():\n    return None\n")
    with pytest.raises(ValueError, match="identity unavailable"):
        guard._current_executor_identity()
    source.write_text(
        "EXECUTOR_IMPLEMENTATION_READY = True\ndef apply_fixed_action():\n    return None\n"
    )
    identity = guard._current_executor_identity()
    monkeypatch.setattr(guard, "_LOADED_EXECUTOR_IDENTITY", identity)
    assert inspect_executor_identity() == identity
    source.write_text(source.read_text() + "\n# modified after load\n")
    with pytest.raises(ValueError, match="identity unavailable"):
        inspect_executor_identity()


def test_legacy_unclaimed_and_pending_idempotent(fixed):
    legacy_check(fixed)
    first, repeated = claim(fixed), claim(fixed)
    assert first["status"] == "pending" and first["created"]
    assert not repeated["created"] and repeated["guard"] == first["guard"]
    assert first["execution_authorized"] is False
    with pytest.raises(ValueError, match="blocks legacy"):
        legacy_check(fixed)
    changed = {**fixed[3], "policy_name": "different"}
    with pytest.raises(ValueError, match="different policy"):
        claim(fixed, changed)


def test_claim_registration_activation_and_retry(fixed):
    claimed = claim(fixed)
    event = register(fixed)
    activated = event["carrier_activation"]
    assert activated["status"] == "active" and activated["created"]
    assert activated["guard"]["claim_id"] == claimed["guard"]["claim_id"]
    assert activated["guard"]["policy_record_id"] == event["event"]["record_id"]
    assert not activate(fixed)["created"]
    with pytest.raises(ValueError, match="blocks legacy"):
        legacy_check(fixed)


@pytest.mark.parametrize("failure", ["sync_error", "cross_start"])
def test_activation_sync_failure_does_not_authenticate_active(fixed, monkeypatch, failure):
    _, clock, _, policy = fixed
    claim(fixed)
    original = guard.control._sync

    def interrupt(ledger, name, check):
        original(ledger, name, check)
        if name == guard._ACTIVATIONS:
            if failure == "sync_error":
                raise OSError("activation sync interrupted")
            clock[0] = _instant(policy["start_at"])

    monkeypatch.setattr(guard.control, "_sync", interrupt)
    assert register(fixed)["status"] == "unknown"
    monkeypatch.setattr(guard.control, "_sync", original)
    result = activate(fixed)
    assert result["status"] == "unknown" and result["activation_observation"] is None
    with pytest.raises(ValueError, match="blocks legacy"):
        legacy_check(fixed)


def test_training_snapshot_change_after_commit_remains_unknown(fixed, monkeypatch):
    from contextlib import contextmanager

    from fund_research import fixed_horizon_paired_evidence as evidence
    from fund_research import provisional_trade_cases as cases

    live, _, initialized, _ = fixed
    claim(fixed)
    calls = []

    @contextmanager
    def reserve(session, _model):
        with cases._reserve_account(session) as path:

            def check():
                calls.append("checked")
                with sqlite3.connect(initialized["paired_path"]) as db:
                    row = db.execute(f"SELECT payload FROM {guard._TABLE}").fetchone()
                if json.loads(row[0])["state"] == "active":
                    raise ValueError("synthetic training changed after commit")

            yield path, check

    monkeypatch.setattr(evidence, "_reserve", reserve)
    result = register(fixed)
    assert result["status"] == "unknown"
    assert calls and "after commit" in result["detail"]
    assert not live.ledger._read(guard._ACTIVATIONS)
    with pytest.raises(ValueError, match="blocks legacy"):
        legacy_check(fixed)


def test_orphan_claim_after_interruption_cannot_be_released(fixed, monkeypatch):
    original = guard.control._sync

    def stop(ledger, name, check):
        original(ledger, name, check)
        if name == guard._CLAIMS:
            raise OSError("interrupted after claim")

    monkeypatch.setattr(guard.control, "_sync", stop)
    with pytest.raises(OSError, match="interrupted"):
        claim(fixed)
    monkeypatch.setattr(guard.control, "_sync", original)
    with pytest.raises(ValueError, match="without database guard"):
        claim(fixed)
    with pytest.raises(ValueError, match="blocks legacy"):
        legacy_check(fixed)


def test_lost_guard_and_claim_mismatch_block_old_path(fixed):
    live, _, initialized, _ = fixed
    claim(fixed)
    with daily._paired_database(initialized["paired_path"], live.clock) as (db, _, _):
        db.execute(f"DROP TABLE {guard._TABLE}")
        db.commit()
    with pytest.raises(ValueError, match="blocks legacy"):
        legacy_check(fixed)
    with pytest.raises(ValueError, match="without database guard"):
        claim(fixed)


def test_pending_cannot_activate_after_start(fixed):
    _, clock, _, policy = fixed
    claimed = claim(fixed)
    clock[0] = _instant(policy["start_at"]) + timedelta(seconds=1)
    assert not claim(fixed)["activation_available"]
    with pytest.raises(ValueError, match="outside enabled window"):
        activate(fixed)
    assert claim(fixed)["guard"] == claimed["guard"]
    with pytest.raises(ValueError, match="blocks legacy"):
        legacy_check(fixed)


def test_wrong_window_or_funds_never_claims(fixed):
    policy = deepcopy(fixed[3])
    policy["end_date"] = (_instant(policy["start_at"]) + timedelta(days=1)).date().isoformat()
    with pytest.raises(ValueError, match="scope mismatch"):
        claim(fixed, policy)
    assert not fixed[0].ledger._read(guard._CLAIMS)
    legacy_check(fixed)


def test_concurrent_same_identity_claims_once(fixed):
    barrier = Barrier(2, timeout=10)

    def worker():
        barrier.wait()
        try:
            return claim(fixed)
        except Timeout:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: worker(), range(2)))
    assert sum(result is not None and result["created"] for result in results) == 1
    recovered = claim(fixed)
    assert not recovered["created"]
    assert all(result is None or result["guard"] == recovered["guard"] for result in results)
    assert len(fixed[0].ledger._read(guard._CLAIMS)) == 1


def add_legacy_skip(fixed):
    live, _, initialized, policy = fixed
    protocol_id = initialized["protocol"]["protocol_id"]
    identity = {
        "protocol_id": protocol_id,
        "store_sha256": initialized["store"]["identity_sha256"],
        "target_date": policy["end_date"],
        "fund_code": next(iter(policy["funds"])),
        "intent_id": None,
        "prediction_id": None,
        "signal_id": None,
    }
    event = {
        "schema": daily._SCHEMA,
        "decision_id": guard.directories._digest(
            [protocol_id, identity["target_date"], identity["fund_code"]]
        ),
        "event_id": str(uuid4()),
        "identity": identity,
        "kind": "skip",
        "deadline": policy["start_at"],
        "recorded_at": live.clock().isoformat(),
        "decision": {"reason": "fixture", "cycle_id": "fixture", "cycle_sha256": "a" * 64},
    }
    event["event_sha256"] = guard.directories._digest(event)
    live.ledger._append(daily._EVENTS, event)
    return event


def test_existing_legacy_decision_prevents_claim(fixed):
    add_legacy_skip(fixed)
    with pytest.raises(ValueError, match="legacy paired decision"):
        claim(fixed)
    assert not fixed[0].ledger._read(guard._CLAIMS)


def test_legacy_entry_points_reject_claim_and_inconsistent_old_decision(fixed):
    live, _, initialized, policy = fixed
    protocol_id = initialized["protocol"]["protocol_id"]
    path = initialized["paired_path"]
    claim(fixed)
    with pytest.raises(ValueError, match="blocks legacy"):
        daily.freeze_action(
            live, path, protocol_id=protocol_id, intent_id="intent", prediction_id="prediction"
        )
    with pytest.raises(ValueError, match="blocks legacy"):
        daily.freeze_skip(
            live,
            path,
            protocol_id=protocol_id,
            fund_code=next(iter(policy["funds"])),
            target_date=policy["end_date"],
            reason="fixture",
        )
    event = add_legacy_skip(fixed)
    with pytest.raises(ValueError, match="blocks legacy"):
        daily.apply_decision(live, path, decision_id=event["decision_id"])
