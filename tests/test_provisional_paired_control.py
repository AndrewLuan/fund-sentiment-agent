"""用合成模型与临时账户验证配对控制层的登记、绑定及恢复。"""

import json
import sqlite3
from datetime import timedelta
from pathlib import Path

import pytest
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared

from fund_research import provisional_comparison_registry as registry
from fund_research import provisional_paired_control as control
from fund_research import provisional_paired_store as store
from fund_research import provisional_trade_cases as cases


@pytest.fixture
def ticking_prepared(prepared):
    live, clock, _, _, _ = prepared

    def tick():
        clock[0] += timedelta(microseconds=1)
        return clock[0]

    live.clock = live.ledger.clock = live.paper.clock = tick
    return prepared


def test_control_registers_real_protocol_and_reuses_bound_store(ticking_prepared):
    live, clock, _, _, policy = ticking_prepared
    first = control.initialize_comparison(live, policy)
    assert first["status"] == "ready"
    assert first["identity_authentication"] == "local_controlled_records"
    assert first["independent_time_authentication"] == "unknown"
    assert first["formal_model_authorization"] is False
    assert first["store"]["identity"]["protocol_event_id"] == first["protocol"]["event_id"]
    assert first["store"]["identity"]["protocol_event_sha256"] == first["protocol"]["event_sha256"]
    assert first["store"]["started_at"] > first["protocol"]["durability_receipt"]["observed_at"]
    assert {account["policy"]["arm"] for account in first["store"]["accounts"].values()} == {
        "baseline",
        "candidate",
    }
    clock[0] += timedelta(minutes=1)
    second = control.initialize_comparison(live, policy)
    assert second["paired_path"] == first["paired_path"]
    assert second["plan"] == first["plan"]
    assert second["binding"] == first["binding"]
    assert second["store"]["initialization_id"] == first["store"]["initialization_id"]


def test_caller_declared_store_is_not_reauthenticated(ticking_prepared):
    live, _, _, _, policy = ticking_prepared
    registered = registry.register(live, policy)
    folder = live.root / "provisional-paired"
    folder.mkdir()
    path = folder / f"{registered['protocol_id']}.sqlite3"
    prior = store.initialize(
        path,
        protocol=registered["protocol"],
        protocol_event_id=registered["event_id"],
        protocol_event_sha256=registered["event_sha256"],
        clock=live.clock,
    )
    with pytest.raises(ValueError, match="caller-declared"):
        control.initialize_comparison(live, policy)
    assert store.inspect(path, clock=live.clock)["initialization_id"] == prior["initialization_id"]
    assert not (live.ledger.root / f"{control._PLANS}.jsonl").exists()


def test_interrupted_store_creation_recovers_at_real_time(ticking_prepared, monkeypatch):
    live, clock, _, _, policy = ticking_prepared
    original = store._sync_file_and_directory
    calls = []

    def fail_first(path):
        calls.append(path)
        if len(calls) == 1:
            raise OSError("synthetic sync interruption")
        return original(path)

    monkeypatch.setattr(store, "_sync_file_and_directory", fail_first)
    with pytest.raises(OSError, match="synthetic sync"):
        control.initialize_comparison(live, policy)
    clock[0] += timedelta(hours=3)
    recovery_started = clock[0]
    recovered = control.initialize_comparison(live, policy)
    assert recovered["status"] == "after_start"
    assert recovered["store"]["timing_status"] == "after_start"
    assert recovered["store"]["observation"]["observed_at"] > recovery_started.isoformat()
    assert control.initialize_comparison(live, policy)["binding"] == recovered["binding"]


def test_interrupted_binding_does_not_accept_intervening_account_changes(
    ticking_prepared, monkeypatch
):
    live, _, _, _, policy = ticking_prepared
    original = control._registered

    def fail_before_binding(*_args):
        raise ValueError("synthetic stop before binding")

    monkeypatch.setattr(control, "_registered", fail_before_binding)
    with pytest.raises(ValueError, match="synthetic stop"):
        control.initialize_comparison(live, policy)
    monkeypatch.setattr(control, "_registered", original)
    path = next((live.root / "provisional-paired").glob("*.sqlite3"))
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO paired_valuation_batches VALUES (?, ?)", ("fixture", "{}"))
    with pytest.raises(ValueError, match="changed before control binding"):
        control.initialize_comparison(live, policy)
    assert not (live.ledger.root / f"{control._BINDINGS}.jsonl").exists()


def test_directory_symlink_is_rejected(ticking_prepared, tmp_path):
    live, _, _, _, policy = ticking_prepared
    other = tmp_path / "other"
    other.mkdir()
    (live.root / "provisional-paired").symlink_to(other, target_is_directory=True)
    with pytest.raises(ValueError, match="cannot be a symlink"):
        control.initialize_comparison(live, policy)
    assert not list(other.iterdir())


def test_equal_clock_does_not_create_store_until_protocol_observation_has_passed(prepared):
    live, clock, _, _, policy = prepared
    with pytest.raises(ValueError, match="has not passed protocol observation"):
        control.initialize_comparison(live, policy)
    assert not list((live.root / "provisional-paired").glob("*.sqlite3"))
    clock[0] += timedelta(microseconds=1)
    result = control.initialize_comparison(live, policy)
    assert result["status"] == "ready"
    assert result["store"]["started_at"] > result["protocol"]["durability_receipt"]["observed_at"]
    assert result["store"]["started_at"] > result["plan_observation"]["observed_at"]


def test_equal_control_observation_does_not_create_store(prepared):
    live, clock, _, _, policy = prepared
    registry.register(live, policy)
    clock[0] += timedelta(microseconds=1)
    with pytest.raises(ValueError, match="has not passed protocol observation"):
        control.initialize_comparison(live, policy)
    assert not list((live.root / "provisional-paired").glob("*.sqlite3"))
    clock[0] += timedelta(microseconds=1)
    result = control.initialize_comparison(live, policy)
    assert result["store"]["started_at"] > result["plan_observation"]["observed_at"]


def test_control_binding_can_be_verified_under_existing_account_transactions(ticking_prepared):
    live, _, _, _, policy = ticking_prepared
    result = control.initialize_comparison(live, policy)
    path = Path(result["paired_path"])
    with live.lock, live.ledger.lock, cases._reserve_account(live) as reserved:
        with sqlite3.connect(path, isolation_level=None) as db:
            db.execute("BEGIN IMMEDIATE")
            checked = control.verify_controlled_binding(
                live, path, result["protocol"]["protocol_id"], reserved_account=reserved, db=db
            )
            assert checked["status"] == "ready"
            assert checked["binding"] == result["binding"]
            db.rollback()


def test_model_unavailable_keeps_existing_binding_ready(ticking_prepared, monkeypatch):
    live, _, _, _, policy = ticking_prepared
    result = control.initialize_comparison(live, policy)
    original = registry._with_current_status

    def unavailable(*args, **kwargs):
        return {**original(*args, **kwargs), "current_model_status": "training_case_changed"}

    monkeypatch.setattr(registry, "_with_current_status", unavailable)
    path = Path(result["paired_path"])
    with live.lock, live.ledger.lock, cases._reserve_account(live) as reserved:
        with sqlite3.connect(path, isolation_level=None) as db:
            db.execute("BEGIN IMMEDIATE")
            checked = control.verify_controlled_binding(
                live, path, result["protocol"]["protocol_id"], reserved_account=reserved, db=db
            )
            assert checked["status"] == "ready"
            assert checked["current_model_status"] == "training_case_changed"
            db.rollback()


def test_equal_control_observation_and_store_start_is_unknown(ticking_prepared):
    live, _, _, _, policy = ticking_prepared
    result = control.initialize_comparison(live, policy)
    observation_file = live.ledger.root / f"{control._OBSERVATIONS}.jsonl"
    binding_file = live.ledger.root / f"{control._BINDINGS}.jsonl"
    observation = json.loads(observation_file.read_text())
    binding = json.loads(binding_file.read_text())
    observation["observed_at"] = result["store"]["started_at"]
    observation["sha256"] = control._digest({k: v for k, v in observation.items() if k != "sha256"})
    binding["observation_sha256"] = observation["sha256"]
    binding["sha256"] = control._digest({k: v for k, v in binding.items() if k != "sha256"})
    observation_file.write_text(json.dumps(observation) + "\n")
    binding_file.write_text(json.dumps(binding) + "\n")
    path = Path(result["paired_path"])
    with live.lock, live.ledger.lock, cases._reserve_account(live) as reserved:
        with sqlite3.connect(path, isolation_level=None) as db:
            db.execute("BEGIN IMMEDIATE")
            checked = control.verify_controlled_binding(
                live, path, result["protocol"]["protocol_id"], reserved_account=reserved, db=db
            )
            assert checked["status"] == "unavailable"
            assert checked["timing_status"] == "unknown"
            db.rollback()


def test_replacing_bound_store_with_copy_is_not_reauthenticated(ticking_prepared, tmp_path):
    live, _, _, _, policy = ticking_prepared
    result = control.initialize_comparison(live, policy)
    path = Path(result["paired_path"])
    replacement = tmp_path / "replacement.sqlite3"
    replacement.write_bytes(path.read_bytes())
    replacement.replace(path)
    with pytest.raises(ValueError, match="binding does not match store"):
        control.initialize_comparison(live, policy)


def test_control_binding_requires_caller_held_transaction(ticking_prepared):
    live, _, _, _, policy = ticking_prepared
    result = control.initialize_comparison(live, policy)
    path = Path(result["paired_path"])
    with sqlite3.connect(path) as db:
        with pytest.raises(ValueError, match="active paired write transaction"):
            control.verify_controlled_binding(
                live,
                path,
                result["protocol"]["protocol_id"],
                reserved_account=live.paper.path,
                db=db,
            )
