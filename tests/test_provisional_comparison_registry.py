"""以临时账本验证暂定比较协议的真实身份、时间与中断恢复。"""

import json
import sqlite3
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from test_provisional_candidate_selection import POLICY
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_policy import policy as policy_template

from fund_research import provisional_comparison_registry as registry
from fund_research import provisional_model_registry as models
from fund_research import provisional_paired_store as paired_store


@pytest.fixture
def prepared(completed_run):
    live, clock, synthetic, run = completed_run
    model = models.publish_provisional_candidate(live, run["run_id"], POLICY)
    method = live.ledger.add_method(
        name="synthetic-nav", hypothesis="fixture", files={"method.md": "fixture"}
    )
    policy = policy_template()
    policy.update(
        nav_method_id=method.method_id,
        candidate_model_id=model["model_id"],
        candidate_model_sha256=model["model_sha256"],
        frozen_at=clock[0].isoformat(),
        start_at=(clock[0] + timedelta(hours=2)).isoformat(),
        end_date=(clock[0] + timedelta(days=30)).date().isoformat(),
        funds={
            code: {
                "initial_budget": str(40000 + index * 20000),
                "rules": fund.rules.model_dump(mode="json"),
            }
            for index, (code, fund) in enumerate(sorted(live.funds.items()))
        },
    )
    return live, clock, synthetic, model, policy


def test_registers_verified_model_and_dynamic_rules_idempotently(prepared):
    live, _, _, model, policy = prepared
    first = registry.register(live, policy)
    assert first["created"] is True
    assert first["timing_status"] == "before_start"
    assert first["identity_authentication"] == "local_registered_records"
    assert first["formal_model_authorization"] is False
    assert first["current_configuration_status"] == "matching"
    assert first["current_model_status"] == "available"
    assert first["current_source_status"] == "matching"
    assert first["allocation"]["fund_order"] == sorted(live.funds)
    assert first["allocation"]["initial_cash"] == "100000"
    assert first["allocation"]["sizing"] == registry._ALLOCATION
    stored = registry.read_protocol(live, first["protocol_id"])
    assert stored["durability_receipt"] == first["durability_receipt"]
    assert stored["protocol"]["candidate_model_id"] == model["model_id"]
    again = registry.register(live, policy)
    assert again["created"] is False
    assert again["event_id"] == first["event_id"]
    assert again["event_sha256"] == first["event_sha256"]
    assert again["durability_receipt"] == first["durability_receipt"]


def test_current_dependencies_are_checked_without_changing_history(prepared):
    live, _, _, model, policy = prepared
    first = registry.register(live, policy)
    live.funds.pop(next(iter(live.funds)))
    (live.root / "provisional-trade-models" / f"{model['model_sha256']}.bin").unlink()
    current = registry.read_protocol(live, first["protocol_id"])
    assert current["current_configuration_status"] == "changed"
    assert current["current_model_status"] == "unavailable"
    assert current["event_id"] == first["event_id"]
    assert current["durability_receipt"] == first["durability_receipt"]


@pytest.mark.parametrize("changed", ["loaded", "disk"])
def test_source_status_requires_loaded_disk_and_registered_versions_to_match(
    prepared, tmp_path, monkeypatch, changed
):
    live, _, _, _, policy = prepared
    first = registry.register(live, policy)
    if changed == "loaded":
        monkeypatch.setattr(registry, "_LOADED_SOURCE_HASH", "f" * 64)
    else:
        source = Path(registry.comparison.__file__)
        replacement = tmp_path / "comparison.py"
        replacement.write_bytes(source.read_bytes() + b"\n# changed source\n")
        monkeypatch.setattr(registry.comparison, "__file__", str(replacement))
    current = registry.read_protocol(live, first["protocol_id"])
    assert current["current_source_status"] == "changed"
    assert current["event_id"] == first["event_id"]
    assert current["durability_receipt"] == first["durability_receipt"]


def test_real_event_identity_initializes_isolated_paired_store(prepared, tmp_path):
    live, _, _, _, policy = prepared
    event = registry.register(live, policy)
    store = paired_store.initialize(
        tmp_path / "paired.sqlite3",
        protocol=event["protocol"],
        protocol_event_id=event["event_id"],
        protocol_event_sha256=event["event_sha256"],
        clock=live.clock,
    )
    assert store["timing_status"] == "before_start"
    assert store["identity"]["protocol_event_id"] == event["event_id"]
    assert store["identity"]["protocol_event_sha256"] == event["event_sha256"]
    assert {state["initial_cash"] for state in store["accounts"].values()} == {"100000"}
    assert "sentiment" not in store["accounts"]


def test_old_caller_declared_store_is_not_reauthenticated(prepared, tmp_path):
    live, _, _, _, policy = prepared
    path = tmp_path / "old.sqlite3"
    original = paired_store.initialize(
        path,
        protocol=policy,
        protocol_event_id="legacy",
        protocol_event_sha256="a" * 64,
        clock=live.clock,
    )
    before = path.read_bytes()
    registry.register(live, policy)
    assert path.read_bytes() == before
    assert (
        paired_store.inspect(path, clock=live.clock)["identity_authentication"] == "caller_declared"
    )
    assert original["identity"]["protocol_event_id"] == "legacy"


@pytest.mark.parametrize("field", ["future_frozen", "outside_window", "funds", "rules", "model"])
def test_invalid_inputs_leave_registry_unchanged(prepared, field):
    live, clock, _, _, policy = prepared
    changed = deepcopy(policy)
    if field == "future_frozen":
        changed["frozen_at"] = (clock[0] + timedelta(minutes=1)).isoformat()
    elif field == "outside_window":
        clock[0] += timedelta(hours=3)
    elif field == "funds":
        changed["funds"].pop(next(iter(changed["funds"])))
    elif field == "rules":
        next(iter(changed["funds"].values()))["rules"]["purchase_fee_rate"] = "0.01"
    else:
        changed["candidate_model_sha256"] = "a" * 64
    with pytest.raises(ValueError):
        registry.register(live, changed)
    assert live.ledger._read(registry._EVENTS) == []
    assert live.ledger._read(registry._RECEIPTS) == []


def test_missing_receipt_recovers_with_actual_observation(prepared, monkeypatch):
    live, clock, _, _, policy = prepared
    append = live.ledger._append

    def interrupted(name, item):
        result = append(name, item)
        if name == registry._EVENTS:
            monkeypatch.setattr(live.ledger, "_append", append)
            raise OSError("synthetic interruption")
        return result

    monkeypatch.setattr(live.ledger, "_append", interrupted)
    with pytest.raises(OSError, match="synthetic interruption"):
        registry.register(live, policy)
    event = live.ledger._read(registry._EVENTS)[0]
    assert registry.read_protocol(live, event["protocol_id"])["timing_status"] == "unknown"
    clock[0] += timedelta(minutes=1)
    recovered = registry.register(live, policy)
    assert recovered["created"] is False
    assert recovered["event_id"] == event["event_id"]
    assert recovered["timing_status"] == "before_start"
    assert recovered["durability_receipt"]["observed_at"] == clock[0].isoformat()


def test_recovery_after_start_records_late_not_backdated(prepared, monkeypatch):
    live, clock, _, _, policy = prepared
    append = live.ledger._append

    def interrupted(name, item):
        result = append(name, item)
        if name == registry._EVENTS:
            monkeypatch.setattr(live.ledger, "_append", append)
            raise OSError("synthetic interruption")
        return result

    monkeypatch.setattr(live.ledger, "_append", interrupted)
    with pytest.raises(OSError, match="synthetic interruption"):
        registry.register(live, policy)
    clock[0] += timedelta(hours=3)
    recovered = registry.register(live, policy)
    assert recovered["created"] is False
    assert recovered["timing_status"] == "after_start"
    assert recovered["durability_receipt"]["observed_at"] == clock[0].isoformat()


def test_crossing_window_after_event_sync_is_late(prepared, monkeypatch):
    live, clock, _, _, policy = prepared
    sync = registry._sync

    def cross(ledger, name, check):
        result = sync(ledger, name, check)
        if name == registry._EVENTS:
            clock[0] += timedelta(hours=3)
        return result

    monkeypatch.setattr(registry, "_sync", cross)
    result = registry.register(live, policy)
    assert result["created"] is True
    assert result["timing_status"] == "after_start"


def test_account_write_lock_covers_receipt(prepared, monkeypatch):
    live, _, _, _, policy = prepared
    append = live.ledger._append
    checked = []

    def check_lock(name, item):
        if name == registry._RECEIPTS:
            with sqlite3.connect(live.paper.path, isolation_level=None, timeout=0) as db:
                with pytest.raises(sqlite3.OperationalError, match="locked"):
                    db.execute("BEGIN IMMEDIATE")
            checked.append(True)
        return append(name, item)

    monkeypatch.setattr(live.ledger, "_append", check_lock)
    assert registry.register(live, policy)["timing_status"] == "before_start"
    assert checked == [True]
    with sqlite3.connect(live.paper.path, isolation_level=None, timeout=0) as db:
        db.execute("BEGIN IMMEDIATE")
        db.rollback()


def test_rehashed_event_tamper_is_rejected(prepared):
    live, _, _, _, policy = prepared
    result = registry.register(live, policy)
    path = live.ledger.root / f"{registry._EVENTS}.jsonl"
    event = json.loads(path.read_text())
    event["identity"]["allocation"]["initial_cash"] = "1"
    event["protocol_id"] = registry._digest(event["identity"])
    event["event_sha256"] = registry._digest(
        {key: value for key, value in event.items() if key != "event_sha256"}
    )
    path.write_text(json.dumps(event) + "\n")
    with pytest.raises(ValueError, match="comparison registry"):
        registry.read_protocol(live, result["protocol_id"])


def test_rehashed_model_receipt_identity_change_is_rejected(prepared):
    live, _, _, _, policy = prepared
    result = registry.register(live, policy)
    path = live.ledger.root / f"{models._RECEIPTS}.jsonl"
    receipts = [json.loads(line) for line in path.read_text().splitlines()]
    receipt = receipts[0]
    receipt["receipt_id"] = uuid4().hex
    receipt["receipt_sha256"] = registry._digest(
        {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    )
    path.write_text("".join(json.dumps(item) + "\n" for item in receipts))
    with pytest.raises(ValueError, match="model event or receipt changed"):
        registry.read_protocol(live, result["protocol_id"])
