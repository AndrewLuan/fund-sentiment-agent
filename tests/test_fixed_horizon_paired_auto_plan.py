"""自动固定载体前置占用与真实时钟恢复的离线测试。"""

import json
import socket
from datetime import timedelta
from pathlib import Path

import pytest
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_paired_control import ticking_prepared as ticking_prepared

from fund_research import fixed_horizon_paired_auto_plan as automatic
from fund_research import fixed_horizon_paired_guard as guard
from fund_research import provisional_comparison_registry as registry
from fund_research.paper import _instant


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic test attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


@pytest.fixture
def setup_plan(ticking_prepared, monkeypatch):
    live, clock, _, _, carrier = ticking_prepared
    carrier = {**carrier, "policy_name": "auto-comparison-fixed-test"}
    template = {
        "policy_name": "auto-fixed-test",
        "shadow_plan_id": "a" * 64,
        "evaluation_plan_id": "b" * 64,
        "model_id": "c" * 64,
        "model_sha256": "d" * 64,
        "nav_method_id": carrier["nav_method_id"],
        "start_at": (_instant(carrier["start_at"]) + timedelta(seconds=1)).isoformat(),
        "end_date": carrier["end_date"],
        "observation_cutoff": "20:30:00",
        "funds": carrier["funds"],
        "holding_sessions": 3,
        "buy_threshold": carrier["buy_threshold"],
        "sell_threshold": carrier["sell_threshold"],
        "min_fixed_horizon_probability": 0.6,
        "unavailable_buy_fallback": "hold",
    }
    identity = {"schema": "synthetic-executor"}
    monkeypatch.setattr(guard, "executor_identity", lambda: identity)
    monkeypatch.setattr(automatic.evidence, "_fixed_binding", lambda *_: {"fixture": True})
    monkeypatch.setattr(automatic.evidence, "_model_event", lambda *_: {"fixture": True})
    from contextlib import contextmanager

    from fund_research import provisional_trade_cases as cases

    @contextmanager
    def reserve_account(session, _model):
        with cases._reserve_account(session) as path:
            yield path, lambda: None

    monkeypatch.setattr(automatic.evidence, "_reserve", reserve_account)
    monkeypatch.setattr(
        automatic.evidence.model_load,
        "inspect_counterfactual_model",
        lambda *_: {"status": "available"},
    )
    original_read = automatic.evidence.trusted_model_bytes.read_bytes

    def read_bytes(root, digest):
        return (
            b"synthetic"
            if Path(root).name == "shadow-counterfactual-models"
            else original_read(root, digest)
        )

    monkeypatch.setattr(automatic.evidence.trusted_model_bytes, "read_bytes", read_bytes)

    def reserve(value=None):
        return automatic.reserve_plan(
            live,
            carrier_policy=carrier,
            fixed_policy_template=template if value is None else value,
            executor_identity=identity,
        )

    return live, clock, carrier, template, reserve


def test_reserves_before_registration_and_blocks_legacy(setup_plan):
    live, _, carrier, _, reserve = setup_plan
    before = set(Path(live.root).rglob("*.sqlite3"))
    created = reserve()
    assert created["status"] == "ready" and created["created"]
    assert "frozen_at" not in created["event"]["identity"]["fixed_policy_template"]
    assert set(Path(live.root).rglob("*.sqlite3")) == before
    event = registry.register(live, carrier)
    assert automatic.blocks_legacy(live, event["protocol_id"], live.clock())
    again = reserve()
    assert again["status"] == "ready" and not again["created"]
    assert again["plan_id"] == created["plan_id"]


def test_v1_preplan_without_new_post_sync_record_remains_readable(setup_plan):
    live, _, _, _, reserve = setup_plan
    created = reserve()
    events = live.ledger._read(automatic._EVENTS)
    # 模拟旧版按原格式保存的观察链；各次摘要均覆盖实际字段。
    previous = None
    for name, parent in (
        (automatic._OBSERVATIONS, None),
        (automatic._COMPLETIONS, "observation_sha256"),
        (automatic._SYNCS, "completion_sha256"),
        (automatic._SYNCS + "_confirmations", "sync_sha256"),
    ):
        row = live.ledger._read(name)[0]
        row.pop("completion_observation_required", None)
        if parent:
            row[parent] = previous
        row["sha256"] = automatic.directories._digest(
            {k: v for k, v in row.items() if k != "sha256"}
        )
        previous = row["sha256"]
        (live.ledger.root / f"{name}.jsonl").write_text(json.dumps(row) + "\n")
    path = live.ledger.root / f"{automatic._SYNCS}_confirmation_sync_observations.jsonl"
    path.unlink()
    recovered = automatic.read_plans(live)
    assert recovered[0]["plan_id"] == created["plan_id"]
    assert recovered[0]["observation"] is not None
    assert "post_sync_observation" not in recovered[0]["observation"]["sync_observation"]
    assert live.ledger._read(automatic._EVENTS) == events
    assert not path.exists()


@pytest.mark.parametrize("failure", ["write_then_raise", "sync_failure", "cross_start"])
def test_new_final_observation_failure_is_not_ready(setup_plan, monkeypatch, failure):
    live, clock, _, template, reserve = setup_plan
    name = automatic._SYNCS + "_confirmation_sync_observations"
    append = live.ledger._append
    sync = automatic.evidence.control._sync

    def interrupted_append(record_name, value):
        result = append(record_name, value)
        if record_name == name and failure == "write_then_raise":
            raise OSError("observation write interrupted")
        return result

    def interrupted_sync(ledger, record_name, check):
        if record_name == name and failure == "sync_failure":
            raise OSError("observation sync interrupted")
        result = sync(ledger, record_name, check)
        if record_name == name and failure == "cross_start":
            clock[0] = _instant(template["start_at"])
        return result

    monkeypatch.setattr(live.ledger, "_append", interrupted_append)
    monkeypatch.setattr(automatic.evidence.control, "_sync", interrupted_sync)
    with pytest.raises((OSError, ValueError)):
        reserve()
    assert automatic.read_plans(live)[0]["status"] == "unknown"


def test_incomplete_event_blocks_and_recovers_real_observation(setup_plan, monkeypatch):
    live, _, carrier, _, reserve = setup_plan
    sync = automatic.evidence.control._sync

    def fail(ledger, name, check):
        if name == automatic._OBSERVATIONS:
            raise OSError("synthetic observation interruption")
        return sync(ledger, name, check)

    monkeypatch.setattr(automatic.evidence.control, "_sync", fail)
    with pytest.raises(OSError, match="interruption"):
        reserve()
    event = registry.register(live, carrier)
    assert automatic.blocks_legacy(live, event["protocol_id"], live.clock())
    assert automatic.read_plans(live)[0]["status"] == "unknown"
    monkeypatch.setattr(automatic.evidence.control, "_sync", sync)
    recovered = reserve()
    assert recovered["status"] == "ready" and not recovered["created"]
    assert len(live.ledger._read(automatic._EVENTS)) == 1
    assert len(live.ledger._read(automatic._OBSERVATIONS)) == 2


def test_late_incomplete_plan_stays_waiting_and_blocks(setup_plan, monkeypatch):
    live, clock, carrier, template, reserve = setup_plan
    sync = automatic.evidence.control._sync

    def fail(ledger, name, check):
        if name == automatic._OBSERVATIONS:
            raise OSError("interrupted")
        return sync(ledger, name, check)

    monkeypatch.setattr(automatic.evidence.control, "_sync", fail)
    with pytest.raises(OSError):
        reserve()
    registered = registry.register(live, carrier)
    monkeypatch.setattr(automatic.evidence.control, "_sync", sync)
    clock[0] = _instant(template["start_at"]) + timedelta(seconds=1)
    assert reserve()["status"] == "waiting"
    assert automatic.blocks_legacy(live, registered["protocol_id"], live.clock())
    assert automatic.read_plans(live)[0]["status"] == "unknown"


def test_preexisting_carrier_and_changed_overlapping_template_are_blocked(setup_plan):
    live, _, carrier, template, reserve = setup_plan
    first = reserve()
    changed = {**template, "policy_name": "another-fixed-policy"}
    assert reserve(changed)["reason"] == "overlapping_fixed_plan"
    event = registry.register(live, carrier)
    assert automatic.blocks_legacy(live, event["protocol_id"], live.clock())
    assert first["status"] == "ready"


def test_finalize_uses_actual_v2_terms_observation(setup_plan):
    from fund_research import provisional_auto_liquidation_plan as liquidation_plan
    from fund_research import provisional_paired_control as control
    from fund_research import provisional_paired_lot_liquidation as lot

    live, _, carrier, _, reserve = setup_plan
    plan = reserve()
    registered = registry.register(live, carrier)
    handoff = liquidation_plan.create_plan(live, registered, version="v2")
    assert handoff["receipt"] is not None
    initialized = control.initialize_comparison(live, carrier)
    terms = lot.register_lot_terms(live, registered["protocol_id"])
    result = automatic.finalize_plan(
        live, plan_id=plan["plan_id"], paired_path=initialized["paired_path"]
    )
    assert result["status"] == "ready" and result["created"]
    frozen = result["event"]["identity"]["fixed_policy"]["frozen_at"]
    assert (
        _instant(terms["receipt"]["observed_at"])
        < _instant(frozen)
        <= _instant(result["event"]["recorded_at"])
    )
    assert (
        result["event"]["identity"]["liquidation"]["receipt_sha256"] == terms["receipt"]["sha256"]
    )
    again = automatic.finalize_plan(
        live, plan_id=plan["plan_id"], paired_path=initialized["paired_path"]
    )
    assert again["status"] == "ready" and not again["created"]
    assert again["finalization"]["identity"]["fixed_policy"]["frozen_at"] == frozen


def test_final_sync_failure_stays_unknown_until_new_observation(setup_plan, monkeypatch):
    live, _, _, _, reserve = setup_plan
    sync = automatic.evidence.control._sync

    def fail(ledger, name, check):
        if name == automatic._SYNCS:
            raise OSError("synthetic final sync failure")
        return sync(ledger, name, check)

    monkeypatch.setattr(automatic.evidence.control, "_sync", fail)
    with pytest.raises(OSError, match="final sync failure"):
        reserve()
    assert automatic.read_plans(live)[0]["status"] == "unknown"
    monkeypatch.setattr(automatic.evidence.control, "_sync", sync)
    result = reserve()
    assert result["status"] == "ready" and not result["created"]
    assert len(live.ledger._read(automatic._EVENTS)) == 1
    assert len(live.ledger._read(automatic._SYNCS)) == 2


def test_finalize_without_v2_terms_leaves_no_final_event(setup_plan):
    from fund_research import provisional_auto_liquidation_plan as liquidation_plan
    from fund_research import provisional_paired_control as control

    live, _, carrier, _, reserve = setup_plan
    plan = reserve()
    registered = registry.register(live, carrier)
    liquidation_plan.create_plan(live, registered, version="v2")
    initialized = control.initialize_comparison(live, carrier)
    with pytest.raises(ValueError, match="v2 liquidation terms unavailable"):
        automatic.finalize_plan(
            live, plan_id=plan["plan_id"], paired_path=initialized["paired_path"]
        )
    assert not live.ledger._read(automatic._FINAL_EVENTS)


def test_corrupt_plan_ledger_fails_closed(setup_plan):
    import json

    live, _, carrier, _, reserve = setup_plan
    reserve()
    registered = registry.register(live, carrier)
    path = live.ledger.root / f"{automatic._EVENTS}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["identity"]["liquidation_version"] = "v1"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    with pytest.raises(ValueError):
        automatic.blocks_legacy(live, registered["protocol_id"], live.clock())


def test_sync_and_uncertainty_marker_both_fail_stays_unknown(setup_plan, monkeypatch):
    live, _, _, _, reserve = setup_plan
    sync = automatic.evidence.control._sync
    append = live.ledger._append

    def fail_sync(ledger, name, check):
        if name == automatic._SYNCS:
            raise OSError("synthetic sync failure")
        return sync(ledger, name, check)

    def fail_marker(name, value):
        if name == automatic._SYNCS + "_uncertainties":
            raise OSError("synthetic uncertainty marker failure")
        return append(name, value)

    monkeypatch.setattr(automatic.evidence.control, "_sync", fail_sync)
    monkeypatch.setattr(live.ledger, "_append", fail_marker)
    with pytest.raises(OSError, match="uncertainty marker failure"):
        reserve()
    assert automatic.read_plans(live)[0]["status"] == "unknown"
    assert len(live.ledger._read(automatic._SYNCS)) == 1
    assert not live.ledger._read(automatic._SYNCS + "_confirmations")


def test_finalization_interruption_recovers_original_frozen_at(setup_plan, monkeypatch):
    from fund_research import provisional_auto_liquidation_plan as liquidation_plan
    from fund_research import provisional_paired_control as control
    from fund_research import provisional_paired_lot_liquidation as lot

    live, _, carrier, _, reserve = setup_plan
    plan = reserve()
    registered = registry.register(live, carrier)
    liquidation_plan.create_plan(live, registered, version="v2")
    initialized = control.initialize_comparison(live, carrier)
    lot.register_lot_terms(live, registered["protocol_id"])
    sync = automatic.evidence.control._sync

    def fail(ledger, name, check):
        if name == automatic._FINAL_OBSERVATIONS:
            raise OSError("synthetic final observation failure")
        return sync(ledger, name, check)

    monkeypatch.setattr(automatic.evidence.control, "_sync", fail)
    with pytest.raises(OSError, match="final observation failure"):
        automatic.finalize_plan(
            live, plan_id=plan["plan_id"], paired_path=initialized["paired_path"]
        )
    frozen = automatic.read_plans(live)[0]["finalization"]["identity"]["fixed_policy"]["frozen_at"]
    assert automatic.read_plans(live)[0]["status"] == "unknown"
    assert reserve()["status"] == "unknown"
    monkeypatch.setattr(automatic.evidence.control, "_sync", sync)
    recovered = automatic.finalize_plan(
        live, plan_id=plan["plan_id"], paired_path=initialized["paired_path"]
    )
    assert recovered["status"] == "ready" and not recovered["created"]
    assert recovered["event"]["identity"]["fixed_policy"]["frozen_at"] == frozen
    assert len(live.ledger._read(automatic._FINAL_EVENTS)) == 1


def test_existing_overlapping_carrier_prevents_new_plan(setup_plan):
    live, _, carrier, _, reserve = setup_plan
    registry.register(live, carrier)
    result = reserve()
    assert result["status"] == "waiting" and result["reason"] == "overlapping_carrier"
    assert not live.ledger._read(automatic._EVENTS)


@pytest.mark.parametrize(
    "failure", ["append_after_write", "sync_failure", "cross_start", "double_failure"]
)
def test_preplan_confirmation_interruption_never_becomes_ready(setup_plan, monkeypatch, failure):
    live, clock, _, template, reserve = setup_plan
    original_append = live.ledger._append
    original_sync = automatic.evidence.control._sync
    confirmation_name = automatic._SYNCS + "_confirmations"
    marker_name = automatic._SYNCS + "_uncertainties"

    def append(name, value):
        if name == marker_name and failure == "double_failure":
            raise OSError("uncertainty write failed")
        result = original_append(name, value)
        if name == confirmation_name and failure == "append_after_write":
            raise OSError("confirmation write interrupted")
        return result

    def sync(ledger, name, check):
        if name == confirmation_name and failure in {"sync_failure", "double_failure"}:
            raise OSError("confirmation sync interrupted")
        result = original_sync(ledger, name, check)
        if name == confirmation_name and failure == "cross_start":
            clock[0] = _instant(template["start_at"])
        return result

    monkeypatch.setattr(live.ledger, "_append", append)
    monkeypatch.setattr(automatic.evidence.control, "_sync", sync)
    with pytest.raises((OSError, ValueError)):
        reserve()
    assert automatic.read_plans(live)[0]["status"] == "unknown"
    assert not live.ledger._read(automatic._SYNCS + "_confirmation_sync_observations")
    monkeypatch.setattr(live.ledger, "_append", original_append)
    monkeypatch.setattr(automatic.evidence.control, "_sync", original_sync)
    recovered = reserve()
    assert recovered["status"] == ("waiting" if failure == "cross_start" else "ready")
