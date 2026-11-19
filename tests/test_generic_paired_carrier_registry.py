"""通用 v2 配对载体的禁网合成登记测试。"""

import socket
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_paired_control import ticking_prepared as ticking_prepared

from fund_research import fixed_horizon_paired_auto_plan as auto
from fund_research import generic_paired_carrier_policy as policy_module
from fund_research import generic_paired_carrier_registry as registry
from fund_research import paired_portfolio_protocol as directories
from fund_research.paper import _instant


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic carrier test attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


@pytest.fixture
def setup_carrier(ticking_prepared, monkeypatch):
    live, clock, _, model, old = ticking_prepared
    policy = {
        "fixed_template_sha256": "a" * 64,
        "nav_method_id": old["nav_method_id"],
        "frozen_at": old["frozen_at"],
        "start_at": old["start_at"],
        "end_date": old["end_date"],
        "funds": old["funds"],
        "buy_threshold": old["buy_threshold"],
        "sell_threshold": old["sell_threshold"],
        "evaluation": old["evaluation"],
    }
    canonical = policy_module.GenericPairedCarrierPolicy.model_validate(policy).model_dump(
        mode="json"
    )
    identity = {
        "carrier_policy": canonical,
        "carrier_policy_sha256": directories._digest(canonical),
        "fixed_policy_template_sha256": canonical["fixed_template_sha256"],
        "liquidation_version": "v2",
    }
    event = {
        "schema": "synthetic-preplan",
        "event_id": str(uuid4()),
        "identity": identity,
        "record_id": directories._digest(identity),
        "recorded_at": live.clock().isoformat(),
    }
    event["sha256"] = directories._digest(event)
    attempt = str(uuid4())
    obs = {
        "event_id": event["event_id"],
        "attempt_id": attempt,
        "event_sha256": event["sha256"],
        "observed_at": live.clock().isoformat(),
    }
    obs["sha256"] = directories._digest(obs)
    completion = {
        "event_id": event["event_id"],
        "attempt_id": attempt,
        "observation_sha256": obs["sha256"],
        "observed_at": live.clock().isoformat(),
    }
    completion["sha256"] = directories._digest(completion)
    synced = {
        "event_id": event["event_id"],
        "attempt_id": attempt,
        "completion_sha256": completion["sha256"],
        "observed_at": live.clock().isoformat(),
    }
    synced["sha256"] = directories._digest(synced)
    confirmation = {
        "event_id": event["event_id"],
        "attempt_id": attempt,
        "sync_sha256": synced["sha256"],
        "observed_at": live.clock().isoformat(),
    }
    confirmation["sha256"] = directories._digest(confirmation)
    post_sync = {
        "event_id": event["event_id"],
        "attempt_id": attempt,
        "confirmation_sha256": confirmation["sha256"],
        "observed_at": live.clock().isoformat(),
    }
    post_sync["sha256"] = directories._digest(post_sync)
    for name, row in (
        (auto._EVENTS, event),
        (auto._OBSERVATIONS, obs),
        (auto._COMPLETIONS, completion),
        (auto._SYNCS, synced),
        (auto._SYNCS + "_confirmations", confirmation),
        (auto._SYNCS + "_confirmation_sync_observations", post_sync),
    ):
        live.ledger._append(name, row)
    item = {
        "plan_id": event["record_id"],
        "event": event,
        "observation": {
            "observation": obs,
            "completion": completion,
            "sync_observation": {
                **synced,
                "confirmation": confirmation,
                "post_sync_observation": post_sync,
            },
        },
    }
    monkeypatch.setattr(auto, "read_plans", lambda *_a, **_k: [item])
    return live, clock, policy, event["record_id"], model, item


def test_missing_preplan_waits_without_writes(ticking_prepared):
    live, _, _, _, old = ticking_prepared
    policy = {
        "fixed_template_sha256": "a" * 64,
        "nav_method_id": old["nav_method_id"],
        "frozen_at": old["frozen_at"],
        "start_at": old["start_at"],
        "end_date": old["end_date"],
        "funds": old["funds"],
        "buy_threshold": old["buy_threshold"],
        "sell_threshold": old["sell_threshold"],
        "evaluation": old["evaluation"],
    }
    result = registry.register_carrier(live, policy, preplan_id="b" * 64)
    assert result["status"] == "waiting"
    assert not live.ledger._read(registry._EVENTS)


def test_register_and_retry_without_legacy_model(setup_carrier):
    live, _, policy, preplan_id, model, _ = setup_carrier
    (live.root / "provisional-trade-models" / f"{model['model_sha256']}.bin").unlink()
    before = set(Path(live.root).rglob("*.sqlite3"))
    first = registry.register_carrier(live, policy, preplan_id=preplan_id)
    assert first["status"] == "ready" and first["created"]
    assert first["current_model_status"] == "not_applicable"
    assert first["preplan_authentication"] == "local_ledger_records"
    assert "candidate_model_id" not in first["protocol"]
    second = registry.register_carrier(live, policy, preplan_id=preplan_id)
    assert second["status"] == "ready" and not second["created"]
    assert second["protocol_id"] == first["protocol_id"]
    assert set(Path(live.root).rglob("*.sqlite3")) == before
    assert registry.read_carrier(live, first["protocol_id"])["preplan_status"] == "verified"


def test_disabled_and_preplan_tamper_do_not_register(setup_carrier):
    live, _, policy, preplan_id, _, item = setup_carrier
    live.settings = live.settings.model_copy(update={"enabled": False})
    assert registry.register_carrier(live, policy, preplan_id=preplan_id)["status"] == "waiting"
    live.settings = live.settings.model_copy(update={"enabled": True})
    item["observation"]["completion"]["observation_sha256"] = "f" * 64
    assert registry.register_carrier(live, policy, preplan_id=preplan_id)["status"] == "unknown"
    assert not live.ledger._read(registry._EVENTS)


def test_initial_cash_must_match_frozen_fund_budgets(setup_carrier):
    live, _, policy, preplan_id, _, _ = setup_carrier
    live.settings = live.settings.model_copy(
        update={"initial_cash": live.settings.initial_cash + 1}
    )
    with pytest.raises(ValueError, match="configuration mismatch"):
        registry.register_carrier(live, policy, preplan_id=preplan_id)
    assert not live.ledger._read(registry._EVENTS)


def test_initial_cash_numeric_roundtrip_preserves_configuration_identity(setup_carrier):
    live, _, policy, preplan_id, _, _ = setup_carrier
    first = registry.register_carrier(live, policy, preplan_id=preplan_id)
    live.settings = live.settings.model_copy(
        update={"initial_cash": float(live.settings.initial_cash)}
    )
    read = registry.read_carrier(live, first["protocol_id"])
    assert read["current_configuration_status"] == "matching"
    assert read["event_sha256"] == first["event_sha256"]
    live.settings = live.settings.model_copy(
        update={"initial_cash": live.settings.initial_cash + 1}
    )
    assert (
        registry.read_carrier(live, first["protocol_id"])["current_configuration_status"]
        == "changed"
    )


def test_initialized_main_account_rejects_changed_principal(setup_carrier):
    from fund_research.live import ACCOUNT_NAMES

    live, *_ = setup_carrier
    live.initialize()
    with pytest.raises(ValueError, match="account exists with different parameters"):
        live.paper.create_account(
            "sentiment",
            ACCOUNT_NAMES["sentiment"],
            live.settings.initial_cash + 1,
            live._initial_policy(),
        )


def test_interrupted_observation_recovers_before_start(setup_carrier, monkeypatch):
    live, _, policy, preplan_id, _, _ = setup_carrier
    sync = registry.legacy._sync

    def fail(ledger, name, check):
        if name == registry._OBSERVATIONS:
            raise OSError("synthetic observation sync failure")
        return sync(ledger, name, check)

    monkeypatch.setattr(registry.legacy, "_sync", fail)
    with pytest.raises(OSError, match="observation sync failure"):
        registry.register_carrier(live, policy, preplan_id=preplan_id)
    assert len(live.ledger._read(registry._EVENTS)) == 1
    monkeypatch.setattr(registry.legacy, "_sync", sync)
    result = registry.register_carrier(live, policy, preplan_id=preplan_id)
    assert result["status"] == "ready" and not result["created"]
    assert len(live.ledger._read(registry._EVENTS)) == 1
    assert len(live.ledger._read(registry._OBSERVATIONS)) == 2


def test_incomplete_registration_cannot_recover_after_start(setup_carrier, monkeypatch):
    live, clock, policy, preplan_id, _, _ = setup_carrier
    sync = registry.legacy._sync

    def fail(ledger, name, check):
        if name == registry._OBSERVATIONS:
            raise OSError("interrupted")
        return sync(ledger, name, check)

    monkeypatch.setattr(registry.legacy, "_sync", fail)
    with pytest.raises(OSError):
        registry.register_carrier(live, policy, preplan_id=preplan_id)
    monkeypatch.setattr(registry.legacy, "_sync", sync)
    clock[0] = _instant(policy["start_at"]) + timedelta(seconds=1)
    assert registry.register_carrier(live, policy, preplan_id=preplan_id)["status"] == "waiting"
    assert len(live.ledger._read(registry._EVENTS)) == 1
    assert not live.ledger._read(registry._COMPLETIONS)


def test_changed_configuration_and_carrier_tamper_fail_closed(setup_carrier):
    import json

    live, _, policy, preplan_id, _, _ = setup_carrier
    first = registry.register_carrier(live, policy, preplan_id=preplan_id)
    live.settings = live.settings.model_copy(update={"buy_threshold": 0.9})
    assert (
        registry.read_carrier(live, first["protocol_id"])["current_configuration_status"]
        == "changed"
    )
    with pytest.raises(ValueError, match="configuration mismatch"):
        registry.register_carrier(live, policy, preplan_id=preplan_id)
    assert len(live.ledger._read(registry._EVENTS)) == 1
    path = live.ledger.root / f"{registry._EVENTS}.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[0]["identity"]["policy"]["buy_threshold"] = 0.99
    path.write_text("\n".join(json.dumps(row) for row in records) + "\n")
    with pytest.raises(ValueError, match="event invalid"):
        registry.read_carrier(live, first["protocol_id"])


def test_unbacked_preplan_reader_result_cannot_create_carrier(setup_carrier):
    live, _, policy, preplan_id, _, item = setup_carrier
    path = live.ledger.root / f"{auto._EVENTS}.jsonl"
    path.unlink()
    result = registry.register_carrier(live, policy, preplan_id=preplan_id)
    assert result["status"] == "unknown" and result["reason"] == "preplan_invalid"
    assert not live.ledger._read(registry._EVENTS)
    assert item["plan_id"] == preplan_id


def test_completion_sync_failure_remains_unknown_then_recovers(setup_carrier, monkeypatch):
    live, _, policy, preplan_id, _, _ = setup_carrier
    sync = registry.legacy._sync

    def fail(ledger, name, check):
        if name == registry._COMPLETIONS:
            raise OSError("synthetic completion sync failure")
        return sync(ledger, name, check)

    monkeypatch.setattr(registry.legacy, "_sync", fail)
    with pytest.raises(OSError, match="completion sync failure"):
        registry.register_carrier(live, policy, preplan_id=preplan_id)
    event = live.ledger._read(registry._EVENTS)[0]
    assert registry.read_carrier(live, event["protocol_id"])["status"] == "unknown"
    assert len(live.ledger._read(registry._UNCERTAINTIES)) == 1
    assert not live.ledger._read(registry._ACKS)
    monkeypatch.setattr(registry.legacy, "_sync", sync)
    recovered = registry.register_carrier(live, policy, preplan_id=preplan_id)
    assert recovered["status"] == "ready" and not recovered["created"]
    assert len(live.ledger._read(registry._EVENTS)) == 1
    assert len(live.ledger._read(registry._COMPLETIONS)) == 2


def test_completion_sync_crosses_start_stays_unknown(setup_carrier, monkeypatch):
    live, clock, policy, preplan_id, _, _ = setup_carrier
    sync = registry.legacy._sync

    def cross(ledger, name, check):
        result = sync(ledger, name, check)
        if name == registry._COMPLETIONS:
            clock[0] = _instant(policy["start_at"])
        return result

    monkeypatch.setattr(registry.legacy, "_sync", cross)
    with pytest.raises(ValueError, match="dependencies changed"):
        registry.register_carrier(live, policy, preplan_id=preplan_id)
    event = live.ledger._read(registry._EVENTS)[0]
    assert registry.read_carrier(live, event["protocol_id"])["status"] == "unknown"
    assert not live.ledger._read(registry._ACKS)
    assert registry.register_carrier(live, policy, preplan_id=preplan_id)["status"] == "waiting"


def test_failed_uncertainty_marker_cannot_promote_incomplete_completion(setup_carrier, monkeypatch):
    live, _, policy, preplan_id, _, _ = setup_carrier
    sync, append = registry.legacy._sync, live.ledger._append

    def fail_sync(ledger, name, check):
        if name == registry._COMPLETIONS:
            raise OSError("completion sync failed")
        return sync(ledger, name, check)

    def fail_marker(name, value):
        if name == registry._UNCERTAINTIES:
            raise OSError("uncertainty marker failed")
        return append(name, value)

    monkeypatch.setattr(registry.legacy, "_sync", fail_sync)
    monkeypatch.setattr(live.ledger, "_append", fail_marker)
    with pytest.raises(OSError, match="uncertainty marker failed"):
        registry.register_carrier(live, policy, preplan_id=preplan_id)
    event = live.ledger._read(registry._EVENTS)[0]
    assert registry.read_carrier(live, event["protocol_id"])["status"] == "unknown"
    assert not live.ledger._read(registry._ACKS)


@pytest.mark.parametrize("kind", ["source", "runtime"])
def test_loaded_source_or_runtime_drift_blocks_registration(setup_carrier, monkeypatch, kind):
    live, _, policy, preplan_id, _, _ = setup_carrier
    first = registry.register_carrier(live, policy, preplan_id=preplan_id)
    if kind == "source":
        original = Path.read_bytes
        target = Path(registry.paired_store.__file__).resolve()

        def changed(path):
            result = original(path)
            return result + b"\nsynthetic drift" if path.resolve() == target else result

        monkeypatch.setattr(Path, "read_bytes", changed)
    else:
        original = registry.metadata.version
        monkeypatch.setattr(
            registry.metadata,
            "version",
            lambda name: "synthetic-drift" if name == "pydantic" else original(name),
        )
    assert (
        registry.register_carrier(live, policy, preplan_id=preplan_id)["reason"]
        == "generic_carrier_source_changed"
    )
    assert registry.read_carrier(live, first["protocol_id"])["current_source_status"] == "changed"
    assert len(live.ledger._read(registry._EVENTS)) == 1


@pytest.mark.parametrize(
    "failure", ["append_after_write", "sync_failure", "cross_start", "double_failure"]
)
def test_ack_interruption_never_becomes_ready(setup_carrier, monkeypatch, failure):
    live, clock, policy, preplan_id, _, _ = setup_carrier
    original_append = live.ledger._append
    original_sync = registry.legacy._sync

    def append(name, value):
        if name == registry._UNCERTAINTIES and failure == "double_failure":
            raise OSError("uncertainty write failed")
        result = original_append(name, value)
        if name == registry._ACKS and failure == "append_after_write":
            raise OSError("ack write interrupted")
        return result

    def sync(ledger, name, check):
        if name == registry._ACKS and failure in {"sync_failure", "double_failure"}:
            raise OSError("ack sync interrupted")
        result = original_sync(ledger, name, check)
        if name == registry._ACKS and failure == "cross_start":
            clock[0] = _instant(policy["start_at"])
        return result

    monkeypatch.setattr(live.ledger, "_append", append)
    monkeypatch.setattr(registry.legacy, "_sync", sync)
    with pytest.raises((OSError, ValueError)):
        registry.register_carrier(live, policy, preplan_id=preplan_id)
    event = live.ledger._read(registry._EVENTS)[0]
    assert registry.read_carrier(live, event["protocol_id"])["status"] == "unknown"
    assert not live.ledger._read(registry._ACK_CONFIRMATIONS)
    monkeypatch.setattr(live.ledger, "_append", original_append)
    monkeypatch.setattr(registry.legacy, "_sync", original_sync)
    if failure != "cross_start":
        assert registry.register_carrier(live, policy, preplan_id=preplan_id)["status"] == "ready"
    else:
        assert registry.register_carrier(live, policy, preplan_id=preplan_id)["status"] == "waiting"
