"""离线验证固定期限配对自动准备、保留占用和中断恢复。"""

import json
import shutil
import socket
from datetime import timedelta
from types import SimpleNamespace

import pytest
from test_fixed_horizon_paired_auto_plan import setup_plan as setup_plan
from test_provisional_candidate_selection import POLICY
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_paired_control import ticking_prepared as ticking_prepared

from fund_research import fixed_horizon_paired_defaults as defaults
from fund_research import fixed_horizon_paired_evidence as evidence
from fund_research import fixed_horizon_paired_guard as guard
from fund_research import generic_paired_carrier_registry as generic
from fund_research import provisional_comparison_defaults as comparison
from fund_research import provisional_comparison_registry as registry
from fund_research import provisional_model_registry as old_models
from fund_research import provisional_paired_lot_liquidation as lots
from fund_research.paper import _instant, _offset


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic fixed preparation attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


@pytest.fixture
def automatic(setup_plan, monkeypatch):
    live, clock, carrier, template, _ = setup_plan
    live.settings = live.settings.model_copy(update={"shadow_enabled": True})
    shadow = {
        "nav_method_id": carrier["nav_method_id"],
        "funds": {code: {"rules": item["rules"]} for code, item in carrier["funds"].items()},
        "observation_cutoff": template["observation_cutoff"],
        "holding_sessions": template["holding_sessions"],
    }
    evaluation = {
        "evaluation_plan_id": template["evaluation_plan_id"],
        "shadow_plan_id": template["shadow_plan_id"],
        "model_id": template["model_id"],
        "model_sha256": template["model_sha256"],
        "start_at": carrier["start_at"],
        "end_target_date": carrier["end_date"],
    }
    monkeypatch.setattr(defaults, "_evaluation", lambda *_: ((evaluation, shadow), None))
    monkeypatch.setattr(
        comparison, "_method", lambda *_: SimpleNamespace(method_id=carrier["nav_method_id"])
    )

    def reject_old_model(*_):
        raise AssertionError("generic carrier must not require the legacy profit model")

    monkeypatch.setattr(comparison, "_model", reject_old_model)
    start = _instant(carrier["start_at"])
    rules = next(iter(live.funds.values())).rules
    target = _offset(start.date(), 1, rules)
    monkeypatch.setattr(comparison, "_start", lambda *_: (start, target))
    monkeypatch.setattr(
        evidence.evaluation, "read_future_evaluation", lambda *_: {"status": "registered"}
    )
    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    fixed, carrier_defaults, _ = defaults.load_defaults(root)

    def prepare():
        return defaults.prepare_default_fixed_paired(
            live,
            project_root=root,
            fixed_defaults=fixed,
            carrier_defaults=carrier_defaults,
            selection_policy=POLICY,
        )

    return live, clock, prepare


def test_prepares_and_retries_same_planned_carrier(automatic):
    live, _, prepare = automatic
    for name in (old_models._NAME, old_models._RECEIPTS):
        (live.ledger.root / f"{name}.jsonl").unlink(missing_ok=True)
    shutil.rmtree(live.root / "provisional-trade-models", ignore_errors=True)
    first = prepare()
    assert first["status"] == "ready", first
    assert first["liquidation"]["version"] == "v2"
    assert first["lot_terms_completion_durability_authentication"] == "unknown"
    assert first["lot_terms_prior_failure_resolution"] == "unknown"
    assert first["policy_id"] and first["plan_id"]
    event = live.ledger._read(generic._EVENTS)[0]
    assert event["identity"]["policy"]["schema_version"] == "generic_paired_carrier_v3"
    assert "candidate_model_id" not in event["identity"]["policy"]
    assert not live.ledger._read(old_models._NAME)
    again = prepare()
    assert again["status"] == "ready", again
    assert (again["plan_id"], again["protocol_id"], again["policy_id"]) == (
        first["plan_id"],
        first["protocol_id"],
        first["policy_id"],
    )
    assert len(live.ledger._read(defaults.plans._EVENTS)) == 1
    assert len(live.ledger._read(evidence._POLICIES)) == 1


def test_default_live_sleeves_preserve_residual_and_reject_overspend():
    budgets, reserve, cap = defaults._live_budget("100000", ["000003", "000001", "000002"])
    assert budgets == {"000001": "33333.33", "000002": "33333.33", "000003": "33333.33"}
    assert reserve == "0.01"
    assert cap == "33333.33"
    budgets, reserve, cap = defaults._live_budget("100000.01", ["000003", "000001", "000002"])
    assert list(budgets.values()) == ["33333.34", "33333.34", "33333.33"]
    assert reserve == "0.00" and cap == "33333.34"


def test_interruption_after_carrier_registration_recovers_same_plan(automatic, monkeypatch):
    live, _, prepare = automatic
    original = generic.register_carrier

    def interrupted(*args, **kwargs):
        original(*args, **kwargs)
        raise OSError("synthetic interruption after registration")

    monkeypatch.setattr(generic, "register_carrier", interrupted)
    with pytest.raises(OSError, match="synthetic interruption"):
        prepare()
    events, _, _ = generic._records(live.ledger, _instant(live.clock()))
    assert len(events) == 1
    protocol_id = next(iter(events.values()))["protocol_id"]
    assert defaults.plans.read_plans(live)[0]["status"] == "planned"
    monkeypatch.setattr(generic, "register_carrier", original)
    recovered = prepare()
    assert recovered["status"] == "ready", recovered
    assert recovered["protocol_id"] == protocol_id
    assert len(live.ledger._read(defaults.plans._EVENTS)) == 1


@pytest.mark.parametrize("tampering", ["removed", "changed"])
def test_generic_terms_completion_is_bound_to_finalized_plan(automatic, tampering):
    live, _, prepare = automatic
    result = prepare()
    assert result["status"] == "ready", result
    path = live.ledger.root / f"{lots._V2_OBS}.jsonl"
    rows = live.ledger._read(lots._V2_OBS)
    assert len(rows) == 1
    if tampering == "removed":
        path.unlink()
    else:
        row = rows[0]
        row["observed_at"] = (_instant(row["observed_at"]) - timedelta(microseconds=1)).isoformat()
        row["sha256"] = defaults.directories._digest(
            {k: v for k, v in row.items() if k != "sha256"}
        )
        path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="liquidation completion"):
        defaults.plans.read_plans(live)


def test_missing_executor_waits_without_writing(automatic, monkeypatch):
    live, _, prepare = automatic

    def unavailable():
        raise ValueError("executor unavailable")

    monkeypatch.setattr(guard, "executor_identity", unavailable)
    result = prepare()
    assert result == {"status": "waiting", "reason": "fixed_executor_identity_unavailable"}
    assert not live.ledger._read(defaults.plans._EVENTS)


def test_active_plan_is_discovered_without_new_writes(automatic, monkeypatch):
    live, clock, prepare = automatic
    first = prepare()
    assert first["status"] == "ready", first
    plan = defaults.plans.read_plans(live)[0]
    clock[0] = _instant(plan["event"]["identity"]["fixed_policy_template"]["start_at"]) + timedelta(
        seconds=1
    )
    from fund_research import fixed_horizon_paired_discovery as discovery

    monkeypatch.setattr(
        discovery,
        "discover_fixed_paired",
        lambda _session: {
            "registry_status": "verified",
            "carriers": [
                {
                    "carrier_protocol_id": first["protocol_id"],
                    "policy_id": first["policy_id"],
                    "state": "active",
                    "binding_status": "ready",
                    "executor_identity_status": "matching",
                }
            ],
        },
    )
    reused = prepare()
    assert reused["status"] == "ready" and reused["reused"]
    assert reused["protocol_id"] == first["protocol_id"]
    assert len(live.ledger._read(defaults.plans._EVENTS)) == 1


def test_legacy_auto_preparation_waits_for_existing_fixed_window(automatic):
    live, _, prepare = automatic
    first = prepare()
    assert first["status"] == "ready", first
    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    _, carrier_defaults, _ = defaults.load_defaults(root)
    result = comparison.prepare_default_comparison(
        live,
        project_root=root,
        defaults=carrier_defaults,
        selection_policy=POLICY,
    )
    assert result["status"] == "waiting"
    assert result["reason"] == "overlapping_fixed_comparison"
    assert result["plan_id"] == first["plan_id"]


def test_existing_legacy_window_prevents_new_fixed_plan(automatic, setup_plan):
    live, _, prepare = automatic
    carrier = setup_plan[2]
    old = registry.register(live, carrier)
    result = prepare()
    assert result["status"] == "waiting"
    assert result["reason"] == "overlapping_comparison"
    assert result["protocol_id"] == old["protocol_id"]
    assert not live.ledger._read(defaults.plans._EVENTS)
