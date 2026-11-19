"""禁网验证未来晋升默认计划、幂等恢复及提前量。"""

import json
import socket
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import pytest
from test_fixed_horizon_paired_auto_plan import setup_plan as setup_plan
from test_fixed_horizon_paired_defaults import automatic as automatic
from test_fixed_horizon_promotion_evaluator_binding import source_tree as source_tree
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_paired_control import ticking_prepared as ticking_prepared
from typer.testing import CliRunner

from fund_research import fixed_horizon_promotion_defaults as defaults
from fund_research import fixed_horizon_promotion_evaluator_binding as bindings
from fund_research import fixed_horizon_promotion_v2 as policies
from fund_research import fixed_horizon_promotion_v2_evaluation as evaluator
from fund_research import provisional_paired_control as control
from fund_research.cli import app
from fund_research.paper import _instant


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic automatic promotion attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


@pytest.fixture
def automatic_promotion_case(automatic, source_tree):
    live, clock, create = automatic
    fixed = create()
    assert fixed["status"] == "ready", fixed
    path = live.root / "provisional-paired" / f"{fixed['protocol_id']}.sqlite3"
    config = {
        "min_opportunities": 20,
        "min_opportunity_dates": 10,
        "max_single_loss": "0.1",
        "minimum_lead_minutes": 10,
    }
    return live, clock, fixed, path, config


def _prepare(case, config=None):
    live, _, fixed, path, original = case
    return defaults.prepare_default_promotion(
        live,
        path,
        fixed_policy_id=fixed["policy_id"],
        defaults=original if config is None else config,
    )


def test_default_plan_freezes_thresholds_and_recovers_across_configuration(
    automatic_promotion_case,
):
    live, clock, _, path, config = automatic_promotion_case
    first = _prepare(automatic_promotion_case)
    assert first["status"] == "ready", first
    assert first["thresholds"]["min_opportunities"] == 20
    changed = {**config, "min_opportunities": 30, "max_single_loss": "0.2"}
    again = _prepare(automatic_promotion_case, changed)
    assert again["status"] == "ready" and again["reused"]
    assert (again["plan_id"], again["promotion_id"], again["binding_id"]) == (
        first["plan_id"],
        first["promotion_id"],
        first["binding_id"],
    )
    assert again["thresholds"] == first["thresholds"]
    assert (
        _prepare(automatic_promotion_case, {"new_config": "invalid"})["thresholds"]
        == first["thresholds"]
    )
    event = live.ledger._read(defaults._EVENTS)[0]
    deadline = _instant(event["identity"]["decision"]["deadline"])
    clock[0] = deadline + timedelta(seconds=1)
    live.settings = live.settings.model_copy(update={"enabled": False})
    read = _prepare(automatic_promotion_case, changed)
    assert read["status"] == "ready" and read["binding_id"] == first["binding_id"]
    assert len(live.ledger._read(defaults._EVENTS)) == 1
    assert len(live.ledger._read(policies._EVENTS)) == 1
    assert len(live.ledger._read(bindings._EVENTS)) == 1
    assert path.is_file()


def test_evaluator_unready_or_late_never_creates_automatic_plan(automatic, monkeypatch):
    live, clock, create = automatic
    fixed = create()
    path = live.root / "provisional-paired" / f"{fixed['protocol_id']}.sqlite3"
    config = {
        "min_opportunities": 20,
        "min_opportunity_dates": 10,
        "max_single_loss": "0.1",
        "minimum_lead_minutes": 10,
    }

    def unavailable():
        raise ValueError("not ready")

    monkeypatch.setattr(bindings, "evaluator_identity", unavailable)
    result = defaults.prepare_default_promotion(
        live, path, fixed_policy_id=fixed["policy_id"], defaults=config
    )
    assert result["status"] == "waiting"
    assert not live.ledger._read(defaults._EVENTS)


def test_real_evaluator_without_ready_marker_creates_no_plan(automatic):
    live, _, create = automatic
    fixed = create()
    path = live.root / "provisional-paired" / f"{fixed['protocol_id']}.sqlite3"
    config = {
        "min_opportunities": 20,
        "min_opportunity_dates": 10,
        "max_single_loss": "0.1",
        "minimum_lead_minutes": 10,
    }
    result = defaults.prepare_default_promotion(
        live, path, fixed_policy_id=fixed["policy_id"], defaults=config
    )
    assert (
        result["status"] == "waiting"
        and result["reason"] == "automatic_promotion_dependencies_unavailable"
    )
    assert not live.ledger._read(defaults._EVENTS)


def test_late_window_does_not_record_plan(automatic_promotion_case):
    live, clock, _, _, _ = automatic_promotion_case
    carrier = live.ledger._read("generic_paired_carrier_events")[0]
    clock[0] = _instant(carrier["identity"]["policy"]["start_at"]) - timedelta(minutes=9)
    result = _prepare(automatic_promotion_case)
    assert (
        result["status"] == "waiting" and result["reason"] == "automatic_promotion_lead_unavailable"
    )
    assert not live.ledger._read(defaults._EVENTS)


def test_interrupted_plan_cannot_be_replaced(automatic_promotion_case, monkeypatch):
    live, *_ = automatic_promotion_case
    sync = control._sync

    def fail(ledger, name, check):
        if name == defaults._OBSERVATIONS:
            raise OSError("synthetic automatic plan interruption")
        return sync(ledger, name, check)

    monkeypatch.setattr(control, "_sync", fail)
    first = _prepare(automatic_promotion_case)
    assert first["status"] == "unknown", first
    monkeypatch.setattr(control, "_sync", sync)
    second = _prepare(automatic_promotion_case)
    assert second["status"] == "unknown" and second["plan_id"] == first["plan_id"]
    assert len(live.ledger._read(defaults._EVENTS)) == 1
    assert not live.ledger._read(policies._EVENTS)


def test_interrupted_policy_registration_recovers_same_plan(automatic_promotion_case, monkeypatch):
    live, *_ = automatic_promotion_case
    original = policies.register_promotion

    def interrupted(*_args, **_kwargs):
        raise OSError("synthetic before policy registration")

    monkeypatch.setattr(policies, "register_promotion", interrupted)
    with pytest.raises(OSError, match="before policy registration"):
        _prepare(automatic_promotion_case)
    event = live.ledger._read(defaults._EVENTS)[0]
    monkeypatch.setattr(policies, "register_promotion", original)
    recovered = _prepare(automatic_promotion_case)
    assert recovered["status"] == "ready", recovered
    assert recovered["plan_id"] == event["record_id"]
    assert len(live.ledger._read(defaults._EVENTS)) == 1


def test_manual_policy_without_plan_is_never_adopted(automatic_promotion_case):
    live, _, fixed, path, config = automatic_promotion_case
    event = live.ledger._read("generic_paired_carrier_events")[0]
    thresholds = {
        **event["identity"]["policy"]["evaluation"],
        "min_opportunities": config["min_opportunities"],
        "min_opportunity_dates": config["min_opportunity_dates"],
        "max_single_loss": config["max_single_loss"],
    }
    manual = policies.register_promotion(
        live, path, fixed_policy_id=fixed["policy_id"], thresholds=thresholds
    )
    assert manual["status"] == "observed"
    result = _prepare(automatic_promotion_case)
    assert (
        result["status"] == "waiting"
        and result["reason"] == "existing_promotion_without_automatic_plan"
    )
    assert not live.ledger._read(defaults._EVENTS)


def test_policy_must_follow_final_plan_observation(automatic_promotion_case):
    live, *_ = automatic_promotion_case
    saved = _prepare(automatic_promotion_case)
    assert saved["status"] == "ready"
    policy = live.ledger._read(policies._EVENTS)[0]
    name = defaults._FINALS + "_sync_observations"
    row = live.ledger._read(name)[0]
    row["observed_at"] = policy["recorded_at"]
    row["sync_observation_sha256"] = defaults.directories._digest(
        {k: v for k, v in row.items() if k != "sync_observation_sha256"}
    )
    (live.ledger.root / f"{name}.jsonl").write_text(json.dumps(row) + "\n")
    result = _prepare(automatic_promotion_case)
    assert (
        result["status"] == "unknown"
        and result["reason"] == "automatic_policy_plan_binding_changed"
    )


def test_concurrent_preparation_preserves_one_identity(automatic_promotion_case):
    live, *_ = automatic_promotion_case
    with ThreadPoolExecutor(max_workers=2) as workers:
        outcomes = list(workers.map(lambda _: _prepare(automatic_promotion_case), range(2)))
    assert all(result["status"] in {"ready", "waiting"} for result in outcomes)
    assert any(result["status"] == "ready" for result in outcomes)
    again = _prepare(automatic_promotion_case)
    assert again["status"] == "ready"
    assert len(live.ledger._read(defaults._EVENTS)) == 1
    assert len(live.ledger._read(policies._EVENTS)) == 1
    assert len(live.ledger._read(bindings._EVENTS)) == 1


def test_frozen_lead_prevents_late_binding_even_if_configuration_changes(
    automatic_promotion_case, monkeypatch
):
    live, clock, _, _, config = automatic_promotion_case
    original = policies.register_promotion

    def cross_lead(*args, **kwargs):
        result = original(*args, **kwargs)
        deadline = _instant(result["event"]["identity"]["decision"]["deadline"])
        clock[0] = deadline - timedelta(minutes=9)
        return result

    monkeypatch.setattr(policies, "register_promotion", cross_lead)
    result = _prepare(automatic_promotion_case)
    assert (
        result["status"] == "waiting" and result["reason"] == "automatic_evaluator_lead_unavailable"
    )
    monkeypatch.setattr(policies, "register_promotion", original)
    retry = _prepare(automatic_promotion_case, {**config, "minimum_lead_minutes": 1})
    assert (
        retry["status"] == "waiting" and retry["reason"] == "automatic_evaluator_lead_unavailable"
    )
    assert len(live.ledger._read(defaults._EVENTS)) == 1
    assert len(live.ledger._read(policies._EVENTS)) == 1
    assert not live.ledger._read(bindings._EVENTS)


def test_manual_policy_after_automatic_plan_is_not_adopted(automatic_promotion_case, monkeypatch):
    live, _, fixed, path, _ = automatic_promotion_case
    original = policies.register_promotion

    def interrupted(*_args, **_kwargs):
        raise OSError("stop after automatic plan")

    monkeypatch.setattr(policies, "register_promotion", interrupted)
    with pytest.raises(OSError, match="stop after automatic plan"):
        _prepare(automatic_promotion_case)
    monkeypatch.setattr(policies, "register_promotion", original)
    plan = live.ledger._read(defaults._EVENTS)[0]
    manual = policies.register_promotion(
        live,
        path,
        fixed_policy_id=fixed["policy_id"],
        thresholds=plan["identity"]["plan"]["thresholds"],
    )
    assert manual["status"] == "observed"
    assert "automatic_plan" not in manual["event"]["identity"]["promotion"]
    retry = _prepare(automatic_promotion_case)
    assert (
        retry["status"] == "waiting" and retry["reason"] == "promotion_not_bound_to_automatic_plan"
    )
    assert not live.ledger._read(bindings._EVENTS)


def test_manual_binding_inside_frozen_lead_is_not_ready(automatic_promotion_case, monkeypatch):
    live, clock, _, path, _ = automatic_promotion_case
    original = bindings.register_binding

    def interrupted(*_args, **_kwargs):
        raise OSError("stop after policy")

    monkeypatch.setattr(bindings, "register_binding", interrupted)
    with pytest.raises(OSError, match="stop after policy"):
        _prepare(automatic_promotion_case)
    monkeypatch.setattr(bindings, "register_binding", original)
    event = live.ledger._read(policies._EVENTS)[0]
    clock[0] = _instant(event["identity"]["decision"]["deadline"]) - timedelta(minutes=9)
    manual = bindings.register_binding(live, path, promotion_id=event["record_id"])
    assert manual["status"] in {"waiting", "unknown"}
    retry = _prepare(automatic_promotion_case)
    assert retry["status"] in {"waiting", "unknown"}
    assert retry.get("reason") in {
        "automatic_evaluator_lead_unavailable",
        "evaluator_observation_unavailable",
        "evaluator_observed_inside_minimum_lead",
    }
    assert retry.get("status") != "ready"


def test_automatic_plan_rejects_new_evaluator_after_interrupted_registration(
    automatic_promotion_case, source_tree, monkeypatch
):
    live, _, _, path, _ = automatic_promotion_case
    original_register = bindings.register_binding

    def interrupted(*_args, **_kwargs):
        raise OSError("stop before evaluator binding")

    monkeypatch.setattr(bindings, "register_binding", interrupted)
    with pytest.raises(OSError, match="stop before evaluator binding"):
        _prepare(automatic_promotion_case)
    monkeypatch.setattr(bindings, "register_binding", original_register)
    event = live.ledger._read(policies._EVENTS)[0]
    plan = live.ledger._read(defaults._EVENTS)[0]["identity"]["plan"]
    original_identity = plan["evaluator_identity"]
    source = source_tree / bindings._RUNTIME_MODULE
    source.write_text(source.read_text() + "\n# synthetic upgraded evaluator\n")
    monkeypatch.setattr(bindings, "_LOADED_IDENTITY", bindings._current_identity())
    assert bindings.evaluator_identity() != original_identity

    refused = bindings.register_binding(live, path, promotion_id=event["record_id"])
    assert refused["status"] == "unknown"
    assert not live.ledger._read(bindings._EVENTS)

    # 建立旧实现可写出的错误绑定，以验证新读取器和评价器也会拒绝。
    actual_lead = bindings._automatic_lead
    monkeypatch.setattr(bindings, "_automatic_lead", lambda *_args: timedelta(minutes=10))
    legacy = bindings.register_binding(live, path, promotion_id=event["record_id"])
    assert legacy["status"] == "observed", legacy
    legacy_id = legacy["event"]["record_id"]
    legacy_proof = bindings.read_binding(live, path, legacy_id)
    assert legacy_proof["status"] == "registered"
    monkeypatch.setattr(bindings, "_automatic_lead", actual_lead)
    assert bindings.read_binding(live, path, legacy_id)["status"] == "unknown"
    result = evaluator.evaluate_promotion(
        live, path, promotion_id=event["record_id"], binding_id=legacy_id
    )
    assert result["status"] == "waiting"

    # 即便读取器返回过时的 registered，评价入口仍独立核验冻结身份。
    monkeypatch.setattr(bindings, "read_binding", lambda *_args: legacy_proof)
    result = evaluator.evaluate_promotion(
        live, path, promotion_id=event["record_id"], binding_id=legacy_id
    )
    assert result["status"] == "unknown"
    assert "automatic promotion plan changed" in result["detail"]


def test_policy_direct_registration_inside_frozen_lead_is_refused(
    automatic_promotion_case, monkeypatch
):
    live, clock, fixed, path, _ = automatic_promotion_case
    original = policies.register_promotion

    def interrupted(*_args, **_kwargs):
        raise OSError("stop after automatic plan")

    monkeypatch.setattr(policies, "register_promotion", interrupted)
    with pytest.raises(OSError, match="stop after automatic plan"):
        _prepare(automatic_promotion_case)
    monkeypatch.setattr(policies, "register_promotion", original)
    event = live.ledger._read(defaults._EVENTS)[0]
    proof, plan = defaults.verified_plan_binding(live, event["record_id"], now=live.clock())
    clock[0] = _instant(event["identity"]["decision"]["deadline"]) - timedelta(minutes=9)
    late = policies.register_promotion(
        live,
        path,
        fixed_policy_id=fixed["policy_id"],
        thresholds=plan["thresholds"],
        automatic_plan=proof,
    )
    assert late["status"] == "waiting" and late["reason"] == "automatic_promotion_lead_unavailable"
    assert not live.ledger._read(policies._EVENTS)


@pytest.mark.parametrize("stage", ["policy", "binding"])
def test_final_sync_crossing_frozen_lead_cannot_become_ready(
    automatic_promotion_case, monkeypatch, stage
):
    live, clock, _, _, _ = automatic_promotion_case
    original = control._sync
    target = policies._FINALS if stage == "policy" else bindings._FINALS

    def crossing(ledger, name, check):
        result = original(ledger, name, check)
        if name == target:
            plan = live.ledger._read(defaults._EVENTS)[0]
            clock[0] = _instant(plan["identity"]["decision"]["deadline"]) - timedelta(minutes=9)
        return result

    monkeypatch.setattr(control, "_sync", crossing)
    if stage == "policy":
        with pytest.raises(ValueError, match="automatic promotion plan changed"):
            _prepare(automatic_promotion_case)
    else:
        first = _prepare(automatic_promotion_case)
        assert (
            first["status"] == "unknown" and first["reason"] == "evaluator_observation_unavailable"
        )
    monkeypatch.setattr(control, "_sync", original)
    retry = _prepare(automatic_promotion_case)
    assert retry["status"] != "ready"
    assert len(live.ledger._read(defaults._EVENTS)) == 1
    assert retry["status"] == "unknown"


def test_final_readback_error_is_unknown_and_recovery_keeps_identity(
    automatic_promotion_case, monkeypatch
):
    live, _, _, _, _ = automatic_promotion_case
    first = _prepare(automatic_promotion_case)
    assert first["status"] == "ready"
    original = bindings.read_binding
    calls = 0

    def failing_readback(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("synthetic readback failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(bindings, "read_binding", failing_readback)
    failed = _prepare(automatic_promotion_case)
    assert failed["status"] == "unknown"
    assert failed["reason"] == "automatic_promotion_readback_unavailable"
    monkeypatch.setattr(bindings, "read_binding", original)
    recovered = _prepare(automatic_promotion_case)
    assert recovered["status"] == "ready"
    assert recovered["plan_id"] == first["plan_id"]
    assert recovered["promotion_id"] == first["promotion_id"]
    assert recovered["binding_id"] == first["binding_id"]
    assert len(live.ledger._read(defaults._EVENTS)) == 1


@pytest.mark.parametrize("damage", ["missing", "malformed"])
def test_cli_recovers_frozen_plan_without_reading_broken_defaults(
    automatic_promotion_case, tmp_path, damage
):
    live, _, fixed, _, _ = automatic_promotion_case
    first = _prepare(automatic_promotion_case)
    assert first["status"] == "ready", first
    config_dir = tmp_path / "fake-project" / "config"
    config_dir.mkdir(parents=True)
    project = config_dir / "project.toml"
    project.write_text((Path(__file__).resolve().parents[1] / "config/project.toml").read_text())
    defaults_file = config_dir / "fixed-horizon-promotion-defaults.json"
    if damage == "malformed":
        defaults_file.write_text("{ malformed json")
    forward = tmp_path / "test-forward.json"
    settings = live.settings.model_copy(
        update={
            "root": str(live.root),
            "shadow_enabled": True,
            "shadow_buy_amounts": {code: "100" for code in live.funds},
            "shadow_buy_sources": {code: "synthetic fixture" for code in live.funds},
        }
    )
    forward.write_text(settings.model_dump_json())
    result = CliRunner().invoke(
        app,
        [
            "--config",
            str(project),
            "forward-fixed-promotion-v2-prepare",
            fixed["protocol_id"],
            fixed["policy_id"],
            "--live-config",
            str(forward),
        ],
    )
    assert result.exit_code == 0, result.output
    recovered = json.loads(result.stdout)
    assert recovered["status"] == "ready", recovered
    assert (recovered["plan_id"], recovered["promotion_id"], recovered["binding_id"]) == (
        first["plan_id"],
        first["promotion_id"],
        first["binding_id"],
    )
