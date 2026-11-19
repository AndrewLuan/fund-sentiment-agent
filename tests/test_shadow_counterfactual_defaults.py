"""用临时账本验证无模型影子默认计划的时间、幂等和中断恢复。"""

import sqlite3
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
import test_live
from test_provisional_candidate_selection import completed_run as completed_run
from test_shadow_counterfactual_audit import _completed
from test_shadow_counterfactual_scenario import cold_setup as cold_setup_fixture

from fund_research import shadow_counterfactual_archive as archive
from fund_research import shadow_counterfactual_defaults as defaults
from fund_research import shadow_counterfactual_discovery as discovery
from fund_research import shadow_counterfactual_protocol as plans


@pytest.fixture
def setup(tmp_path, monkeypatch):
    live, clock, _ = test_live.rig.__wrapped__(tmp_path)
    live.settings = live.settings.model_copy(
        update={
            "shadow_enabled": True,
            "shadow_buy_amounts": {code: "1000.00" for code in live.funds},
            "shadow_buy_sources": {code: "synthetic" for code in live.funds},
        }
    )
    (tmp_path / "method.md").write_text("synthetic", encoding="utf-8")
    live.ledger.add_method(name="synthetic", hypothesis="fixture", files={"method.md": "synthetic"})
    clock[0] += timedelta(seconds=1)
    spec = {
        "window_days": 180,
        "minimum_lead_minutes": 30,
        "holding_sessions": 10,
        "nav_method_name": "synthetic",
        "nav_method_files": ["method.md"],
    }

    def blocked(*_args, **_kwargs):
        raise AssertionError("model lookup or network is forbidden")

    monkeypatch.setattr(plans.models, "inspect_provisional_candidate", blocked)
    monkeypatch.setattr(plans.comparison_registry, "_model", blocked)
    monkeypatch.setattr(live, "fetcher", blocked)
    return live, clock, tmp_path, spec


def prepare(setup):
    live, _, root, spec = setup
    return defaults.prepare_default_shadow_counterfactual(live, project_root=root, defaults=spec)


def test_waits_for_initialized_account_without_creating_it(setup):
    live, _, _, _ = setup
    result = prepare(setup)
    assert result["reason"] == "initial_account_unavailable"
    assert live.ledger._read(plans._EVENTS) == []
    live.initialize()
    assert prepare(setup)["status"] == "ready"


def test_freezes_future_window_and_reuses_identity(setup):
    live, clock, _, _ = setup
    live.initialize()
    first = prepare(setup)
    policy = first["plan"]["protocol"]
    assert first["status"] == "ready" and not first["reused"]
    assert policy["start_at"].startswith("2025-03-04T20:30:00")
    assert policy["observation_cutoff"] == policy["exit_submission_cutoff"] == "20:45:00"
    assert policy["holding_sessions"] == 10
    assert policy["schema_version"] == "shadow_counterfactual_protocol_v3"
    assert policy["candidate_model_id"] is None and policy["model_binding"] == "none_at_freeze"
    assert {item["amount"] for item in policy["funds"].values()} == {"1000.00"}
    assert first["plan"]["confirmation"]
    clock[0] += timedelta(minutes=1)
    second = prepare(setup)
    assert second["reused"] and second["plan_id"] == first["plan_id"]
    assert len(live.ledger._read(plans._EVENTS)) == 1


def test_disabled_and_missing_or_ambiguous_method_wait(setup):
    live, _, root, _ = setup
    live.initialize()
    live.settings = live.settings.model_copy(update={"shadow_enabled": False})
    assert prepare(setup)["reason"] == "shadow_configuration_disabled"
    live.settings = live.settings.model_copy(update={"shadow_enabled": True})
    (root / "method.md").write_text("changed", encoding="utf-8")
    assert prepare(setup)["reason"] == "nav_method_unavailable_or_ambiguous"
    (root / "method.md").write_text("synthetic", encoding="utf-8")
    live.ledger.add_method(name="synthetic", hypothesis="second", files={"method.md": "synthetic"})
    assert prepare(setup)["reason"] == "nav_method_unavailable_or_ambiguous"
    assert not live.ledger._read(plans._EVENTS)


def test_changed_configuration_preserves_active_plan(setup):
    live, _, _, spec = setup
    live.initialize()
    first = prepare(setup)
    spec["holding_sessions"] = 12
    result = prepare(setup)
    assert result["reason"] == "active_plan_spec_changed"
    assert result["plan_id"] == first["plan_id"]
    assert len(live.ledger._read(plans._EVENTS)) == 1
    live.settings = live.settings.model_copy(update={"enabled": False})
    assert prepare(setup)["reason"] == "shadow_configuration_disabled"


def test_interrupted_plan_recovers_only_before_start(setup, monkeypatch):
    live, clock, _, _ = setup
    live.initialize()
    append = live.ledger._append

    def interrupt(name, value):
        if name == plans._RECEIPTS:
            raise OSError("synthetic interruption")
        return append(name, value)

    monkeypatch.setattr(live.ledger, "_append", interrupt)
    with pytest.raises(OSError, match="synthetic interruption"):
        prepare(setup)
    monkeypatch.setattr(live.ledger, "_append", append)
    event = live.ledger._read(plans._EVENTS)[0]
    result = prepare(setup)
    assert result["reused"] and result["plan_id"] == event["plan_id"]
    assert result["plan"]["confirmation"]
    clock[0] += timedelta(days=181)
    assert prepare(setup)["plan_id"] != result["plan_id"]


def test_too_short_holding_period_waits(setup):
    live, _, _, spec = setup
    live.initialize()
    spec["holding_sessions"] = 1
    assert prepare(setup)["reason"] == "holding_period_unavailable"


def test_weekend_and_insufficient_lead_choose_future_open_day(setup):
    live, clock, _, _ = setup
    live.initialize()
    clock[0] = datetime(2025, 3, 7, 20, 10, tzinfo=ZoneInfo("Asia/Shanghai"))
    result = prepare(setup)
    assert result["plan"]["protocol"]["start_at"].startswith("2025-03-10T20:30:00")


@pytest.mark.parametrize("interrupt_name", [plans._RECEIPTS, plans._CONFIRMATIONS])
def test_late_or_unconfirmed_observation_never_creates_new_plan(setup, monkeypatch, interrupt_name):
    live, clock, _, _ = setup
    live.initialize()
    append = live.ledger._append

    def interrupt(name, value):
        if name == interrupt_name:
            raise OSError("synthetic interruption")
        return append(name, value)

    monkeypatch.setattr(live.ledger, "_append", interrupt)
    with pytest.raises(OSError, match="synthetic interruption"):
        prepare(setup)
    monkeypatch.setattr(live.ledger, "_append", append)
    if interrupt_name == plans._RECEIPTS:
        clock[0] += timedelta(days=2)
    result = prepare(setup)
    assert result["reason"] == "plan_confirmation_unavailable"
    assert len(live.ledger._read(plans._EVENTS)) == 1
    assert not live.ledger._read(plans._CONFIRMATIONS)


@pytest.mark.parametrize("mutation", ["method", "account"])
def test_dependencies_rechecked_under_account_reservation(setup, monkeypatch, mutation):
    live, _, root, _ = setup
    live.initialize()
    register = plans.register_plan

    def change_before_registration(session, policy, **kwargs):
        if mutation == "method":
            (root / "method.md").write_text("changed", encoding="utf-8")
        else:
            with sqlite3.connect(session.paper.path) as db:
                db.execute("DELETE FROM accounts WHERE id='sentiment'")
        return register(session, policy, **kwargs)

    monkeypatch.setattr(plans, "register_plan", change_before_registration)
    result = prepare(setup)
    assert result["reason"] == "automatic_dependencies_changed"
    assert not live.ledger._read(plans._CONFIRMATIONS)


def test_method_change_after_confirmation_leaves_unusable_plan_then_recovers(setup, monkeypatch):
    live, _, root, _ = setup
    live.initialize()
    append = live.ledger._append

    def change_after_confirmation(name, value):
        result = append(name, value)
        if name == plans._CONFIRMATIONS:
            (root / "method.md").write_text("changed", encoding="utf-8")
        return result

    monkeypatch.setattr(live.ledger, "_append", change_after_confirmation)
    assert prepare(setup)["reason"] == "automatic_dependencies_changed"
    event = live.ledger._read(plans._EVENTS)[0]
    assert live.ledger._read(plans._CONFIRMATIONS)
    assert not live.ledger._read(plans._AUTOMATIC_SEALS)
    assert plans.read_plan(live, event["plan_id"])["timing_status"] == "unknown"
    monkeypatch.setattr(live.ledger, "_append", append)
    (root / "method.md").write_text("synthetic", encoding="utf-8")
    recovered = prepare(setup)
    assert recovered["status"] == "ready" and recovered["plan_id"] == event["plan_id"]
    assert len(live.ledger._read(plans._AUTOMATIC_SEALS)) == 1


def test_account_delete_is_blocked_during_confirmation(setup, monkeypatch):
    live, _, _, _ = setup
    live.initialize()
    append = live.ledger._append
    attempts = []

    def race_delete(name, value):
        result = append(name, value)
        if name == plans._CONFIRMATIONS:
            with sqlite3.connect(live.paper.path, timeout=0) as db:
                with pytest.raises(sqlite3.OperationalError, match="locked"):
                    db.execute("DELETE FROM accounts WHERE id='sentiment'")
            attempts.append(True)
        return result

    monkeypatch.setattr(live.ledger, "_append", race_delete)
    assert prepare(setup)["status"] == "ready"
    assert attempts == [True]


def test_missing_seal_cannot_be_finalized_without_guard(setup, monkeypatch):
    live, _, _, _ = setup
    live.initialize()
    append = live.ledger._append

    def interrupt(name, value):
        if name == plans._AUTOMATIC_SEALS:
            raise OSError("synthetic interruption")
        return append(name, value)

    monkeypatch.setattr(live.ledger, "_append", interrupt)
    with pytest.raises(OSError, match="synthetic interruption"):
        prepare(setup)
    event = live.ledger._read(plans._EVENTS)[0]
    assert plans.read_plan(live, event["plan_id"])["timing_status"] == "unknown"
    with pytest.raises(ValueError, match="requires guarded"):
        plans.register_plan(live, event["identity"]["policy"])


def test_method_change_during_seal_requires_new_completion_observation(setup, monkeypatch):
    live, _, root, _ = setup
    live.initialize()
    append = live.ledger._append

    def change_during_seal(name, value):
        if name == plans._AUTOMATIC_SEALS:
            (root / "method.md").write_text("changed", encoding="utf-8")
        return append(name, value)

    monkeypatch.setattr(live.ledger, "_append", change_during_seal)
    assert prepare(setup)["reason"] == "automatic_dependencies_changed"
    event = live.ledger._read(plans._EVENTS)[0]
    assert len(live.ledger._read(plans._AUTOMATIC_SEALS)) == 1
    assert not live.ledger._read(plans._AUTOMATIC_COMPLETIONS)
    assert plans.read_plan(live, event["plan_id"])["timing_status"] == "unknown"
    monkeypatch.setattr(live.ledger, "_append", append)
    (root / "method.md").write_text("synthetic", encoding="utf-8")
    recovered = prepare(setup)
    assert recovered["status"] == "ready" and recovered["plan_id"] == event["plan_id"]
    assert len(live.ledger._read(plans._AUTOMATIC_SEALS)) == 1
    assert len(live.ledger._read(plans._AUTOMATIC_COMPLETIONS)) == 1


def test_account_remains_reserved_during_completion(setup, monkeypatch):
    live, _, _, _ = setup
    live.initialize()
    append = live.ledger._append
    attempts = []

    def race_delete(name, value):
        if name == plans._AUTOMATIC_COMPLETIONS:
            with sqlite3.connect(live.paper.path, timeout=0) as db:
                with pytest.raises(sqlite3.OperationalError, match="locked"):
                    db.execute("DELETE FROM accounts WHERE id='sentiment'")
            attempts.append(True)
        return append(name, value)

    monkeypatch.setattr(live.ledger, "_append", race_delete)
    assert prepare(setup)["status"] == "ready"
    assert attempts == [True]


@pytest.mark.parametrize("expire", [False, True])
def test_interrupted_completion_uses_actual_recovery_time(setup, monkeypatch, expire):
    live, clock, _, _ = setup
    live.initialize()
    append = live.ledger._append

    def interrupt(name, value):
        if name == plans._AUTOMATIC_COMPLETIONS:
            raise OSError("completion interrupted")
        return append(name, value)

    monkeypatch.setattr(live.ledger, "_append", interrupt)
    with pytest.raises(OSError, match="completion interrupted"):
        prepare(setup)
    event = live.ledger._read(plans._EVENTS)[0]
    assert plans.read_plan(live, event["plan_id"])["timing_status"] == "unknown"
    monkeypatch.setattr(live.ledger, "_append", append)
    if expire:
        clock[0] = datetime.fromisoformat(event["identity"]["policy"]["start_at"])
        assert prepare(setup)["reason"] == "plan_confirmation_unavailable"
        assert not live.ledger._read(plans._AUTOMATIC_COMPLETIONS)
    else:
        clock[0] += timedelta(seconds=1)
        assert prepare(setup)["status"] == "ready"
        completion = live.ledger._read(plans._AUTOMATIC_COMPLETIONS)[0]
        assert datetime.fromisoformat(completion["observed_at"]) == clock[0]


def test_manual_v2_prefix_does_not_block_automatic_v3(setup):
    from test_shadow_counterfactual_protocol import _cold_policy

    live, clock, root, spec = setup
    live.initialize()
    configured = defaults.ShadowCounterfactualDefaults.model_validate(spec)
    method = defaults._method(live, root, configured, clock[0])
    policy = _cold_policy(live, clock, method)
    policy["name"] = "auto-cold-shadow-manual"
    manual = plans.register_plan(live, policy)
    automatic = prepare(setup)
    assert manual["protocol"]["schema_version"] == "shadow_counterfactual_protocol_v2"
    assert automatic["status"] == "ready" and automatic["plan_id"] != manual["plan_id"]
    assert automatic["plan"]["protocol"]["schema_version"] == "shadow_counterfactual_protocol_v3"


def test_manual_v2_with_automatic_name_prefix_keeps_existing_semantics(setup):
    live, _, _, _ = setup
    live.initialize()
    value = prepare(setup)["plan"]["protocol"].copy()
    value["schema_version"] = "shadow_counterfactual_protocol_v2"
    value["name"] = "auto-cold-shadow-manual"
    result = plans.register_plan(live, value)
    assert result["protocol"]["schema_version"] == "shadow_counterfactual_protocol_v2"
    assert result["timing_status"] == "before_start"


def test_automatic_v3_scenario_discovery_exit_audit_and_archive(completed_run, monkeypatch):
    original = plans.register_plan

    def automatic_plan(session, policy, **kwargs):
        policy = dict(policy, schema_version="shadow_counterfactual_protocol_v3")
        return original(session, policy, _automatic_guard=lambda _reserved: None)

    monkeypatch.setattr(plans, "register_plan", automatic_plan)
    context = cold_setup_fixture.__wrapped__(completed_run)
    live, clock, plan, *_ = context
    assert plan["protocol"]["schema_version"] == "shadow_counterfactual_protocol_v3"
    discovered = discovery.discover_shadow_counterfactuals(live)
    assert discovered["plans"][0]["model_binding"] == "none_at_freeze"
    _, key, _, _ = _completed(context)
    reviewed = archive.audit.audit_scenario(live, scenario_key=key)
    assert reviewed["status"] == "observed", reviewed
    saved = archive.archive_scenario(live, scenario_key=key)
    clock[0] += timedelta(seconds=1)
    assert (
        archive.training_cases(live, training_cutoff=clock[0])["samples"][0]["event_id"]
        == saved["event"]["event_id"]
    )
