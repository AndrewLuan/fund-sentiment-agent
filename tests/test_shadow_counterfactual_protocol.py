"""在临时账本中验证固定期限影子计划的冻结、身份和中断恢复。

复用合成候选模型 fixture，不采集行情、不创建真实预测、订单或影子账户。
验证基金规则、持有期限、目标区别、事前登记、幂等及依赖变化的行为。
"""

import json
import socket
from copy import deepcopy
from datetime import datetime, timedelta

import pytest
import test_live
from test_provisional_candidate_selection import POLICY
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared

from fund_research import provisional_model_registry as models
from fund_research import shadow_counterfactual_protocol as counterfactual


@pytest.fixture
def plan(prepared):
    live, clock, _, model, comparison = prepared
    for code, fund in list(live.funds.items()):
        live.funds[code] = fund.model_copy(update={"rule_sources": [f"synthetic-source-{code}"]})
    value = {
        "name": "synthetic-fixed-horizon",
        "frozen_at": clock[0].isoformat(),
        "start_at": (clock[0] + timedelta(hours=2)).isoformat(),
        "end_date": (clock[0] + timedelta(days=30)).date().isoformat(),
        "observation_cutoff": "23:00:00",
        "exit_submission_cutoff": "20:45:00",
        "nav_method_id": comparison["nav_method_id"],
        "candidate_model_id": model["model_id"],
        "candidate_model_sha256": model["model_sha256"],
        "buy_threshold": 0.55,
        "holding_sessions": 10,
        "funds": {
            code: {
                "amount": "1000.00",
                "rules": fund.rules.model_dump(mode="json"),
                "rule_sources": fund.rule_sources,
            }
            for code, fund in live.funds.items()
        },
    }
    return live, clock, value


def test_registers_future_plan_and_reuses_frozen_identity(plan):
    live, clock, value = plan
    first = counterfactual.register_plan(live, value)
    assert first["created"] is True
    assert first["timing_status"] == "before_start"
    assert first["current_model_status"] == "available"
    assert first["current_configuration_status"] == "matching"
    policy = first["protocol"]
    assert policy["main_strategy_probability_target"] != policy["fixed_horizon_label_target"]
    assert policy["current_model_use"] == "descriptive_only_different_target"
    assert policy["selection"] == "timely_nav_buy_before_candidate_gate"
    assert first["durability_receipt"]["observed_at"] < policy["start_at"]
    clock[0] += timedelta(minutes=1)
    again = counterfactual.register_plan(live, value)
    assert again["created"] is False
    assert again["plan_id"] == first["plan_id"]
    assert again["durability_receipt"] == first["durability_receipt"]
    assert counterfactual.read_plan(live, first["plan_id"])["plan_id"] == first["plan_id"]
    assert not (live.root / "shadow.sqlite3").exists()


@pytest.mark.parametrize(
    "field", ["frozen_at", "start_at", "sources", "rules", "amount", "holding", "target"]
)
def test_invalid_plan_rejected(plan, field):
    live, _, original = plan
    value = deepcopy(original)
    fund = next(iter(value["funds"].values()))
    if field == "frozen_at":
        value["frozen_at"] = value["start_at"]
    elif field == "start_at":
        value["start_at"] = value["frozen_at"]
    elif field == "sources":
        fund["rule_sources"] = ["different"]
    elif field == "rules":
        fund["rules"]["purchase_fee_rate"] = "0.01"
    elif field == "amount":
        fund["amount"] = "1000.001"
    elif field == "holding":
        value["holding_sessions"] = fund["rules"]["redemption_available_sessions"]
    else:
        value["fixed_horizon_label_target"] = counterfactual._MAIN_TARGET
    with pytest.raises(ValueError):
        counterfactual.register_plan(live, value)
    assert live.ledger._read(counterfactual._EVENTS) == []


def test_interrupted_registration_recovers_only_before_start(plan, monkeypatch):
    live, clock, value = plan
    sync = counterfactual.comparison_registry._sync
    failed = []

    def interrupt(ledger, name, check):
        if name == counterfactual._EVENTS and not failed:
            failed.append(True)
            raise OSError("synthetic stop")
        return sync(ledger, name, check)

    monkeypatch.setattr(counterfactual.comparison_registry, "_sync", interrupt)
    with pytest.raises(OSError, match="synthetic stop"):
        counterfactual.register_plan(live, value)
    clock[0] += timedelta(minutes=1)
    recovered = counterfactual.register_plan(live, value)
    assert recovered["created"] is False
    assert recovered["timing_status"] == "before_start"
    assert len(live.ledger._read(counterfactual._EVENTS)) == 1


def test_missing_observation_after_start_never_becomes_timely(plan, monkeypatch):
    live, clock, value = plan
    sync = counterfactual.comparison_registry._sync

    def interrupt(ledger, name, check):
        if name == counterfactual._EVENTS:
            raise OSError("synthetic stop")
        return sync(ledger, name, check)

    monkeypatch.setattr(counterfactual.comparison_registry, "_sync", interrupt)
    with pytest.raises(OSError):
        counterfactual.register_plan(live, value)
    monkeypatch.setattr(counterfactual.comparison_registry, "_sync", sync)
    clock[0] += timedelta(hours=3)
    with pytest.raises(ValueError, match="missing before start"):
        counterfactual.register_plan(live, value)
    event = live.ledger._read(counterfactual._EVENTS)[0]
    assert counterfactual.read_plan(live, event["plan_id"])["timing_status"] == "unknown"
    assert live.ledger._read(counterfactual._RECEIPTS) == []


def test_existing_plan_reports_current_configuration_change(plan):
    live, _, value = plan
    first = counterfactual.register_plan(live, value)
    code = next(iter(live.funds))
    live.funds[code] = live.funds[code].model_copy(update={"rule_sources": ["changed"]})
    after = counterfactual.read_plan(live, first["plan_id"])
    assert after["current_configuration_status"] == "changed"
    assert after["protocol"] == first["protocol"]


def test_corrupt_receipt_is_rejected(plan):
    import json

    live, _, value = plan
    first = counterfactual.register_plan(live, value)
    path = live.ledger.root / f"{counterfactual._RECEIPTS}.jsonl"
    receipt = json.loads(path.read_text())
    receipt["receipt_sha256"] = "0" * 64
    path.write_text(json.dumps(receipt) + "\n")
    with pytest.raises(ValueError, match="receipt ledger"):
        counterfactual.read_plan(live, first["plan_id"])


def test_nav_selection_threshold_must_match_strategy(plan):
    live, _, value = plan
    changed = {**value, "buy_threshold": 0.1}
    with pytest.raises(ValueError, match="threshold differs"):
        counterfactual.register_plan(live, changed)
    assert live.ledger._read(counterfactual._EVENTS) == []
    first = counterfactual.register_plan(live, value)
    live.settings = live.settings.model_copy(update={"buy_threshold": 0.7})
    assert (
        counterfactual.read_plan(live, first["plan_id"])["current_configuration_status"]
        == "changed"
    )


def test_dependency_change_after_receipt_never_becomes_timely(plan, prepared, monkeypatch):
    live, _, value = plan
    synthetic = prepared[2]
    sync = counterfactual.comparison_registry._sync

    def change_after_receipt(ledger, name, check):
        sync(ledger, name, check)
        if name == counterfactual._RECEIPTS:
            synthetic[0]["final_profit_exact"] = "-2"

    monkeypatch.setattr(counterfactual.comparison_registry, "_sync", change_after_receipt)
    with pytest.raises(ValueError, match="model status unavailable"):
        counterfactual.register_plan(live, value)
    monkeypatch.setattr(counterfactual.comparison_registry, "_sync", sync)
    event = live.ledger._read(counterfactual._EVENTS)[0]
    result = counterfactual.read_plan(live, event["plan_id"])
    assert result["timing_status"] == "unknown"
    assert result["durability_receipt"] is None
    assert result["unconfirmed_receipt"] is not None
    assert live.ledger._read(counterfactual._CONFIRMATIONS) == []
    synthetic[0]["final_profit_exact"] = "1"
    with pytest.raises(ValueError, match="unconfirmed plan receipt cannot be recovered"):
        counterfactual.register_plan(live, value)


def test_pre_and_post_checks_hold_main_account_write_reservation(plan, monkeypatch):
    import sqlite3

    live, _, value = plan
    original = counterfactual._verify_dependencies
    seen = []

    def checked(session, event, reserved):
        with sqlite3.connect(session.paper.path, timeout=0) as db:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                db.execute("BEGIN IMMEDIATE")
        seen.append(bool(session.ledger._read(counterfactual._RECEIPTS)))
        return original(session, event, reserved)

    monkeypatch.setattr(counterfactual, "_verify_dependencies", checked)
    result = counterfactual.register_plan(live, value)
    assert result["timing_status"] == "before_start"
    assert seen == [False, True]


def _cold_policy(live, clock, method):
    return {
        "schema_version": "shadow_counterfactual_protocol_v2",
        "model_binding": "none_at_freeze",
        "name": "synthetic-cold",
        "frozen_at": clock[0].isoformat(),
        "start_at": (clock[0] + timedelta(hours=1)).isoformat(),
        "end_date": (clock[0] + timedelta(days=30)).date().isoformat(),
        "observation_cutoff": "23:00:00",
        "exit_submission_cutoff": "20:45:00",
        "nav_method_id": method.method_id,
        "buy_threshold": live.settings.buy_threshold,
        "holding_sessions": 10,
        "funds": {
            code: {
                "amount": "1000.00",
                "rules": fund.rules.model_dump(mode="json"),
                "rule_sources": fund.rule_sources,
            }
            for code, fund in live.funds.items()
        },
    }


@pytest.fixture
def cold(tmp_path, monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic cold protocol attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    live, clock, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    method = live.ledger.add_method(name="cold-nav", hypothesis="synthetic", files={"x": "x"})
    clock[0] += timedelta(seconds=1)
    return live, clock, _cold_policy(live, clock, method)


def test_cold_plan_registers_without_any_model(cold, monkeypatch):
    live, clock, value = cold

    def prohibited(*_args, **_kwargs):
        raise AssertionError("model lookup is not part of a model-free plan")

    monkeypatch.setattr(counterfactual.comparison_registry, "_model", prohibited)
    monkeypatch.setattr(counterfactual.models, "inspect_provisional_candidate", prohibited)
    first = counterfactual.register_plan(live, value)
    assert first["created"] and first["timing_status"] == "before_start"
    assert first["current_model_status"] == "not_bound"
    assert first["protocol"]["model_binding"] == "none_at_freeze"
    assert first["protocol"]["candidate_model_id"] is None
    assert first["protocol"]["candidate_model_sha256"] is None
    assert first["protocol"]["main_strategy_probability_target"] is None
    assert first["protocol"]["current_model_use"] == "no_model_bound"
    event = live.ledger._read(counterfactual._EVENTS)[0]
    assert event["schema"] == "shadow_counterfactual_plan_v2"
    assert event["identity"]["model"] is None
    assert live.ledger._read(models._NAME) == []
    clock[0] += timedelta(minutes=1)
    assert not counterfactual.register_plan(live, value)["created"]
    assert counterfactual.read_plan(live, first["plan_id"])["current_model_status"] == "not_bound"


@pytest.mark.parametrize(
    "change",
    [
        {"candidate_model_id": "invented"},
        {"candidate_model_sha256": "0" * 64},
        {"main_strategy_probability_target": counterfactual._MAIN_TARGET},
        {"current_model_use": "descriptive_only_different_target"},
        {"model_binding": "registered_model"},
        {"q": 0.8},
    ],
)
def test_cold_plan_rejects_fake_model_or_probability(cold, change):
    live, _, value = cold
    with pytest.raises(ValueError):
        counterfactual.register_plan(live, {**value, **change})
    assert live.ledger._read(counterfactual._EVENTS) == []


def test_cold_plan_requires_explicit_binding(cold):
    live, _, value = cold
    value = {key: item for key, item in value.items() if key != "model_binding"}
    with pytest.raises(ValueError):
        counterfactual.register_plan(live, value)
    assert live.ledger._read(counterfactual._EVENTS) == []


def test_cold_interruption_recovers_before_start_only(cold, monkeypatch):
    live, clock, value = cold
    original = counterfactual.comparison_registry._sync
    failures = []

    def interrupted(ledger, name, check):
        if name == counterfactual._EVENTS and not failures:
            failures.append(True)
            raise OSError("synthetic cold interruption")
        return original(ledger, name, check)

    monkeypatch.setattr(counterfactual.comparison_registry, "_sync", interrupted)
    with pytest.raises(OSError, match="cold interruption"):
        counterfactual.register_plan(live, value)
    clock[0] += timedelta(minutes=1)
    resumed = counterfactual.register_plan(live, value)
    assert not resumed["created"] and resumed["current_model_status"] == "not_bound"
    assert datetime.fromisoformat(resumed["confirmation"]["confirmed_at"]) >= clock[0]
    assert len(live.ledger._read(counterfactual._EVENTS)) == 1


def test_cold_missing_observation_after_start_remains_unknown(cold, monkeypatch):
    live, clock, value = cold
    original = counterfactual.comparison_registry._sync

    def interrupted(ledger, name, check):
        if name == counterfactual._EVENTS:
            raise OSError("synthetic cold interruption")
        return original(ledger, name, check)

    monkeypatch.setattr(counterfactual.comparison_registry, "_sync", interrupted)
    with pytest.raises(OSError):
        counterfactual.register_plan(live, value)
    monkeypatch.setattr(counterfactual.comparison_registry, "_sync", original)
    clock[0] += timedelta(hours=3)
    with pytest.raises(ValueError, match="missing before start"):
        counterfactual.register_plan(live, value)
    event = live.ledger._read(counterfactual._EVENTS)[0]
    assert counterfactual.read_plan(live, event["plan_id"])["timing_status"] == "unknown"
    assert live.ledger._read(counterfactual._RECEIPTS) == []


def test_cold_dependency_change_after_receipt_never_confirms(cold, monkeypatch):
    live, _, value = cold
    original = counterfactual.comparison_registry._sync

    def change_after_receipt(ledger, name, check):
        original(ledger, name, check)
        if name == counterfactual._RECEIPTS:
            live.settings = live.settings.model_copy(update={"buy_threshold": 0.7})

    monkeypatch.setattr(counterfactual.comparison_registry, "_sync", change_after_receipt)
    with pytest.raises(ValueError, match="threshold differs"):
        counterfactual.register_plan(live, value)
    monkeypatch.setattr(counterfactual.comparison_registry, "_sync", original)
    event = live.ledger._read(counterfactual._EVENTS)[0]
    result = counterfactual.read_plan(live, event["plan_id"])
    assert result["current_model_status"] == "not_bound"
    assert result["current_configuration_status"] == "changed"
    assert result["timing_status"] == "unknown"
    assert result["durability_receipt"] is None
    assert result["unconfirmed_receipt"] is not None
    assert live.ledger._read(counterfactual._CONFIRMATIONS) == []
    live.settings = live.settings.model_copy(update={"buy_threshold": value["buy_threshold"]})
    with pytest.raises(ValueError, match="unconfirmed plan receipt cannot be recovered"):
        counterfactual.register_plan(live, value)


def test_later_model_publication_does_not_bind_cold_plan(completed_run):
    live, clock, _, run = completed_run
    method = live.ledger.add_method(name="cold-nav", hypothesis="synthetic", files={"x": "x"})
    clock[0] += timedelta(seconds=1)
    value = _cold_policy(live, clock, method)
    first = counterfactual.register_plan(live, value)
    path = live.ledger.root / f"{counterfactual._EVENTS}.jsonl"
    original = path.read_bytes()
    clock[0] += timedelta(minutes=1)
    model = models.publish_provisional_candidate(live, run["run_id"], POLICY)
    result = counterfactual.read_plan(live, first["plan_id"])
    assert model["model_id"] and result["current_model_status"] == "not_bound"
    assert result["protocol"] == first["protocol"]
    assert path.read_bytes() == original


def test_v1_and_cold_plan_keep_distinct_unmodified_identities(plan):
    live, clock, value = plan
    old = counterfactual.register_plan(live, value)
    path = live.ledger.root / f"{counterfactual._EVENTS}.jsonl"
    original = path.read_bytes()
    clock[0] += timedelta(minutes=1)
    new_value = {
        key: item
        for key, item in value.items()
        if key not in {"candidate_model_id", "candidate_model_sha256"}
    }
    new_value.update(
        schema_version="shadow_counterfactual_protocol_v2",
        model_binding="none_at_freeze",
        name="cold-second",
        frozen_at=clock[0].isoformat(),
    )
    new = counterfactual.register_plan(live, new_value)
    assert new["plan_id"] != old["plan_id"]
    assert path.read_bytes().startswith(original)
    assert counterfactual.read_plan(live, old["plan_id"])["protocol"] == old["protocol"]
    assert "model_binding" not in old["protocol"]


def test_rehashed_model_in_cold_event_is_rejected(cold):
    live, _, value = cold
    result = counterfactual.register_plan(live, value)
    path = live.ledger.root / f"{counterfactual._EVENTS}.jsonl"
    event = json.loads(path.read_text())
    event["identity"]["model"] = {"model_id": "invented"}
    event["plan_id"] = counterfactual._digest(event["identity"])
    event["event_sha256"] = counterfactual._digest(
        {key: item for key, item in event.items() if key != "event_sha256"}
    )
    path.write_text(json.dumps(event) + "\n")
    with pytest.raises(ValueError, match="invalid counterfactual plan ledger"):
        counterfactual.read_plan(live, result["plan_id"])
