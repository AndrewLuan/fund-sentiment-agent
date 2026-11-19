# 功能概述：以全合成账户、净值和计划验证共同影子只读发现。
# 主要职责：覆盖活动计划、停用配置、买入与赎回到账、证明丢失和专库损坏。
# 代码库关系：复用既有影子预测、固定期限退出及净值批次 fixture；
# 每项测试禁网，全部数据只写 pytest 临时目录，发现入口本身不产生场景或订单。

import json
import socket
import sqlite3
from datetime import datetime, timedelta

import pytest
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_paired_refresh import _capture
from test_shadow_counterfactual_exit import _entry, _ready_exit
from test_shadow_counterfactual_scenario import _tamper_cold_signal
from test_shadow_counterfactual_scenario import cold_setup as cold_setup
from test_shadow_counterfactual_scenario import setup as setup

from fund_research import shadow_counterfactual_discovery as discovery
from fund_research import shadow_counterfactual_exit as exits
from fund_research import shadow_counterfactual_protocol as plans
from fund_research import shadow_counterfactual_scenario as scenarios
from fund_research.paper import _offset


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic discovery attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


def _files(root):
    return {
        str(path.relative_to(root)): path.read_bytes() for path in root.rglob("*") if path.is_file()
    }


def test_active_plan_is_discovered_without_creating_scenario(setup):
    live, _, plan, model, _, prediction = setup
    before = _files(live.root)
    result = discovery.discover_shadow_counterfactuals(live)
    assert result["plan_ledger_status"] == result["scenario_ledger_status"] == "valid"
    assert result["exit_ledger_status"] == "valid"
    assert result["scenarios"] == []
    entry = result["plans"][0]
    assert entry["plan_id"] == plan["plan_id"]
    assert entry["window_status"] == "active" and entry["status"] == "verified"
    assert entry["candidate_model_id"] == model["model_id"]
    fund = next(item for item in entry["funds"] if item["fund_code"] == prediction.fund_code)
    assert fund["eligible_for_new_scenario"] is True
    assert fund["next_target_date"] == prediction.target_nav_date.isoformat()
    assert _files(live.root) == before


def test_cold_plan_and_entry_are_discovered(cold_setup):
    live, _, plan, _, _, _ = cold_setup
    initial = discovery.discover_shadow_counterfactuals(live)
    assert initial["plans"][0]["plan_id"] == plan["plan_id"]
    assert initial["plans"][0]["model_binding"] == "none_at_freeze"
    assert initial["plans"][0]["candidate_model_id"] is None
    assert initial["plans"][0]["current_model_status"] == "not_bound"
    assert any(fund["eligible_for_new_scenario"] for fund in initial["plans"][0]["funds"])
    entry = _entry(cold_setup)
    found = discovery.discover_shadow_counterfactuals(live)
    assert found["scenarios"][0]["scenario_key"] == entry["event"]["scenario_key"]
    assert found["scenarios"][0]["stage"] == "buy_settlement_pending"
    _tamper_cold_signal(live)
    damaged = discovery.discover_shadow_counterfactuals(live)["scenarios"][0]
    assert damaged["stage"] == "unknown"
    assert "model-free counterfactual signal proof invalid" in damaged["reason"]


def test_disabled_plan_and_pending_buy_are_visible(setup):
    live, _, _, _, _, _ = setup
    entry = _entry(setup)
    live.settings = live.settings.model_copy(update={"enabled": False})
    before = _files(live.root)
    result = discovery.discover_shadow_counterfactuals(live)
    assert result["forward_enabled"] is False
    assert all(not fund["eligible_for_new_scenario"] for fund in result["plans"][0]["funds"])
    scenario = result["scenarios"][0]
    assert scenario["scenario_key"] == entry["event"]["scenario_key"]
    assert scenario["stage"] == "buy_settlement_pending"
    assert scenario["buy_status"] == "pending"
    assert scenario["entry_timing_status"] == "within_deadline"
    assert _files(live.root) == before


def test_holding_exit_and_paid_states(setup):
    live, _, plan, _, _, prediction = setup
    entry = _entry(setup)
    key = entry["event"]["scenario_key"]
    exits.refresh_scenario(live, scenario_key=key, nav_batch=_capture(setup, "2026-05-19"))
    exits.refresh_scenario(live, scenario_key=key, nav_batch=_capture(setup, "2026-05-20"))
    holding = discovery.discover_shadow_counterfactuals(live)["scenarios"][0]
    rules = live.funds[prediction.fund_code].rules
    target = _offset(prediction.target_nav_date, plan["protocol"]["holding_sessions"], rules)
    assert holding["stage"] == "holding" and holding["planned_exit_date"] == target.isoformat()
    submission = exits._previous_session(target, rules)
    sold = exits.refresh_scenario(
        live, scenario_key=key, nav_batch=_capture(setup, submission.isoformat())
    )
    pending = discovery.discover_shadow_counterfactuals(live)["scenarios"][0]
    assert pending["stage"] == "exit_settlement_pending"
    assert pending["exit_order_id"] == sold["exit_order_id"]
    assert pending["exit_timing_status"] == "within_deadline"
    payment_day = _offset(target, rules.redemption_payment_sessions, rules)
    exits.refresh_scenario(
        live, scenario_key=key, nav_batch=_capture(setup, payment_day.isoformat())
    )
    paid = discovery.discover_shadow_counterfactuals(live)["scenarios"][0]
    assert paid["stage"] == "paid" and paid["exit_status"] == "paid"
    assert paid["account_totals_consistency"] == "not_verified"


@pytest.mark.parametrize("damage", ["units", "cost", "fee", "cash"])
def test_paid_with_damaged_position_or_account_is_unknown(setup, damage):
    live, _, plan, _, _, prediction = setup
    entry, key, batch = _ready_exit(setup)
    exits.refresh_scenario(live, scenario_key=key, nav_batch=batch)
    rules = live.funds[prediction.fund_code].rules
    target = _offset(prediction.target_nav_date, plan["protocol"]["holding_sessions"], rules)
    payment_day = _offset(target, rules.redemption_payment_sessions, rules)
    exits.refresh_scenario(
        live, scenario_key=key, nav_batch=_capture(setup, payment_day.isoformat())
    )
    with sqlite3.connect(entry["scenario_path"]) as db:
        account, raw = db.execute("SELECT id,state FROM accounts").fetchone()
        state = json.loads(raw)
        if damage == "units":
            state["lots"][0]["units"] = "1"
        elif damage == "cost":
            state["lots"][0]["cost_remaining_exact"] = "1"
        elif damage == "fee":
            state["fees_paid"] = "1"
        else:
            state["cash"] = "1"
        db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), account))
    result = discovery.discover_shadow_counterfactuals(live)
    assert result["discovery_complete"] is False
    assert result["scenarios"][0]["stage"] == "unknown"


def test_account_reservation_failure_retains_known_scenario(setup, monkeypatch):
    live, _, *_ = setup
    entry = _entry(setup)
    before = _files(live.root)

    def fail(*_args, **_kwargs):
        raise sqlite3.OperationalError("synthetic read-only account")

    monkeypatch.setattr(discovery.cases, "_reserve_account", fail)
    result = discovery.discover_shadow_counterfactuals(live)
    assert result["scenario_ledger_status"] == "valid"
    assert result["discovery_complete"] is False
    assert result["errors"]["account_reservation"]
    assert result["scenarios"][0]["scenario_key"] == entry["event"]["scenario_key"]
    assert result["scenarios"][0]["stage"] == "unknown"
    assert "synthetic read-only account" in result["scenarios"][0]["reason"]
    assert _files(live.root) == before


def test_expired_disabled_plan_with_missing_model_keeps_pending_scenario(setup):
    from datetime import datetime

    live, clock, plan, model, _, _ = setup
    entry = _entry(setup)
    live.settings = live.settings.model_copy(update={"enabled": False})
    (live.root / "provisional-trade-models" / f"{model['model_sha256']}.bin").unlink()
    clock[0] = datetime.fromisoformat(plan["protocol"]["end_date"] + "T00:00:00+08:00") + timedelta(
        days=1
    )
    result = discovery.discover_shadow_counterfactuals(live)
    assert result["plans"][0]["current_model_status"] == "unavailable"
    assert result["plans"][0]["window_status"] == "ended"
    assert result["scenarios"][0]["scenario_key"] == entry["event"]["scenario_key"]
    assert result["scenarios"][0]["stage"] == "buy_settlement_pending"


def test_source_and_configuration_change_preserve_existing_scenario(setup):
    live, _, _, _, _, _ = setup
    entry = _entry(setup)
    live.settings = live.settings.model_copy(update={"buy_threshold": 0.7})
    result = discovery.discover_shadow_counterfactuals(live)
    assert result["plans"][0]["current_configuration_status"] == "changed"
    assert all(not item["eligible_for_new_scenario"] for item in result["plans"][0]["funds"])
    assert result["scenarios"][0]["scenario_key"] == entry["event"]["scenario_key"]
    assert result["scenarios"][0]["stage"] == "buy_settlement_pending"


def test_unconfirmed_plan_and_damaged_ledger_report_unknown(setup):
    live, _, _, _, _, _ = setup
    (live.ledger.root / f"{plans._CONFIRMATIONS}.jsonl").unlink()
    result = discovery.discover_shadow_counterfactuals(live)
    assert result["plans"][0]["status"] == "unknown"
    assert all(not item["eligible_for_new_scenario"] for item in result["plans"][0]["funds"])
    path = live.ledger.root / f"{plans._EVENTS}.jsonl"
    event = json.loads(path.read_text())
    event["event_sha256"] = "0" * 64
    path.write_text(json.dumps(event) + "\n")
    result = discovery.discover_shadow_counterfactuals(live)
    assert result["plan_ledger_status"] == "invalid"
    assert result["errors"]["plans"]


def test_store_and_exit_proof_damage_are_not_reported_as_paid(setup):
    live, _, *_ = setup
    entry, key, batch = _ready_exit(setup)
    exits.refresh_scenario(live, scenario_key=key, nav_batch=batch)
    with sqlite3.connect(entry["scenario_path"]) as db:
        db.execute(
            "DELETE FROM requests WHERE request=?", (f"exit:{entry['event']['scenario_id']}",)
        )
    result = discovery.discover_shadow_counterfactuals(live)
    scenario = result["scenarios"][0]
    assert scenario["stage"] == "unknown"
    assert "exit order or request disappeared" in scenario["reason"]


def test_missing_scenario_store_is_explicit(setup):
    live, _, _, _, _, _ = setup
    entry = _entry(setup)
    from pathlib import Path

    Path(entry["scenario_path"]).unlink()
    scenario = discovery.discover_shadow_counterfactuals(live)["scenarios"][0]
    assert scenario["stage"] == "unknown" and scenario["reason"]


def test_ended_plan_retains_pending_scenario(setup):
    live, clock, plan, _, _, _ = setup
    _entry(setup)
    from datetime import datetime

    clock[0] = datetime.fromisoformat(plan["protocol"]["end_date"] + "T00:00:00+08:00") + timedelta(
        days=1
    )
    result = discovery.discover_shadow_counterfactuals(live)
    assert result["plans"][0]["window_status"] == "ended"
    assert result["scenarios"][0]["stage"] == "buy_settlement_pending"


def test_interrupted_entry_reports_real_deadline_without_writes(setup, monkeypatch):
    live, clock, plan, _, intent, prediction = setup
    original = scenarios._append

    def interrupted(ledger, name, record, check):
        if name == scenarios._RECEIPTS:
            raise OSError("synthetic interruption")
        return original(ledger, name, record, check)

    monkeypatch.setattr(scenarios, "_append", interrupted)
    with pytest.raises(OSError, match="synthetic interruption"):
        scenarios.create_scenario(
            live,
            plan_id=plan["plan_id"],
            intent_id=intent["event"]["intent_id"],
            prediction_id=prediction.prediction_id,
        )
    before = _files(live.root)
    entry = discovery.discover_shadow_counterfactuals(live)["scenarios"][0]
    assert entry["stage"] == "entry_incomplete" and entry["reason"] == "decision_receipt_missing"
    assert entry["entry_deadline_passed"] is False
    assert entry["intent_id"] == intent["event"]["intent_id"]
    assert entry["prediction_id"] == prediction.prediction_id
    assert entry["signal_id"] is None
    assert datetime.fromisoformat(entry["deadline"]) == prediction.deadline
    assert entry["recovery_status"] == "eligible_for_retry" and entry["recovery_reason"] is None
    assert _files(live.root) == before
    live.settings = live.settings.model_copy(update={"enabled": False})
    disabled = discovery.discover_shadow_counterfactuals(live)["scenarios"][0]
    assert disabled["recovery_status"] == "unknown"
    assert disabled["recovery_reason"] == "forward_disabled"
    live.settings = live.settings.model_copy(update={"enabled": True})
    source_hash = plans._source_hash
    monkeypatch.setattr(plans, "_source_hash", lambda: "0" * 64)
    changed = discovery.discover_shadow_counterfactuals(live)["scenarios"][0]
    assert changed["recovery_status"] == "unknown"
    assert changed["recovery_reason"] == "dependencies_changed"
    monkeypatch.setattr(plans, "_source_hash", source_hash)
    clock[0] = prediction.deadline + timedelta(seconds=1)
    expired = discovery.discover_shadow_counterfactuals(live)["scenarios"][0]
    assert expired["entry_deadline_passed"] and expired["stage"] == "unknown"
    assert (
        expired["recovery_status"] == "unknown" and expired["recovery_reason"] == "deadline_passed"
    )


def test_incomplete_entry_identifiers_allow_before_deadline_recovery(setup, monkeypatch):
    live, _, plan, _, intent, prediction = setup
    original = scenarios._create_buy_tx

    def interrupted(*_args, **_kwargs):
        raise OSError("synthetic transaction interruption")

    monkeypatch.setattr(scenarios, "_create_buy_tx", interrupted)
    with pytest.raises(OSError, match="synthetic transaction interruption"):
        scenarios.create_scenario(
            live,
            plan_id=plan["plan_id"],
            intent_id=intent["event"]["intent_id"],
            prediction_id=prediction.prediction_id,
        )
    entry = discovery.discover_shadow_counterfactuals(live)["scenarios"][0]
    assert entry["reason"] == "buy_order_missing"
    assert entry["recovery_status"] == "eligible_for_retry"
    monkeypatch.setattr(scenarios, "_create_buy_tx", original)
    result = scenarios.create_scenario(
        live,
        plan_id=entry["plan_id"],
        intent_id=entry["intent_id"],
        prediction_id=entry["prediction_id"],
        signal_id=entry["signal_id"],
    )
    assert result["status"] == "submitted"
    assert result["event"]["scenario_key"] == entry["scenario_key"]


def test_unbound_existing_store_is_unknown(setup, monkeypatch):
    live, _, plan, _, intent, prediction = setup
    original = scenarios._append

    def interrupted(ledger, name, record, check):
        if name == scenarios._BINDINGS:
            raise OSError("synthetic interruption")
        return original(ledger, name, record, check)

    monkeypatch.setattr(scenarios, "_append", interrupted)
    with pytest.raises(OSError, match="synthetic interruption"):
        scenarios.create_scenario(
            live,
            plan_id=plan["plan_id"],
            intent_id=intent["event"]["intent_id"],
            prediction_id=prediction.prediction_id,
        )
    entry = discovery.discover_shadow_counterfactuals(live)["scenarios"][0]
    assert entry["stage"] == "unknown" and "cannot be adopted" in entry["reason"]
    assert "intent_id" not in entry and "prediction_id" not in entry


def test_discovery_holds_read_only_scenario_transaction(setup, monkeypatch):
    live, _, *_ = setup
    _entry(setup)
    original = scenarios._read_order
    seen = []

    def inspect(path, event, binding, *, db=None):
        assert db is not None and db.in_transaction
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            db.execute("DELETE FROM requests")
        seen.append(True)
        return original(path, event, binding, db=db)

    monkeypatch.setattr(scenarios, "_read_order", inspect)
    assert (
        discovery.discover_shadow_counterfactuals(live)["scenarios"][0]["stage"]
        == "buy_settlement_pending"
    )
    assert seen == [True]


def test_exit_ledger_damage_is_exposed(setup):
    live, _, *_ = setup
    _, key, batch = _ready_exit(setup)
    exits.refresh_scenario(live, scenario_key=key, nav_batch=batch)
    path = live.ledger.root / f"{exits._EVENTS}.jsonl"
    event = json.loads(path.read_text())
    event["event_sha256"] = "0" * 64
    path.write_text(json.dumps(event) + "\n")
    result = discovery.discover_shadow_counterfactuals(live)
    assert result["exit_ledger_status"] == "invalid" and result["errors"]["exits"]
    assert result["scenarios"][0]["stage"] == "unknown"
