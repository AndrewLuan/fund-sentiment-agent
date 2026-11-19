"""以临时账本验证共同影子场景的预测证明、时序和幂等。

复用合成基金、模型及前向预测 fixture；断言主账户持仓不影响独立场景，
可选收益信号仅用于描述。测试不调用外部行情或真实交易。
"""

import json
import os
import shutil
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from test_provisional_candidate_selection import POLICY
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_paired_daily import setup as daily_setup

from fund_research import provisional_future_signal as signals
from fund_research import provisional_model_registry as models
from fund_research import sentiment_forecast_intent as forecasts
from fund_research import sentiment_input_registry as inputs
from fund_research import shadow_counterfactual_protocol as plans
from fund_research import shadow_counterfactual_scenario as scenarios
from fund_research.models import EvidenceInput, ForecastInput


@pytest.fixture
def setup(completed_run, tmp_path):
    live, clock, _, run = completed_run
    model = models.publish_provisional_candidate(live, run["run_id"], POLICY)
    method = live.ledger.add_method(
        name="daily paired fixture", hypothesis="test", files={"x": "x"}
    )
    for code, fund in list(live.funds.items()):
        live.funds[code] = fund.model_copy(update={"rule_sources": [f"synthetic-{code}"]})
    policy = {
        "name": "common-test",
        "frozen_at": clock[0].isoformat(),
        "start_at": (clock[0] + timedelta(hours=3)).isoformat(),
        "end_date": (clock[0] + timedelta(days=60)).date().isoformat(),
        "observation_cutoff": "20:45:00",
        "exit_submission_cutoff": "20:45:00",
        "nav_method_id": method.method_id,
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
    plan = plans.register_plan(live, policy)
    current = daily_setup.__wrapped__(completed_run, tmp_path)
    live, clock, _, _, model, intent, prediction = current

    def tick():
        clock[0] += timedelta(microseconds=1)
        return clock[0]

    live.clock = live.ledger.clock = live.paper.clock = tick
    return live, clock, plan, model, intent, prediction


@pytest.fixture
def cold_setup(completed_run):
    """用合成前向账本创建冻结在模型登记之前的 v2 计划与准时预测。"""
    live, clock, _, run = completed_run
    method = live.ledger.add_method(name="cold paired fixture", hypothesis="test", files={"x": "x"})
    for code, fund in list(live.funds.items()):
        live.funds[code] = fund.model_copy(update={"rule_sources": [f"synthetic-{code}"]})
    policy = {
        "schema_version": "shadow_counterfactual_protocol_v2",
        "model_binding": "none_at_freeze",
        "name": "cold-common-test",
        "frozen_at": clock[0].isoformat(),
        "start_at": (clock[0] + timedelta(hours=3)).isoformat(),
        "end_date": (clock[0] + timedelta(days=60)).date().isoformat(),
        "observation_cutoff": "20:45:00",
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
    assert live.ledger._read(models._NAME) == []
    plan = plans.register_plan(live, policy)
    clock[0] = datetime(2026, 5, 18, 20, 31, tzinfo=ZoneInfo("Asia/Shanghai"))

    def tick():
        clock[0] += timedelta(microseconds=1)
        return clock[0]

    live.clock = live.ledger.clock = live.paper.clock = tick

    def fetch(code):
        dates = pd.bdate_range(end=date(2026, 5, 18), periods=25)
        return pd.DataFrame(
            dict(
                fund_code=code,
                nav_date=dates,
                unit_nav=[1 + i * 0.01 for i in range(len(dates))],
                observed_at=clock[0].isoformat(),
                source="synthetic",
            )
        )

    live.fetcher = fetch
    live.cycle()
    cycle = json.loads((live.root / "cycle-latest.json").read_bytes())
    code = sorted(live.funds)[0]
    evidence = live.ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/cold-synthetic",
            content="合成观点",
            query="fixture",
            observed_at=clock[0],
            related_funds=[code],
        )
    )
    cutoff = clock[0] + timedelta(seconds=10)
    bundle = inputs.freeze_sentiment_inputs(
        live.ledger,
        live.paper,
        cycle_id=cycle["registry"]["cycle_id"],
        fund_code=code,
        method_id=method.method_id,
        evidence_ids=[evidence.evidence_id],
        information_cutoff=cutoff,
    )
    request = ForecastInput(
        fund_code=code,
        base_nav_date=cycle["base_nav_date"],
        target_nav_date=cycle["target_nav_date"],
        information_cutoff=cutoff,
        deadline=cycle["deadline"],
        p_up=0.8,
        method_id=method.method_id,
        evidence_ids=[evidence.evidence_id],
        data_snapshot_sha256=cycle["snapshot_sha256"],
        rationale="synthetic cold",
    )
    intent = forecasts.freeze_forecast_intent(
        live.ledger,
        live.paper,
        bundle_id=bundle["event"]["bundle_id"],
        request=request,
    )
    clock[0] = cutoff + timedelta(seconds=1)
    prediction = forecasts.add_sentiment_forecast(
        live.ledger,
        live.paper,
        intent_id=intent["event"]["intent_id"],
    )["prediction"]
    return live, clock, plan, run, intent, prediction


def test_no_signal_submits_once_and_late_retry_only_reads(setup):
    live, clock, plan, _, intent, prediction = setup
    with sqlite3.connect(live.paper.path) as db:
        main_before = db.execute("SELECT state FROM accounts WHERE id='sentiment'").fetchone()
    args = {
        "plan_id": plan["plan_id"],
        "intent_id": intent["event"]["intent_id"],
        "prediction_id": prediction.prediction_id,
    }
    first = scenarios.create_scenario(live, **args)
    assert first["status"] == "submitted"
    assert first["event"]["signal"]["status"] == "signal_missing"
    assert first["event"]["signal"]["probability"] is None
    assert first["order"]["side"] == "buy"
    assert first["order"]["amount"] == "1000.00"
    assert first["event"]["scenario"]["identity"]["strategy_account"] == "counterfactual"
    with sqlite3.connect(live.paper.path) as db:
        assert (
            db.execute("SELECT state FROM accounts WHERE id='sentiment'").fetchone() == main_before
        )
    again = scenarios.create_scenario(live, **args)
    assert again["order"]["order_id"] == first["order"]["order_id"]
    clock[0] = prediction.deadline + timedelta(minutes=2)
    late = scenarios.create_scenario(live, **args)
    assert late["order"]["order_id"] == first["order"]["order_id"]
    assert len(live.ledger._read(scenarios._EVENTS)) == 1


def test_cold_scenario_requires_no_signal_and_stays_unbound(cold_setup):
    live, _, plan, run, intent, prediction = cold_setup
    args = {
        "plan_id": plan["plan_id"],
        "intent_id": intent["event"]["intent_id"],
        "prediction_id": prediction.prediction_id,
    }
    with pytest.raises(ValueError, match="cannot accept a model signal"):
        scenarios.create_scenario(live, **args, signal_id="invented-signal")
    assert live.ledger._read(scenarios._EVENTS) == []
    first = scenarios.create_scenario(live, **args)
    assert first["status"] == "submitted"
    assert first["event"]["signal"] == {
        "status": "model_not_bound",
        "signal_id": None,
        "probability": None,
        "source": None,
    }
    assert first["order"]["side"] == "buy"
    before = (live.ledger.root / f"{scenarios._EVENTS}.jsonl").read_bytes()
    later_model = models.publish_provisional_candidate(live, run["run_id"], POLICY)
    assert later_model["model_id"]
    assert plans.read_plan(live, plan["plan_id"])["current_model_status"] == "not_bound"
    again = scenarios.create_scenario(live, **args)
    assert again["order"]["order_id"] == first["order"]["order_id"]
    assert (live.ledger.root / f"{scenarios._EVENTS}.jsonl").read_bytes() == before
    with pytest.raises(ValueError, match="cannot accept a model signal"):
        scenarios.create_scenario(live, **args, signal_id="later-signal")


def test_cold_scenario_after_deadline_not_created(cold_setup):
    live, clock, plan, _, intent, prediction = cold_setup
    clock[0] = prediction.deadline + timedelta(seconds=1)
    with pytest.raises(ValueError, match="eligibility"):
        scenarios.create_scenario(
            live,
            plan_id=plan["plan_id"],
            intent_id=intent["event"]["intent_id"],
            prediction_id=prediction.prediction_id,
        )
    assert live.ledger._read(scenarios._EVENTS) == []


def test_cold_scenario_respects_disabled_configuration(cold_setup):
    live, _, plan, _, intent, prediction = cold_setup
    args = {
        "plan_id": plan["plan_id"],
        "intent_id": intent["event"]["intent_id"],
        "prediction_id": prediction.prediction_id,
    }
    live.settings = live.settings.model_copy(update={"enabled": False})
    with pytest.raises(ValueError, match="forward configuration is disabled"):
        scenarios.create_scenario(live, **args)
    assert live.ledger._read(scenarios._EVENTS) == []
    live.settings = live.settings.model_copy(update={"enabled": True})
    assert scenarios.create_scenario(live, **args)["status"] == "submitted"


def _tamper_cold_signal(live):
    event_path = live.ledger.root / f"{scenarios._EVENTS}.jsonl"
    event = json.loads(event_path.read_text())
    event["signal"]["probability"] = 0.9
    event["event_sha256"] = scenarios.directories._digest(
        {key: value for key, value in event.items() if key != "event_sha256"}
    )
    event_path.write_text(json.dumps(event) + "\n")
    observation_hash = None
    for name in (
        scenarios._RECEIPTS,
        scenarios._BINDINGS,
        scenarios._OBSERVATIONS,
        scenarios._CONFIRMATIONS,
    ):
        path = live.ledger.root / f"{name}.jsonl"
        row = json.loads(path.read_text())
        row["event_sha256"] = event["event_sha256"]
        if name == scenarios._CONFIRMATIONS:
            row["observation_sha256"] = observation_hash
        row["sha256"] = scenarios.directories._digest(
            {k: v for k, v in row.items() if k != "sha256"}
        )
        if name == scenarios._OBSERVATIONS:
            observation_hash = row["sha256"]
        path.write_text(json.dumps(row) + "\n")


def test_rehashed_cold_scenario_cannot_gain_probability(cold_setup):
    live, _, plan, _, intent, prediction = cold_setup
    args = {
        "plan_id": plan["plan_id"],
        "intent_id": intent["event"]["intent_id"],
        "prediction_id": prediction.prediction_id,
    }
    scenarios.create_scenario(live, **args)
    _tamper_cold_signal(live)
    with pytest.raises(ValueError, match="model-free counterfactual signal proof invalid"):
        scenarios.create_scenario(live, **args)


def test_signal_is_description_even_when_gate_would_hold(setup):
    live, _, plan, model, intent, prediction = setup
    signal = signals.freeze_provisional_profit_signal(
        live,
        model_id=model["model_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    result = scenarios.create_scenario(
        live,
        plan_id=plan["plan_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
        signal_id=signal["signal_id"],
    )
    assert result["status"] == "submitted"
    assert result["event"]["signal"]["status"] == "signal_available"
    assert result["event"]["signal"]["probability"] == signal["result"]["net_profit_probability"]
    assert result["event"]["signal"]["source"]["event_sha256"] == signal["event_sha256"]
    assert plan["protocol"]["current_model_use"] == "descriptive_only_different_target"
    again = scenarios.create_scenario(
        live,
        plan_id=plan["plan_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
        signal_id=signal["signal_id"],
    )
    assert again["order"]["order_id"] == result["order"]["order_id"]
    (live.ledger.root / f"{signals._NAME}.jsonl").unlink()
    with pytest.raises(ValueError):
        scenarios.create_scenario(
            live,
            plan_id=plan["plan_id"],
            intent_id=intent["event"]["intent_id"],
            prediction_id=prediction.prediction_id,
            signal_id=signal["signal_id"],
        )


def test_missing_plan_receipt_rejects_scenario(setup):
    live, _, plan, _, intent, prediction = setup
    (live.ledger.root / f"{plans._RECEIPTS}.jsonl").unlink()
    (live.ledger.root / f"{plans._CONFIRMATIONS}.jsonl").unlink()
    with pytest.raises(ValueError, match="plan observation unavailable"):
        scenarios.create_scenario(
            live,
            plan_id=plan["plan_id"],
            intent_id=intent["event"]["intent_id"],
            prediction_id=prediction.prediction_id,
        )
    assert live.ledger._read(scenarios._EVENTS) == []


def test_unconfirmed_plan_receipt_rejects_scenario(setup):
    live, _, plan, _, intent, prediction = setup
    (live.ledger.root / f"{plans._CONFIRMATIONS}.jsonl").unlink()
    with pytest.raises(ValueError, match="plan observation unavailable"):
        scenarios.create_scenario(
            live,
            plan_id=plan["plan_id"],
            intent_id=intent["event"]["intent_id"],
            prediction_id=prediction.prediction_id,
        )
    assert live.ledger._read(scenarios._EVENTS) == []


def test_no_scene_created_after_cutoff(setup):
    live, clock, plan, _, intent, prediction = setup
    clock[0] = prediction.deadline + timedelta(seconds=1)
    with pytest.raises(ValueError, match="eligibility"):
        scenarios.create_scenario(
            live,
            plan_id=plan["plan_id"],
            intent_id=intent["event"]["intent_id"],
            prediction_id=prediction.prediction_id,
        )
    assert live.ledger._read(scenarios._EVENTS) == []


def test_crossing_cutoff_during_observation_remains_unknown(setup, monkeypatch):
    live, clock, plan, _, intent, prediction = setup
    original = scenarios.registry._sync

    def sync(ledger, name, check):
        original(ledger, name, check)
        if name == scenarios._OBSERVATIONS:
            clock[0] = prediction.deadline + timedelta(seconds=1)

    monkeypatch.setattr(scenarios.registry, "_sync", sync)
    args = {
        "plan_id": plan["plan_id"],
        "intent_id": intent["event"]["intent_id"],
        "prediction_id": prediction.prediction_id,
    }
    result = scenarios.create_scenario(live, **args)
    assert result["status"] == "timing_unknown"
    assert result["order_confirmation"] is None
    again = scenarios.create_scenario(live, **args)
    assert again["status"] == "timing_unknown"
    assert again["order"]["order_id"] == result["order"]["order_id"]
    assert live.ledger._read(scenarios._CONFIRMATIONS) == []


def test_unbound_store_after_crash_is_not_adopted(setup, monkeypatch):
    live, _, plan, _, intent, prediction = setup
    original = scenarios._append

    def interrupted(ledger, name, record, check):
        if name == scenarios._BINDINGS:
            raise OSError("synthetic interruption")
        return original(ledger, name, record, check)

    monkeypatch.setattr(scenarios, "_append", interrupted)
    args = {
        "plan_id": plan["plan_id"],
        "intent_id": intent["event"]["intent_id"],
        "prediction_id": prediction.prediction_id,
    }
    with pytest.raises(OSError, match="synthetic interruption"):
        scenarios.create_scenario(live, **args)
    with pytest.raises(ValueError, match="cannot be adopted"):
        scenarios.create_scenario(live, **args)


def test_observed_order_missing_does_not_create_replacement(setup):
    live, _, plan, _, intent, prediction = setup
    args = dict(
        plan_id=plan["plan_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    first = scenarios.create_scenario(live, **args)
    path = first["scenario_path"]
    account = first["event"]["scenario_id"]
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM requests WHERE account=?", (account,))
        db.execute("DELETE FROM accounts WHERE id=?", (account,))
    before = open(path, "rb").read()
    with pytest.raises(ValueError, match="observed counterfactual order unavailable"):
        scenarios.create_scenario(live, **args)
    assert open(path, "rb").read() == before
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT state FROM accounts WHERE id=?", (account,)).fetchone() is None


def test_signal_rechecked_after_main_account_is_reserved(setup, completed_run, monkeypatch):
    live, _, plan, model, intent, prediction = setup
    signal = signals.freeze_provisional_profit_signal(
        live,
        model_id=model["model_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    synthetic = completed_run[2]
    original = scenarios.cases._reserve_account
    calls = []

    @contextmanager
    def change_before_scenario_lock(session):
        calls.append(True)
        if len(calls) == 2:
            synthetic[0]["final_profit_exact"] = "-2"
        with original(session) as reserved:
            yield reserved

    monkeypatch.setattr(scenarios.cases, "_reserve_account", change_before_scenario_lock)
    result = scenarios.create_scenario(
        live,
        plan_id=plan["plan_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
        signal_id=signal["signal_id"],
    )
    assert result["status"] == "submitted"
    assert result["event"]["signal"]["status"] == "model_unavailable"
    assert result["event"]["signal"]["probability"] is None
    assert (
        models.inspect_provisional_candidate(live, model["model_id"])["status"]
        == "training_case_changed"
    )


def test_existing_order_is_read_only_after_configuration_change(setup):
    live, _, plan, _, intent, prediction = setup
    args = dict(
        plan_id=plan["plan_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    first = scenarios.create_scenario(live, **args)
    before = open(first["scenario_path"], "rb").read()
    ledger = {p: p.read_bytes() for p in live.ledger.root.glob("*.jsonl")}
    live.settings = live.settings.model_copy(update={"buy_threshold": 0.7})
    result = scenarios.create_scenario(live, **args)
    assert result["order"]["order_id"] == first["order"]["order_id"]
    assert result["current_configuration_status"] == "changed"
    assert open(first["scenario_path"], "rb").read() == before
    assert {p: p.read_bytes() for p in live.ledger.root.glob("*.jsonl")} == ledger


def test_existing_order_is_read_only_after_scenario_source_change(setup, monkeypatch):
    live, _, plan, _, intent, prediction = setup
    args = dict(
        plan_id=plan["plan_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    first = scenarios.create_scenario(live, **args)
    before = open(first["scenario_path"], "rb").read()
    monkeypatch.setattr(scenarios, "_source_hash", lambda: "0" * 64)
    result = scenarios.create_scenario(live, **args)
    assert result["order"]["order_id"] == first["order"]["order_id"]
    assert result["scenario_source_status"] == "changed"
    assert open(first["scenario_path"], "rb").read() == before


def test_replacement_between_file_check_and_sqlite_open_is_rejected(setup, tmp_path, monkeypatch):
    live, _, plan, _, intent, prediction = setup
    args = dict(
        plan_id=plan["plan_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    first = scenarios.create_scenario(live, **args)
    path = first["scenario_path"]
    replacement = tmp_path / "replacement.sqlite3"
    shutil.copyfile(path, replacement)
    before = replacement.read_bytes()
    connect = sqlite3.connect
    swaps = []

    def replace_during_open(database, *args, **kwargs):
        if "shadow-counterfactual" in str(database) and "mode=rw" in str(database) and not swaps:
            os.replace(replacement, path)
            swaps.append(True)
        return connect(database, *args, **kwargs)

    monkeypatch.setattr(scenarios.sqlite3, "connect", replace_during_open)
    with pytest.raises(ValueError, match="store identity changed"):
        scenarios.create_scenario(live, **args)
    assert swaps
    assert open(path, "rb").read() == before


def test_replacement_during_order_transaction_rolls_back(setup, tmp_path, monkeypatch):
    live, _, plan, _, intent, prediction = setup
    args = dict(
        plan_id=plan["plan_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    original = scenarios._create_buy_tx
    replacement = tmp_path / "replacement.sqlite3"

    def replace_after_write(db, event, clock):
        order = original(db, event, clock)
        path = live.root / "shadow-counterfactual" / f"{event['scenario_id']}.sqlite3"
        shutil.copyfile(path, replacement)
        os.replace(replacement, path)
        return order

    monkeypatch.setattr(scenarios, "_create_buy_tx", replace_after_write)
    with pytest.raises(ValueError, match="store identity changed"):
        scenarios.create_scenario(live, **args)
    with sqlite3.connect(next((live.root / "shadow-counterfactual").glob("*.sqlite3"))) as db:
        assert db.execute("SELECT COUNT(*) FROM accounts").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 0


def test_interrupted_buy_transaction_recovers_without_partial_account(setup, monkeypatch):
    live, _, plan, _, intent, prediction = setup
    args = dict(
        plan_id=plan["plan_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    original = scenarios.paper.PaperStore._submit_order_tx

    def interrupted(*_args, **_kwargs):
        raise OSError("synthetic order interruption")

    monkeypatch.setattr(scenarios.paper.PaperStore, "_submit_order_tx", interrupted)
    with pytest.raises(OSError, match="synthetic order interruption"):
        scenarios.create_scenario(live, **args)
    path = next((live.root / "shadow-counterfactual").glob("*.sqlite3"))
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM scenarios").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM accounts").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 0
    monkeypatch.setattr(scenarios.paper.PaperStore, "_submit_order_tx", original)
    assert scenarios.create_scenario(live, **args)["status"] == "submitted"


def test_disabled_configuration_rejects_new_scenario(setup):
    live, _, plan, _, intent, prediction = setup
    live.settings = live.settings.model_copy(update={"enabled": False})
    with pytest.raises(ValueError, match="forward configuration is disabled"):
        scenarios.create_scenario(
            live,
            plan_id=plan["plan_id"],
            intent_id=intent["event"]["intent_id"],
            prediction_id=prediction.prediction_id,
        )
    assert live.ledger._read(scenarios._EVENTS) == []
    assert not (live.root / "shadow-counterfactual").exists()


def test_disabled_configuration_reads_existing_order_without_writes(setup):
    live, _, plan, _, intent, prediction = setup
    args = dict(
        plan_id=plan["plan_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    first = scenarios.create_scenario(live, **args)
    before = open(first["scenario_path"], "rb").read()
    ledger = {p: p.read_bytes() for p in live.ledger.root.glob("*.jsonl")}
    live.settings = live.settings.model_copy(update={"enabled": False})
    result = scenarios.create_scenario(live, **args)
    assert result["status"] == "submitted"
    assert result["forward_enabled"] is False
    assert result["order"]["order_id"] == first["order"]["order_id"]
    assert open(first["scenario_path"], "rb").read() == before
    assert {p: p.read_bytes() for p in live.ledger.root.glob("*.jsonl")} == ledger


def test_disabling_during_buy_transaction_rolls_back(setup, monkeypatch):
    live, _, plan, _, intent, prediction = setup
    args = dict(
        plan_id=plan["plan_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    original = scenarios._create_buy_tx

    def disable_after_order(db, event, clock):
        order = original(db, event, clock)
        live.settings = live.settings.model_copy(update={"enabled": False})
        return order

    monkeypatch.setattr(scenarios, "_create_buy_tx", disable_after_order)
    with pytest.raises(ValueError, match="forward configuration is disabled"):
        scenarios.create_scenario(live, **args)
    path = next((live.root / "shadow-counterfactual").glob("*.sqlite3"))
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM scenarios").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM accounts").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 0
    assert live.ledger._read(scenarios._OBSERVATIONS) == []
    monkeypatch.setattr(scenarios, "_create_buy_tx", original)
    live.settings = live.settings.model_copy(update={"enabled": True})
    assert scenarios.create_scenario(live, **args)["status"] == "submitted"


def test_disabling_after_event_prevents_new_receipt_or_store(setup, monkeypatch):
    live, _, plan, _, intent, prediction = setup
    original = scenarios.registry._sync

    def disable_after_event(ledger, name, check):
        original(ledger, name, check)
        if name == scenarios._EVENTS:
            live.settings = live.settings.model_copy(update={"enabled": False})

    monkeypatch.setattr(scenarios.registry, "_sync", disable_after_event)
    with pytest.raises(ValueError, match="forward configuration is disabled"):
        scenarios.create_scenario(
            live,
            plan_id=plan["plan_id"],
            intent_id=intent["event"]["intent_id"],
            prediction_id=prediction.prediction_id,
        )
    assert len(live.ledger._read(scenarios._EVENTS)) == 1
    assert live.ledger._read(scenarios._RECEIPTS) == []
    assert not (live.root / "shadow-counterfactual").exists()
