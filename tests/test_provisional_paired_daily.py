"""用真实项目合成账本验证双臂动作的冻结、原子提交和恢复。"""

import json
import sqlite3
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from test_provisional_candidate_selection import POLICY
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_policy import policy as policy_template

from fund_research import provisional_comparison_registry as registry
from fund_research import provisional_future_signal as signals
from fund_research import provisional_model_registry as models
from fund_research import provisional_paired_control as control
from fund_research import provisional_paired_daily as daily
from fund_research import provisional_paired_store as paired
from fund_research import sentiment_forecast_intent as forecasts
from fund_research import sentiment_input_registry as inputs
from fund_research.models import EvidenceInput, ForecastInput


@pytest.fixture
def setup(completed_run, tmp_path):
    live, clock, _, run = completed_run
    model = models.publish_provisional_candidate(live, run["run_id"], POLICY)
    method = live.ledger.add_method(
        name="daily paired fixture", hypothesis="test", files={"x": "x"}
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
            code: {"initial_budget": "1000", "rules": fund.rules.model_dump(mode="json")}
            for code, fund in sorted(live.funds.items())
        },
        min_net_profit_probability=1.0,
    )
    protocol = registry.register(live, policy)
    clock[0] += timedelta(microseconds=1)
    original_clocks = live.clock, live.ledger.clock, live.paper.clock

    def tick():
        clock[0] += timedelta(microseconds=1)
        return clock[0]

    live.clock = live.ledger.clock = live.paper.clock = tick
    try:
        initialized = control.initialize_comparison(live, policy)
    finally:
        live.clock, live.ledger.clock, live.paper.clock = original_clocks
    path = live.root / "provisional-paired" / f"{protocol['protocol_id']}.sqlite3"
    assert initialized["paired_path"] == str(path)
    clock[0] = datetime(2026, 5, 18, 20, 31, tzinfo=ZoneInfo("Asia/Shanghai"))

    def fetch(code):
        dates = pd.bdate_range(end=date(2026, 5, 18), periods=25)
        return pd.DataFrame(
            dict(
                fund_code=code,
                nav_date=dates,
                unit_nav=[1 + index * 0.01 for index in range(len(dates))],
                observed_at=clock[0].isoformat(),
                source="synthetic",
            )
        )

    live.fetcher = fetch
    live.cycle()
    cycle = json.loads((live.root / "cycle-latest.json").read_bytes())
    clock[0] += timedelta(seconds=1)
    code = sorted(live.funds)[0]
    evidence = live.ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/synthetic",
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
    clock[0] += timedelta(seconds=1)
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
        rationale="synthetic",
    )
    intent = forecasts.freeze_forecast_intent(
        live.ledger, live.paper, bundle_id=bundle["event"]["bundle_id"], request=request
    )
    clock[0] = cutoff + timedelta(seconds=1)
    prediction = forecasts.add_sentiment_forecast(
        live.ledger, live.paper, intent_id=intent["event"]["intent_id"]
    )["prediction"]
    clock[0] += timedelta(seconds=1)
    return live, clock, path, protocol, model, intent, prediction


def test_two_arms_apply_atomically_and_retry_after_deadline(setup):
    live, clock, path, protocol, model, intent, prediction = setup
    signal = signals.freeze_provisional_profit_signal(
        live,
        model_id=model["model_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    clock[0] += timedelta(seconds=1)
    frozen = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
        signal_id=signal["signal_id"],
    )
    assert frozen["decision"]["comparison"]["baseline_action"] == "buy"
    assert frozen["decision"]["comparison"]["candidate_action"] == "hold"
    clock[0] += timedelta(seconds=1)
    result = daily.apply_decision(live, path, decision_id=frozen["decision_id"])
    assert result["status"] == "applied"
    assert result["identity_authentication"] == "local_controlled_records"
    assert result["arms"]["baseline"]["advice"]["status"] == "submitted"
    assert result["arms"]["candidate"]["advice"]["status"] == "hold"
    clock[0] = prediction.deadline + timedelta(minutes=1)
    repeated = daily.apply_decision(live, path, decision_id=frozen["decision_id"])
    assert repeated["created"] is False
    assert repeated["identity_authentication"] == "local_controlled_records"
    assert repeated["arms"] == result["arms"]


def test_caller_declared_account_cannot_freeze_action_or_skip(setup, tmp_path):
    live, _, _, protocol, _, intent, prediction = setup
    legacy = tmp_path / "legacy.sqlite3"
    after_observation = datetime.fromisoformat(
        protocol["durability_receipt"]["observed_at"]
    ) + timedelta(microseconds=1)
    paired.initialize(
        legacy,
        protocol=protocol["protocol"],
        protocol_event_id=protocol["event_id"],
        protocol_event_sha256=protocol["event_sha256"],
        clock=lambda: after_observation,
    )
    with pytest.raises(ValueError, match="outside its controlled path"):
        daily.freeze_action(
            live,
            legacy,
            protocol_id=protocol["protocol_id"],
            intent_id=intent["event"]["intent_id"],
            prediction_id=prediction.prediction_id,
        )
    with pytest.raises(ValueError, match="outside its controlled path"):
        daily.freeze_skip(
            live,
            legacy,
            protocol_id=protocol["protocol_id"],
            fund_code=prediction.fund_code,
            target_date=prediction.target_nav_date,
            reason="synthetic missing input",
        )
    assert not live.ledger._read(daily._EVENTS)


def test_binding_loss_blocks_new_order_but_completed_result_remains_readable(setup):
    live, clock, path, protocol, _, intent, prediction = setup
    frozen = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    clock[0] += timedelta(seconds=1)
    bindings = live.ledger.root / f"{control._BINDINGS}.jsonl"
    original = bindings.read_bytes()
    bindings.write_bytes(b"")
    with pytest.raises(ValueError, match="binding unavailable"):
        daily.apply_decision(live, path, decision_id=frozen["decision_id"])
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 0
    bindings.write_bytes(original)
    result = daily.apply_decision(live, path, decision_id=frozen["decision_id"])
    assert result["identity_authentication"] == "local_controlled_records"
    bindings.write_bytes(b"")
    clock[0] = prediction.deadline + timedelta(seconds=1)
    recovered = daily.apply_decision(live, path, decision_id=frozen["decision_id"])
    assert recovered["created"] is False
    assert recovered["identity_authentication"] == "unknown"
    assert recovered["arms"] == result["arms"]
    assert bindings.read_bytes() == b""


def test_copied_account_recovers_history_without_authenticating_or_creating_actions(
    setup, tmp_path
):
    live, clock, path, protocol, _, intent, prediction = setup
    frozen = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    clock[0] += timedelta(seconds=1)
    result = daily.apply_decision(live, path, decision_id=frozen["decision_id"])
    copied_path = tmp_path / "copied-paired.sqlite3"
    with sqlite3.connect(path) as source, sqlite3.connect(copied_path) as destination:
        source.backup(destination)
    with sqlite3.connect(copied_path) as db:
        before = list(db.iterdump())
    bindings = live.ledger._read(control._BINDINGS)

    clock[0] = prediction.deadline + timedelta(seconds=1)
    recovered = daily.apply_decision(live, copied_path, decision_id=frozen["decision_id"])
    assert recovered["created"] is False
    assert recovered["identity_authentication"] == "unknown"
    assert recovered["arms"] == result["arms"]
    with sqlite3.connect(copied_path) as db:
        assert list(db.iterdump()) == before
    assert live.ledger._read(control._BINDINGS) == bindings

    with pytest.raises(ValueError, match="outside its controlled path"):
        daily.freeze_skip(
            live,
            copied_path,
            protocol_id=protocol["protocol_id"],
            fund_code=prediction.fund_code,
            target_date=prediction.target_nav_date,
            reason="synthetic copied account",
        )


def test_historical_binding_remains_identified_when_current_dependencies_change(setup, monkeypatch):
    live, clock, path, protocol, _, intent, prediction = setup
    frozen = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    clock[0] += timedelta(seconds=1)
    result = daily.apply_decision(live, path, decision_id=frozen["decision_id"])
    original = registry._with_current_status

    def changed(*args, **kwargs):
        status = original(*args, **kwargs)
        status["current_source_status"] = "changed"
        status["current_model_status"] = "unavailable"
        return status

    monkeypatch.setattr(registry, "_with_current_status", changed)
    clock[0] = prediction.deadline + timedelta(seconds=1)
    recovered = daily.apply_decision(live, path, decision_id=frozen["decision_id"])
    assert recovered["created"] is False
    assert recovered["identity_authentication"] == "local_controlled_records"
    assert recovered["arms"] == result["arms"]


def test_control_failure_before_commit_rolls_back_both_arms(setup, monkeypatch):
    live, clock, path, protocol, _, intent, prediction = setup
    frozen = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    clock[0] += timedelta(seconds=1)
    original = control.verify_controlled_binding
    calls = []

    def fail_before_commit(*args, **kwargs):
        calls.append(True)
        if len(calls) == 2:
            raise OSError("synthetic control interruption")
        return original(*args, **kwargs)

    monkeypatch.setattr(control, "verify_controlled_binding", fail_before_commit)
    with pytest.raises(OSError, match="synthetic control interruption"):
        daily.apply_decision(live, path, decision_id=frozen["decision_id"])
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 0
        for (raw,) in db.execute("SELECT state FROM accounts"):
            state = json.loads(raw)
            assert not state["orders"] and not state.get("advices")
    monkeypatch.setattr(control, "verify_controlled_binding", original)
    assert (
        daily.apply_decision(live, path, decision_id=frozen["decision_id"])["status"] == "applied"
    )


@pytest.mark.parametrize("model_status", ["unavailable", "changed", "training_case_changed"])
def test_unavailable_model_falls_back_to_nav_even_with_a_saved_signal(
    setup, monkeypatch, model_status
):
    live, clock, path, protocol, model, intent, prediction = setup
    signal = signals.freeze_provisional_profit_signal(
        live,
        model_id=model["model_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    clock[0] += timedelta(seconds=1)
    original = registry._with_current_status

    def unavailable(*args, **kwargs):
        result = original(*args, **kwargs)
        result["current_model_status"] = model_status
        return result

    monkeypatch.setattr(registry, "_with_current_status", unavailable)
    frozen = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
        signal_id=signal["signal_id"],
    )
    decision = frozen["decision"]["comparison"]
    assert decision["signal_status"] == "model_unavailable"
    assert decision["baseline_action"] == decision["candidate_action"] == "buy"
    clock[0] += timedelta(seconds=1)
    result = daily.apply_decision(live, path, decision_id=frozen["decision_id"])
    assert {arm["advice"]["status"] for arm in result["arms"].values()} == {"submitted"}


def test_model_loss_after_signal_freeze_blocks_previously_fixed_q_action(setup, monkeypatch):
    live, clock, path, protocol, model, intent, prediction = setup
    signal = signals.freeze_provisional_profit_signal(
        live,
        model_id=model["model_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    clock[0] += timedelta(seconds=1)
    frozen = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
        signal_id=signal["signal_id"],
    )
    assert frozen["decision"]["comparison"]["signal_status"] == "signal_available"
    clock[0] += timedelta(seconds=1)
    original = registry._with_current_status

    def unavailable(*args, **kwargs):
        result = original(*args, **kwargs)
        result["current_model_status"] = "unavailable"
        return result

    monkeypatch.setattr(registry, "_with_current_status", unavailable)
    with pytest.raises(ValueError, match="dependencies changed"):
        daily.apply_decision(live, path, decision_id=frozen["decision_id"])
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 0


def test_model_loss_at_final_control_check_rolls_back_q_action(setup, monkeypatch):
    live, clock, path, protocol, model, intent, prediction = setup
    signal = signals.freeze_provisional_profit_signal(
        live,
        model_id=model["model_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    clock[0] += timedelta(seconds=1)
    frozen = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
        signal_id=signal["signal_id"],
    )
    clock[0] += timedelta(seconds=1)
    original = control.verify_controlled_binding
    calls = []

    def model_lost(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(True)
        if len(calls) == 2:
            result["protocol"]["current_model_status"] = "unavailable"
        return result

    monkeypatch.setattr(control, "verify_controlled_binding", model_lost)
    with pytest.raises(ValueError, match="dependencies changed"):
        daily.apply_decision(live, path, decision_id=frozen["decision_id"])
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 0


def test_transaction_failure_rolls_back_both_arms(setup, monkeypatch):
    live, clock, path, protocol, _, intent, prediction = setup
    frozen = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    clock[0] += timedelta(seconds=1)
    original = daily._execute_arm
    called = []

    def fail_second(*args):
        called.append(args[3])
        result = original(*args)
        if len(called) == 2:
            raise OSError("synthetic interrupt")
        return result

    monkeypatch.setattr(daily, "_execute_arm", fail_second)
    with pytest.raises(OSError, match="synthetic interrupt"):
        daily.apply_decision(live, path, decision_id=frozen["decision_id"])
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 0
        for (raw,) in db.execute("SELECT state FROM accounts"):
            state = json.loads(raw)
            assert not state["orders"] and not state.get("advices")


def test_missing_signal_keeps_both_nav_actions(setup):
    live, clock, path, protocol, _, intent, prediction = setup
    frozen = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    assert frozen["decision"]["comparison"]["signal_status"] == "signal_missing"
    clock[0] += timedelta(seconds=1)
    result = daily.apply_decision(live, path, decision_id=frozen["decision_id"])
    assert {value["advice"]["status"] for value in result["arms"].values()} == {"submitted"}


def _prediction_for_second_fund(setup):
    live, clock, _, _, _, intent, _ = setup
    cycle = json.loads((live.root / "cycle-latest.json").read_bytes())
    code = sorted(live.funds)[1]
    method_id = intent["request"].method_id
    clock[0] += timedelta(seconds=1)
    evidence = live.ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/second",
            content="另一只合成基金",
            query="fixture",
            observed_at=clock[0],
            related_funds=[code],
        )
    )
    cutoff = clock[0] + timedelta(seconds=3)
    bundle = inputs.freeze_sentiment_inputs(
        live.ledger,
        live.paper,
        cycle_id=cycle["registry"]["cycle_id"],
        fund_code=code,
        method_id=method_id,
        evidence_ids=[evidence.evidence_id],
        information_cutoff=cutoff,
    )
    clock[0] += timedelta(seconds=1)
    request = ForecastInput(
        fund_code=code,
        base_nav_date=cycle["base_nav_date"],
        target_nav_date=cycle["target_nav_date"],
        information_cutoff=cutoff,
        deadline=cycle["deadline"],
        p_up=0.8,
        method_id=method_id,
        evidence_ids=[evidence.evidence_id],
        data_snapshot_sha256=cycle["snapshot_sha256"],
        rationale="synthetic second fund",
    )
    second_intent = forecasts.freeze_forecast_intent(
        live.ledger, live.paper, bundle_id=bundle["event"]["bundle_id"], request=request
    )
    clock[0] = cutoff + timedelta(seconds=1)
    prediction = forecasts.add_sentiment_forecast(
        live.ledger, live.paper, intent_id=second_intent["event"]["intent_id"]
    )["prediction"]
    clock[0] += timedelta(seconds=1)
    return second_intent, prediction


def test_explicit_skip_allows_later_fund_without_changing_allocation_order(setup):
    live, clock, path, protocol, _, _, first_prediction = setup
    intent, prediction = _prediction_for_second_fund(setup)
    action = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    clock[0] += timedelta(seconds=1)
    with pytest.raises(ValueError, match="earlier fund"):
        daily.apply_decision(live, path, decision_id=action["decision_id"])
    skip = daily.freeze_skip(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        fund_code=first_prediction.fund_code,
        target_date=prediction.target_nav_date,
        reason="no timely input",
    )
    clock[0] += timedelta(seconds=1)
    result = daily.apply_decision(live, path, decision_id=skip["decision_id"])
    assert result["status"] == "skipped"
    output = daily.apply_decision(live, path, decision_id=action["decision_id"])
    assert output["status"] == "applied"
    with pytest.raises(ValueError, match="identity conflict"):
        daily.freeze_action(
            live,
            path,
            protocol_id=protocol["protocol_id"],
            intent_id=setup[5]["event"]["intent_id"],
            prediction_id=first_prediction.prediction_id,
        )


def test_abandon_unavailable_signal_keeps_first_decision_and_unblocks_second(setup, monkeypatch):
    live, clock, path, protocol, model, first_intent, first_prediction = setup
    signal = signals.freeze_provisional_profit_signal(
        live,
        model_id=model["model_id"],
        intent_id=first_intent["event"]["intent_id"],
        prediction_id=first_prediction.prediction_id,
    )
    clock[0] += timedelta(seconds=1)
    frozen = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=first_intent["event"]["intent_id"],
        prediction_id=first_prediction.prediction_id,
        signal_id=signal["signal_id"],
    )
    second_intent, second_prediction = _prediction_for_second_fund(setup)
    (
        live.root
        / "provisional-trade-models"
        / f"{protocol['protocol']['candidate_model_sha256']}.bin"
    ).unlink()
    second = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=second_intent["event"]["intent_id"],
        prediction_id=second_prediction.prediction_id,
    )
    clock[0] += timedelta(seconds=1)
    with pytest.raises(ValueError, match="earlier fund"):
        daily.apply_decision(live, path, decision_id=second["decision_id"])
    abandoned = daily.abandon_decision(live, path, decision_id=frozen["decision_id"])
    assert abandoned["reason"] == "model_unavailable"
    assert abandoned["status"] == "abandoned" and abandoned["created"] is True
    assert abandoned["event_sha256"] == frozen["event_sha256"]
    assert daily.abandon_decision(live, path, decision_id=frozen["decision_id"])["created"] is False
    assert (
        daily.apply_decision(live, path, decision_id=frozen["decision_id"])["status"] == "abandoned"
    )
    output = daily.apply_decision(live, path, decision_id=second["decision_id"])
    assert output["status"] == "applied"
    for arm in output["arms"].values():
        assert arm["intent"]["fund_code"] == second_prediction.fund_code


@pytest.mark.parametrize("failure", ["disabled", "expired"])
def test_abandon_unexecuted_decision_and_keep_orders_empty(setup, failure):
    live, clock, path, protocol, _, intent, prediction = setup
    frozen = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    clock[0] += timedelta(seconds=1)
    with pytest.raises(ValueError, match="still available"):
        daily.abandon_decision(live, path, decision_id=frozen["decision_id"])
    if failure == "disabled":
        live.settings = live.settings.model_copy(update={"enabled": False})
    else:
        clock[0] = prediction.deadline + timedelta(seconds=1)
    result = daily.abandon_decision(live, path, decision_id=frozen["decision_id"])
    assert result["reason"] == (
        "configuration_disabled" if failure == "disabled" else "deadline_expired"
    )
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 0


def test_abandon_rejects_an_already_applied_decision(setup):
    live, clock, path, protocol, _, intent, prediction = setup
    frozen = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    clock[0] += timedelta(seconds=1)
    applied = daily.apply_decision(live, path, decision_id=frozen["decision_id"])
    assert applied["status"] == "applied"
    clock[0] = prediction.deadline + timedelta(seconds=1)
    with pytest.raises(ValueError, match="executed decision"):
        daily.abandon_decision(live, path, decision_id=frozen["decision_id"])


@pytest.mark.parametrize(
    ("status_key", "reason"),
    [
        ("current_configuration_status", "configuration_changed"),
        ("current_source_status", "source_changed"),
    ],
)
def test_abandon_records_verified_configuration_changes(setup, monkeypatch, status_key, reason):
    live, clock, path, protocol, _, intent, prediction = setup
    frozen = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    clock[0] += timedelta(seconds=1)
    original = registry._with_current_status

    def changed(*args, **kwargs):
        result = original(*args, **kwargs)
        result[status_key] = "changed"
        return result

    monkeypatch.setattr(registry, "_with_current_status", changed)
    result = daily.abandon_decision(live, path, decision_id=frozen["decision_id"])
    assert result["status"] == "abandoned" and result["reason"] == reason


def test_abandon_rolls_back_when_final_control_check_fails(setup, monkeypatch):
    live, clock, path, protocol, _, intent, prediction = setup
    frozen = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    clock[0] = prediction.deadline + timedelta(seconds=1)
    original = control.verify_controlled_binding
    calls = []

    def fail_final(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("synthetic control loss")
        return original(*args, **kwargs)

    monkeypatch.setattr(control, "verify_controlled_binding", fail_final)
    with pytest.raises(ValueError, match="synthetic control loss"):
        daily.abandon_decision(live, path, decision_id=frozen["decision_id"])
    with sqlite3.connect(path) as db:
        assert (
            db.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE name='paired_daily_results'"
            ).fetchone()[0]
            == 0
        )
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 0


def _freeze_signal_action(setup):
    live, clock, path, protocol, model, intent, prediction = setup
    signal = signals.freeze_provisional_profit_signal(
        live,
        model_id=model["model_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    clock[0] += timedelta(seconds=1)
    frozen = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
        signal_id=signal["signal_id"],
    )
    clock[0] += timedelta(seconds=1)
    return frozen


@pytest.mark.parametrize("state", ["available", "model_missing", "disabled", "expired"])
def test_abandon_rejects_corrupt_signal_ledger_in_every_state(setup, monkeypatch, state):
    live, clock, path, protocol, *_ = setup
    frozen = _freeze_signal_action(setup)
    if state == "model_missing":
        (
            live.root
            / "provisional-trade-models"
            / f"{protocol['protocol']['candidate_model_sha256']}.bin"
        ).unlink()
    elif state == "disabled":
        live.settings = live.settings.model_copy(update={"enabled": False})
    elif state == "expired":
        clock[0] = datetime.fromisoformat(frozen["deadline"]) + timedelta(seconds=1)
    with open(live.ledger.root / f"{signals._RECEIPTS}.jsonl", "ab") as stream:
        stream.write(b"{}\n")
    with pytest.raises(ValueError, match="signal"):
        daily.abandon_decision(live, path, decision_id=frozen["decision_id"])
    with sqlite3.connect(path) as db:
        assert (
            db.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE name='paired_daily_results'"
            ).fetchone()[0]
            == 0
        )


def test_abandon_rejects_signal_sync_io_failure(setup, monkeypatch):
    live, _, path, *_ = setup
    frozen = _freeze_signal_action(setup)

    def fail_sync(*args, **kwargs):
        raise OSError("synthetic signal I/O failure")

    monkeypatch.setattr(signals, "_sync", fail_sync)
    with pytest.raises(OSError, match="synthetic signal I/O failure"):
        daily.abandon_decision(live, path, decision_id=frozen["decision_id"])
    with sqlite3.connect(path) as db:
        assert (
            db.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE name='paired_daily_results'"
            ).fetchone()[0]
            == 0
        )


@pytest.mark.parametrize("error_type", [OSError, ValueError])
def test_abandon_rejects_unverified_model_check_errors(setup, monkeypatch, error_type):
    live, _, path, *_ = setup
    frozen = _freeze_signal_action(setup)

    def fail_inspection(*args, **kwargs):
        raise error_type("synthetic model inspection failure")

    monkeypatch.setattr(models, "inspect_provisional_candidate", fail_inspection)
    with pytest.raises(error_type, match="synthetic model inspection failure"):
        daily.abandon_decision(live, path, decision_id=frozen["decision_id"])
    with sqlite3.connect(path) as db:
        assert (
            db.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE name='paired_daily_results'"
            ).fetchone()[0]
            == 0
        )


def test_abandon_rolls_back_if_model_recovers_before_commit(setup, monkeypatch):
    live, _, path, protocol, *_ = setup
    frozen = _freeze_signal_action(setup)
    model_path = (
        live.root
        / "provisional-trade-models"
        / f"{protocol['protocol']['candidate_model_sha256']}.bin"
    )
    artifact = model_path.read_bytes()
    model_path.unlink()
    original = control.verify_controlled_binding
    calls = []

    def transient(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            model_path.write_bytes(artifact)
        return original(*args, **kwargs)

    monkeypatch.setattr(control, "verify_controlled_binding", transient)
    with pytest.raises(ValueError, match="abandonment reason changed"):
        daily.abandon_decision(live, path, decision_id=frozen["decision_id"])
    with sqlite3.connect(path) as db:
        assert (
            db.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE name='paired_daily_results'"
            ).fetchone()[0]
            == 0
        )


@pytest.mark.parametrize("ledger_name", [daily._RECEIPTS, signals._RECEIPTS])
def test_abandon_rejects_concurrent_receipt_change(setup, monkeypatch, ledger_name):
    live, clock, path, _, _, _, prediction = setup
    frozen = _freeze_signal_action(setup)
    clock[0] = prediction.deadline + timedelta(seconds=1)
    original = control.verify_controlled_binding
    calls = []

    def change_ledger(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(1)
        if len(calls) == 2:
            with open(live.ledger.root / f"{ledger_name}.jsonl", "ab") as stream:
                stream.write(b"{}\n")
        return result

    monkeypatch.setattr(control, "verify_controlled_binding", change_ledger)
    with pytest.raises(ValueError, match="receipt"):
        daily.abandon_decision(live, path, decision_id=frozen["decision_id"])
    with sqlite3.connect(path) as db:
        assert (
            db.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE name='paired_daily_results'"
            ).fetchone()[0]
            == 0
        )


def test_one_arm_insufficient_cash_does_not_block_other(setup):
    live, clock, path, protocol, _, intent, prediction = setup
    frozen = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    with sqlite3.connect(path) as db:
        rows = db.execute("SELECT id, state FROM accounts").fetchall()
        account, state = next(
            (key, json.loads(raw))
            for key, raw in rows
            if json.loads(raw)["policy"]["arm"] == "baseline"
        )
        state["cash"] = "0.25"
        db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), account))
    clock[0] += timedelta(seconds=1)
    result = daily.apply_decision(live, path, decision_id=frozen["decision_id"])
    assert result["arms"]["baseline"]["advice"]["status"] == "blocked"
    assert result["arms"]["baseline"]["advice"]["result"]["reason"] == "insufficient_cash"
    assert result["arms"]["candidate"]["advice"]["status"] == "submitted"


def test_missing_observation_after_deadline_cannot_backdate_or_submit(setup, monkeypatch):
    live, clock, path, protocol, _, intent, prediction = setup
    original = live.ledger._append

    def fail(name, item):
        result = original(name, item)
        if name == daily._EVENTS:
            monkeypatch.setattr(live.ledger, "_append", original)
            raise OSError("synthetic interruption")
        return result

    monkeypatch.setattr(live.ledger, "_append", fail)
    with pytest.raises(OSError, match="synthetic interruption"):
        daily.freeze_action(
            live,
            path,
            protocol_id=protocol["protocol_id"],
            intent_id=intent["event"]["intent_id"],
            prediction_id=prediction.prediction_id,
        )
    event = live.ledger._read(daily._EVENTS)[0]
    clock[0] = prediction.deadline + timedelta(seconds=1)
    with pytest.raises(ValueError, match="observation unavailable or late"):
        daily.apply_decision(live, path, decision_id=event["decision_id"])
    assert live.ledger._read(daily._RECEIPTS) == []
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 0


def test_protocol_receipt_sync_failure_blocks_new_action_and_recovers(setup, monkeypatch):
    live, clock, path, protocol, _, intent, prediction = setup
    actual_now = clock[0]
    receipt_file = live.ledger.root / f"{registry._RECEIPTS}.jsonl"
    receipt_file.write_bytes(b"")
    clock[0] = datetime.fromisoformat(protocol["durability_receipt"]["observed_at"])
    original = registry._sync

    def fail_receipt(ledger, name, check):
        if name == registry._RECEIPTS:
            raise OSError("synthetic protocol receipt sync failure")
        return original(ledger, name, check)

    monkeypatch.setattr(registry, "_sync", fail_receipt)
    with pytest.raises(OSError, match="synthetic protocol receipt sync failure"):
        registry.register(live, protocol["protocol"])
    receipt = receipt_file.read_bytes()
    assert receipt
    clock[0] = actual_now
    with pytest.raises(OSError, match="synthetic protocol receipt sync failure"):
        daily.freeze_action(
            live,
            path,
            protocol_id=protocol["protocol_id"],
            intent_id=intent["event"]["intent_id"],
            prediction_id=prediction.prediction_id,
        )
    assert not live.ledger._read(daily._EVENTS)
    monkeypatch.setattr(registry, "_sync", original)
    frozen = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    assert frozen["created"] is True
    assert receipt_file.read_bytes() == receipt


@pytest.mark.parametrize("offset_us", [-1, 0])
def test_account_initialization_must_follow_protocol_observation(setup, tmp_path, offset_us):
    live, _, _, protocol, _, intent, prediction = setup
    observed = datetime.fromisoformat(protocol["durability_receipt"]["observed_at"])
    earlier = tmp_path / "earlier.sqlite3"
    paired.initialize(
        earlier,
        protocol=protocol["protocol"],
        protocol_event_id=protocol["event_id"],
        protocol_event_sha256=protocol["event_sha256"],
        clock=lambda: observed + timedelta(microseconds=offset_us),
    )
    with pytest.raises(ValueError, match="comparison protocol or paired account identity"):
        daily.freeze_action(
            live,
            earlier,
            protocol_id=protocol["protocol_id"],
            intent_id=intent["event"]["intent_id"],
            prediction_id=prediction.prediction_id,
        )


def test_signal_receipt_sync_failure_blocks_gating_and_recovers(setup, monkeypatch):
    live, clock, path, protocol, model, intent, prediction = setup
    original = signals._sync

    def fail_receipt(ledger, name, check):
        if name == signals._RECEIPTS:
            raise OSError("synthetic signal receipt sync failure")
        return original(ledger, name, check)

    monkeypatch.setattr(signals, "_sync", fail_receipt)
    with pytest.raises(OSError, match="synthetic signal receipt sync failure"):
        signals.freeze_provisional_profit_signal(
            live,
            model_id=model["model_id"],
            intent_id=intent["event"]["intent_id"],
            prediction_id=prediction.prediction_id,
        )
    event = live.ledger._read(signals._NAME)[0]
    receipt_file = live.ledger.root / f"{signals._RECEIPTS}.jsonl"
    receipt = receipt_file.read_bytes()
    assert receipt
    clock[0] += timedelta(seconds=1)
    with pytest.raises(OSError, match="synthetic signal receipt sync failure"):
        daily.freeze_action(
            live,
            path,
            protocol_id=protocol["protocol_id"],
            intent_id=intent["event"]["intent_id"],
            prediction_id=prediction.prediction_id,
            signal_id=event["signal_id"],
        )
    assert not live.ledger._read(daily._EVENTS)
    monkeypatch.setattr(signals, "_sync", original)
    frozen = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
        signal_id=event["signal_id"],
    )
    assert frozen["decision"]["comparison"]["signal_status"] == "signal_available"
    assert receipt_file.read_bytes() == receipt


def test_signal_sync_failure_during_apply_rolls_back_both_arms(setup, monkeypatch):
    live, clock, path, protocol, model, intent, prediction = setup
    signal = signals.freeze_provisional_profit_signal(
        live,
        model_id=model["model_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    clock[0] += timedelta(seconds=1)
    frozen = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
        signal_id=signal["signal_id"],
    )
    clock[0] += timedelta(seconds=1)
    original = signals._sync

    def fail_receipt(ledger, name, check):
        if name == signals._RECEIPTS:
            raise OSError("synthetic signal receipt sync failure")
        return original(ledger, name, check)

    monkeypatch.setattr(signals, "_sync", fail_receipt)
    with pytest.raises(OSError, match="synthetic signal receipt sync failure"):
        daily.apply_decision(live, path, decision_id=frozen["decision_id"])
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 0
        for (raw,) in db.execute("SELECT state FROM accounts"):
            state = json.loads(raw)
            assert not state["orders"] and not state.get("advices")
    monkeypatch.setattr(signals, "_sync", original)
    result = daily.apply_decision(live, path, decision_id=frozen["decision_id"])
    assert result["status"] == "applied"


def test_disabled_config_blocks_freeze_and_unapplied_decision(setup):
    live, clock, path, protocol, _, intent, prediction = setup
    frozen = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    clock[0] += timedelta(seconds=1)
    live.settings = live.settings.model_copy(update={"enabled": False})
    with pytest.raises(ValueError, match="configuration is disabled"):
        daily.apply_decision(live, path, decision_id=frozen["decision_id"])
    with pytest.raises(ValueError, match="configuration is disabled"):
        daily.freeze_action(
            live,
            path,
            protocol_id=protocol["protocol_id"],
            intent_id=intent["event"]["intent_id"],
            prediction_id=prediction.prediction_id,
        )
    with pytest.raises(ValueError, match="configuration is disabled"):
        daily.freeze_skip(
            live,
            path,
            protocol_id=protocol["protocol_id"],
            fund_code=prediction.fund_code,
            target_date=prediction.target_nav_date,
            reason="synthetic",
        )
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 0


def test_disabled_config_still_allows_completed_result_recovery(setup):
    live, clock, path, protocol, _, intent, prediction = setup
    frozen = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    clock[0] += timedelta(seconds=1)
    result = daily.apply_decision(live, path, decision_id=frozen["decision_id"])
    live.settings = live.settings.model_copy(update={"enabled": False})
    clock[0] = prediction.deadline + timedelta(seconds=1)
    recovered = daily.apply_decision(live, path, decision_id=frozen["decision_id"])
    assert recovered["created"] is False
    assert recovered["arms"] == result["arms"]


def test_disabled_config_before_commit_rolls_back_both_arms(setup, monkeypatch):
    live, clock, path, protocol, _, intent, prediction = setup
    frozen = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    clock[0] += timedelta(seconds=1)
    original = daily._execute_arm
    calls = []

    def disable_after_execution(*args):
        result = original(*args)
        calls.append(True)
        if len(calls) == 2:
            live.settings = live.settings.model_copy(update={"enabled": False})
        return result

    monkeypatch.setattr(daily, "_execute_arm", disable_after_execution)
    with pytest.raises(ValueError, match="configuration is disabled"):
        daily.apply_decision(live, path, decision_id=frozen["decision_id"])
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 0
        for (raw,) in db.execute("SELECT state FROM accounts"):
            state = json.loads(raw)
            assert not state["orders"] and not state.get("advices")
