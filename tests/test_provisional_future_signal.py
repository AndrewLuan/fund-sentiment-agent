"""用合成模型与未来周期验证净盈利信号、时间及幂等恢复。"""

import json
import sqlite3
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from test_provisional_candidate_selection import POLICY
from test_provisional_candidate_selection import completed_run as completed_run

from fund_research import provisional_future_signal as signals
from fund_research import provisional_model_registry as registry
from fund_research import sentiment_forecast_intent as forecasts
from fund_research import sentiment_input_registry as inputs
from fund_research.models import EvidenceInput, ForecastInput


@pytest.fixture
def future(completed_run):
    live, clock, synthetic, run = completed_run
    model = registry.publish_provisional_candidate(live, run["run_id"], POLICY)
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
    method = live.ledger.add_method(name="signal fixture", hypothesis="test", files={"x": "x"})
    code = next(iter(live.funds))
    evidence = live.ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/future",
            content="合成舆情",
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
        base_nav_date=date.fromisoformat(cycle["base_nav_date"]),
        target_nav_date=date.fromisoformat(cycle["target_nav_date"]),
        information_cutoff=cutoff,
        deadline=datetime.fromisoformat(cycle["deadline"]),
        p_up=0.7,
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
    return live, clock, synthetic, model, intent, prediction


def freeze(future):
    live, _, _, model, intent, prediction = future
    return signals.freeze_provisional_profit_signal(
        live,
        model_id=model["model_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )


def test_signal_separates_profit_and_nav_and_reuses_event(future):
    first = freeze(future)
    assert first["created"] is True
    assert first["timing_status"] == "within_deadline"
    assert first["result"]["nav_p_up"] == 0.7
    assert 0 <= first["result"]["net_profit_probability"] <= 1
    assert 0 <= first["result"]["training_prior_probability"] <= 1
    assert first["result"]["probability_target"].startswith("positive_final_net_profit")
    assert first["result"]["formal_model_authorization"] is False
    second = freeze(future)
    assert second["created"] is False
    assert second["event_id"] == first["event_id"]
    assert second["durability_receipt"] == first["durability_receipt"]


def test_training_case_revision_prevents_signal(future):
    live, _, synthetic, _, _, _ = future
    synthetic[0]["final_profit_exact"] = "-2"
    with pytest.raises(ValueError, match="training_case_changed"):
        freeze(future)
    assert live.ledger._read(signals._NAME) == []


def test_missing_model_receipt_prevents_signal(future):
    live, _, _, _, _, _ = future
    (live.ledger.root / f"{registry._RECEIPTS}.jsonl").unlink()
    with pytest.raises(ValueError, match="timing_unknown"):
        freeze(future)
    assert live.ledger._read(signals._NAME) == []


def test_lost_signal_receipt_keeps_unknown_without_backdating(future, monkeypatch):
    live, clock, _, _, _, _ = future
    append = live.ledger._append

    def interrupted(name, item):
        result = append(name, item)
        if name == signals._NAME:
            monkeypatch.setattr(live.ledger, "_append", append)
            raise OSError("synthetic interruption")
        return result

    monkeypatch.setattr(live.ledger, "_append", interrupted)
    with pytest.raises(OSError, match="synthetic interruption"):
        freeze(future)
    clock[0] += timedelta(days=1)
    recovered = freeze(future)
    assert recovered["created"] is False
    assert recovered["timing_status"] == "unknown"
    assert recovered["durability_receipt"] is None
    assert live.ledger._read(signals._RECEIPTS) == []


def test_lost_receipt_before_deadline_is_observed_at_recovery_time(future, monkeypatch):
    live, clock, _, _, _, _ = future
    append = live.ledger._append

    def interrupted(name, item):
        result = append(name, item)
        if name == signals._NAME:
            monkeypatch.setattr(live.ledger, "_append", append)
            raise OSError("synthetic interruption")
        return result

    monkeypatch.setattr(live.ledger, "_append", interrupted)
    with pytest.raises(OSError, match="synthetic interruption"):
        freeze(future)
    clock[0] += timedelta(seconds=5)
    recovery_time = clock[0]
    recovered = freeze(future)
    assert recovered["created"] is False
    assert recovered["timing_status"] == "within_deadline"
    assert datetime.fromisoformat(recovered["durability_receipt"]["observed_at"]) == recovery_time
    assert len(live.ledger._read(signals._NAME)) == 1


def test_model_or_training_change_during_inference_prevents_persistence(future, monkeypatch):
    live, _, synthetic, _, _, _ = future
    predict = Pipeline.predict_proba

    def changed(pipeline, features, **kwargs):
        result = predict(pipeline, features, **kwargs)
        synthetic[0]["final_profit_exact"] = "-2"
        return result

    monkeypatch.setattr(Pipeline, "predict_proba", changed)
    with pytest.raises(ValueError, match="training_case_changed"):
        freeze(future)
    assert live.ledger._read(signals._NAME) == []


def test_event_synced_after_deadline_is_retained_as_late(future, monkeypatch):
    live, clock, _, _, _, prediction = future
    sync = signals._sync

    def delayed(ledger, name, check):
        sync(ledger, name, check)
        if name == signals._NAME:
            clock[0] = prediction.deadline + timedelta(seconds=1)

    monkeypatch.setattr(signals, "_sync", delayed)
    result = freeze(future)
    assert result["timing_status"] == "after_deadline"
    assert datetime.fromisoformat(result["durability_receipt"]["observed_at"]) > prediction.deadline
    assert freeze(future)["timing_status"] == "after_deadline"


def test_rehashed_invalid_signal_is_rejected_without_an_extra_event(future):
    live, _, _, _, _, _ = future
    first = freeze(future)
    path = live.ledger.root / f"{signals._NAME}.jsonl"
    item = json.loads(path.read_text())
    item["result"]["training_prior_probability"] = 2.0
    item["event_sha256"] = signals.research._digest(
        {key: value for key, value in item.items() if key != "event_sha256"}
    )
    path.write_text(json.dumps(item) + "\n")
    with pytest.raises(ValueError, match="invalid provisional signal"):
        freeze(future)
    assert first["created"] is True


def test_account_write_is_locked_until_signal_receipt_is_saved(future, monkeypatch):
    live, _, _, _, _, _ = future
    original = signals._new_receipt
    attempts = []

    def inspect_lock(event, observed):
        with sqlite3.connect(live.paper.path, timeout=0) as db:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                db.execute("BEGIN IMMEDIATE")
        attempts.append(True)
        return original(event, observed)

    monkeypatch.setattr(signals, "_new_receipt", inspect_lock)
    assert freeze(future)["timing_status"] == "within_deadline"
    assert attempts == [True]
    with sqlite3.connect(live.paper.path, timeout=0) as db:
        db.execute("BEGIN IMMEDIATE")
        db.rollback()


def test_receipt_recovery_holds_account_write_lock(future, monkeypatch):
    live, clock, _, _, _, _ = future
    append = live.ledger._append

    def interrupted(name, item):
        value = append(name, item)
        if name == signals._NAME:
            monkeypatch.setattr(live.ledger, "_append", append)
            raise OSError("synthetic interruption")
        return value

    monkeypatch.setattr(live.ledger, "_append", interrupted)
    with pytest.raises(OSError, match="synthetic interruption"):
        freeze(future)
    clock[0] += timedelta(seconds=1)
    original = signals._new_receipt
    attempts = []

    def inspect_lock(event, observed):
        with sqlite3.connect(live.paper.path, timeout=0) as db:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                db.execute("BEGIN IMMEDIATE")
        attempts.append(True)
        return original(event, observed)

    monkeypatch.setattr(signals, "_new_receipt", inspect_lock)
    recovered = freeze(future)
    assert recovered["created"] is False
    assert recovered["timing_status"] == "within_deadline"
    assert attempts == [True]
