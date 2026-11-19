"""离线合成前向周期，验证舆情冻结链接入逐基金模拟执行及恢复。"""

import json
from datetime import date, datetime, timedelta

import pytest
import test_live

from fund_research import sentiment_advice_freeze as freezes
from fund_research import sentiment_forecast_intent as forecasts
from fund_research import sentiment_input_registry as inputs
from fund_research.models import EvidenceInput, ForecastInput


@pytest.fixture
def ready(tmp_path, monkeypatch):
    live, clock, _ = test_live.rig.__wrapped__(tmp_path)
    live.cycle()
    cycle = json.loads((live.root / "cycle-latest.json").read_bytes())
    clock[0] += timedelta(seconds=1)
    method = live.ledger.add_method(
        name="synthetic proof integration", hypothesis="test", files={"method.txt": "fixture"}
    )
    code = next(iter(live.funds))
    evidence = live.ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/synthetic",
            content="synthetic",
            query="fixture",
            observed_at=clock[0],
            related_funds=[code],
        )
    )
    cutoff = clock[0] + timedelta(seconds=1)
    bundle = inputs.freeze_sentiment_inputs(
        live.ledger,
        live.paper,
        cycle_id=cycle["registry"]["cycle_id"],
        fund_code=code,
        method_id=method.method_id,
        evidence_ids=[evidence.evidence_id],
        information_cutoff=cutoff,
    )
    clock[0] += timedelta(seconds=2)
    request = ForecastInput(
        fund_code=code,
        base_nav_date=date.fromisoformat(cycle["base_nav_date"]),
        target_nav_date=date.fromisoformat(cycle["target_nav_date"]),
        information_cutoff=cutoff,
        deadline=datetime.fromisoformat(cycle["deadline"]),
        p_up=0.8,
        method_id=method.method_id,
        evidence_ids=[evidence.evidence_id],
        data_snapshot_sha256=cycle["snapshot_sha256"],
        rationale="synthetic",
    )
    intent = forecasts.freeze_forecast_intent(
        live.ledger, live.paper, bundle_id=bundle["event"]["bundle_id"], request=request
    )
    clock[0] += timedelta(seconds=1)
    original = live.ledger._append

    def append_with_ticks(name, row):
        result = original(name, row)
        if name in ("predictions", freezes._RECEIPTS):
            clock[0] += timedelta(seconds=1)
        return result

    monkeypatch.setattr(live.ledger, "_append", append_with_ticks)
    prediction = forecasts.add_sentiment_forecast(
        live.ledger, live.paper, intent_id=intent["event"]["intent_id"]
    )["prediction"]
    clock[0] += timedelta(seconds=1)
    return live, clock, cycle, method, code, prediction


def test_partial_apply_freezes_before_order_and_retry_is_idempotent(ready):
    live, _, _, method, code, prediction = ready
    result = live.apply_sentiment(method.method_id, code)
    assert result["cycle_status"]["application"]["funds"][code]["status"] == "applied"
    events = live.ledger._read(freezes._EVENTS)
    receipts = live.ledger._read(freezes._RECEIPTS)
    orders = live.paper.report("sentiment", [])["orders"]
    assert len(events) == len(receipts) == len(orders) == 1
    assert events[0]["prediction_id"] == prediction.prediction_id
    assert orders[0]["prediction_id"] == prediction.prediction_id
    assert datetime.fromisoformat(receipts[0]["observed_at"]) < datetime.fromisoformat(
        orders[0]["submitted_at"]
    )
    live.apply_sentiment(method.method_id, code)
    assert len(live.ledger._read(freezes._EVENTS)) == 1
    assert len(live.paper.report("sentiment", [])["orders"]) == 1


def test_missing_intent_cannot_create_advice_or_order(ready):
    live, _, _, method, code, _ = ready
    (live.ledger.root / f"{forecasts._EVENTS}.jsonl").unlink()
    with pytest.raises(ValueError):
        live.apply_sentiment(method.method_id, code)
    assert not live.paper.report("sentiment", [])["advices"]
    assert not live.paper.report("sentiment", [])["orders"]


def test_deadline_crossing_after_freeze_prevents_new_advice(ready, monkeypatch):
    live, clock, cycle, method, code, _ = ready
    original = live._freeze_sentiment_advice

    def cross(*args):
        result = original(*args)
        clock[0] = datetime.fromisoformat(cycle["deadline"]) + timedelta(seconds=1)
        return result

    monkeypatch.setattr(live, "_freeze_sentiment_advice", cross)
    with pytest.raises(ValueError):
        live.apply_sentiment(method.method_id, code)
    assert not live.paper.report("sentiment", [])["advices"]
    assert not live.paper.report("sentiment", [])["orders"]


@pytest.mark.parametrize("stage", ["order", "outcome"])
def test_interrupted_execution_reuses_advice_and_order(ready, monkeypatch, stage):
    live, _, _, method, code, _ = ready
    owner, name = (live, "_orders") if stage == "order" else (live.paper, "resolve_advice")
    original = getattr(owner, name)

    def interrupted(*args, **kwargs):
        raise RuntimeError("synthetic interruption")

    monkeypatch.setattr(owner, name, interrupted)
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        live.apply_sentiment(method.method_id, code)
    monkeypatch.setattr(owner, name, original)
    result = live.apply_sentiment(method.method_id, code)
    assert result["cycle_status"]["application"]["funds"][code]["status"] == "applied"
    assert len(live.ledger._read(freezes._EVENTS)) == 1
    assert len(live.paper.report("sentiment", [])["orders"]) == 1


def test_account_change_after_freeze_blocks_execution(ready, monkeypatch):
    live, _, _, method, code, _ = ready
    original = live._freeze_sentiment_advice

    def change(*args):
        result = original(*args)
        with live.paper._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            state = live.paper._load(db, "sentiment")
            state["initial_cash"] = "1"
            live.paper._save(db, state)
            db.commit()
        return result

    monkeypatch.setattr(live, "_freeze_sentiment_advice", change)
    with pytest.raises(ValueError):
        live.apply_sentiment(method.method_id, code)
    assert not live.paper.report("sentiment", [])["advices"]
    assert not live.paper.report("sentiment", [])["orders"]


def test_deadline_crossing_during_advice_transaction_rolls_back(ready, monkeypatch):
    live, clock, cycle, method, code, _ = ready
    original = live.paper._record_advice_batch_tx

    def cross(*args, **kwargs):
        result = original(*args, **kwargs)
        clock[0] = datetime.fromisoformat(cycle["deadline"]) + timedelta(seconds=1)
        return result

    monkeypatch.setattr(live.paper, "_record_advice_batch_tx", cross)
    with pytest.raises(ValueError, match="事务已超过截止时间"):
        live.apply_sentiment(method.method_id, code)
    assert not live.paper.report("sentiment", [])["advices"]
    assert not live.paper.report("sentiment", [])["orders"]


def test_all_funds_applies_ready_fund_and_reports_missing_one(ready):
    live, _, _, method, code, _ = ready
    with pytest.raises(ValueError, match="缺失"):
        live.apply_sentiment(method.method_id)
    assert [order["fund_code"] for order in live.paper.report("sentiment", [])["orders"]] == [code]
    assert len(live.ledger._read(freezes._EVENTS)) == 1
