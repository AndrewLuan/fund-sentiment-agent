"""用合成账户、输入包和预测证明核验舆情建议事前冻结。"""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import pytest
import test_sentiment_forecast_intent as fixtures

from fund_research import sentiment_advice_freeze as freeze
from fund_research import sentiment_forecast_intent as forecasts


@pytest.fixture
def setup(tmp_path):
    return fixtures.setup.__wrapped__(tmp_path)


def _ready(setup):
    ledger, paper, context, now, _, _, _ = setup
    bundle, request = fixtures.prepare(setup)
    now[0] += timedelta(seconds=1)
    intent = forecasts.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    now[0] += timedelta(seconds=1)
    linked = forecasts.add_sentiment_forecast(ledger, paper, intent_id=intent["event"]["intent_id"])
    cycle = forecasts.inputs.cycles.read_cycle(ledger, intent["event"]["cycle_id"])["context"]
    with paper._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        state = paper._load(db, "sentiment")
        state["name"] = "Codex舆情策略"
        state["policy"] = {
            "funds": sorted(cycle["funds"]),
            **cycle["thresholds"],
            "allocation": "initial_cash_equal_sleeves",
            "rules": cycle["funds"],
        }
        paper._save(db, state)
        db.commit()
    prediction = linked["prediction"]
    advice = dict(
        request_id=f"sentiment:{prediction.fund_code}:{prediction.target_nav_date}",
        fund_code=prediction.fund_code,
        prediction_id=prediction.prediction_id,
        execution_date=prediction.target_nav_date,
        deadline=prediction.deadline,
        probability=prediction.p_up,
        action="buy",
    )
    args = dict(
        forecast_intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
        advice=advice,
    )
    return ledger, paper, context, now, args


def test_freezes_full_advice_after_proof_and_is_idempotent(setup):
    ledger, paper, _, now, args = _ready(setup)
    assert freeze.freeze_advice(ledger, paper, **args)["status"] == "unknown"
    assert ledger._read(freeze._EVENTS) == []
    now[0] += timedelta(seconds=1)
    result = freeze.freeze_advice(ledger, paper, **args)
    assert result["status"] == "complete" and result["created"]
    assert result["advice"].model_dump(mode="json") == result["event"]["advice"]
    assert result["source_authentication"] == "unknown"
    assert result["inference_authentication"] == "caller_declared"
    assert result["persistence_order"] == "unknown"
    assert not freeze.freeze_advice(ledger, paper, **args)["created"]
    assert len(ledger._read(freeze._EVENTS)) == len(ledger._read(freeze._COMPLETIONS)) == 1


@pytest.mark.parametrize("stage", [freeze._EVENTS, freeze._COMPLETIONS, freeze._RECEIPTS])
def test_interrupted_write_resumes_same_event(setup, monkeypatch, stage):
    ledger, paper, _, now, args = _ready(setup)
    now[0] += timedelta(seconds=1)
    append = ledger._append

    def interrupted(name, row):
        if name == stage:
            raise OSError("interrupted")
        return append(name, row)

    monkeypatch.setattr(ledger, "_append", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        freeze.freeze_advice(ledger, paper, **args)
    monkeypatch.setattr(ledger, "_append", append)
    result = freeze.freeze_advice(ledger, paper, **args)
    assert result["status"] == "complete"
    assert len(ledger._read(freeze._EVENTS)) == len(ledger._read(freeze._COMPLETIONS)) == 1


def test_prior_advice_and_late_attempt_remain_unknown(setup):
    ledger, paper, _, now, args = _ready(setup)
    now[0] += timedelta(seconds=1)
    paper.record_advice_batch("sentiment", [args["advice"]])
    result = freeze.freeze_advice(ledger, paper, **args)
    assert result["status"] == "unknown"
    assert ledger._read(freeze._EVENTS) == []
    now[0] = args["advice"]["deadline"] + timedelta(seconds=1)
    assert freeze.freeze_advice(ledger, paper, **args)["status"] == "unknown"


def test_orphan_request_fails_closed(setup):
    ledger, paper, _, now, args = _ready(setup)
    now[0] += timedelta(seconds=1)
    with paper._connect() as db:
        db.execute(
            "INSERT INTO requests VALUES (?, ?, ?, ?)", ("sentiment", "orphan", "{}", "missing")
        )
        db.commit()
    with pytest.raises(ValueError, match="request and order"):
        freeze.freeze_advice(ledger, paper, **args)


def test_identity_or_action_mismatch_fails(setup):
    ledger, paper, _, now, args = _ready(setup)
    now[0] += timedelta(seconds=1)
    args["advice"]["action"] = "sell"
    with pytest.raises(ValueError, match="advice and prediction"):
        freeze.freeze_advice(ledger, paper, **args)
    assert ledger._read(freeze._EVENTS) == []


def test_concurrent_retries_produce_one_freeze(setup):
    ledger, paper, _, now, args = _ready(setup)
    now[0] += timedelta(seconds=1)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: freeze.freeze_advice(ledger, paper, **args), range(2)))
    assert sorted(item["created"] for item in results) == [False, True]
    assert len(ledger._read(freeze._EVENTS)) == 1


def test_completion_missing_cannot_be_recovered_after_advice(setup, monkeypatch):
    ledger, paper, _, now, args = _ready(setup)
    now[0] += timedelta(seconds=1)
    append = ledger._append

    def interrupted(name, row):
        if name == freeze._COMPLETIONS:
            raise OSError("interrupted")
        return append(name, row)

    monkeypatch.setattr(ledger, "_append", interrupted)
    with pytest.raises(OSError):
        freeze.freeze_advice(ledger, paper, **args)
    monkeypatch.setattr(ledger, "_append", append)
    paper.record_advice_batch("sentiment", [args["advice"]])
    assert freeze.freeze_advice(ledger, paper, **args)["status"] == "unknown"
    assert ledger._read(freeze._COMPLETIONS) == []


@pytest.mark.parametrize("stage", [freeze._EVENTS, freeze._COMPLETIONS, freeze._RECEIPTS])
def test_write_after_failure_retry_preserves_identity(setup, monkeypatch, stage):
    ledger, paper, _, now, args = _ready(setup)
    now[0] += timedelta(seconds=1)
    append = ledger._append

    def interrupted(name, row):
        result = append(name, row)
        if name == stage:
            raise OSError("postwrite interruption")
        return result

    monkeypatch.setattr(ledger, "_append", interrupted)
    with pytest.raises(OSError, match="postwrite"):
        freeze.freeze_advice(ledger, paper, **args)
    prior = ledger._read(freeze._EVENTS)[0]
    monkeypatch.setattr(ledger, "_append", append)
    result = freeze.freeze_advice(ledger, paper, **args)
    assert result["event"] == prior
    assert len(ledger._read(freeze._EVENTS)) == len(ledger._read(freeze._COMPLETIONS)) == 1


def test_missing_prediction_persistence_cannot_gain_freeze(setup):
    ledger, paper, _, now, args = _ready(setup)
    now[0] += timedelta(seconds=1)
    (ledger.root / f"{forecasts._PERSISTENCES}.jsonl").unlink()
    result = freeze.freeze_advice(ledger, paper, **args)
    assert result["status"] == "unknown"
    assert ledger._read(freeze._EVENTS) == []


@pytest.mark.parametrize("mutation", ["missing", "tampered", "threshold", "rules", "name", "cash"])
def test_unverifiable_account_policy_blocks_freeze(setup, mutation):
    ledger, paper, _, now, args = _ready(setup)
    now[0] += timedelta(seconds=1)
    with paper._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        state = paper._load(db, "sentiment")
        if mutation == "missing":
            state.pop("policy")
        elif mutation == "tampered":
            state["policy"] = {"kind": "tampered", "rules": {}}
        elif mutation == "threshold":
            state["policy"]["buy_threshold"] = 0.99
        elif mutation == "rules":
            state["policy"]["rules"]["000001"]["subscription_allowed"] = False
        elif mutation == "name":
            state["name"] = "other"
        else:
            state["initial_cash"] = "0"
        paper._save(db, state)
        db.commit()
    assert freeze.freeze_advice(ledger, paper, **args)["status"] == "unknown"
    assert ledger._read(freeze._EVENTS) == []


def test_frozen_account_identity_rechecked_on_read(setup):
    ledger, paper, _, now, args = _ready(setup)
    now[0] += timedelta(seconds=1)
    result = freeze.freeze_advice(ledger, paper, **args)
    with paper._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        state = paper._load(db, "sentiment")
        state["initial_cash"] = "200"
        paper._save(db, state)
        db.commit()
    assert (
        freeze.read_advice_freeze(ledger, paper, result["event"]["freeze_id"])["status"]
        == "unknown"
    )
    assert freeze.freeze_advice(ledger, paper, **args)["status"] == "unknown"


def test_completion_written_after_deadline_stays_unknown_on_retry(setup, monkeypatch):
    ledger, paper, _, now, args = _ready(setup)
    now[0] += timedelta(seconds=1)
    append = ledger._append

    def crosses_deadline(name, row):
        result = append(name, row)
        if name == freeze._COMPLETIONS:
            now[0] = args["advice"]["deadline"] + timedelta(seconds=1)
        return result

    monkeypatch.setattr(ledger, "_append", crosses_deadline)
    first = freeze.freeze_advice(ledger, paper, **args)
    assert first["status"] == "unknown"
    monkeypatch.setattr(ledger, "_append", append)
    assert freeze.freeze_advice(ledger, paper, **args)["status"] == "unknown"
    identity = ledger._read(freeze._EVENTS)[0]["freeze_id"]
    assert freeze.read_advice_freeze(ledger, paper, identity)["status"] == "unknown"
    assert ledger._read(freeze._RECEIPTS) == []


def test_positive_mutable_cash_is_not_authenticated_as_original(setup):
    ledger, paper, _, now, args = _ready(setup)
    now[0] += timedelta(seconds=1)
    with paper._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        state = paper._load(db, "sentiment")
        state["initial_cash"] = "200"
        paper._save(db, state)
        db.commit()
    result = freeze.freeze_advice(ledger, paper, **args)
    assert result["historical_freeze_status"] == "complete"
    assert result["account_identity"]["initial_cash_exact"] == "200"
    assert result["initial_cash_authentication"] == "unknown"
    assert result["execution_eligibility"] == "unknown"


def test_receipt_written_after_deadline_cannot_authorize_execution(setup, monkeypatch):
    ledger, paper, _, now, args = _ready(setup)
    now[0] += timedelta(seconds=1)
    append = ledger._append

    def crosses_deadline(name, row):
        result = append(name, row)
        if name == freeze._RECEIPTS:
            now[0] = args["advice"]["deadline"] + timedelta(seconds=1)
        return result

    monkeypatch.setattr(ledger, "_append", crosses_deadline)
    first = freeze.freeze_advice(ledger, paper, **args)
    assert first["status"] == "unknown"
    assert first["historical_freeze_status"] == "complete"
    assert first["execution_eligibility"] == "expired"
    monkeypatch.setattr(ledger, "_append", append)
    retry = freeze.freeze_advice(ledger, paper, **args)
    assert retry["status"] == "unknown"
    assert retry["execution_eligibility"] == "expired"
    assert len(ledger._read(freeze._RECEIPTS)) == 1
    now[0] = args["advice"]["deadline"] - timedelta(seconds=1)
    after_rollback = freeze.freeze_advice(ledger, paper, **args)
    assert after_rollback["status"] == "unknown"
    assert after_rollback["execution_eligibility"] == "expired"
    assert len(ledger._read(freeze._EXPIRIES)) == 1


@pytest.mark.parametrize("missing", [freeze._EXPIRIES, freeze._EXPIRY_ANCHORS])
def test_one_sided_expiry_loss_fails_closed(setup, missing):
    ledger, paper, _, now, args = _ready(setup)
    now[0] += timedelta(seconds=1)
    freeze.freeze_advice(ledger, paper, **args)
    now[0] = args["advice"]["deadline"] + timedelta(seconds=1)
    assert freeze.freeze_advice(ledger, paper, **args)["execution_eligibility"] == "expired"
    (ledger.root / f"{missing}.jsonl").unlink()
    now[0] = args["advice"]["deadline"] - timedelta(seconds=1)
    with pytest.raises(ValueError, match="expiry observation and anchor mismatch"):
        freeze.freeze_advice(ledger, paper, **args)


def test_expiry_anchor_write_interrupted_fails_closed(setup, monkeypatch):
    ledger, paper, _, now, args = _ready(setup)
    now[0] += timedelta(seconds=1)
    freeze.freeze_advice(ledger, paper, **args)
    now[0] = args["advice"]["deadline"] + timedelta(seconds=1)
    original = ledger._append

    def fail_after_anchor(name, item):
        result = original(name, item)
        if name == freeze._EXPIRY_ANCHORS:
            raise OSError("expiry anchor interrupted")
        return result

    monkeypatch.setattr(ledger, "_append", fail_after_anchor)
    with pytest.raises(OSError, match="expiry anchor interrupted"):
        freeze.freeze_advice(ledger, paper, **args)
    monkeypatch.setattr(ledger, "_append", original)
    now[0] = args["advice"]["deadline"] - timedelta(seconds=1)
    with pytest.raises(ValueError, match="expiry observation and anchor mismatch"):
        freeze.freeze_advice(ledger, paper, **args)
