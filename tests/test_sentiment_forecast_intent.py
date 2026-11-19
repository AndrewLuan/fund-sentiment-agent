"""用临时账本核验舆情预测意图、登记顺序与中断恢复。"""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from threading import Barrier

import pytest
import test_sentiment_input_registry as fixtures

from fund_research import sentiment_forecast_intent as intents
from fund_research.ledger import Ledger
from fund_research.models import ForecastInput
from fund_research.paper import PaperStore


@pytest.fixture
def setup(tmp_path):
    return fixtures.setup.__wrapped__(tmp_path)


def prepare(setup):
    ledger, paper, context, now, method, evidence, _ = setup
    frozen = fixtures.freeze(setup, information_cutoff=now[0])
    request = ForecastInput(
        fund_code="000001",
        base_nav_date=context["base_nav_date"],
        target_nav_date=context["target_nav_date"],
        information_cutoff=now[0],
        deadline=context["deadline"],
        p_up=0.7,
        method_id=method.method_id,
        evidence_ids=[item.evidence_id for item in evidence],
        data_snapshot_sha256=context["snapshot_sha256"],
        rationale="synthetic",
    )
    return frozen["event"]["bundle_id"], request


def test_full_request_frozen_and_prediction_rechecked(setup):
    ledger, paper, _, now, _, _, _ = setup
    bundle, request = prepare(setup)
    now[0] += timedelta(seconds=1)
    frozen = intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    assert frozen["request"] == request
    assert frozen["input_order_authentication"] == "recorded_before"
    assert frozen["clock_authentication"] == "caller_declared"
    assert frozen["independent_time_authentication"] == "unknown"
    assert frozen["final_commit_persistence_time_authentication"] == "unknown"
    assert frozen["execution_eligibility"] == "provisional_under_controlled_clock"
    now[0] += timedelta(seconds=1)
    linked = intents.add_sentiment_forecast(ledger, paper, intent_id=frozen["event"]["intent_id"])
    assert linked["prediction_order_authentication"] == "recorded_before"
    assert linked["prediction_persistence_status"] == "within_deadline"
    assert linked["timing_score_eligibility"] == "eligible_if_other_checks_pass"
    assert linked["source_authentication"] == "unknown"
    assert linked["inference_authentication"] == "caller_declared"
    retry = intents.add_sentiment_forecast(ledger, paper, intent_id=frozen["event"]["intent_id"])
    assert retry["prediction"].prediction_id == linked["prediction"].prediction_id
    assert len(ledger._read("predictions")) == 1
    assert not intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)[
        "created"
    ]


def test_equal_timestamp_stays_unknown(setup):
    ledger, paper, _, _, _, _, _ = setup
    bundle, request = prepare(setup)
    result = intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    assert result["input_order_authentication"] == "unknown"
    linked = intents.add_sentiment_forecast(ledger, paper, intent_id=result["event"]["intent_id"])
    assert linked["prediction_order_authentication"] == "unknown"


def test_input_and_intent_same_time_prevents_timing_eligibility(setup):
    ledger, paper, _, now, _, _, _ = setup
    bundle, request = prepare(setup)
    result = intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    assert result["input_order_authentication"] == "unknown"
    now[0] += timedelta(seconds=1)
    linked = intents.add_sentiment_forecast(ledger, paper, intent_id=result["event"]["intent_id"])
    assert linked["prediction_persistence_status"] == "within_deadline"
    assert linked["prediction_order_authentication"] == "recorded_before"
    assert linked["timing_score_eligibility"] == "unknown"


def test_old_prediction_cannot_gain_intent(setup):
    ledger, paper, context, _, _, _, _ = setup
    bundle, request = prepare(setup)
    ledger.add_forecast(request, snapshot=Path(context["snapshot_path"]))
    with pytest.raises(ValueError, match="forecast already exists"):
        intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    assert ledger._read(intents._EVENTS) == []


@pytest.mark.parametrize("stage", [intents._EVENTS, intents._COMPLETIONS])
def test_interrupted_freeze_recovers_identity_before_prediction(setup, monkeypatch, stage):
    ledger, paper, _, _, _, _, _ = setup
    bundle, request = prepare(setup)
    append = ledger._append

    def interrupted(name, item):
        if name == stage:
            raise OSError("interrupted")
        return append(name, item)

    monkeypatch.setattr(ledger, "_append", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    events = ledger._read(intents._EVENTS)
    if events:
        with pytest.raises(ValueError, match="completion unavailable"):
            intents.read_forecast_intent(ledger, paper, events[0]["intent_id"])
    monkeypatch.setattr(ledger, "_append", append)
    result = intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    if events:
        assert result["event"]["intent_id"] == events[0]["intent_id"]
    assert len(ledger._read(intents._EVENTS)) == len(ledger._read(intents._COMPLETIONS)) == 1


def test_incomplete_cannot_recover_after_prediction(setup, monkeypatch):
    ledger, paper, context, _, _, _, _ = setup
    bundle, request = prepare(setup)
    append = ledger._append

    def interrupted(name, item):
        if name == intents._COMPLETIONS:
            raise OSError("interrupted")
        return append(name, item)

    monkeypatch.setattr(ledger, "_append", interrupted)
    with pytest.raises(OSError):
        intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    monkeypatch.setattr(ledger, "_append", append)
    ledger.add_forecast(request, snapshot=Path(context["snapshot_path"]))
    with pytest.raises(ValueError, match="forecast already exists"):
        intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    assert ledger._read(intents._COMPLETIONS) == []


@pytest.mark.parametrize("phase", ["initial", "recovery"])
@pytest.mark.parametrize("action", ["advice", "order", "orphan_request", "orphan_order"])
def test_prior_sentiment_action_blocks_intent(setup, monkeypatch, phase, action):
    ledger, paper, context, _, _, _, _ = setup
    bundle, request = prepare(setup)
    if phase == "recovery":
        append = ledger._append

        def interrupted(name, item):
            if name == intents._COMPLETIONS:
                raise OSError("interrupted")
            return append(name, item)

        monkeypatch.setattr(ledger, "_append", interrupted)
        with pytest.raises(OSError):
            intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
        monkeypatch.setattr(ledger, "_append", append)
    if action == "advice":
        paper.record_advice_batch(
            "sentiment",
            [
                dict(
                    request_id="advice",
                    fund_code="000001",
                    prediction_id="declared",
                    execution_date=context["target_nav_date"],
                    deadline=context["deadline"],
                    probability=0.8,
                    action="buy",
                )
            ],
        )
    else:
        paper.submit_order(
            "sentiment",
            "order",
            "000001",
            "buy",
            context["target_nav_date"],
            context["funds"]["000001"],
            amount="1",
        )
        if action in ("orphan_request", "orphan_order"):
            with paper._connect() as db:
                db.execute("BEGIN IMMEDIATE")
                if action == "orphan_request":
                    state = paper._load(db, "sentiment")
                    state["orders"] = []
                    paper._save(db, state)
                else:
                    db.execute("DELETE FROM requests WHERE account=?", ("sentiment",))
                db.commit()
    with pytest.raises(
        ValueError, match="sentiment advice|sentiment order|paper request and order"
    ):
        intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    assert ledger._read(intents._COMPLETIONS) == []


def test_other_fund_order_keeps_intent_available(setup):
    ledger, paper, context, _, _, _, _ = setup
    bundle, request = prepare(setup)
    paper.submit_order(
        "sentiment",
        "other",
        "000002",
        "buy",
        context["target_nav_date"],
        context["funds"]["000002"],
        amount="1",
    )
    assert intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)[
        "created"
    ]


@pytest.mark.parametrize("action", ["advice", "order", "orphan_request", "orphan_order"])
def test_actions_after_intent_block_new_prediction(setup, action):
    ledger, paper, context, now, _, _, _ = setup
    bundle, request = prepare(setup)
    event = intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    now[0] += timedelta(seconds=1)
    if action == "advice":
        paper.record_advice_batch(
            "sentiment",
            [
                dict(
                    request_id="advice",
                    fund_code="000001",
                    prediction_id="other",
                    execution_date=context["target_nav_date"],
                    deadline=context["deadline"],
                    probability=0.8,
                    action="buy",
                )
            ],
        )
    else:
        paper.submit_order(
            "sentiment",
            "order",
            "000001",
            "buy",
            context["target_nav_date"],
            context["funds"]["000001"],
            amount="1",
        )
        if action in ("orphan_request", "orphan_order"):
            with paper._connect() as db:
                db.execute("BEGIN IMMEDIATE")
                if action == "orphan_request":
                    state = paper._load(db, "sentiment")
                    state["orders"] = []
                    paper._save(db, state)
                else:
                    db.execute("DELETE FROM requests WHERE account=?", ("sentiment",))
                db.commit()
    with pytest.raises(
        ValueError, match="sentiment advice|sentiment order|paper request and order"
    ):
        intents.add_sentiment_forecast(ledger, paper, intent_id=event["event"]["intent_id"])
    assert ledger._read("predictions") == []


@pytest.mark.parametrize("action", ["advice", "order"])
def test_prediction_retry_after_action_preserves_identity_and_unknown_order(setup, action):
    ledger, paper, context, _, _, _, _ = setup
    bundle, request = prepare(setup)
    event = intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    identity = event["event"]["intent_id"]
    result = intents.add_sentiment_forecast(ledger, paper, intent_id=identity)
    prediction_id = result["prediction"].prediction_id
    if action == "advice":
        paper.record_advice_batch(
            "sentiment",
            [
                dict(
                    request_id="advice",
                    fund_code="000001",
                    prediction_id=prediction_id,
                    execution_date=context["target_nav_date"],
                    deadline=context["deadline"],
                    probability=0.8,
                    action="buy",
                )
            ],
        )
    else:
        paper.submit_order(
            "sentiment",
            "order",
            "000001",
            "buy",
            context["target_nav_date"],
            context["funds"]["000001"],
            amount="1",
            prediction_id=prediction_id,
        )
    retry = intents.add_sentiment_forecast(ledger, paper, intent_id=identity)
    assert retry["prediction"].prediction_id == prediction_id
    assert retry["prediction_persistence_status"] == "within_deadline"
    assert retry["prediction_order_authentication"] == "unknown"
    assert len(ledger._read("predictions")) == 1


def test_sqlite_write_lock_is_held_during_forecast_append(setup, monkeypatch):
    ledger, paper, _, _, _, _, _ = setup
    bundle, request = prepare(setup)
    event = intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    append = ledger._append
    checked = []

    def check_lock(name, item):
        if name == "predictions":
            with sqlite3.connect(paper.path, timeout=0) as other:
                with pytest.raises(sqlite3.OperationalError, match="locked"):
                    other.execute("BEGIN IMMEDIATE")
            checked.append(True)
        return append(name, item)

    monkeypatch.setattr(ledger, "_append", check_lock)
    intents.add_sentiment_forecast(ledger, paper, intent_id=event["event"]["intent_id"])
    assert checked == [True]


def test_short_clock_rollback_during_forecast_cannot_append(setup, monkeypatch):
    ledger, paper, _, now, _, _, _ = setup
    initial = now[0]
    bundle, request = prepare(setup)
    now[0] = initial + timedelta(seconds=2)
    intent = intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    now[0] = initial + timedelta(seconds=3)
    original = Ledger.add_forecast

    def clock_back_then_restore(self, *args, **kwargs):
        now[0] = initial + timedelta(seconds=1)
        try:
            return original(self, *args, **kwargs)
        finally:
            now[0] = initial + timedelta(seconds=3)

    monkeypatch.setattr(Ledger, "add_forecast", clock_back_then_restore)
    with pytest.raises(ValueError, match="clock moved backwards"):
        intents.add_sentiment_forecast(ledger, paper, intent_id=intent["event"]["intent_id"])
    assert ledger._read("predictions") == []
    assert now[0] == initial + timedelta(seconds=3)


def test_append_guard_rejects_clock_change_during_forecast(setup, monkeypatch):
    ledger, paper, _, now, _, _, _ = setup
    initial = now[0]
    bundle, request = prepare(setup)
    now[0] = initial + timedelta(seconds=2)
    intent = intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    now[0] = initial + timedelta(seconds=3)
    original = Ledger.add_forecast

    def backward_before_append(self, *args, **kwargs):
        append = self._append

        def injected(name, item):
            now[0] = initial + timedelta(seconds=1)
            try:
                return append(name, item)
            finally:
                now[0] = initial + timedelta(seconds=3)

        self._append = injected
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Ledger, "add_forecast", backward_before_append)
    with pytest.raises(ValueError, match="clock moved backwards"):
        intents.add_sentiment_forecast(ledger, paper, intent_id=intent["event"]["intent_id"])
    assert ledger._read("predictions") == []


def test_interruption_after_forecast_append_reuses_original_prediction(setup, monkeypatch):
    ledger, paper, _, now, _, _, _ = setup
    bundle, request = prepare(setup)
    event = intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    now[0] += timedelta(seconds=1)
    append = ledger._append

    def interrupted(name, item):
        saved = append(name, item)
        if name == "predictions":
            raise OSError("after append")
        return saved

    monkeypatch.setattr(ledger, "_append", interrupted)
    with pytest.raises(OSError, match="after append"):
        intents.add_sentiment_forecast(ledger, paper, intent_id=event["event"]["intent_id"])
    prediction_id = ledger._read("predictions")[0]["prediction_id"]
    monkeypatch.setattr(ledger, "_append", append)
    result = intents.add_sentiment_forecast(ledger, paper, intent_id=event["event"]["intent_id"])
    assert result["prediction"].prediction_id == prediction_id
    assert result["prediction_persistence_status"] == "unverified"
    assert result["prediction_order_authentication"] == "unknown"
    assert result["timing_score_eligibility"] == "unknown"
    assert len(ledger._read("predictions")) == 1


def test_forecast_append_crossing_deadline_is_late(setup, monkeypatch):
    ledger, paper, _, now, _, _, _ = setup
    bundle, request = prepare(setup)
    intent = intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    now[0] += timedelta(seconds=1)
    append = ledger._append

    def cross_deadline(name, item):
        if name == "predictions":
            now[0] = request.deadline + timedelta(seconds=1)
        return append(name, item)

    monkeypatch.setattr(ledger, "_append", cross_deadline)
    result = intents.add_sentiment_forecast(ledger, paper, intent_id=intent["event"]["intent_id"])
    assert result["prediction"].late is False
    assert result["prediction_persistence_status"] == "after_deadline"
    assert result["prediction_order_authentication"] == "unknown"
    assert result["timing_score_eligibility"] == "late"
    assert datetime.fromisoformat(result["persistence_observation"]["observed_at"]) == now[0]
    retry = intents.add_sentiment_forecast(ledger, paper, intent_id=intent["event"]["intent_id"])
    assert retry["prediction"].prediction_id == result["prediction"].prediction_id
    assert retry["timing_score_eligibility"] == "late"
    assert len(ledger._read("predictions")) == 1


@pytest.mark.parametrize("written", [False, True])
def test_persistence_observation_interruption_does_not_recreate_time(setup, monkeypatch, written):
    ledger, paper, _, now, _, _, _ = setup
    bundle, request = prepare(setup)
    intent = intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    now[0] += timedelta(seconds=1)
    append = ledger._append

    def interrupted(name, item):
        if name == intents._PERSISTENCES:
            if written:
                append(name, item)
            raise OSError("observation interrupted")
        return append(name, item)

    monkeypatch.setattr(ledger, "_append", interrupted)
    with pytest.raises(OSError, match="observation interrupted"):
        intents.add_sentiment_forecast(ledger, paper, intent_id=intent["event"]["intent_id"])
    assert len(ledger._read("predictions")) == 1
    monkeypatch.setattr(ledger, "_append", append)
    now[0] += timedelta(seconds=3)
    result = intents.add_sentiment_forecast(ledger, paper, intent_id=intent["event"]["intent_id"])
    assert result["prediction_persistence_status"] == (
        "within_deadline" if written else "unverified"
    )
    assert len(ledger._read(intents._PERSISTENCES)) == int(written)
    if written:
        assert datetime.fromisoformat(result["persistence_observation"]["observed_at"]) < now[0]
    else:
        assert result["prediction_order_authentication"] == "unknown"
        assert result["timing_score_eligibility"] == "unknown"


def test_persistence_observation_tampering_is_rejected(setup):
    ledger, paper, _, now, _, _, _ = setup
    bundle, request = prepare(setup)
    intent = intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    now[0] += timedelta(seconds=1)
    result = intents.add_sentiment_forecast(ledger, paper, intent_id=intent["event"]["intent_id"])
    rows = ledger._read(intents._PERSISTENCES)
    rows[0]["prediction_sha256"] = "0" * 64
    (ledger.root / f"{intents._PERSISTENCES}.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    with pytest.raises(ValueError, match="invalid forecast persistence observation"):
        intents.verify_forecast_prediction(
            ledger,
            paper,
            intent_id=intent["event"]["intent_id"],
            prediction_id=result["prediction"].prediction_id,
        )


def test_completion_write_crossing_deadline_never_gains_observation(setup, monkeypatch):
    ledger, paper, _, now, _, _, _ = setup
    bundle, request = prepare(setup)
    append = ledger._append

    def cross_deadline(name, item):
        saved = append(name, item)
        if name == intents._COMPLETIONS:
            now[0] = request.deadline + timedelta(seconds=1)
        return saved

    monkeypatch.setattr(ledger, "_append", cross_deadline)
    with pytest.raises(ValueError, match="completion observation unavailable after deadline"):
        intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    assert len(ledger._read(intents._COMPLETIONS)) == 1
    assert ledger._read(intents._OBSERVATIONS) == []
    identity = ledger._read(intents._EVENTS)[0]["intent_id"]
    monkeypatch.setattr(ledger, "_append", append)
    with pytest.raises(ValueError, match="deadline expired"):
        intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    now[0] = request.deadline - timedelta(seconds=1)
    with pytest.raises(ValueError, match="deadline expired"):
        intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    with pytest.raises(ValueError, match="completion unavailable"):
        intents.read_forecast_intent(ledger, paper, identity)
    assert ledger._read(intents._OBSERVATIONS) == []


def test_intent_observation_late_then_clock_rollback_stays_expired(setup, monkeypatch):
    ledger, paper, _, now, _, _, _ = setup
    bundle, request = prepare(setup)
    append = ledger._append

    def cross_deadline(name, item):
        saved = append(name, item)
        if name == intents._OBSERVATIONS:
            now[0] = request.deadline + timedelta(seconds=1)
        return saved

    monkeypatch.setattr(ledger, "_append", cross_deadline)
    with pytest.raises(ValueError, match="deadline expired"):
        intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    assert len(ledger._read(intents._EXPIRIES)) == len(ledger._read(intents._EXPIRY_ANCHORS)) == 1
    identity = ledger._read(intents._EVENTS)[0]["intent_id"]
    monkeypatch.setattr(ledger, "_append", append)
    now[0] = request.deadline - timedelta(seconds=1)
    with pytest.raises(ValueError, match="deadline expired"):
        intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    with pytest.raises(ValueError, match="completion unavailable"):
        intents.add_sentiment_forecast(ledger, paper, intent_id=identity)
    with pytest.raises(ValueError, match="completion unavailable"):
        intents.read_forecast_intent(ledger, paper, identity)
    assert ledger._read(intents._OBSERVATION_ACKS) == []
    assert ledger._read("predictions") == []


@pytest.mark.parametrize("name", [intents._EXPIRIES, intents._EXPIRY_ANCHORS])
@pytest.mark.parametrize("damage", ["delete", "truncate"])
def test_one_sided_intent_expiry_damage_fails_closed(setup, name, damage):
    ledger, paper, _, now, _, _, _ = setup
    bundle, request = prepare(setup)
    event = intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    now[0] = request.deadline + timedelta(seconds=1)
    with pytest.raises(ValueError, match="deadline expired"):
        intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    path = ledger.root / f"{name}.jsonl"
    if damage == "delete":
        path.unlink()
    else:
        path.write_bytes(path.read_bytes().rstrip(b"\n"))
    now[0] = request.deadline - timedelta(seconds=1)
    with pytest.raises(ValueError, match="expiry observation and anchor mismatch|incomplete"):
        intents.add_sentiment_forecast(ledger, paper, intent_id=event["event"]["intent_id"])


@pytest.mark.parametrize("stage", [intents._EXPIRY_ANCHORS, intents._EXPIRIES])
def test_intent_expiry_write_interruption_is_fail_closed(setup, monkeypatch, stage):
    ledger, paper, _, now, _, _, _ = setup
    bundle, request = prepare(setup)
    event = intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    now[0] = request.deadline + timedelta(seconds=1)
    append = ledger._append

    def interrupted(name, item):
        saved = append(name, item)
        if name == stage:
            raise OSError("expiry interrupted")
        return saved

    monkeypatch.setattr(ledger, "_append", interrupted)
    with pytest.raises(OSError, match="expiry interrupted"):
        intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    monkeypatch.setattr(ledger, "_append", append)
    now[0] = request.deadline - timedelta(seconds=1)
    with pytest.raises(ValueError, match="expiry observation and anchor mismatch|deadline expired"):
        intents.add_sentiment_forecast(ledger, paper, intent_id=event["event"]["intent_id"])
    assert ledger._read("predictions") == []


@pytest.mark.parametrize("written", [False, True])
def test_intent_observation_interruption_never_fabricates_time(setup, monkeypatch, written):
    ledger, paper, _, now, _, _, _ = setup
    bundle, request = prepare(setup)
    append = ledger._append

    def interrupted(name, item):
        if name == intents._OBSERVATIONS:
            if written:
                append(name, item)
            raise OSError("observation interrupted")
        return append(name, item)

    monkeypatch.setattr(ledger, "_append", interrupted)
    with pytest.raises(OSError, match="observation interrupted"):
        intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    monkeypatch.setattr(ledger, "_append", append)
    now[0] += timedelta(seconds=1)
    if written:
        with pytest.raises(ValueError, match="finalization unavailable"):
            intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    else:
        with pytest.raises(ValueError, match="finalization unavailable"):
            intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    assert len(ledger._read(intents._OBSERVATIONS)) == int(written)
    assert ledger._read(intents._OBSERVATION_ACKS) == []


@pytest.mark.parametrize(
    "failure", ["normal_clock", "clock_unavailable", "watermark_unavailable", "watermark_partial"]
)
def test_observation_write_then_error_after_deadline_fails_closed(setup, monkeypatch, failure):
    ledger, paper, _, now, _, _, _ = setup
    bundle, request = prepare(setup)
    append, clock = ledger._append, ledger.clock

    def interrupted(name, item):
        if name == intents._OBSERVATIONS:
            append(name, item)
            now[0] = request.deadline + timedelta(seconds=1)
            if failure == "clock_unavailable":
                monkeypatch.setattr(
                    ledger, "clock", lambda: (_ for _ in ()).throw(OSError("clock"))
                )
            raise OSError("observation write interrupted")
        if name == intents._EXPIRY_ANCHORS and failure == "watermark_unavailable":
            raise OSError("watermark")
        if name == intents._EXPIRIES and failure == "watermark_partial":
            raise OSError("watermark")
        return append(name, item)

    monkeypatch.setattr(ledger, "_append", interrupted)
    with pytest.raises(OSError, match="observation write interrupted"):
        intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    assert len(ledger._read(intents._OBSERVATIONS)) == 1
    assert ledger._read(intents._OBSERVATION_ACKS) == []
    monkeypatch.setattr(ledger, "_append", append)
    monkeypatch.setattr(ledger, "clock", clock)
    now[0] = request.deadline - timedelta(seconds=1)
    with pytest.raises(
        ValueError,
        match="deadline expired|finalization unavailable|expiry observation and anchor mismatch",
    ):
        intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    identity = ledger._read(intents._EVENTS)[0]["intent_id"]
    with pytest.raises(
        ValueError, match="completion unavailable|expiry observation and anchor mismatch"
    ):
        intents.add_sentiment_forecast(ledger, paper, intent_id=identity)
    assert ledger._read("predictions") == []
    assert len(ledger._read(intents._EXPIRIES)) == int(failure == "normal_clock")


@pytest.mark.parametrize("stage", [intents._OBSERVATION_ACKS, intents._COMMITS])
def test_ack_or_commit_written_then_clock_fails_cannot_be_reused(setup, monkeypatch, stage):
    ledger, paper, _, now, _, _, _ = setup
    bundle, request = prepare(setup)
    append, clock = ledger._append, ledger.clock

    def interrupted(name, item):
        saved = append(name, item)
        if name == stage:
            now[0] = request.deadline + timedelta(seconds=1)
            monkeypatch.setattr(ledger, "clock", lambda: (_ for _ in ()).throw(OSError("clock")))
            raise OSError("postwrite failure")
        return saved

    monkeypatch.setattr(ledger, "_append", interrupted)
    with pytest.raises(OSError, match="postwrite failure"):
        intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    assert len(ledger._read(intents._ATTEMPTS)) == 1
    assert len(ledger._read(intents._UNCERTAINTIES)) == 1
    assert ledger._read(intents._UNCERTAINTIES) == ledger._read(intents._UNCERTAINTY_ANCHORS)
    monkeypatch.setattr(ledger, "_append", append)
    monkeypatch.setattr(ledger, "clock", clock)
    now[0] = request.deadline - timedelta(seconds=1)
    with pytest.raises(ValueError, match="finalization unavailable"):
        intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    identity = ledger._read(intents._EVENTS)[0]["intent_id"]
    with pytest.raises(ValueError, match="completion unavailable"):
        intents.add_sentiment_forecast(ledger, paper, intent_id=identity)
    assert ledger._read("predictions") == []


def test_pending_finalization_without_commit_cannot_be_recovered(setup, monkeypatch):
    ledger, paper, _, _, _, _, _ = setup
    bundle, request = prepare(setup)
    append = ledger._append

    def interrupted(name, item):
        saved = append(name, item)
        if name == intents._ATTEMPTS:
            raise OSError("attempt interrupted")
        return saved

    monkeypatch.setattr(ledger, "_append", interrupted)
    with pytest.raises(OSError, match="attempt interrupted"):
        intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    monkeypatch.setattr(ledger, "_append", append)
    with pytest.raises(ValueError, match="finalization unavailable"):
        intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    assert ledger._read(intents._COMMITS) == []


def test_missing_input_observation_cannot_freeze_intent(setup):
    ledger, paper, _, _, _, _, _ = setup
    bundle, request = prepare(setup)
    (ledger.root / "sentiment_input_completion_observations.jsonl").unlink()
    with pytest.raises(ValueError, match="input completion observation unavailable"):
        intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    assert ledger._read(intents._EVENTS) == []


def test_prediction_order_uses_intent_write_after_observation(setup, monkeypatch):
    ledger, paper, _, now, _, _, _ = setup
    bundle, request = prepare(setup)
    now[0] += timedelta(seconds=1)
    append = ledger._append

    def advance_on_completion(name, item):
        saved = append(name, item)
        if name == intents._COMPLETIONS:
            now[0] += timedelta(seconds=1)
        return saved

    monkeypatch.setattr(ledger, "_append", advance_on_completion)
    intent = intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    assert datetime.fromisoformat(intent["completion"]["observed_at"]) < now[0]
    assert datetime.fromisoformat(intent["completion_observation"]["observed_at"]) == now[0]
    result = intents.add_sentiment_forecast(ledger, paper, intent_id=intent["event"]["intent_id"])
    assert result["prediction_order_authentication"] == "unknown"
    assert result["timing_score_eligibility"] == "unknown"


def test_prediction_order_uses_observation_ack_time(setup, monkeypatch):
    ledger, paper, _, now, _, _, _ = setup
    bundle, request = prepare(setup)
    now[0] += timedelta(seconds=1)
    append = ledger._append

    def advance_on_observation(name, item):
        saved = append(name, item)
        if name == intents._OBSERVATIONS:
            now[0] += timedelta(seconds=1)
        return saved

    monkeypatch.setattr(ledger, "_append", advance_on_observation)
    intent = intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    assert datetime.fromisoformat(intent["completion_observation"]["observed_at"]) < now[0]
    assert datetime.fromisoformat(intent["completion_observation_ack"]["observed_at"]) == now[0]
    result = intents.add_sentiment_forecast(ledger, paper, intent_id=intent["event"]["intent_id"])
    assert result["prediction_order_authentication"] == "unknown"
    assert result["timing_score_eligibility"] == "unknown"


def test_observation_ack_tampering_is_rejected(setup):
    ledger, paper, _, _, _, _, _ = setup
    bundle, request = prepare(setup)
    intent = intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    rows = ledger._read(intents._OBSERVATION_ACKS)
    rows[0]["observation_sha256"] = "0" * 64
    (ledger.root / f"{intents._OBSERVATION_ACKS}.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    with pytest.raises(ValueError, match="invalid forecast intent observation acknowledgement"):
        intents.read_forecast_intent(ledger, paper, intent["event"]["intent_id"])


def test_altered_completion_observation_fails_closed(setup):
    ledger, paper, _, _, _, _, _ = setup
    bundle, request = prepare(setup)
    intent = intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    path = ledger.root / f"{intents._OBSERVATIONS}.jsonl"
    rows = ledger._read(intents._OBSERVATIONS)
    rows[0]["completion_sha256"] = "0" * 64
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="invalid forecast intent completion observation"):
        intents.read_forecast_intent(ledger, paper, intent["event"]["intent_id"])


def test_completion_cannot_be_created_after_deadline(setup, monkeypatch):
    ledger, paper, _, now, _, _, _ = setup
    bundle, request = prepare(setup)
    append = ledger._append

    def cross_deadline(name, item):
        saved = append(name, item)
        if name == intents._EVENTS:
            now[0] = request.deadline + timedelta(seconds=1)
        return saved

    monkeypatch.setattr(ledger, "_append", cross_deadline)
    with pytest.raises(ValueError, match="deadline expired"):
        intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    assert ledger._read(intents._COMPLETIONS) == []
    monkeypatch.setattr(ledger, "_append", append)
    with pytest.raises(ValueError, match="deadline expired"):
        intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)


@pytest.mark.parametrize("corruption", ["request", "early", "late", "duplicate"])
def test_prediction_corruption_cannot_be_verified(setup, corruption):
    ledger, paper, _, now, _, _, _ = setup
    bundle, request = prepare(setup)
    event = intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    now[0] += timedelta(seconds=1)
    result = intents.add_sentiment_forecast(ledger, paper, intent_id=event["event"]["intent_id"])
    prediction_id = result["prediction"].prediction_id
    rows = ledger._read("predictions")
    if corruption == "request":
        rows[0]["p_up"] = 0.1
    elif corruption == "early":
        rows[0]["issued_at"] = (now[0] - timedelta(seconds=2)).isoformat()
    elif corruption == "late":
        rows[0]["late"] = True
    else:
        rows.append({**rows[0], "prediction_id": "duplicate"})
    (ledger.root / "predictions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="forecast and intent mismatch|duplicate forecast"):
        intents.verify_forecast_prediction(
            ledger, paper, intent_id=event["event"]["intent_id"], prediction_id=prediction_id
        )


def test_conflict_and_evidence_tampering_rejected(setup):
    ledger, paper, _, _, _, _, _ = setup
    bundle, request = prepare(setup)
    event = intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    with pytest.raises(ValueError, match="identity conflict"):
        intents.freeze_forecast_intent(
            ledger, paper, bundle_id=bundle, request=request.model_copy(update={"p_up": 0.2})
        )
    evidence_path = ledger.root / "evidence.jsonl"
    evidence_path.unlink()
    with pytest.raises(ValueError, match="evidence unavailable"):
        intents.read_forecast_intent(ledger, paper, event["event"]["intent_id"])


def test_concurrent_freeze_has_one_identity(setup):
    ledger, paper, _, now, _, _, _ = setup
    bundle, request = prepare(setup)
    barrier = Barrier(2)

    def freeze(_):
        local_ledger = Ledger(ledger.root, clock=lambda: now[0])
        local_paper = PaperStore(paper.path, clock=lambda: now[0])
        barrier.wait(timeout=10)
        return intents.freeze_forecast_intent(
            local_ledger, local_paper, bundle_id=bundle, request=request
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(freeze, range(2)))
    assert sorted(result["created"] for result in results) == [False, True]
    assert len(ledger._read(intents._EVENTS)) == len(ledger._read(intents._COMPLETIONS)) == 1
