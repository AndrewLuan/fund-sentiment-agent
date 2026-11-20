"""验证配对模拟日常推进的覆盖、等待与防重。"""

from copy import deepcopy
from datetime import datetime, timezone

from test_paid_shadow_adoption_fallback import setup_fallback

from fund_research import paid_shadow_adoption_cycle as cycle


def test_current_fallback_is_executed_and_reused(tmp_path, monkeypatch):
    session, clock, bound, _ = setup_fallback(tmp_path, monkeypatch, 0.5)
    first = cycle.advance(session, bound["binding_id"])
    assert first["status"] == "observed", first
    assert first["items"][0]["result"]["created"] is True
    second = cycle.advance(session, bound["binding_id"])
    assert second["status"] == "observed", second
    assert second["items"][0]["result"]["created"] is False
    clock[0] = datetime(2026, 1, 5, tzinfo=timezone.utc)
    assert cycle.advance(session, bound["binding_id"])["status"] == "waiting"


def test_selected_direction_waits_for_signal(tmp_path, monkeypatch):
    session, _, bound, _ = setup_fallback(tmp_path, monkeypatch, 0.7)
    result = cycle.advance(session, bound["binding_id"])
    assert result["status"] == "waiting", result
    assert result["items"][0]["reason"] == "matching_signal_unavailable"


def test_selected_direction_executes_one_matching_signal(tmp_path, monkeypatch):
    session, _, bound, _ = setup_fallback(tmp_path, monkeypatch, 0.7)
    original = cycle.proofs._records
    signal = {
        "event_id": "event-1",
        "record_id": "signal",
        "identity": {"signal": {"prediction_id": "prediction"}},
    }

    def records(ledger, now, *names, **kwargs):
        if names == cycle.future._SIGNAL:
            return {"event-1": signal}, {}, {"event-1": {}}
        return original(ledger, now, *names, **kwargs)

    monkeypatch.setattr(cycle.proofs, "_records", records)
    monkeypatch.setattr(
        cycle.intents,
        "propose_intent",
        lambda *_args, **_kwargs: {
            "status": "proposed",
            "prediction_id": "prediction",
            "original_action": "buy",
        },
    )
    result = cycle.advance(session, bound["binding_id"])
    assert result["status"] == "observed", result
    arms = result["items"][0]["result"]["receipt"]["arms"]
    assert arms["baseline"]["advice"]["status"] == "submitted"
    assert arms["candidate"]["advice"]["status"] == "hold"


def test_duplicate_prediction_is_not_executed(tmp_path, monkeypatch):
    session, _, bound, prediction = setup_fallback(tmp_path, monkeypatch, 0.5)
    other = deepcopy(prediction)
    other["prediction_id"] = "second-prediction"
    original = session.ledger.records
    monkeypatch.setattr(
        session.ledger,
        "records",
        lambda key: [prediction, other] if key == "predictions" else original(key),
    )
    result = cycle.advance(session, bound["binding_id"])
    assert result["status"] == "partial", result
    assert [row["reason"] for row in result["items"]] == [
        "prediction_ambiguous",
        "prediction_ambiguous",
    ]
    assert not session.ledger._read(cycle.fallback._EVENTS[0])


def test_invalid_calendar_is_reported(tmp_path, monkeypatch):
    session, _, bound, prediction = setup_fallback(tmp_path, monkeypatch, 0.5)
    prediction["base_nav_date"] = "2026-01-03"
    result = cycle.advance(session, bound["binding_id"])
    assert result["status"] == "partial", result
    assert result["items"][0]["reason"] == "prediction_scope_invalid"


def test_stage_exception_is_a_per_prediction_failure(tmp_path, monkeypatch):
    session, _, bound, _ = setup_fallback(tmp_path, monkeypatch, 0.5)

    def fail(*args):
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(cycle.fallback, "freeze_action", fail)
    result = cycle.advance(session, bound["binding_id"])
    assert result["status"] == "partial", result
    assert result["items"][0]["result"]["reason"] == "stage_unavailable"
