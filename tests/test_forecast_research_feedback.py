"""用合成账本验证指定时点的预测复盘。"""

from datetime import datetime, timezone

import pytest

from fund_research.ledger import Ledger


def test_as_of_versions_groups_zero_and_duplicates(tmp_path):
    def clock():
        return datetime(2026, 1, 10, tzinfo=timezone.utc)

    ledger = Ledger(tmp_path, clock=clock)
    prediction = dict(
        fund_code="003096",
        base_nav_date="2026-01-01",
        target_nav_date="2026-01-02",
        information_cutoff="2026-01-01T01:00:00Z",
        deadline="2026-01-01T02:00:00Z",
        p_up=0.4,
        method_id="missing",
        evidence_ids=["missing"],
        data_snapshot_sha256="a" * 64,
        rationale="synthetic",
        mode="forward",
        prediction_id="p1",
        issued_at="2026-01-01T01:30:00Z",
        late=False,
    )
    ledger._append("predictions", prediction)
    ledger._append(
        "predictions", dict(prediction, prediction_id="p2", late=True, method_id="late-method")
    )
    ledger._append("predictions", dict(prediction, prediction_id="p3", mode="replay"))
    outcome = dict(
        outcome_id="o1",
        prediction_id="p1",
        recorded_at="2026-01-03T00:00:00Z",
        status="settled",
        base_nav=1.0,
        target_nav=1.0,
        actual_return=0.0,
        observed_at="2026-01-02T12:00:00Z",
        source="synthetic",
        event_status="not_checked",
    )
    ledger._append("outcomes", outcome)
    ledger._append(
        "outcomes",
        dict(
            outcome,
            outcome_id="o2",
            previous_outcome_id="o1",
            recorded_at="2026-01-06T00:00:00Z",
            target_nav=1.1,
            actual_return=0.1,
        ),
    )
    result = ledger.forecast_research_feedback(datetime(2026, 1, 5, tzinfo=timezone.utc))
    assert len(result["cases"]) == 3
    case = next(c for c in result["cases"] if c["forecast"]["prediction_id"] == "p1")
    assert case["latest_outcome"]["outcome_id"] == "o1" and case["y_up"] == 0
    assert case["feedback_status"] == "correct" and case["reference_status"][
        "missing_evidence_ids"
    ] == ["missing"]
    summary = next(s for s in result["summaries"] if s["group"] == "forward_on_time")
    assert summary["zero_return"] == 1 and summary["event_status"] == "unknown"
    assert {s["group"] for s in result["summaries"]} == {
        "forward_on_time",
        "forward_late",
        "replay",
    }
    ledger._append("predictions", prediction)
    with pytest.raises(ValueError, match="duplicate prediction"):
        ledger.forecast_research_feedback(datetime(2026, 1, 5, tzinfo=timezone.utc))


def test_future_observed_evidence_and_duplicate_references(tmp_path):
    def clock():
        return datetime(2026, 1, 10, tzinfo=timezone.utc)

    ledger = Ledger(tmp_path, clock=clock)
    prediction = dict(
        fund_code="003096",
        base_nav_date="2026-01-01",
        target_nav_date="2026-01-02",
        information_cutoff="2026-01-01T01:00:00Z",
        deadline="2026-01-01T02:00:00Z",
        p_up=0.4,
        method_id="m",
        evidence_ids=["e"],
        data_snapshot_sha256="a" * 64,
        rationale="fixture",
        mode="forward",
        prediction_id="p",
        issued_at="2026-01-01T01:30:00Z",
        late=False,
    )
    ledger._append("predictions", prediction)
    ledger._append("methods", {"method_id": "m", "recorded_at": "2026-01-01T00:00:00Z"})
    evidence = {
        "evidence_id": "e",
        "recorded_at": "2026-01-01T00:00:00Z",
        "observed_at": "2026-01-06T00:00:00Z",
    }
    ledger._append("evidence", evidence)
    cutoff = datetime(2026, 1, 5, tzinfo=timezone.utc)
    result = ledger.forecast_research_feedback(cutoff)
    assert result["replay_basis"] == "declared_record_times"
    assert result["historical_persistence_status"] == "unknown"
    assert result["cases"][0]["reference_status"]["missing_evidence_ids"] == ["e"]
    assert result["cases"][0]["reference_status"]["current_snapshot_hash_status"] == "missing"
    assert result["summaries"][0]["reference_missing"] == 1
    assert result["summaries"][0]["current_snapshot_unavailable"] == 1
    assert result["summaries"][0]["settlement_source_missing"] == 0
    ledger._append("evidence", evidence)
    with pytest.raises(ValueError, match="duplicate method or evidence"):
        ledger.forecast_research_feedback(cutoff)


def test_invalid_outcome_chain_rejected(tmp_path):
    def clock():
        return datetime(2026, 1, 10, tzinfo=timezone.utc)

    ledger = Ledger(tmp_path, clock=clock)
    item = dict(
        outcome_id="o",
        prediction_id="p",
        recorded_at="2026-01-03T00:00:00Z",
        status="pending",
        observed_at="2026-01-02T00:00:00Z",
        source="fixture",
    )
    ledger._append("outcomes", item)
    ledger._append(
        "outcomes",
        dict(
            item, outcome_id="o2", previous_outcome_id="wrong", recorded_at="2026-01-04T00:00:00Z"
        ),
    )
    with pytest.raises(ValueError, match="correction chain"):
        ledger.forecast_research_feedback(datetime(2026, 1, 5, tzinfo=timezone.utc))


def test_equal_recorded_time_uses_append_order(tmp_path):
    def clock():
        return datetime(2026, 1, 10, tzinfo=timezone.utc)

    ledger = Ledger(tmp_path, clock=clock)
    forecast = dict(
        fund_code="003096",
        base_nav_date="2026-01-01",
        target_nav_date="2026-01-02",
        information_cutoff="2026-01-01T01:00:00Z",
        deadline="2026-01-01T02:00:00Z",
        p_up=0.4,
        method_id="m",
        data_snapshot_sha256="a" * 64,
        rationale="fixture",
        mode="forward",
        prediction_id="p",
        issued_at="2026-01-01T01:30:00Z",
        late=False,
    )
    ledger._append("predictions", forecast)
    outcome = dict(
        outcome_id="o1",
        prediction_id="p",
        recorded_at="2026-01-03T00:00:00Z",
        status="settled",
        base_nav=1.0,
        target_nav=1.0,
        actual_return=0.0,
        observed_at="2026-01-02T00:00:00Z",
        source="fixture",
    )
    ledger._append("outcomes", outcome)
    ledger._append(
        "outcomes",
        dict(outcome, outcome_id="o2", previous_outcome_id="o1", target_nav=1.1, actual_return=0.1),
    )
    report = ledger.forecast_research_feedback(datetime(2026, 1, 5, tzinfo=timezone.utc))
    assert report["same_timestamp_order"] == "jsonl_append_order"
    assert report["cases"][0]["latest_outcome"]["outcome_id"] == "o2"


def test_reversed_recorded_times_keep_chain_and_exclude_outcome(tmp_path):
    def clock():
        return datetime(2026, 1, 10, tzinfo=timezone.utc)

    ledger = Ledger(tmp_path, clock=clock)
    forecast = dict(
        fund_code="003096",
        base_nav_date="2026-01-01",
        target_nav_date="2026-01-02",
        information_cutoff="2026-01-01T01:00:00Z",
        deadline="2026-01-01T02:00:00Z",
        p_up=0.4,
        method_id="m",
        data_snapshot_sha256="a" * 64,
        rationale="fixture",
        mode="forward",
        prediction_id="p",
        issued_at="2026-01-01T01:30:00Z",
        late=False,
    )
    ledger._append("predictions", forecast)
    outcome = dict(
        outcome_id="o1",
        prediction_id="p",
        recorded_at="2026-01-06T00:00:00Z",
        status="settled",
        base_nav=1.0,
        target_nav=1.0,
        actual_return=0.0,
        observed_at="2026-01-02T00:00:00Z",
        source="fixture",
    )
    ledger._append("outcomes", outcome)
    ledger._append(
        "outcomes",
        dict(
            outcome, outcome_id="o2", previous_outcome_id="o1", recorded_at="2026-01-04T00:00:00Z"
        ),
    )
    case = ledger.forecast_research_feedback(datetime(2026, 1, 5, tzinfo=timezone.utc))["cases"][0]
    assert case["outcome_time_order"] == "unknown"
    assert case["latest_outcome"] is None and case["feedback_status"] == "pending"
