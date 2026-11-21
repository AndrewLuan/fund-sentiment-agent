"""验证实际净值日期上的影子日度观察覆盖。"""

from copy import deepcopy

import pytest

from fund_research import shadow_advice_horizon_coverage as coverage

NOW = "2026-01-09T12:00:00+00:00"


def inputs(action="buy"):
    item = {
        "action": action,
        "fund_code": "000001",
        "target_date": "2026-01-05",
        "order_id": "entry",
        "prediction_id": "prediction",
    }
    original = {
        "order_id": "entry",
        "fund_code": "000001",
        "side": action,
        "execution_date": "2026-01-05",
        "prediction_id": "prediction",
        "submitted_at": "2026-01-04T12:00:00+00:00",
        "executed_recorded_at": "2026-01-05T10:00:00+00:00",
        "status": "confirmed" if action == "buy" else "paid",
    }
    dates = ["2026-01-05", "2026-01-06", "2026-01-08"]
    history = [{"fund_code": "000001", "nav_date": day, "nav": "1.2"} for day in dates]
    batch = {
        "status": "available",
        "coverage": {"000001": {"status": "available", "nav_date": dates[-1], "nav": "1.2"}},
        "history": history,
    }
    rows = [
        {
            "valuation_date": day,
            "version": 1,
            "captured_at": f"{day}T12:00:00+00:00",
            "calculation_verified": True,
            "source_file_integrity": "verified",
            "source_sha256": "a" * 64,
            "input_nav": {
                "fund_code": "000001",
                "nav_date": day,
                "nav": "1.2",
                "observed_at": f"{day}T10:00:00+00:00",
            },
        }
        for day in dates
    ]
    return item, {"status": "observed", "observations": rows}, batch, original


def test_only_actual_nav_dates_are_checked_and_gap_is_visible():
    item, timeline, batch, original = inputs()
    timeline["observations"].pop(1)
    result = coverage.assess_coverage(item, timeline, batch, original, None, observed_at=NOW)
    assert result["status"] == "waiting"
    assert [(row["nav_date"], row["status"]) for row in result["dates"]] == [
        ("2026-01-05", "matched_value"),
        ("2026-01-06", "missing"),
        ("2026-01-08", "matched_value"),
    ]
    assert result["outside_batch_coverage"] == "unknown"


@pytest.mark.parametrize(
    ("damage", "expected"),
    [
        ("revised", "revision_or_conflict"),
        ("no_nav", "missing_nav"),
        ("source", "unknown"),
        ("time", "unknown"),
        ("version", "unknown"),
    ],
)
def test_daily_evidence_damage_is_not_hidden(damage, expected):
    item, timeline, batch, original = inputs()
    row = timeline["observations"][1]
    if damage == "revised":
        row["input_nav"]["nav"] = "1.3"
    elif damage == "no_nav":
        row["input_nav"] = None
    elif damage == "source":
        row["source_file_integrity"] = "hash_mismatch"
    elif damage == "time":
        row["input_nav"]["observed_at"] = "2026-01-06T06:00:00+00:00"
    else:
        later = deepcopy(row)
        later.update(version=2, captured_at="2026-01-06T11:00:00+00:00")
        timeline["observations"].append(later)
    result = coverage.assess_coverage(item, timeline, batch, original, None, observed_at=NOW)
    assert result["dates"][1]["status"] == expected
    assert result["status"] in {"waiting", "unknown"}


@pytest.mark.parametrize("action", ["buy", "sell"])
def test_executed_exit_limits_window_before_payment(action):
    item, timeline, batch, original = inputs(action)
    exit_order = {
        "order_id": "exit",
        "fund_code": "000001",
        "side": "sell",
        "prediction_id": "prediction",
        "submitted_at": "2026-01-05T12:30:00+00:00",
        "status": "awaiting_payment",
        "execution_date": "2026-01-06",
        "executed_recorded_at": "2026-01-06T10:00:00+00:00",
    }
    kwargs = {"control_order": exit_order} if action == "sell" else {}
    result = coverage.assess_coverage(
        item,
        timeline,
        batch,
        original,
        exit_order if action == "buy" else None,
        observed_at=NOW,
        **kwargs,
    )
    assert result["status"] == "observed"
    assert [row["nav_date"] for row in result["dates"]] == ["2026-01-05", "2026-01-06"]
    assert result["checked_through"] == "2026-01-06"


def test_batch_scope_and_order_failures_remain_explicit():
    item, timeline, batch, original = inputs()
    batch["history"] = batch["history"][1:]
    result = coverage.assess_coverage(item, timeline, batch, original, None, observed_at=NOW)
    assert result["status"] == "observed" and result["batch_history_start"] == "2026-01-06"
    assert result["outside_batch_coverage"] == "unknown"
    original["status"] = "pending"
    assert (
        coverage.assess_coverage(item, timeline, batch, original, None, observed_at=NOW)["reason"]
        == "entry_not_executed"
    )
    original["status"] = "confirmed"
    original["fund_code"] = "999999"
    assert (
        coverage.assess_coverage(item, timeline, batch, original, None, observed_at=NOW)["status"]
        == "unknown"
    )


def test_late_snapshot_reports_lag_without_claiming_daily_completion():
    item, timeline, batch, original = inputs()
    timeline["observations"][1]["captured_at"] = "2026-01-09T12:00:00+00:00"
    result = coverage.assess_coverage(item, timeline, batch, original, None, observed_at=NOW)
    assert result["dates"][1]["status"] == "matched_value"
    assert result["dates"][1]["latest_snapshot_lag_days"] == 3
    assert result["latest_snapshot_capture_timing"]["later_calendar_day"] == 1
    assert result["daily_completion"] == "unknown"
    assert result["exit_position_coverage"] == "unknown"


def test_coverage_rejects_inconsistent_latest_nav():
    item, timeline, batch, original = inputs()
    batch["coverage"]["000001"]["nav"] = "1.3"
    result = coverage.assess_coverage(item, timeline, batch, original, None, observed_at=NOW)
    assert result["status"] == "unknown"
