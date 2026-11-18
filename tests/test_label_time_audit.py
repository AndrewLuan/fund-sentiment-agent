"""合成日期组检验训练标签声明时间审计。"""

import pandas as pd
import pytest

from fund_research.label_time_audit import audit_label_times


def test_fold_filter_and_same_date_group():
    rows = []
    for i, day in enumerate(pd.date_range("2026-01-01", periods=20)):
        for fund in ("000001", "000002"):
            rows.append(
                dict(
                    sample_id=f"{i}-{fund}",
                    fund_code=fund,
                    base_nav_date=day.date().isoformat(),
                    target_nav_date=(day + pd.Timedelta(days=1)).date().isoformat(),
                    prediction_cutoff=f"{day.date()}T12:00:00Z",
                    label_observed_at=f"{(day + pd.Timedelta(days=1)).date()}T12:00:00Z",
                    label_recorded_at=f"{(day + pd.Timedelta(days=1)).date()}T13:00:00Z",
                )
            )
    rows[0]["label_observed_at"] = None
    rows[1]["label_recorded_at"] = "2026-12-01T00:00:00Z"
    rows[2]["label_observed_at"] = "invalid"
    result = audit_label_times(
        pd.DataFrame(rows),
        n_splits=2,
        selection_cutoff="2026-01-17T10:00:00Z",
        as_of="2026-02-02T00:00:00Z",
    )
    first = result["folds"][0]
    reasons = {x["sample_id"]: x["reason"] for x in first["excluded"]}
    assert reasons["0-000001"] == reasons["1-000001"] == "missing_or_invalid_label_time"
    assert reasons["0-000002"] == "label_after_cutoff"
    assert len(first["validation_sample_ids"]) % 2 == 0
    assert result["historical_persistence_status"] == "unknown"
    next(row for row in rows if row["sample_id"] == first["validation_sample_ids"][0])[
        "prediction_cutoff"
    ] = None
    with pytest.raises(ValueError, match="prediction cutoff unavailable"):
        audit_label_times(
            pd.DataFrame(rows),
            n_splits=2,
            selection_cutoff="2026-01-17T10:00:00Z",
            as_of="2026-02-02T00:00:00Z",
        )


def test_empty_and_reversed_time():
    columns = [
        "sample_id",
        "fund_code",
        "base_nav_date",
        "target_nav_date",
        "prediction_cutoff",
        "label_observed_at",
        "label_recorded_at",
    ]
    with pytest.raises(ValueError, match="empty"):
        audit_label_times(
            pd.DataFrame(columns=columns),
            selection_cutoff="2026-01-17T10:00:00Z",
            as_of="2026-02-02T00:00:00Z",
        )


def test_reversed_and_early_target_are_excluded():
    rows = []
    for i, day in enumerate(pd.date_range("2035-01-01", periods=20)):
        rows.append(
            dict(
                sample_id=str(i),
                fund_code="000001",
                base_nav_date=str(day.date()),
                target_nav_date=str((day + pd.Timedelta(days=1)).date()),
                prediction_cutoff=f"{day.date()}T12:00:00Z",
                label_observed_at="2020-01-01T00:00:00Z",
                label_recorded_at="2019-01-01T00:00:00Z",
            )
        )
    result = audit_label_times(
        pd.DataFrame(rows),
        selection_cutoff="2035-01-17T10:00:00Z",
        as_of="2035-02-02T00:00:00Z",
        n_splits=2,
    )
    assert all(x["reason"] == "invalid_time_order" for x in result["folds"][0]["excluded"])
    for row in rows:
        row["label_recorded_at"] = "2020-01-02T00:00:00Z"
    result = audit_label_times(
        pd.DataFrame(rows),
        selection_cutoff="2035-01-17T10:00:00Z",
        as_of="2035-02-02T00:00:00Z",
        n_splits=2,
    )
    assert all(x["reason"] == "target_nav_time_unknown" for x in result["folds"][0]["excluded"])


def test_target_day_prediction_cutoff_rejected():
    row = dict(
        sample_id="p",
        fund_code="000001",
        base_nav_date="2026-01-01",
        target_nav_date="2026-01-02",
        prediction_cutoff="2026-01-02T01:00:00Z",
        label_observed_at="2026-01-02T02:00:00Z",
        label_recorded_at="2026-01-02T03:00:00Z",
    )
    with pytest.raises(ValueError, match="prediction cutoff outside"):
        audit_label_times(
            pd.DataFrame([row]),
            selection_cutoff="2026-01-03T00:00:00Z",
            as_of="2026-01-04T00:00:00Z",
        )


def test_all_development_predictions_precede_selection():
    rows = []
    for i, day in enumerate(pd.date_range("2026-01-01", periods=20)):
        target = day + pd.Timedelta(days=1)
        rows.append(
            dict(
                sample_id=str(i),
                fund_code="000001",
                base_nav_date=str(day.date()),
                target_nav_date=str(target.date()),
                prediction_cutoff=f"{day.date()}T12:00:00Z",
                label_observed_at=f"{target.date()}T12:00:00Z",
                label_recorded_at=f"{target.date()}T13:00:00Z",
            )
        )
    with pytest.raises(ValueError, match="development prediction cutoff after selection"):
        audit_label_times(
            pd.DataFrame(rows),
            selection_cutoff="2026-01-10T10:00:00Z",
            as_of="2026-02-02T00:00:00Z",
            n_splits=2,
        )
