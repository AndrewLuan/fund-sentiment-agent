"""用合成版本验证截止时间与修订链。"""

import pandas as pd
import pytest

from fund_research.versioned_nav_folds import build_versioned_folds


def test_revision_and_missing_versions():
    days = pd.date_range("2026-01-01", periods=27)
    versions = []
    for i, day in enumerate(days):
        versions.append(
            dict(
                version_id=f"v{i}",
                previous_version_id=None,
                fund_code="000001",
                nav_date=day.date().isoformat(),
                unit_nav=1 + i * 0.01,
                observed_at=f"{day.date()}T01:00:00Z",
                recorded_at=f"{day.date()}T02:00:00Z",
            )
        )
    versions.append(
        dict(
            version_id="revision",
            previous_version_id="v7",
            fund_code="000001",
            nav_date=days[7].date().isoformat(),
            unit_nav=2.0,
            observed_at="2026-01-30T00:00:00Z",
            recorded_at="2026-01-30T01:00:00Z",
        )
    )
    predictions = [
        dict(
            sample_id=f"p{i}",
            fund_code="000001",
            base_nav_date=day.date().isoformat(),
            target_nav_date=days[i + 1].date().isoformat(),
            prediction_cutoff=f"{day.date()}T12:00:00Z",
        )
        for i, day in enumerate(days[:-1])
    ]
    result = build_versioned_folds(
        pd.DataFrame(versions),
        pd.DataFrame(predictions),
        selection_cutoff="2026-01-21T10:00:00Z",
        evaluation_as_of="2026-02-01T00:00:00Z",
        n_splits=2,
    )
    assert result["training_authorized"] is False
    sample = next(x for x in result["folds"][1]["train"] if x["sample_id"] == "p7")
    assert "v7" in sample["feature_version_ids"] and "revision" not in sample["feature_version_ids"]
    assert sample["label_version_ids"] == ["v7", "v8"]
    sample = next(x for x in result["folds"][1]["train"] if x["sample_id"] == "p0")
    assert sample["feature_status"] == "unknown"
    with pytest.raises(ValueError, match="development prediction cutoff after selection"):
        build_versioned_folds(
            pd.DataFrame(versions),
            pd.DataFrame(predictions),
            selection_cutoff="2026-01-10T10:00:00Z",
            evaluation_as_of="2026-02-01T00:00:00Z",
            n_splits=2,
        )
    versions[-1]["previous_version_id"] = "wrong"
    with pytest.raises(ValueError, match="version chain"):
        build_versioned_folds(
            pd.DataFrame(versions),
            pd.DataFrame(predictions),
            selection_cutoff="2026-01-21T10:00:00Z",
            evaluation_as_of="2026-02-01T00:00:00Z",
            n_splits=2,
        )


def test_empty_and_target_day_cutoff_rejected():
    versions = pd.DataFrame(
        [
            dict(
                version_id="v",
                previous_version_id=None,
                fund_code="000001",
                nav_date="2026-01-01",
                unit_nav=1.0,
                observed_at="2026-01-01T01:00:00Z",
                recorded_at="2026-01-01T02:00:00Z",
            )
        ]
    )
    predictions = pd.DataFrame(
        [
            dict(
                sample_id="p",
                fund_code="000001",
                base_nav_date="2026-01-01",
                target_nav_date="2026-01-02",
                prediction_cutoff="2026-01-02T01:00:00Z",
            )
        ]
    )
    kwargs = dict(selection_cutoff="2026-01-03T00:00:00Z", evaluation_as_of="2026-01-04T00:00:00Z")
    with pytest.raises(ValueError, match="empty inputs"):
        build_versioned_folds(versions, predictions.iloc[:0], **kwargs)
    with pytest.raises(ValueError, match="prediction cutoff outside"):
        build_versioned_folds(versions, predictions, **kwargs)


def test_frame_identity_preserves_types_and_float_precision():
    from decimal import Decimal

    from fund_research.versioned_nav_folds import _frame_identity

    values = ["1.00000000001", Decimal("1.00000000001"), 1.00000000001, 1.00000000002]
    identities = [_frame_identity(pd.DataFrame({"unit_nav": [x]})) for x in values]
    assert len(set(identities)) == len(values)
    assert _frame_identity(pd.DataFrame({"previous_version_id": [None]})) != _frame_identity(
        pd.DataFrame({"previous_version_id": ["None"]})
    )
    for value in (float("nan"), float("inf"), Decimal("NaN")):
        with pytest.raises(ValueError, match="nonfinite"):
            _frame_identity(pd.DataFrame({"unit_nav": [value]}))
