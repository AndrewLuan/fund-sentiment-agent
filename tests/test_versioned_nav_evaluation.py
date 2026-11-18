"""用合成净值验证离线评价及不可用标签。"""

import pandas as pd

from fund_research.versioned_nav_evaluation import evaluate_versioned_folds


def test_evaluation_uses_frozen_samples_and_keeps_test_separate(monkeypatch):
    from fund_research import versioned_nav_folds

    calls = []
    original = versioned_nav_folds.build_versioned_folds

    def spy(*args, **kwargs):
        calls.append(kwargs["include_test"])
        return original(*args, **kwargs)

    monkeypatch.setattr(versioned_nav_folds, "build_versioned_folds", spy)
    days = pd.date_range("2026-01-01", periods=50)
    versions, predictions = [], []
    for fund in ("000001", "000002"):
        for i, day in enumerate(days):
            versions.append(
                dict(
                    version_id=f"{fund}-{i}",
                    previous_version_id=None,
                    fund_code=fund,
                    nav_date=str(day.date()),
                    unit_nav=1 + i * 0.002 + (i % 2) * 0.02,
                    observed_at=f"{day.date()}T01:00:00Z",
                    recorded_at=f"{day.date()}T02:00:00Z",
                )
            )
            if i < len(days) - 1:
                predictions.append(
                    dict(
                        sample_id=f"{fund}-{i}",
                        fund_code=fund,
                        base_nav_date=str(day.date()),
                        target_nav_date=str(days[i + 1].date()),
                        prediction_cutoff=f"{day.date()}T12:00:00Z",
                    )
                )
    versions = [v for v in versions if v["version_id"] != "000002-49"]
    result = evaluate_versioned_folds(
        pd.DataFrame(versions),
        pd.DataFrame(predictions),
        selection_cutoff="2026-02-09T10:00:00Z",
        evaluation_as_of="2026-03-01T00:00:00Z",
        n_splits=2,
    )
    assert calls == [False, True]
    assert result["input_read_scope"] == "full_input_validated_before_development"
    assert result["label_precision"] == "decimal_from_float_input_precision_unknown"
    assert result["status"] == "completed"
    assert result["automatic_promotion"] is False and result["model_exported"] is False
    assert result["calendar_completeness"] == "unknown"
    assert result["environment"]["python"]
    assert set(result["environment"]["packages"]) >= {"numpy", "pandas", "scikit-learn", "scipy"}
    assert set(result["environment"]["dependency_file_sha256"]) == {"uv.lock", "pyproject.toml"}
    for fold in result["folds"]:
        assert fold["candidate_metrics"]["n"] == fold["baseline_metrics"]["n"]
        assert fold["candidate_metrics"]["weighting"] == "equal_target_dates"
        assert all(
            row["feature_version_ids"] and row["label_version_ids"] for row in fold["train_samples"]
        )
    assert result["test_status"] == "completed"
    assert result["test"]["metric_scope"] == "eligible_subset"
    assert result["test"]["evaluation_coverage"]["case_fraction"] < 1
    assert result["test"]["evaluation_excluded"]
    assert "forecast_coverage" not in result["test"]["candidate_metrics"]


def test_incomplete_development_does_not_evaluate_test(monkeypatch):
    from fund_research import versioned_nav_folds

    calls = []
    original = versioned_nav_folds.build_versioned_folds

    def spy(*args, **kwargs):
        calls.append(kwargs["include_test"])
        return original(*args, **kwargs)

    monkeypatch.setattr(versioned_nav_folds, "build_versioned_folds", spy)
    days = pd.date_range("2026-01-01", periods=35)
    versions = [
        dict(
            version_id=f"v{i}",
            previous_version_id=None,
            fund_code="000001",
            nav_date=str(day.date()),
            unit_nav=1 + i * 0.01,
            observed_at=f"{day.date()}T01:00:00Z",
            recorded_at=f"{day.date()}T02:00:00Z",
        )
        for i, day in enumerate(days)
    ]
    predictions = [
        dict(
            sample_id=f"p{i}",
            fund_code="000001",
            base_nav_date=str(day.date()),
            target_nav_date=str(days[i + 1].date()),
            prediction_cutoff=f"{day.date()}T12:00:00Z",
        )
        for i, day in enumerate(days[:-1])
    ]
    result = evaluate_versioned_folds(
        pd.DataFrame(versions),
        pd.DataFrame(predictions),
        selection_cutoff="2026-01-28T10:00:00Z",
        evaluation_as_of="2026-02-10T00:00:00Z",
        n_splits=2,
    )
    assert calls == [False]
    assert result["status"] == "development_incomplete"
    assert result["test_status"] == "not_started"
    assert any("two classes" in f.get("reason", "") for f in result["folds"])


def test_missing_environment_dependency_fails(monkeypatch):
    from importlib.metadata import PackageNotFoundError

    import pytest

    from fund_research import versioned_nav_evaluation as module

    def missing(_):
        raise PackageNotFoundError("missing")

    monkeypatch.setattr(module, "version", missing)
    with pytest.raises(ValueError, match="environment dependency identity unavailable"):
        module._environment_identity()


def test_second_stage_identity_or_development_change_is_rejected(monkeypatch):
    import pytest

    from fund_research import versioned_nav_evaluation as module

    days = pd.date_range("2026-01-01", periods=50)
    versions = pd.DataFrame(
        [
            dict(
                version_id=f"v{i}",
                previous_version_id=None,
                fund_code="000001",
                nav_date=str(day.date()),
                unit_nav=1 + i * 0.002 + (i % 2) * 0.02,
                observed_at=f"{day.date()}T01:00:00Z",
                recorded_at=f"{day.date()}T02:00:00Z",
            )
            for i, day in enumerate(days)
        ]
    )
    predictions = pd.DataFrame(
        [
            dict(
                sample_id=f"p{i}",
                fund_code="000001",
                base_nav_date=str(day.date()),
                target_nav_date=str(days[i + 1].date()),
                prediction_cutoff=f"{day.date()}T12:00:00Z",
            )
            for i, day in enumerate(days[:-1])
        ]
    )
    original = module.versioned_nav_folds.build_versioned_folds
    for field in ("input_identity", "folds", "small_float"):

        def altered(*args, **kwargs):
            if kwargs["include_test"] and field == "small_float":
                versions.loc[0, "unit_nav"] = 1.00000000002
            result = original(*args, **kwargs)
            if kwargs["include_test"] and field != "small_float":
                if field == "input_identity":
                    result[field]["versions_sha256"] = "changed"
                else:
                    result[field][0]["training_cutoff"] = "changed"
            return result

        versions.loc[0, "unit_nav"] = 1.00000000001
        monkeypatch.setattr(module.versioned_nav_folds, "build_versioned_folds", altered)
        with pytest.raises(ValueError, match="frozen evaluation changed"):
            evaluate_versioned_folds(
                versions,
                predictions,
                selection_cutoff="2026-02-09T10:00:00Z",
                evaluation_as_of="2026-03-01T00:00:00Z",
                n_splits=2,
            )
