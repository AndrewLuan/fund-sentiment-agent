"""临时 CSV 验证版本化净值评价 CLI 的离线契约。"""

import hashlib
import json

import pandas as pd
from typer.testing import CliRunner

from fund_research.cli import app


def test_versioned_evaluation_cli(tmp_path):
    days = pd.date_range("2026-01-01", periods=50)
    versions = [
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
    versions[40]["unit_nav"] = "1"
    versions[41]["unit_nav"] = "1.0000000000000001"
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
    version_path, prediction_path = tmp_path / "versions.csv", tmp_path / "predictions.csv"
    pd.DataFrame(versions).to_csv(version_path, index=False)
    pd.DataFrame(predictions).to_csv(prediction_path, index=False)
    args = [
        "evaluate-versioned-nav",
        str(version_path),
        str(prediction_path),
        "2026-02-09T18:00:00+08:00",
        "2026-03-01T08:00:00+08:00",
        "--n-splits",
        "2",
    ]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["input_file_sha256"] == {
        "versions": hashlib.sha256(version_path.read_bytes()).hexdigest(),
        "predictions": hashlib.sha256(prediction_path.read_bytes()).hexdigest(),
    }
    dev = {x["sample_id"] for f in report["folds"] for x in f["evaluation"]}
    test = {x["sample_id"] for x in report["test"]["evaluation"]}
    assert dev and test and not dev & test
    sample = next(row for row in report["test"]["evaluation"] if row["sample_id"] == "p40")
    assert sample["y_up"] == 1
    assert report["label_precision"] == "decimal_exact"
    assert report["feature_precision"] == "float64_may_lose_small_differences"
    assert report["model_exported"] is False and report["automatic_promotion"] is False
    assert {p.name for p in tmp_path.iterdir()} == {"versions.csv", "predictions.csv"}
    missing = CliRunner().invoke(app, [args[0], str(tmp_path / "missing.csv"), *args[2:]])
    assert missing.exit_code != 0 and "missing.csv" in missing.output
    invalid = CliRunner().invoke(app, [*args[:3], "not-a-time", *args[4:]])
    assert invalid.exit_code != 0 and "not-a-time" in invalid.output
