"""合成净值及本地账本验证共同样本和固定对照。"""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from fund_research import sentiment
from fund_research.ledger import Ledger
from fund_research.models import EvidenceInput
from fund_research.sentiment import AnnotationInput, SnapshotInput
from fund_research.versioned_sentiment_evaluation import evaluate_sentiment_contrasts


def test_common_samples_and_constant_controls(tmp_path, monkeypatch):
    clock = [datetime(2025, 12, 1, tzinfo=timezone.utc)]
    ledger = Ledger(tmp_path / "ledger", clock=lambda: clock[0])
    annotation_method = ledger.add_method(name="a", hypothesis="fixture", files={"a": "fixture"})
    feature_method = ledger.add_method(
        name="f", hypothesis="fixture", files={"s.py": Path(sentiment.__file__).read_text()}
    )
    days = pd.date_range("2026-01-01", periods=36)
    versions, predictions, mapping = [], [], {}
    for i, day in enumerate(days):
        date = day.date().isoformat()
        versions.append(
            dict(
                version_id=f"v{i}",
                previous_version_id=None,
                fund_code="000001",
                nav_date=date,
                unit_nav=1 + i * 0.002 + (i % 2) * 0.02,
                observed_at=f"{date}T01:00:00Z",
                recorded_at=f"{date}T02:00:00Z",
            )
        )
        if i == len(days) - 1:
            continue
        predictions.append(
            dict(
                sample_id=f"p{i}",
                fund_code="000001",
                base_nav_date=date,
                target_nav_date=str(days[i + 1].date()),
                prediction_cutoff=f"{date}T12:00:00Z",
            )
        )
        if i == 12:
            continue
        clock[0] = datetime.fromisoformat(date).replace(tzinfo=timezone.utc, hour=9)
        e = ledger.add_evidence(
            EvidenceInput(
                url=f"https://example.com/{i}",
                content="synthetic negative",
                query="fixture",
                related_funds=["000001"],
                observed_at=clock[0],
            )
        )
        clock[0] += timedelta(minutes=1)
        a = ledger.add_annotation(
            AnnotationInput(
                evidence_id=e.evidence_id,
                fund_code="000001",
                method_id=annotation_method.method_id,
                polarity=-1,
                panic_level=None,
                relevance=1,
                rationale="fixture",
            )
        )
        evidence_cutoff = clock[0]
        clock[0] += timedelta(minutes=1)
        snapshot = ledger.build_sentiment(
            SnapshotInput(
                annotation_ids=[a.annotation_id],
                fund_code="000001",
                base_nav_date=day.date(),
                cutoff_at=evidence_cutoff,
                annotation_method_id=annotation_method.method_id,
                feature_method_id=feature_method.method_id,
            )
        )
        mapping[f"p{i}"] = snapshot["snapshot_id"]
    clock[0] = datetime(2026, 3, 1, tzinfo=timezone.utc)
    result = evaluate_sentiment_contrasts(
        ledger,
        pd.DataFrame(versions),
        pd.DataFrame(predictions),
        mapping,
        delta=0.1,
        selection_cutoff="2026-01-28T10:00:00Z",
        evaluation_as_of="2026-03-01T00:00:00Z",
        n_splits=2,
    )
    assert result["status"] == "completed" and result["selection"] == "all_candidates_fixed"
    assert result["label_precision"] == "decimal_from_float_input_precision_unknown"
    assert result["feature_precision"] == "float64_may_lose_small_differences"
    assert result["model_exported"] is False and result["semantic_verification"] == "unknown"
    rows = [r for fold in result["folds"] for r in fold["evaluation"]]
    assert rows and all(
        r["probabilities"]["same_direction"] == r["probabilities"]["constant_minus"] for r in rows
    )
    assert all(
        r["probabilities"]["reverse_direction"] == r["probabilities"]["constant_plus"] for r in rows
    )
    assert any(x["sample_id"] == "p12" for f in result["folds"] for x in f["evaluation_excluded"])
    assert all(len({m["n"] for m in f["metrics"].values()}) == 1 for f in result["folds"])
    dev = {r["sample_id"] for r in rows}
    test = {r["sample_id"] for r in result["test"]["evaluation"]}
    assert dev.isdisjoint(test)
    import hashlib
    import json

    from typer.testing import CliRunner

    from fund_research.cli import app

    vpath, ppath, mpath = (
        tmp_path / "versions.csv",
        tmp_path / "predictions.csv",
        tmp_path / "mapping.json",
    )
    pd.DataFrame(versions).to_csv(vpath, index=False)
    pd.DataFrame(predictions).to_csv(ppath, index=False)
    mpath.write_text(json.dumps(mapping))
    args = [
        "evaluate-versioned-sentiment",
        str(ledger.root),
        str(vpath),
        str(ppath),
        str(mpath),
        "2026-01-28T10:00:00Z",
        "2026-03-01T00:00:00Z",
        "--delta",
        "0.1",
        "--n-splits",
        "2",
    ]
    cli = CliRunner().invoke(app, args)
    assert cli.exit_code == 0, cli.output
    report = json.loads(cli.stdout)
    assert report["input_file_sha256"] == {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in (("versions", vpath), ("predictions", ppath), ("snapshot_mapping", mpath))
    }
    assert not report["model_exported"] and not report["automatic_promotion"]
    assert not list(tmp_path.rglob("*.joblib")) and not list(tmp_path.rglob("paper.sqlite3"))
    bad = CliRunner().invoke(app, [*args[:5], "bad-time", *args[6:]])
    assert bad.exit_code != 0 and "bad-time" in bad.output
    missing = CliRunner().invoke(app, [args[0], str(tmp_path / "missing"), *args[2:]])
    assert missing.exit_code != 0 and "existing ledger directory required" in missing.output
    mpath.write_text('{"p1":"first","p1":"second"}')
    duplicate = CliRunner().invoke(app, args)
    assert duplicate.exit_code != 0 and "duplicate JSON object key: p1" in duplicate.output
    mpath.write_text(json.dumps(mapping))
    from filelock import FileLock

    acquire = FileLock.acquire
    swapped = []

    def swap_before_lock(lock, *args, **kwargs):
        if not swapped and str(lock.lock_file) == str(ledger.root / ".ledger.lock"):
            swapped.append(True)
            ledger.root.rename(tmp_path / "moved-ledger")
            ledger.root.mkdir()
        return acquire(lock, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(FileLock, "acquire", swap_before_lock)
        changed = CliRunner().invoke(app, args)
    assert (
        swapped and changed.exit_code != 0 and "ledger directory identity changed" in changed.output
    )
    (ledger.root / ".ledger.lock").unlink()
    ledger.root.rmdir()
    (tmp_path / "moved-ledger").rename(ledger.root)

    import pytest

    from fund_research import versioned_sentiment_evaluation as module

    original_pipeline = module.experiment._pipeline

    class MutatingPipeline:
        def __init__(self):
            self.inner = original_pipeline("logistic")

        def fit(self, x, y):
            mapping["p34"] = "changed"
            return self.inner.fit(x, y)

        def predict_proba(self, x):
            return self.inner.predict_proba(x)

    monkeypatch.setattr(module.experiment, "_pipeline", lambda *_: MutatingPipeline())
    with pytest.raises(ValueError, match="snapshot mapping changed"):
        evaluate_sentiment_contrasts(
            ledger,
            pd.DataFrame(versions),
            pd.DataFrame(predictions),
            mapping,
            delta=0.1,
            selection_cutoff="2026-01-28T10:00:00Z",
            evaluation_as_of="2026-03-01T00:00:00Z",
            n_splits=2,
        )


def test_failed_development_never_constructs_or_reads_test(tmp_path, monkeypatch):
    from fund_research import versioned_sentiment_evaluation as module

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
    calls, read_ids = [], []
    original = module.versioned_nav_folds.build_versioned_folds

    def spy(*args, **kwargs):
        calls.append(kwargs["include_test"])
        return original(*args, **kwargs)

    def signal_spy(_ledger, **kwargs):
        read_ids.append(kwargs["sample_id"])
        return dict(signal_status="unknown")

    monkeypatch.setattr(module.versioned_nav_folds, "build_versioned_folds", spy)
    monkeypatch.setattr(module.sentiment_sample_adapter, "adapt_sample", signal_spy)
    ledger = Ledger(tmp_path, clock=lambda: datetime(2026, 3, 1, tzinfo=timezone.utc))
    result = module.evaluate_sentiment_contrasts(
        ledger,
        pd.DataFrame(versions),
        pd.DataFrame(predictions),
        {},
        delta=0.1,
        selection_cutoff="2026-01-28T10:00:00Z",
        evaluation_as_of="2026-03-01T00:00:00Z",
        n_splits=2,
    )
    assert result["status"] == "development_incomplete" and calls == [False]
    assert set(read_ids).isdisjoint(result["protocol"]["test_sample_ids"])
    assert result["protocol"]["n_splits"] == 2 and result["protocol"]["min_train_dates"] == 2
    assert result["protocol"]["test_fraction"] == 0.2 and result["protocol_sha256"]
