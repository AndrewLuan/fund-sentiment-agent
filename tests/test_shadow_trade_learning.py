"""用合成影子账户验证固定期限标签、冻结输入与逐折时间隔离。"""

import hashlib
import json
import sqlite3
from collections import Counter
from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from test_shadow_learning_archive import live_shadow
from test_shadow_learning_cases import fixture, project

from fund_research.models import Forecast
from fund_research.shadow_learning_archive import archive_shadow_daily_cases
from fund_research.shadow_trade_learning import (
    _prediction_inputs,
    _temporal_folds,
    prepare_shadow_trade_learning,
)


@pytest.mark.parametrize("action", ["buy", "sell"])
def test_real_synthetic_shadow_uses_fixed_horizon_and_receipts(tmp_path, action):
    live, _, _ = live_shadow(tmp_path, action)
    archived = archive_shadow_daily_cases(live)
    before = {
        path: path.read_bytes() for path in live.ledger.root.glob("shadow_learning_case_*.jsonl")
    }
    output = prepare_shadow_trade_learning(live, action=action, horizon=1)
    assert output["status"] == "insufficient_data"
    assert output["protocol"]["action"] == action
    assert output["protocol"]["horizon_open_sessions"] == 1
    assert output["protocol"]["included_in_account_win_rate"] is False
    assert output["source_authentication"] == "unknown"
    assert output["samples"]
    archived_by_id = {case["archive_event_id"]: case for case in archived["cases"]}
    for row in output["samples"]:
        original = archived_by_id[row["archive_event_id"]]
        assert row["label_available_at"] == original["archive_receipt_observed_at"]
        assert row["included_in_account_win_rate"] is False
        assert row["label_quality"] == "provisional_shadow_price"
        assert row["holding_start"] == original["target_nav_date"]
        assert row["holding_end"] == original["valuation_date"]
    assert len({row["scenario_id"] for row in output["samples"]}) == len(output["samples"])
    assert before == {path: path.read_bytes() for path in before}
    outside = prepare_shadow_trade_learning(live, action=action, horizon=2)
    assert outside["samples"] == []
    assert all(row["reason"] == "outside_fixed_horizon" for row in outside["excluded"])


def _daily_samples(count):
    start = date(2026, 1, 1)
    samples = []
    for index in range(count):
        day = start + timedelta(days=index)
        cutoff = datetime.combine(day - timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc)
        available = cutoff + timedelta(days=2, hours=3)
        samples.append(
            {
                "scenario_id": f"scenario-{index}",
                "target_nav_date": day.isoformat(),
                "holding_start": day.isoformat(),
                "holding_end": (day + timedelta(days=1)).isoformat(),
                "information_cutoff": cutoff.isoformat(),
                "label_available_at": available.isoformat(),
                "label": index % 2,
                "prediction_ids": [f"prediction-{index}"],
                "evidence_ids": [f"evidence-{index}"],
                "source_urls": [f"https://example.org/{index}"],
            }
        )
    return samples


def test_continuous_overlapping_windows_are_purged_per_fold_not_merged():
    samples = _daily_samples(18)
    folds, reasons = _temporal_folds(samples, n_splits=2, min_train_samples=2)
    assert reasons == []
    assert len(folds) == 2
    for fold in folds:
        assert fold["usable"]
        assert fold["train_indices"] and fold["validation_indices"]
        assert fold["purged"]
        assert all(
            samples[index]["label_available_at"] < fold["validation_cutoff"]
            and samples[index]["holding_end"] < fold["validation_holding_start"]
            for index in fold["train_indices"]
        )


def test_cross_fold_shared_evidence_and_source_are_purged_without_deleting_samples():
    samples = _daily_samples(18)
    samples[0]["evidence_ids"] = samples[6]["evidence_ids"]
    samples[1]["source_urls"] = samples[6]["source_urls"]
    samples[2]["label_available_at"] = "2026-12-31T00:00:00+00:00"
    original = deepcopy(samples)
    folds, _ = _temporal_folds(samples, n_splits=2, min_train_samples=2)
    first = {row["index"]: row["reasons"] for row in folds[0]["purged"]}
    assert "shared_evidence" in first[0]
    assert "shared_source" in first[1]
    assert "label_not_available" in first[2]
    assert samples == original


def test_evidence_with_distinct_ids_and_same_text_is_retained():
    view, predictions = fixture("buy")
    case = project(view, predictions)["cases"][0]
    prediction = Forecast.model_validate(predictions[0]).model_dump(mode="json")
    evidence = [
        {"evidence_id": identity, "url": "https://example.org/repeated", "content": "快跑"}
        for identity in prediction["evidence_ids"]
    ]
    method = {
        "method_id": "method",
        "name": "synthetic",
        "hypothesis": "synthetic",
        "files": {},
        "parent_method_id": None,
        "recorded_at": "2026-01-02T19:00:00+08:00",
    }
    proof = {
        "prediction": prediction,
        "baselines": [],
        "evidence": evidence,
        "methods": {"method": method},
    }
    payload = json.dumps(case["assumptions"], ensure_ascii=False)
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE shadow_advice_verified (id, payload_sha256, proof, verified_at)")
        db.execute("CREATE TABLE shadow_advice (id, payload)")
        db.execute(
            "INSERT INTO shadow_advice_verified VALUES (?, ?, ?, ?)",
            (
                case["scenario_id"],
                hashlib.sha256(payload.encode()).hexdigest(),
                json.dumps(proof),
                "2026-01-02T20:41:00+08:00",
            ),
        )
        db.execute("INSERT INTO shadow_advice VALUES (?, ?)", (case["scenario_id"], payload))
        session = SimpleNamespace(
            ledger=SimpleNamespace(validate_forecast_dependencies=lambda _: None)
        )
        result = _prediction_inputs(
            session,
            db,
            case,
            {prediction["prediction_id"]: prediction},
            Counter([prediction["prediction_id"]]),
            {row["evidence_id"]: row for row in evidence},
            Counter(row["evidence_id"] for row in evidence),
            {"method": method},
            Counter(["method"]),
        )
    assert [row["content"] for row in result["features"]["evidence"]] == ["快跑", "快跑"]
    assert len(result["evidence_ids"]) == 2


def test_bad_frozen_prediction_is_excluded_individually(tmp_path):
    live, _, _ = live_shadow(tmp_path)
    archived = archive_shadow_daily_cases(live)
    first = next(case for case in archived["cases"] if case["status"] == "observed")
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        raw = db.execute(
            "SELECT proof FROM shadow_advice_verified WHERE id = ?", (first["scenario_id"],)
        ).fetchone()[0]
        proof = json.loads(raw)
        proof["prediction"]["p_up"] = 0.123
        db.execute(
            "UPDATE shadow_advice_verified SET proof = ? WHERE id = ?",
            (json.dumps(proof), first["scenario_id"]),
        )
    output = prepare_shadow_trade_learning(live, action="buy", horizon=1)
    assert any(row["scenario_id"] == first["scenario_id"] for row in output["excluded"])
    assert all(row["scenario_id"] != first["scenario_id"] for row in output["samples"])
    assert output["samples"]


def test_missing_receipt_excludes_only_that_case_without_creating_it(tmp_path):
    live, _, _ = live_shadow(tmp_path)
    archived = archive_shadow_daily_cases(live)
    case = next(row for row in archived["cases"] if row["status"] == "observed")
    path = live.ledger.root / "shadow_learning_case_receipts.jsonl"
    receipts = [json.loads(line) for line in path.read_text().splitlines()]
    path.write_text(
        "".join(
            json.dumps(row) + "\n"
            for row in receipts
            if row["event_id"] != case["archive_event_id"]
        )
    )
    before = path.read_bytes()
    output = prepare_shadow_trade_learning(live, action="buy", horizon=1)
    assert any(
        row["archive_event_id"] == case["archive_event_id"]
        and row["reason"] == "shadow_receipt_unavailable"
        for row in output["excluded"]
    )
    assert path.read_bytes() == before
    assert output["samples"]


@pytest.mark.parametrize(
    "failed_name", ["shadow_learning_case_events", "shadow_learning_case_receipts"]
)
def test_sync_failure_stops_preparation_and_recovery_reuses_receipts(
    tmp_path, monkeypatch, failed_name
):
    from fund_research import shadow_learning_archive as archive

    live, _, _ = live_shadow(tmp_path)
    archived = archive_shadow_daily_cases(live)
    before = {
        path: path.read_bytes() for path in live.ledger.root.glob("shadow_learning_case_*.jsonl")
    }
    original_sync = archive._sync_file

    def fail_selected(ledger, name, check_root):
        if name == failed_name:
            raise OSError("synthetic sync failure")
        return original_sync(ledger, name, check_root)

    monkeypatch.setattr(archive, "_sync_file", fail_selected)
    with pytest.raises(OSError, match="synthetic sync failure"):
        prepare_shadow_trade_learning(live, action="buy", horizon=1)
    assert before == {path: path.read_bytes() for path in before}

    monkeypatch.setattr(archive, "_sync_file", original_sync)
    result = prepare_shadow_trade_learning(live, action="buy", horizon=1)
    receipts = {
        item["archive_event_id"]: item["archive_receipt_observed_at"] for item in archived["cases"]
    }
    assert result["samples"]
    assert all(
        row["label_available_at"] == receipts[row["archive_event_id"]] for row in result["samples"]
    )
    assert before == {path: path.read_bytes() for path in before}


def test_unsynced_receipt_from_failed_archive_requires_sync_before_consumption(
    tmp_path, monkeypatch
):
    from fund_research import shadow_learning_archive as archive

    live, _, _ = live_shadow(tmp_path)
    original_sync = archive._sync_file

    def fail_receipt(ledger, name, check_root):
        if name == archive._RECEIPTS:
            raise OSError("synthetic receipt sync failure")
        return original_sync(ledger, name, check_root)

    monkeypatch.setattr(archive, "_sync_file", fail_receipt)
    with pytest.raises(OSError, match="synthetic receipt sync failure"):
        archive_shadow_daily_cases(live)
    path = live.ledger.root / f"{archive._RECEIPTS}.jsonl"
    before = path.read_bytes()
    receipt = json.loads(before.splitlines()[0])
    with pytest.raises(OSError, match="synthetic receipt sync failure"):
        prepare_shadow_trade_learning(live, action="buy", horizon=1)
    assert path.read_bytes() == before

    monkeypatch.setattr(archive, "_sync_file", original_sync)
    result = prepare_shadow_trade_learning(live, action="buy", horizon=1)
    assert len(result["samples"]) == 1
    assert result["samples"][0]["label_available_at"] == receipt["observed_at"]
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "kwargs",
    [
        {"action": "hold", "horizon": 1},
        {"action": "buy", "horizon": 0},
        {"action": "buy", "horizon": True},
        {"action": "buy", "horizon": 1, "n_splits": 1},
    ],
)
def test_invalid_protocol_rejected_before_session_access(kwargs):
    with pytest.raises(ValueError):
        prepare_shadow_trade_learning(None, **kwargs)
