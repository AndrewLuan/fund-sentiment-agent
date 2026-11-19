"""以合成影子案例核对开发折拟合、目标范围与输入变化。"""

import sqlite3
from copy import deepcopy
from pathlib import Path

import pytest
from test_shadow_learning_archive import live_shadow
from test_shadow_trade_learning import _daily_samples

from fund_research import shadow_learning_cases, shadow_trade_learning, shadow_trade_training
from fund_research.shadow_learning_archive import archive_shadow_daily_cases


def prepared(action="buy", *, count=18, text=True, n_splits=2, minimum=2):
    rows = _daily_samples(count)
    for index, row in enumerate(rows):
        row.update(
            valuation_date=row["holding_end"],
            case_id=f"{row['scenario_id']}:{row['holding_end']}",
            fund_code="000001",
            archive_event_id=f"event-{index}",
            archive_content_sha256="a" * 64,
            archive_receipt_observed_at=row["label_available_at"],
            proof_sha256="b" * 64,
            label_quality="provisional_shadow_price",
            sample_type="shadow_hypothesis",
            included_in_account_win_rate=False,
            metric=shadow_learning_cases._BUY_METRIC
            if action == "buy"
            else shadow_learning_cases._SELL_METRIC,
            metric_exact="1" if row["label"] else "-1",
            features={
                "p_up": 0.8 if row["label"] else 0.2,
                "evidence": (
                    [
                        {
                            "evidence_id": row["evidence_ids"][0],
                            "content": "上涨 反弹" if row["label"] else "快跑 下跌",
                        }
                    ]
                    if text
                    else []
                ),
                "annotations": [],
            },
        )
    folds, reasons = shadow_trade_learning._temporal_folds(rows, n_splits, minimum)
    protocol = {
        "action": action,
        "horizon_open_sessions": 1,
        "probability_target": shadow_trade_learning._TARGETS[action],
        "label_quality": "provisional_shadow_price",
        "sample_type": "shadow_hypothesis",
        "included_in_account_win_rate": False,
        "n_splits": n_splits,
        "min_train_samples": minimum,
    }
    return {
        "schema": "shadow_trade_learning_v1",
        "generated_at": "2027-01-01T00:00:00+00:00",
        "protocol": protocol,
        "status": "insufficient_data" if reasons else "ready",
        "reasons": reasons,
        "samples": rows,
        "excluded": [],
        "folds": folds,
        "input_sha256": shadow_trade_learning._digest(
            {"protocol": protocol, "samples": rows, "excluded": []}
        ),
        "split_sha256": shadow_trade_learning._digest({"protocol": protocol, "folds": folds}),
    }


@pytest.mark.parametrize("action", ["buy", "sell"])
def test_development_folds_keep_shadow_target_and_case_identity(action):
    data = prepared(action)
    original = deepcopy(data)
    result = shadow_trade_training.evaluate_prepared_shadow_candidates(data)
    assert data == original
    assert result["status"] == "completed"
    assert result["input_authentication"] == "caller_supplied"
    assert result["protocol"]["probability_target"] == shadow_trade_learning._TARGETS[action]
    assert result["label_quality"] == "provisional_shadow_price"
    assert result["included_in_account_win_rate"] is False
    assert result["formal_model_authorization"] is False
    assert result["zero_effect_policy"] == "excluded_from_binary_development"
    assert result["corporate_action_coverage"] == "unknown"
    baseline = result["baseline"]
    assert baseline["status"] == "ok"
    assert baseline["metrics"]["weighting"] == "equal_target_dates"
    assert "positive_effect_accuracy" in baseline["metrics"]
    assert "direction_accuracy" not in baseline["metrics"]
    for candidate in result["candidates"].values():
        assert candidate["status"] == "ok"
        assert len(candidate["oof"]) == len(baseline["oof"])
        assert all(row["included_in_account_win_rate"] is False for row in candidate["oof"])
        assert all(row["label_quality"] == "provisional_shadow_price" for row in candidate["oof"])
        assert all(row["archive_event_id"] and row["proof_sha256"] for row in candidate["oof"])


def test_no_samples_and_missing_text_remain_explicit():
    output = shadow_trade_training.evaluate_prepared_shadow_candidates(prepared(count=0))
    assert output["status"] == "insufficient_data"
    assert output["baseline"]["status"] == "no_result"
    output = shadow_trade_training.evaluate_prepared_shadow_candidates(prepared(text=False))
    assert output["status"] == "partial"
    assert output["candidates"]["numeric_logistic"]["status"] == "ok"
    assert output["candidates"]["char_tfidf_logistic"]["status"] == "no_result"
    assert all(
        fold["reason"] == "no_evidence_text"
        for fold in output["candidates"]["char_tfidf_logistic"]["folds"]
    )


def test_fold_tampering_rejected_even_with_recomputed_fingerprint():
    data = prepared()
    data["folds"][0]["train_indices"].append(data["folds"][0]["validation_indices"][0])
    data["split_sha256"] = shadow_trade_learning._digest(
        {"protocol": data["protocol"], "folds": data["folds"]}
    )
    with pytest.raises(ValueError, match="fold plan mismatch"):
        shadow_trade_training.evaluate_prepared_shadow_candidates(data)


@pytest.mark.parametrize(
    "field",
    [
        "metric",
        "metric_exact",
        "label_quality",
        "included_in_account_win_rate",
        "archive_receipt_observed_at",
    ],
)
def test_invalid_shadow_target_or_receipt_rejected(field):
    data = prepared()
    sample = data["samples"][0]
    sample[field] = {
        "metric": shadow_learning_cases._SELL_METRIC,
        "metric_exact": "1",
        "label_quality": "verified",
        "included_in_account_win_rate": True,
        "archive_receipt_observed_at": "2026-01-01T00:00:00+00:00",
    }[field]
    data["input_sha256"] = shadow_trade_learning._digest(
        {"protocol": data["protocol"], "samples": data["samples"], "excluded": data["excluded"]}
    )
    with pytest.raises(ValueError):
        shadow_trade_training.evaluate_prepared_shadow_candidates(data)


def test_live_evaluation_rechecks_and_marks_changed_input_stale(monkeypatch):
    first, changed = prepared(), prepared()
    changed["samples"][0]["features"]["p_up"] = 0.3
    changed["input_sha256"] = shadow_trade_learning._digest(
        {
            "protocol": changed["protocol"],
            "samples": changed["samples"],
            "excluded": changed["excluded"],
        }
    )
    observations = iter([first, changed])
    monkeypatch.setattr(
        shadow_trade_learning, "prepare_shadow_trade_learning", lambda *_a, **_k: next(observations)
    )
    result = shadow_trade_training.evaluate_shadow_candidates(
        None, action="buy", horizon=1, min_train_samples=2
    )
    assert result["status"] == "stale"
    assert "changed" in result["invalidation"]
    assert result["input_authentication"] == "local_shadow_archive"


def test_live_recheck_database_failure_marks_result_stale(monkeypatch):
    data = prepared()
    calls = iter([data, sqlite3.OperationalError("synthetic recheck failure")])

    def prepare(*_args, **_kwargs):
        item = next(calls)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(shadow_trade_learning, "prepare_shadow_trade_learning", prepare)
    result = shadow_trade_training.evaluate_shadow_candidates(
        None, action="buy", horizon=1, min_train_samples=2
    )
    assert result["status"] == "stale"
    assert "synthetic recheck failure" in result["invalidation"]


@pytest.mark.parametrize("package", ["pydantic", "jsonlines", "filelock", "joblib"])
def test_dependency_version_change_marks_live_evaluation_stale(monkeypatch, package):
    data = prepared()
    monkeypatch.setattr(
        shadow_trade_learning, "prepare_shadow_trade_learning", lambda *_a, **_k: data
    )
    original_version = shadow_trade_training.version
    original_evaluate = shadow_trade_training.evaluate_prepared_shadow_candidates
    changed = False

    def version_with_change(name):
        if name == package and changed:
            return "999.0"
        return original_version(name)

    def evaluate_then_change(prepared_data):
        nonlocal changed
        result = original_evaluate(prepared_data)
        changed = True
        return result

    monkeypatch.setattr(shadow_trade_training, "version", version_with_change)
    monkeypatch.setattr(
        shadow_trade_training, "evaluate_prepared_shadow_candidates", evaluate_then_change
    )
    result = shadow_trade_training.evaluate_shadow_candidates(
        None, action="buy", horizon=1, min_train_samples=2
    )
    assert result["status"] == "stale"
    assert result["environment"]["libraries"][package] == original_version(package)
    assert "environment changed" in result["invalidation"]


def test_proof_parser_change_changes_training_source_fingerprint(tmp_path, monkeypatch):
    original = shadow_trade_training._source_hash()
    source = Path(shadow_trade_training.workflow_proof_audit.__file__)
    changed = tmp_path / "workflow_proof_audit.py"
    changed.write_bytes(source.read_bytes() + b"\n# changed proof parser\n")
    monkeypatch.setattr(shadow_trade_training.workflow_proof_audit, "__file__", str(changed))
    assert shadow_trade_training._source_hash() != original


@pytest.mark.parametrize("action", ["buy", "sell"])
def test_real_synthetic_shadow_account_runs_insufficient_research(tmp_path, action):
    live, _, _ = live_shadow(tmp_path, action)
    archive_shadow_daily_cases(live)
    before = {
        path: path.read_bytes() for path in live.ledger.root.glob("shadow_learning_case_*.jsonl")
    }
    result = shadow_trade_training.evaluate_shadow_candidates(
        live, action=action, horizon=1, n_splits=2, min_train_samples=2
    )
    assert result["status"] == "insufficient_data"
    assert result["input_authentication"] == "local_shadow_archive"
    assert result["protocol"]["action"] == action
    assert result["sample_counts"]["included"] == 2
    assert result["sample_counts"]["scenarios"] == 2
    assert result["included_in_account_win_rate"] is False
    assert before == {path: path.read_bytes() for path in before}
