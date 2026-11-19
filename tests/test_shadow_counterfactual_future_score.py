"""固定期限未来样本配对与日期等权评分的离线测试。"""

from copy import deepcopy
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from filelock import FileLock

from fund_research import shadow_counterfactual_future_score as scoring


def _fixture():
    training = [{"case_id": "training-case"}]
    model = {
        "model_id": "model",
        "event_id": "model-event",
        "model_sha256": "model-sha",
        "evaluation": {"samples": training},
    }
    deps = {
        "model_event_id": "model-event",
        "model_sha256": "model-sha",
        "model_completion_sha256": "model-completion",
        "baseline": {"sample_sha256": scoring.directories._digest(training), "probability": 0.5},
    }
    plan = {
        "event_sha256": "plan-hash",
        "identity": {
            "protocol": {
                "plan_id": "plan",
                "model_id": "model",
                "start_at": "2024-01-01T00:00:00Z",
            },
            "dependencies": deps,
        },
    }
    rows, signals, archived, receipts, confirmations = [], [], {}, {}, {}
    for i, (day, label, probability, overlap) in enumerate(
        [
            ("2024-01-03", 1, 0.9, "no_common_url"),
            ("2024-01-03", 0, 0.9, "overlap"),
            ("2024-01-04", 0, 0.1, "unknown"),
        ]
    ):
        prediction_id, opportunity_id, case_id = f"prediction-{i}", f"opportunity-{i}", f"case-{i}"
        forecast = {
            "prediction_id": prediction_id,
            "fund_code": f"00{i:04d}",
            "target_nav_date": day,
            "information_cutoff": "2024-01-02T10:00:00Z",
        }
        result = {
            "probability_target": scoring.plans._SHADOW_TARGET,
            "fixed_horizon_net_profit_probability": probability,
            "baseline_probability": 0.5,
            "baseline_case_ids": ["training-case"],
            "model_event_id": "model-event",
            "model_sha256": "model-sha",
            "model_completion_sha256": "model-completion",
        }
        signal = {
            "status": "predicted",
            "opportunity_timing": "within_deadline",
            "completion": {"observed_at": "2024-01-02T12:00:00Z"},
            "opportunity_receipt": {"observed_at": "2024-01-02T11:30:00Z"},
            "result_event": {
                "started_at": "2024-01-02T11:45:00Z",
                "recorded_at": "2024-01-02T11:55:00Z",
            },
            "result_receipt": {"observed_at": "2024-01-02T11:59:00Z"},
            "opportunity": {
                "opportunity_id": opportunity_id,
                "identity": {
                    "plan_id": "plan",
                    "model_id": "model",
                    "prediction_id": prediction_id,
                    "intent_id": f"intent-{i}",
                },
                "dependencies": {"forecast": forecast, "deadline": "2024-01-02T12:30:00Z"},
            },
            "result": result,
        }
        case = {
            "status": "observed",
            "reason": None,
            "label_target": scoring.plans._SHADOW_TARGET,
            "label_quality": "provisional_shadow_registered_ledger",
            "plan_id": "plan",
            "fund_code": forecast["fund_code"],
            "target_nav_date": day,
            "prediction_id": prediction_id,
            "scenario_key": f"scenario-{i}",
            "forecast_sha256": scoring.directories._digest(forecast),
            "label": "positive" if label else "negative",
            "binary_label": label,
        }
        archive_event = {"event_id": case_id, "case_sha256": f"case-sha-{i}", "case": case}
        rows.append(
            {
                "window_status": "due",
                "scope_status": "eligible",
                "fund_code": forecast["fund_code"],
                "target_nav_date": day,
                "window_cutoff": "2024-01-02T12:30:00Z",
                "prediction": {
                    "status": "timely_eligible",
                    "prediction_id": prediction_id,
                    "intent_id": f"intent-{i}",
                },
                "signal_v2": {"status": "missing_signal"},
                "signal": {
                    "status": "timely",
                    "opportunity_id": opportunity_id,
                    "source_overlap": overlap,
                },
                "case": {"status": case["label"], "scenario_key": case["scenario_key"]},
                "archive": {
                    "status": "confirmed",
                    "case_event_id": case_id,
                    "case_sha256": archive_event["case_sha256"],
                    "confirmed_at": "2024-01-15T00:00:00Z",
                },
            }
        )
        signals.append(signal)
        archived[f"key-{i}"] = archive_event
        receipts[case_id] = {"receipt_sha256": f"receipt-{i}"}
        confirmations[case_id] = {
            "receipt_sha256": f"receipt-{i}",
            "confirmed_at": "2024-01-15T00:00:00Z",
        }
    return rows, plan, signals, archived, receipts, confirmations, model


def test_paired_equal_date_brier_log_loss_and_no_common_url():
    rows, plan, signals, archived, receipts, confirmations, model = _fixture()
    annotated, paired = scoring._pairs(
        rows, plan, signals, archived, receipts, confirmations, model
    )
    assert all(row["scoring"]["status"] == "paired" for row in annotated)
    assert len(paired) == 3
    metrics = scoring._report_metrics(paired)
    assert metrics["model"]["brier_score"] == pytest.approx(0.21)
    assert metrics["baseline"]["brier_score"] == pytest.approx(0.25)
    assert metrics["brier_improvement"] == pytest.approx(0.04)
    assert metrics["model"]["log_loss"] > 0
    no_common_url = scoring._report_metrics(
        [r for r in paired if r["normalized_url_overlap"] == "no_common_url"]
    )
    assert no_common_url["n"] == 1


def test_preserve_every_window_and_reject_nonpaired_states():
    rows, plan, signals, archived, receipts, confirmations, model = _fixture()
    variants = [
        ("future", "window_status", "future"),
        ("missing", "prediction", {"status": "no_prediction"}),
        ("late", "signal", {"status": "late"}),
        ("pending", "case", {"status": "pending_payment"}),
        ("unknown", "case", {"status": "unknown", "reason": "audit proof damaged"}),
        ("zero", "case", {"status": "zero"}),
        ("delayed", "case", {"status": "delayed_exit"}),
        ("unconfirmed", "archive", {"status": "confirmation_unknown"}),
    ]
    extra = []
    for i, (name, field, value) in enumerate(variants):
        row = deepcopy(rows[0])
        row["fund_code"] = f"extra-{i}"
        row["signal"] = {"status": "not_applicable"}
        row["archive"] = {"status": "not_applicable"}
        row[field] = value
        row["test"] = name
        extra.append(row)
    annotated, paired = scoring._pairs(
        rows + extra, plan, signals, archived, receipts, confirmations, model
    )
    assert len(annotated) == len(rows) + len(extra)
    assert len(paired) == 3
    assert all(row["scoring"]["status"] == "excluded" for row in annotated[3:])


@pytest.mark.parametrize(
    "field", ["prediction_id", "fund_code", "target_nav_date", "plan_id", "label_target"]
)
def test_case_identity_mismatch_never_scores(field):
    rows, plan, signals, archived, receipts, confirmations, model = _fixture()
    archived["key-0"]["case"][field] = "different"
    annotated, paired = scoring._pairs(
        rows, plan, signals, archived, receipts, confirmations, model
    )
    assert annotated[0]["scoring"]["status"] == "unknown"
    assert len(paired) == 2


def test_late_signal_and_changed_baseline_never_score():
    rows, plan, signals, archived, receipts, confirmations, model = _fixture()
    signals[0]["completion"]["observed_at"] = "2024-01-02T12:31:00Z"
    signals[1]["result"]["baseline_probability"] = 0.6
    annotated, paired = scoring._pairs(
        rows, plan, signals, archived, receipts, confirmations, model
    )
    assert [row["scoring"]["status"] for row in annotated] == ["unknown", "unknown", "paired"]
    assert len(paired) == 1


def test_empty_scoring_is_waiting():
    assert scoring._report_metrics([]) == {
        "status": "waiting",
        "reason": "no_eligible_pairs",
        "n": 0,
    }


def test_inputs_changed_during_scoring_do_not_return_metrics(monkeypatch, tmp_path):
    rows, plan, signals, archived, receipts, confirmations, model = _fixture()
    session = SimpleNamespace(
        lock=FileLock(tmp_path / "session.lock"),
        ledger=SimpleNamespace(lock=FileLock(tmp_path / "ledger.lock")),
        clock=lambda: datetime(2024, 2, 1, tzinfo=timezone.utc),
    )
    grid = {
        "status": "observed",
        "model_status": "available",
        "rows": rows,
        "observed_at": "2024-02-01T00:00:00Z",
    }
    changed = deepcopy(grid)
    changed["rows"][0]["case"]["status"] = "zero"
    calls = iter([grid, changed])
    monkeypatch.setattr(scoring, "_source_hash", lambda: "loaded")
    monkeypatch.setattr(scoring, "_LOADED_SOURCE", "loaded")
    monkeypatch.setattr(scoring.coverage, "_source_hash", lambda: "coverage")
    monkeypatch.setattr(scoring.coverage, "_LOADED_SOURCE", "coverage")
    monkeypatch.setattr(
        scoring.coverage, "evaluate_expected_coverage", lambda *args, **kwargs: next(calls)
    )
    monkeypatch.setattr(
        scoring.evaluation_plans,
        "read_future_evaluation",
        lambda *args: {"status": "registered", "event": plan},
    )
    monkeypatch.setattr(
        scoring.archive, "_records", lambda *args: (archived, receipts, confirmations)
    )
    monkeypatch.setattr(
        scoring.models, "_records", lambda *args: ({"model-event": model}, {}, {}, {}, set())
    )
    monkeypatch.setattr(scoring.signals, "read_future_signals", lambda *args: signals)
    monkeypatch.setattr(scoring.evaluation_signals, "read_evaluation_signals", lambda *args: [])
    monkeypatch.setattr(scoring.signals, "_records", lambda *args: ({}, {}, {}, {}, {}))
    monkeypatch.setattr(scoring.evaluation_signals, "_records", lambda *args: ({}, {}, {}, {}, {}))
    result = scoring.evaluate_paired_future_scores(session, evaluation_plan_id="id")
    assert result["status"] == "unknown"
    assert result["reason"] == "evaluation_inputs_changed"
    assert "paired_metrics" not in result


def test_public_score_keeps_windows_and_never_claims_formal_superiority(monkeypatch, tmp_path):
    rows, plan, signals, archived, receipts, confirmations, model = _fixture()
    future = deepcopy(rows[0])
    future["window_status"] = "future"
    future["target_nav_date"] = "2024-02-01"
    future["signal"] = {"status": "future"}
    future["archive"] = {"status": "future"}
    all_rows = rows + [future]
    session = SimpleNamespace(
        lock=FileLock(tmp_path / "session.lock"),
        ledger=SimpleNamespace(lock=FileLock(tmp_path / "ledger.lock")),
        clock=lambda: datetime(2024, 2, 1, tzinfo=timezone.utc),
    )
    grid = {
        "status": "observed",
        "model_status": "available",
        "rows": all_rows,
        "observed_at": "2024-02-01T00:00:00Z",
    }
    monkeypatch.setattr(scoring, "_source_hash", lambda: "loaded")
    monkeypatch.setattr(scoring, "_LOADED_SOURCE", "loaded")
    monkeypatch.setattr(scoring.coverage, "_source_hash", lambda: "coverage")
    monkeypatch.setattr(scoring.coverage, "_LOADED_SOURCE", "coverage")
    monkeypatch.setattr(
        scoring.coverage, "evaluate_expected_coverage", lambda *args, **kwargs: deepcopy(grid)
    )
    monkeypatch.setattr(
        scoring.evaluation_plans,
        "read_future_evaluation",
        lambda *args: {"status": "registered", "event": plan},
    )
    monkeypatch.setattr(
        scoring.archive, "_records", lambda *args: (archived, receipts, confirmations)
    )
    monkeypatch.setattr(
        scoring.models, "_records", lambda *args: ({"model-event": model}, {}, {}, {}, set())
    )
    monkeypatch.setattr(scoring.signals, "read_future_signals", lambda *args: signals)
    monkeypatch.setattr(scoring.evaluation_signals, "read_evaluation_signals", lambda *args: [])
    monkeypatch.setattr(scoring.signals, "_records", lambda *args: ({}, {}, {}, {}, {}))
    monkeypatch.setattr(scoring.evaluation_signals, "_records", lambda *args: ({}, {}, {}, {}, {}))
    result = scoring.evaluate_paired_future_scores(session, evaluation_plan_id="id")
    assert result["status"] == "observed", result
    assert len(result["windows"]) == 4
    assert result["windows"][-1]["scoring"]["status"] == "excluded"
    assert result["paired_metrics"]["model"]["brier_score"] == pytest.approx(0.21)
    assert result["normalized_url_overlap_counts"] == {
        "no_common_url": 1,
        "overlap": 1,
        "unknown": 1,
    }
    assert result["no_common_normalized_url_metrics"]["n"] == 1
    assert result["source_independence"] == "unknown"
    assert result["author_independence"] == "unknown"
    assert result["content_independence"] == "unknown"
    assert result["audience_independence"] == "unknown"
    assert result["formal_forward_superiority_eligible"] is False
    assert result["included_in_account_win_rate"] is False


@pytest.mark.parametrize("kind", ["window", "signal", "case"])
def test_conflicting_references_all_unknown_in_any_order(kind):
    rows, plan, signals, archived, receipts, confirmations, model = _fixture()
    for i, row in enumerate(rows):
        row["test_key"] = f"original-{i}"
    duplicate = deepcopy(rows[0])
    duplicate["test_key"] = "duplicate"
    if kind != "window":
        duplicate["fund_code"] = "999999"
        duplicate["target_nav_date"] = "2024-01-05"
    if kind == "signal":
        duplicate["archive"] = {"status": "missing"}
    elif kind == "case":
        duplicate["signal"] = {"status": "missing_signal"}
    else:
        duplicate["signal"] = {"status": "missing_signal"}
        duplicate["archive"] = {"status": "missing"}
    candidates = rows + [duplicate]
    forward, scored_forward = scoring._pairs(
        candidates, plan, signals, archived, receipts, confirmations, model
    )
    backward, scored_backward = scoring._pairs(
        list(reversed(candidates)), plan, signals, archived, receipts, confirmations, model
    )

    def summary(values):
        return {row["test_key"]: row["scoring"] for row in values}

    assert summary(forward) == summary(backward)
    assert summary(forward)["original-0"] == {
        "status": "unknown",
        "reason": "duplicate_window_signal_or_case",
    }
    assert summary(forward)["duplicate"] == {
        "status": "unknown",
        "reason": "duplicate_window_signal_or_case",
    }
    assert (
        {row["case_event_id"] for row in scored_forward}
        == {row["case_event_id"] for row in scored_backward}
        == {"case-1", "case-2"}
    )


def test_partial_known_urls_do_not_enter_complete_no_overlap_subset():
    rows, plan, signals, archived, receipts, confirmations, model = _fixture()
    rows[0]["signal"]["source_overlap"] = "unknown"
    rows[0]["signal"]["known_url_overlap"] = "none_in_known_sources"
    annotated, paired = scoring._pairs(
        rows, plan, signals, archived, receipts, confirmations, model
    )
    assert paired[0]["normalized_url_overlap"] == "unknown"
    assert (
        scoring._report_metrics(
            [row for row in paired if row["normalized_url_overlap"] == "no_common_url"]
        )["n"]
        == 0
    )
    presented = scoring._presentation_rows(annotated)
    assert presented[0]["signal"]["known_url_overlap"] == "none_in_known_sources"
    assert presented[0]["signal"]["source_independence"] == "unknown"


def _v2_fixture():
    from test_shadow_counterfactual_future_coverage import _v2_binding_fixture

    rows, plan, v1_signals, archived, receipts, confirmations, model = _fixture()
    example, registered = _v2_binding_fixture()
    binding = example["opportunity"]["dependencies"]["evaluation"]
    dependencies = registered["event"]["identity"]["dependencies"]
    dependencies["baseline"]["sample_sha256"] = scoring.directories._digest(
        model["evaluation"]["samples"]
    )
    binding["baseline"]["sample_sha256"] = dependencies["baseline"]["sample_sha256"]
    plan = registered["event"]
    signals = []
    for row, source in zip(rows, v1_signals, strict=True):
        value = deepcopy(source)
        value["evaluation_binding"] = "predeclared_local_observation"
        value["opportunity"]["schema"] = scoring.evaluation_signals._SCHEMA
        value["opportunity"]["identity"]["evaluation_plan_id"] = "eval"
        value["opportunity"]["dependencies"]["evaluation"] = deepcopy(binding)
        value["opportunity"]["dependencies"]["plan_id"] = "plan"
        value["opportunity"]["dependencies"]["plan_event_sha256"] = dependencies[
            "plan_event_sha256"
        ]
        value["opportunity"]["dependencies"]["plan_confirmation_sha256"] = dependencies[
            "plan_confirmation_sha256"
        ]
        value["result"]["model_completion_sha256"] = dependencies["model_completion_sha256"]
        row["signal_v2"] = deepcopy(row["signal"])
        row["signal"] = {"status": "missing_signal"}
        signals.append(value)
    return rows, plan, signals, archived, receipts, confirmations, model, registered


def test_v2_pairs_only_with_current_predeclared_binding():
    rows, plan, signals, archived, receipts, confirmations, model, registered = _v2_fixture()
    annotated, paired = scoring._pairs(
        rows,
        plan,
        signals,
        archived,
        receipts,
        confirmations,
        model,
        signal_field="signal_v2",
        evaluation_plan_id="eval",
        registered=registered,
    )
    assert len(paired) == 3
    assert all(row["scoring"]["status"] == "paired" for row in annotated)
    signals[0]["opportunity"]["dependencies"]["evaluation"]["plan_completion_sha256"] = "changed"
    annotated, paired = scoring._pairs(
        rows,
        plan,
        signals,
        archived,
        receipts,
        confirmations,
        model,
        signal_field="signal_v2",
        evaluation_plan_id="eval",
        registered=registered,
    )
    assert annotated[0]["scoring"] == {
        "status": "unknown",
        "reason": "evaluation binding unavailable",
    }
    assert len(paired) == 2


def test_cross_version_conflict_excludes_both_without_order_preference():
    rows, plan, v2_signals, archived, receipts, confirmations, model, registered = _v2_fixture()
    rows[0]["signal"] = deepcopy(rows[0]["signal_v2"])
    key = scoring.signals._hash(
        ["plan", rows[0]["prediction"]["intent_id"], rows[0]["prediction"]["prediction_id"]]
    )
    for version, reports, options in (
        ("signal", deepcopy(v2_signals), {}),
        ("signal_v2", v2_signals, {"evaluation_plan_id": "eval", "registered": registered}),
    ):
        annotated, paired = scoring._pairs(
            rows,
            plan,
            reports,
            archived,
            receipts,
            confirmations,
            model,
            signal_field=version,
            cross_version_conflicts={key},
            **options,
        )
        assert annotated[0]["scoring"] == {
            "status": "unknown",
            "reason": "cross_version_opportunity_conflict",
        }
        assert len(paired) == (0 if version == "signal" else 2)


def test_public_v2_only_keeps_version_results_separate(monkeypatch, tmp_path):
    rows, plan, v2_signals, archived, receipts, confirmations, model, registered = _v2_fixture()
    session = SimpleNamespace(
        lock=FileLock(tmp_path / "session.lock"),
        ledger=SimpleNamespace(lock=FileLock(tmp_path / "ledger.lock")),
        clock=lambda: datetime(2024, 2, 1, tzinfo=timezone.utc),
    )
    grid = {
        "status": "observed",
        "model_status": "available",
        "rows": rows,
        "observed_at": "2024-02-01T00:00:00Z",
    }
    monkeypatch.setattr(scoring, "_source_hash", lambda: "loaded")
    monkeypatch.setattr(scoring, "_LOADED_SOURCE", "loaded")
    monkeypatch.setattr(scoring.coverage, "_source_hash", lambda: "coverage")
    monkeypatch.setattr(scoring.coverage, "_LOADED_SOURCE", "coverage")
    monkeypatch.setattr(
        scoring.coverage, "evaluate_expected_coverage", lambda *args, **kwargs: deepcopy(grid)
    )
    monkeypatch.setattr(
        scoring.evaluation_plans, "read_future_evaluation", lambda *args: deepcopy(registered)
    )
    monkeypatch.setattr(
        scoring.archive, "_records", lambda *args: (archived, receipts, confirmations)
    )
    monkeypatch.setattr(
        scoring.models, "_records", lambda *args: ({"model-event": model}, {}, {}, {}, set())
    )
    monkeypatch.setattr(scoring.signals, "read_future_signals", lambda *args: [])
    monkeypatch.setattr(
        scoring.evaluation_signals, "read_evaluation_signals", lambda *args: deepcopy(v2_signals)
    )
    monkeypatch.setattr(scoring.signals, "_records", lambda *args: ({}, {}, {}, {}, {}))
    monkeypatch.setattr(scoring.evaluation_signals, "_records", lambda *args: ({}, {}, {}, {}, {}))
    result = scoring.evaluate_paired_future_scores(session, evaluation_plan_id="eval")
    assert result["status"] == "observed", result
    assert result["signal_versions"]["v1"]["paired_metrics"]["n"] == 0
    assert result["signal_versions"]["v2"]["paired_metrics"]["n"] == 3
    assert result["signal_versions"]["v2"]["paired_metrics"]["model"][
        "brier_score"
    ] == pytest.approx(0.21)
    assert result["formal_forward_superiority_eligible"] is False
    assert result["model_selection_time_authentication"] == "unknown"
