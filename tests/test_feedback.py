# 功能概述：用手工开发折外案例验证复盘的日期等权、边界与失败留存，不运行训练。
# 主要职责：development_result 构造目标日期跨基金及跨折重叠的五条案例；测试核对
# 原始对错计数与日期等权评分的差别、基线同样评分、部分失败与无反馈、输入校验及特征保留。
# 代码库关系：调用 feedback.summarize_development_cases；用 spy 确认复用已有 _metrics，
# 并禁止模型拟合、推理、文件加载和网络连接，确保汇总不触发新的实验或额外 LLM。
# 输入输出与副作用：全部数据在内存内创建；不读取项目 data、模型、真实预测或测试留出集。
# probability-report CLI 测试复用同一手工案例，只写临时 JSON；核对原文件哈希、裸结果与
# 账本包装交接及缺少开发反馈时的拒绝，不写实验账本或改动预测。

import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import joblib
import pytest
from sklearn.pipeline import Pipeline
from typer.testing import CliRunner

import fund_research.feedback as feedback
from fund_research.cli import app
from fund_research.feedback import summarize_development_cases


def _range(first, last, target, rows, dates):
    return {
        "first_base_date": first,
        "last_base_date": last,
        "last_target_date": target,
        "n_rows": rows,
        "n_dates": dates,
    }


@pytest.fixture
def development_result():
    folds = [
        {
            "train": _range("2015-01-01", "2015-01-07", "2015-01-08", 12, 7),
            "validation": _range("2015-01-10", "2015-01-11", "2015-01-16", 3, 2),
            "baseline_p_up": 0.25,
        },
        {
            "train": _range("2015-01-01", "2015-01-10", "2015-01-12", 16, 10),
            "validation": _range("2015-01-13", "2015-01-14", "2015-01-17", 2, 2),
            "baseline_p_up": 0.75,
        },
    ]
    raw = [
        ("000001", "2015-01-10", "2015-01-12", 1, 0.9, 0.02, 1),
        ("000002", "2015-01-10", "2015-01-12", 0, 0.8, 0.0, 1),
        ("000003", "2015-01-11", "2015-01-16", 1, 0.4, 0.01, 1),
        ("000001", "2015-01-13", "2015-01-16", 0, 0.2, -0.01, 2),
        ("000002", "2015-01-14", "2015-01-17", 1, 0.5, 0.02, 2),
    ]
    rows = []
    for fund, base, target, label, probability, target_return, fold_id in raw:
        fold = folds[fold_id - 1]
        rows.append(
            {
                "fund_code": fund,
                "base_nav_date": base,
                "target_nav_date": target,
                "y_up": label,
                "p_up": probability,
                "target_return": target_return,
                "baseline_p_up": fold["baseline_p_up"],
                "fold_id": fold_id,
                "train_last_base_date": fold["train"]["last_base_date"],
                "train_last_target_date": fold["train"]["last_target_date"],
            }
        )
    return {
        "experiment_id": "synthetic-development",
        "status": "completed",
        "development_feedback": {
            "evaluation_role": "out_of_fold_development",
            "independent_test": False,
            "direction_threshold": 0.5,
            "status": "completed",
            "features_included": False,
            "feature_stage": None,
        },
        "split": {"test": {"first_base_date": "2015-01-20"}},
        "validation_folds": folds,
        "candidates": [
            {
                "name": "price_only",
                "status": "completed",
                "feedback_status": "completed",
                "oof_predictions": rows,
            }
        ],
        "test_predictions": [{"must_not_read": "independent holdout"}],
    }


def test_irregular_target_dates_are_equal_weighted_in_every_group(development_result):
    original = deepcopy(development_result)
    result = summarize_development_cases(development_result)
    candidate = result["candidates"][0]
    overall = candidate["overall"]
    assert overall["n"] == 5
    assert overall["n_target_dates"] == 3
    assert (overall["n_correct"], overall["n_incorrect"]) == (3, 2)
    assert overall["direction_accuracy"] == pytest.approx(2 / 3)
    assert overall["direction_accuracy"] != 3 / 5
    assert overall["brier_score"] == pytest.approx((0.325 + 0.20 + 0.25) / 3)
    assert overall["baseline"]["brier_score"] == pytest.approx(0.3125)
    assert overall["baseline"]["direction_accuracy"] == pytest.approx(0.5)
    assert (overall["baseline"]["n_correct"], overall["baseline"]["n_incorrect"]) == (2, 3)
    assert candidate["by_fold"]["1"]["brier_score"] == pytest.approx((0.325 + 0.36) / 2)
    assert candidate["by_fold"]["2"]["brier_score"] == pytest.approx((0.04 + 0.25) / 2)
    assert candidate["by_fund"]["000001"]["n_correct"] == 2
    assert candidate["by_fund"]["000003"]["n_incorrect"] == 1
    assert candidate["by_predicted_direction"]["up"]["direction_accuracy"] == pytest.approx(0.75)
    assert candidate["by_predicted_direction"]["not_up"]["direction_accuracy"] == pytest.approx(0.5)
    assert candidate["partial"] is False
    assert all(fold["complete"] for fold in candidate["fold_coverage"])
    assert result["independent_test"] is False
    assert not {"selection", "ranking", "test_predictions"}.intersection(result)
    assert development_result == original


def test_case_derivations_threshold_and_preimputation_features_are_preserved(development_result):
    declaration = development_result["development_feedback"]
    declaration.update(features_included=True, feature_stage="pre_imputation")
    development_result["candidates"][0]["feature_columns"] = ["return_1", "missing_sentiment"]
    for row in development_result["candidates"][0]["oof_predictions"]:
        row["features"] = {"return_1": 0.1, "missing_sentiment": None}
    result = summarize_development_cases(development_result)
    cases = result["candidates"][0]["cases"]
    assert cases[0]["correct"] is True
    assert cases[0]["baseline_correct"] is False
    assert cases[0]["per_case_brier"] == pytest.approx(0.01)
    assert cases[0]["baseline_brier"] == pytest.approx(0.5625)
    assert cases[-1]["p_up"] == 0.5 and cases[-1]["predicted_direction"] == "up"
    assert cases[1]["target_return"] == 0 and cases[1]["y_up"] == 0
    assert cases[0]["features"] == {"return_1": 0.1, "missing_sentiment": None}
    cases[0]["features"]["return_1"] = 999
    assert development_result["candidates"][0]["oof_predictions"][0]["features"]["return_1"] == 0.1


def test_partial_failed_and_empty_candidates_remain_separate_without_ranking(development_result):
    full = development_result["candidates"][0]
    partial, empty = deepcopy(full), deepcopy(full)
    partial.update(
        name="partial_candidate", status="failed", feedback_status="partial", error="budget"
    )
    partial["oof_predictions"] = partial["oof_predictions"][:3]
    empty.update(
        name="no_predictions",
        status="failed",
        feedback_status="not_started",
        oof_predictions=[],
        error="first fit failed",
    )
    development_result["candidates"] = [partial, full, empty]
    development_result["status"] = "failed"
    development_result["development_feedback"]["status"] = "partial"
    result = summarize_development_cases(development_result)
    assert [candidate["name"] for candidate in result["candidates"]] == [
        "partial_candidate",
        "price_only",
        "no_predictions",
    ]
    reported_partial, reported_full, reported_empty = result["candidates"]
    assert reported_partial["partial"] is True
    assert reported_partial["overall"]["n"] == 3
    assert reported_partial["fold_coverage"][1]["observed_n"] == 0
    assert reported_full["partial"] is False
    assert reported_empty["overall"] is None and reported_empty["cases"] == []
    assert reported_empty["has_predictions"] is False and reported_empty["partial"] is True
    assert result["partial"] is True


def test_all_rows_do_not_override_failed_aggregate_scoring(development_result):
    development_result["status"] = "failed"
    development_result["development_feedback"]["status"] = "partial"
    development_result["candidates"][0].update(status="failed", feedback_status="partial")
    result = summarize_development_cases(development_result)["candidates"][0]
    assert all(fold["complete"] for fold in result["fold_coverage"])
    assert result["partial"] is True and result["status"] == "failed"


def test_final_fit_failure_does_not_erase_completed_oof_feedback(development_result):
    development_result["status"] = "failed"
    result = summarize_development_cases(development_result)
    assert result["experiment_status"] == "failed"
    assert result["candidates"][0]["partial"] is False


def test_fold_id_presence_does_not_claim_complete_coverage(development_result):
    development_result["candidates"][0]["oof_predictions"].pop(1)
    candidate = summarize_development_cases(development_result)["candidates"][0]
    assert set(candidate["by_fold"]) == {"1", "2"}
    assert candidate["partial"] is True
    assert candidate["fold_coverage"][0] == {
        "fold_id": 1,
        "expected_n": 3,
        "observed_n": 2,
        "complete": False,
    }


def test_existing_metrics_are_reused_without_fit_loading_network_or_test_access(
    development_result, monkeypatch
):
    class ProtectedResult(dict):
        def get(self, key, default=None):
            assert key not in {"test_predictions", "test_metrics"}
            return super().get(key, default)

        def __getitem__(self, key):
            assert key not in {"test_predictions", "test_metrics"}
            return super().__getitem__(key)

    forbidden = Mock(side_effect=AssertionError("unexpected fit, predict, load or network"))
    monkeypatch.setattr(Pipeline, "fit", forbidden)
    monkeypatch.setattr(Pipeline, "predict_proba", forbidden)
    monkeypatch.setattr(joblib, "load", forbidden)
    monkeypatch.setattr("socket.create_connection", forbidden)
    spy = Mock(wraps=feedback._metrics)
    monkeypatch.setattr(feedback, "_metrics", spy)
    result = summarize_development_cases(ProtectedResult(development_result))
    assert result["candidates"][0]["overall"]["n"] == 5
    assert spy.call_count == 16  # overall + 3 funds + 2 folds + 2 directions, each with baseline.
    forbidden.assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [
        ("p_up", float("nan")),
        ("p_up", float("inf")),
        ("p_up", -0.1),
        ("p_up", 1.1),
        ("p_up", "0.9"),
        ("p_up", True),
        ("baseline_p_up", float("nan")),
        ("baseline_p_up", -0.1),
        ("baseline_p_up", 1.1),
        ("baseline_p_up", 0.3),
        ("y_up", 2),
        ("y_up", -1),
        ("y_up", 0.5),
        ("y_up", True),
        ("y_up", "1"),
        ("target_return", float("nan")),
        ("target_return", float("inf")),
        ("target_return", 0),
        ("target_return", -0.1),
        ("fold_id", 0),
        ("fold_id", 3),
        ("fold_id", True),
        ("fold_id", 1.5),
        ("fund_code", ""),
    ],
)
def test_rejects_invalid_probability_label_return_or_fold(development_result, field, value):
    development_result["candidates"][0]["oof_predictions"][0][field] = value
    with pytest.raises(ValueError):
        summarize_development_cases(development_result)


@pytest.mark.parametrize(
    "field",
    [
        "base_nav_date",
        "target_nav_date",
        "train_last_base_date",
        "train_last_target_date",
    ],
)
@pytest.mark.parametrize(
    "value",
    [
        "2015-01-10T00:00:00",
        "2015-01-10T00:00:00+08:00",
        "2015-02-30",
    ],
)
def test_rejects_timestamp_or_invalid_calendar_dates(development_result, field, value):
    development_result["candidates"][0]["oof_predictions"][0][field] = value
    with pytest.raises(ValueError, match="日期|时间"):
        summarize_development_cases(development_result)


@pytest.mark.parametrize(
    "field,value",
    [
        ("base_nav_date", "2015-01-09"),
        ("base_nav_date", "2015-01-12"),
        ("target_nav_date", "2015-01-10"),
        ("target_nav_date", "2015-01-17"),
        ("train_last_base_date", "2015-01-06"),
        ("train_last_target_date", "2015-01-09"),
    ],
)
def test_rejects_case_outside_declared_validation_or_training_boundary(
    development_result, field, value
):
    development_result["candidates"][0]["oof_predictions"][0][field] = value
    with pytest.raises(ValueError, match="验证范围|训练边界"):
        summarize_development_cases(development_result)


def test_rejects_training_label_at_validation_start(development_result):
    development_result["validation_folds"][0]["train"]["last_target_date"] = "2015-01-10"
    with pytest.raises(ValueError, match="训练标签"):
        summarize_development_cases(development_result)


def test_rejects_development_target_at_test_boundary(development_result):
    development_result["split"]["test"]["first_base_date"] = "2015-01-17"
    with pytest.raises(ValueError, match="测试分界"):
        summarize_development_cases(development_result)


def test_rejects_overlapping_validation_base_ranges(development_result):
    second = development_result["validation_folds"][1]
    second["validation"]["first_base_date"] = "2015-01-11"
    second["train"].update(last_base_date="2015-01-09", last_target_date="2015-01-10")
    with pytest.raises(ValueError, match="重叠或倒序"):
        summarize_development_cases(development_result)


@pytest.mark.parametrize("duplicate_kind", ["same_row", "target_across_folds"])
def test_rejects_duplicate_fund_date_keys(development_result, duplicate_kind):
    rows = development_result["candidates"][0]["oof_predictions"]
    if duplicate_kind == "same_row":
        rows.append(deepcopy(rows[0]))
    else:
        rows[2]["fund_code"] = "000001"  # Same target as fold 2 for this fund.
    with pytest.raises(ValueError, match="重复"):
        summarize_development_cases(development_result)


def test_rejects_more_cases_than_planned_fold(development_result):
    rows = development_result["candidates"][0]["oof_predictions"]
    extra = deepcopy(rows[0])
    extra["fund_code"] = "000004"
    rows.append(extra)
    with pytest.raises(ValueError, match="计划行数"):
        summarize_development_cases(development_result)


@pytest.mark.parametrize(
    "change,error",
    [
        (lambda r: r.pop("development_feedback"), "旧实验"),
        (lambda r: r["candidates"][0].pop("oof_predictions"), "缺少 OOF"),
        (lambda r: r["candidates"][0].update(oof_predictions=[]), "均无"),
        (lambda r: r["development_feedback"].update(independent_test=True), "声明无效"),
        (lambda r: r["development_feedback"].update(direction_threshold=0.6), "声明无效"),
        (lambda r: r["candidates"].append(deepcopy(r["candidates"][0])), "唯一"),
    ],
)
def test_rejects_legacy_no_feedback_or_invalid_declarations(development_result, change, error):
    change(development_result)
    with pytest.raises(ValueError, match=error):
        summarize_development_cases(development_result)


def test_rejects_nonfinite_raw_features_without_changing_missing_values(development_result):
    development_result["development_feedback"].update(
        features_included=True, feature_stage="pre_imputation"
    )
    development_result["candidates"][0]["feature_columns"] = ["raw"]
    for row in development_result["candidates"][0]["oof_predictions"]:
        row["features"] = {"raw": None}
    development_result["candidates"][0]["oof_predictions"][0]["features"]["raw"] = float("nan")
    with pytest.raises(ValueError, match="有限数值"):
        summarize_development_cases(development_result)


def test_archive_restrictions_and_provenance_survive_price_only_selection(development_result):
    context = {
        "point_in_time_status": "historical_archive_assumption",
        "usage_restriction": "archival_research_only",
        "sentiment_time_mode": "archive_assumption",
        "method_id": "synthetic-method",
        "code_hash": "a" * 64,
        "data_hashes": {"development_samples": "b" * 64},
    }
    development_result.update(deepcopy(context))
    result = summarize_development_cases(development_result)
    assert result["candidates"][0]["name"] == "price_only"
    assert {key: result[key] for key in context} == context
    result["data_hashes"]["development_samples"] = "changed copy"
    assert development_result["data_hashes"] == context["data_hashes"]


@pytest.mark.parametrize("columns", [None, [], ["wrong"], ["raw", "raw"]])
def test_original_features_must_match_declared_candidate_columns(development_result, columns):
    development_result["development_feedback"].update(
        features_included=True, feature_stage="pre_imputation"
    )
    candidate = development_result["candidates"][0]
    candidate["feature_columns"] = columns
    for row in candidate["oof_predictions"]:
        row["features"] = {"raw": None}
    with pytest.raises(ValueError, match="feature_columns"):
        summarize_development_cases(development_result)


def test_context_must_be_strictly_json_serializable(development_result):
    development_result["data_hashes"] = {"unexpected": float("nan")}
    with pytest.raises(ValueError, match="JSON"):
        summarize_development_cases(development_result)


@pytest.mark.parametrize("wrapped", [False, True])
def test_probability_cli_preserves_input_and_identifies_source(
    development_result, tmp_path, wrapped
):
    record = (
        {"experiment_id": "ledger-record", "result": development_result}
        if wrapped
        else development_result
    )
    path = tmp_path / "development.json"
    payload = json.dumps(record).encode("utf-8")
    path.write_bytes(payload)
    config = Path(__file__).resolve().parents[1] / "config/project.toml"
    response = CliRunner().invoke(
        app,
        [
            "--config",
            str(config),
            "--data-dir",
            str(tmp_path / "ledger"),
            "probability-report",
            str(path),
        ],
    )
    assert response.exit_code == 0, response.output
    result = json.loads(response.stdout)
    assert result["source_sha256"] == sha256(payload).hexdigest()
    assert result["source_ledger_record_id"] == ("ledger-record" if wrapped else None)
    assert result["experiment_id"] == "synthetic-development"
    assert result["independent_test"] is False
    assert result["candidates"][0]["scores"]["constant_half"]["brier_score"] == pytest.approx(0.25)
    assert len(result["candidates"][0]["bins"]) == 10
    assert path.read_bytes() == payload
    assert not (tmp_path / "ledger").exists()


def test_probability_cli_rejects_test_only_result(tmp_path):
    path = tmp_path / "test-only.json"
    path.write_text(json.dumps({"status": "completed", "test_predictions": []}))
    config = Path(__file__).resolve().parents[1] / "config/project.toml"
    response = CliRunner().invoke(app, ["--config", str(config), "probability-report", str(path)])
    assert response.exit_code != 0
    assert "旧实验" in response.output or "开发" in response.output
