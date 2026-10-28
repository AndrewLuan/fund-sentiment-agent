# 功能概述：用手工 OOF 概率验证诊断的全局日期权重与 Brier 恒等式，不执行真实实验。
# 主要职责：diagnostic_result 提供五条跨基金、跨折且同目标日期的案例；手算测试核对
# 概率箱边界、箱内沿用全局权重、三个参照评分、带符号恒等式与 0.5 阈值行为。
# 其他测试检查空箱和无预测候选、部分反馈、不排名、来源限制与不修改输入、独立诊断源码指纹；确认复用
# feedback 的拒绝行为及 experiment._metrics，并禁止拟合、推理、文件加载和网络。
# 输入输出与副作用：全部数据在内存中合成，只调用 probability 的纯函数，不读项目 data。

import hashlib
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import joblib
import numpy as np
import pytest
from sklearn.pipeline import Pipeline

import fund_research.experiment as experiment
import fund_research.feedback as feedback
import fund_research.probability as probability
from fund_research.probability import summarize_probability_diagnostics


def _range(first, last, target, rows, dates):
    return {
        "first_base_date": first,
        "last_base_date": last,
        "last_target_date": target,
        "n_rows": rows,
        "n_dates": dates,
    }


@pytest.fixture
def diagnostic_result():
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
    values = [
        ("000001", "2015-01-10", "2015-01-12", 1, 0.0, 1),
        ("000002", "2015-01-10", "2015-01-12", 0, 0.1, 1),
        ("000003", "2015-01-11", "2015-01-16", 1, 0.1, 1),
        ("000001", "2015-01-13", "2015-01-16", 0, 0.5, 2),
        ("000002", "2015-01-14", "2015-01-17", 1, 1.0, 2),
    ]
    cases = []
    for fund, base, target, label, prediction, fold_id in values:
        fold = folds[fold_id - 1]
        cases.append(
            {
                "fund_code": fund,
                "base_nav_date": base,
                "target_nav_date": target,
                "y_up": label,
                "p_up": prediction,
                "target_return": 0.01 if label else -0.01,
                "baseline_p_up": fold["baseline_p_up"],
                "fold_id": fold_id,
                "train_last_base_date": fold["train"]["last_base_date"],
                "train_last_target_date": fold["train"]["last_target_date"],
            }
        )
    return {
        "experiment_id": "synthetic-probability-diagnostics",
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
                "name": "synthetic",
                "status": "completed",
                "feedback_status": "completed",
                "oof_predictions": cases,
            }
        ],
        "point_in_time_status": "historical_archive_assumption",
        "usage_restriction": "archival_research_only",
        "sentiment_time_mode": "archive_assumption",
        "method_id": "synthetic-method",
        "code_hash": "a" * 64,
        "data_hashes": {"history": "b" * 64},
        "test_predictions": object(),
    }


def test_hand_calculated_global_date_weights_and_three_probability_scores(diagnostic_result):
    report = summarize_probability_diagnostics(diagnostic_result)
    candidate = report["candidates"][0]
    scores = candidate["scores"]
    # Target dates have 2, 2, 1 rows, so weights are 1/2, 1/2, 1/2, 1/2, 1.
    assert scores["model"]["brier_score"] == pytest.approx(0.345)
    assert scores["model"]["direction_accuracy"] == pytest.approx(0.5)
    assert scores["frequency_baseline"]["brier_score"] == pytest.approx(0.3125)
    assert scores["constant_half"]["brier_score"] == pytest.approx(0.25)
    assert scores["constant_half"]["direction_accuracy"] == pytest.approx(2 / 3)
    assert all(score["n"] == 5 and score["n_target_dates"] == 3 for score in scores.values())
    identity = candidate["brier_identity"]
    assert identity["reference_brier"] == 0.25
    assert identity["confidence_penalty"] == pytest.approx(107 / 600)
    assert identity["alignment_credit"] == pytest.approx(1 / 12)
    assert identity["reconstructed_brier"] == pytest.approx(scores["model"]["brier_score"])
    summary = candidate["probability_summary"]
    assert summary == {
        "p_min": 0.0,
        "p_max": 1.0,
        "weighted_abs_distance_from_half": pytest.approx(23 / 60),
        "weighted_predicted_up_rate": pytest.approx(0.5),
        "weight_mass": 3.0,
    }
    assert report["weight_mass_unit"] == "target_date_equivalent"


def test_bin_edges_and_global_weights_are_not_recomputed_within_bins(diagnostic_result):
    candidate = summarize_probability_diagnostics(diagnostic_result)["candidates"][0]
    bins = candidate["bins"]
    assert len(bins) == 10 and sum(bin_["count"] for bin_ in bins) == 5
    assert [bin_["count"] for bin_ in bins] == [3, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    first = bins[0]
    assert first["lower"] == 0 and first["upper"] == 0.1
    assert first["left_closed"] is True and first["right_closed"] is True
    assert first["weight_mass"] == 1.5 and first["weight_fraction"] == 0.5
    assert first["mean_p_up"] == pytest.approx(1 / 15)
    assert first["observed_up_rate"] == pytest.approx(2 / 3)
    assert first["mean_confidence"] == pytest.approx(14 / 15)
    # Reweighting the dates inside this bin would give 0.075 and 0.75 instead.
    assert first["mean_p_up"] != pytest.approx(0.075)
    assert first["observed_up_rate"] != pytest.approx(0.75)
    assert bins[4]["upper"] == 0.5 and bins[4]["mean_p_up"] == 0.5
    assert bins[4]["weight_mass"] == 0.5  # Same target date occurs in both folds.
    assert bins[9]["upper"] == 1 and bins[9]["mean_confidence"] == 1
    assert all(bin_["left_closed"] is False for bin_ in bins[1:])
    assert sum(bin_["weight_mass"] for bin_ in bins) == 3
    assert sum(bin_["weight_fraction"] for bin_ in bins) == pytest.approx(1)
    for index in (1, 2, 3, 5, 6, 7, 8):
        assert bins[index]["weight_mass"] == bins[index]["weight_fraction"] == 0
        assert all(
            bins[index][key] is None for key in ("mean_p_up", "observed_up_rate", "mean_confidence")
        )


def test_wrong_confidence_produces_negative_alignment_credit(diagnostic_result):
    for case in diagnostic_result["candidates"][0]["oof_predictions"]:
        case["p_up"] = 1 - case["y_up"]
    candidate = summarize_probability_diagnostics(diagnostic_result)["candidates"][0]
    assert candidate["brier_identity"] == {
        "reference_brier": 0.25,
        "confidence_penalty": 0.25,
        "alignment_credit": -0.5,
        "reconstructed_brier": 1.0,
    }
    assert candidate["scores"]["model"]["brier_score"] == 1


def test_diagnostic_method_keeps_its_own_source_identity(diagnostic_result):
    report = summarize_probability_diagnostics(diagnostic_result)
    method = report["diagnostic_method"]
    assert (
        method["probability_code_sha256"]
        == hashlib.sha256(Path(probability.__file__).read_bytes()).hexdigest()
    )
    assert (
        method["feedback_code_sha256"]
        == hashlib.sha256(Path(feedback.__file__).read_bytes()).hexdigest()
    )
    assert (
        method["experiment_code_sha256"]
        == hashlib.sha256(Path(experiment.__file__).read_bytes()).hexdigest()
    )
    assert method["bin_edges"] == report["binning"]["edges"]
    assert method["case_weighting"] == report["binning"]["weighting"]
    assert method["recalibration"] is False and method["new_validation"] is False
    assert report["code_hash"] == diagnostic_result["code_hash"]
    assert report["method_id"] == diagnostic_result["method_id"]


def test_partial_and_empty_candidates_remain_explicit_without_ranking(diagnostic_result):
    full = diagnostic_result["candidates"][0]
    partial, empty = deepcopy(full), deepcopy(full)
    partial.update(name="partial", status="failed", feedback_status="partial", error="budget")
    partial["oof_predictions"] = partial["oof_predictions"][:3]
    empty.update(name="empty", status="failed", feedback_status="not_started", oof_predictions=[])
    diagnostic_result["candidates"] = [partial, full, empty]
    diagnostic_result["status"] = "failed"
    diagnostic_result["development_feedback"]["status"] = "partial"
    report = summarize_probability_diagnostics(diagnostic_result)
    assert [item["name"] for item in report["candidates"]] == ["partial", "synthetic", "empty"]
    partial_result, full_result, empty_result = report["candidates"]
    assert partial_result["partial"] is True and partial_result["diagnostic_status"] == "partial"
    assert partial_result["probability_summary"]["weight_mass"] == 2
    assert full_result["partial"] is False and full_result["diagnostic_status"] == "completed"
    assert empty_result["diagnostic_status"] == "no_predictions" and empty_result["partial"] is True
    assert all(
        empty_result[key] is None for key in ("scores", "probability_summary", "brier_identity")
    )
    assert len(empty_result["bins"]) == 10
    assert all(bin_["count"] == 0 and bin_["mean_p_up"] is None for bin_ in empty_result["bins"])
    assert report["partial"] is True
    assert not {"ranking", "recommendation", "selection"}.intersection(report)
    assert all(
        not {"ranking", "recommendation", "selection"}.intersection(item)
        for item in report["candidates"]
    )


def test_metadata_is_preserved_input_unchanged_and_test_cases_never_read(
    diagnostic_result, monkeypatch
):
    class ProtectedResult(dict):
        def get(self, key, default=None):
            assert key not in {"test_predictions", "test_metrics"}
            return super().get(key, default)

        def __getitem__(self, key):
            assert key not in {"test_predictions", "test_metrics"}
            return super().__getitem__(key)

    original_cases = deepcopy(diagnostic_result["candidates"])
    original_source = deepcopy(diagnostic_result["data_hashes"])
    forbidden = Mock(side_effect=AssertionError("unexpected fit, predict, load or network"))
    for method in ("fit", "predict_proba"):
        monkeypatch.setattr(Pipeline, method, forbidden)
    monkeypatch.setattr(joblib, "load", forbidden)
    monkeypatch.setattr("socket.create_connection", forbidden)
    validation = Mock(wraps=probability.summarize_development_cases)
    metrics = Mock(wraps=probability._metrics)
    monkeypatch.setattr(probability, "summarize_development_cases", validation)
    monkeypatch.setattr(probability, "_metrics", metrics)
    report = summarize_probability_diagnostics(ProtectedResult(diagnostic_result))
    assert validation.call_count == 1 and metrics.call_count == 3
    np.testing.assert_array_equal(metrics.call_args_list[-1].args[1], [0.5] * 5)
    forbidden.assert_not_called()
    for key in (
        "experiment_id",
        "point_in_time_status",
        "usage_restriction",
        "sentiment_time_mode",
        "method_id",
        "code_hash",
        "data_hashes",
    ):
        assert report[key] == diagnostic_result[key]
    assert report["evaluation_role"] == "out_of_fold_development"
    assert report["independent_test"] is False and report["direction_threshold"] == 0.5
    report["data_hashes"]["history"] = "changed"
    assert diagnostic_result["data_hashes"] == original_source
    assert diagnostic_result["candidates"] == original_cases


@pytest.mark.parametrize(
    "case_change",
    [
        {"p_up": float("nan")},
        {"p_up": 1.1},
        {"baseline_p_up": 0.3},
        {"target_nav_date": "2015-01-20"},
        {"y_up": True},
    ],
)
def test_original_feedback_rejections_are_not_bypassed(diagnostic_result, case_change):
    diagnostic_result["candidates"][0]["oof_predictions"][0].update(case_change)
    with pytest.raises(ValueError):
        summarize_probability_diagnostics(diagnostic_result)


def test_all_empty_candidates_keep_existing_feedback_rejection(diagnostic_result):
    diagnostic_result["candidates"][0].update(
        status="failed", feedback_status="not_started", oof_predictions=[]
    )
    with pytest.raises(ValueError, match="所有候选均无开发 OOF"):
        summarize_probability_diagnostics(diagnostic_result)
