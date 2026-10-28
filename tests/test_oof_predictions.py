# 功能概述：用合成多基金数据检查开发折逐例反馈，不读取真实净值或产生实际预测。
# 主要职责：research_input 构造不规则日历与缺失因子；测试核对每候选/折的样本、训练
# 边界、基线与日期等权指标，并统计 Pipeline 调用次数，防止记录反馈触发额外计算。
# 故障注入验证评分、预算和后续拟合失败仍保留已生成案例；原始特征缺值必须写为 null。
# 未预期 RuntimeError 必须终止运行中的候选，区分无反馈与部分反馈；最终拟合失败不降级
# 已完成开发折，避免合法案例因为遗留 running 状态而无法复盘。
# 代码库关系：消费 experiment.run_experiment 的 oof_predictions/development_feedback，
# 覆盖开发反馈与保留测试隔离、档案假设标签，以及共用行转换后原测试记录的兼容性。
# 输入输出与副作用：只使用固定种子的合成 DataFrame 和 pytest monkeypatch；无网络、
# LLM、外部账本、长期任务或模型文件写入。

import json
import math

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

import fund_research.experiment as experiment
from fund_research.experiment import ExperimentError, build_features, run_experiment


@pytest.fixture
def research_input():
    rng = np.random.default_rng(481)
    dates = pd.bdate_range("2023-01-02", periods=180)
    history = pd.concat(
        [
            pd.DataFrame(
                {
                    "fund_code": code,
                    "nav_date": dates,
                    "unit_nav": np.cumprod(1 + rng.normal(0, 0.013, len(dates))),
                }
            )
            for code in ("000001", "000002")
        ],
        ignore_index=True,
    )
    history = history.loc[
        ~((history.fund_code == "000002") & history.nav_date.isin(dates[61:99]))
    ].copy()
    samples = build_features(history)
    sentiment = samples[["fund_code", "base_nav_date"]].copy()
    for field, hour in (("observed_at", 22), ("cutoff_at", 23)):
        sentiment[field] = (sentiment["base_nav_date"] + np.timedelta64(hour, "h")).dt.tz_localize(
            "Asia/Shanghai"
        )
    sentiment["crowd_score"] = np.sin(np.arange(len(sentiment)) / 7)
    sentiment["missing_signal"] = np.where(np.arange(len(sentiment)) % 3, 0.5, np.nan)
    return history, sentiment


def test_oof_reuses_predictions_and_reconstructs_equal_date_metrics(research_input, monkeypatch):
    history, sentiment = research_input
    samples = build_features(history)
    dates = sorted(samples.base_nav_date.unique())
    test_start = pd.Timestamp(dates[-math.ceil(len(dates) * 0.2)])
    test_indices = set(samples.index[samples.base_nav_date >= test_start])
    original_fit, original_predict, original_metrics = (
        Pipeline.fit,
        Pipeline.predict_proba,
        experiment._metrics,
    )
    calls = {"fit": 0, "predict": 0}

    def counted_fit(self, features, labels, *args, **kwargs):
        calls["fit"] += 1
        assert test_indices.isdisjoint(features.index)
        return original_fit(self, features, labels, *args, **kwargs)

    def counted_predict(self, features, *args, **kwargs):
        calls["predict"] += 1
        assert test_indices.isdisjoint(features.index)
        return original_predict(self, features, *args, **kwargs)

    def guarded_metrics(labels, probabilities, target_dates):
        assert (target_dates < test_start).all()
        return original_metrics(labels, probabilities, target_dates)

    monkeypatch.setattr(Pipeline, "fit", counted_fit)
    monkeypatch.setattr(Pipeline, "predict_proba", counted_predict)
    monkeypatch.setattr(experiment, "_metrics", guarded_metrics)
    result = run_experiment(history, sentiment=sentiment, evaluation_mode="development_only")
    assert calls == {"fit": 2 * 3 + 1, "predict": 2 * 3}
    assert result["development_feedback"] == {
        "evaluation_role": "out_of_fold_development",
        "independent_test": False,
        "direction_threshold": 0.5,
        "status": "completed",
        "features_included": False,
        "feature_stage": None,
    }
    assert not {"test_predictions", "test_metrics", "evaluated_test_cases"}.intersection(result)
    for candidate in result["candidates"]:
        assert candidate["feedback_status"] == "completed"
        rows = pd.DataFrame(candidate["oof_predictions"])
        assert "features" not in rows
        assert not rows.duplicated(["fund_code", "base_nav_date"]).any()
        assert rows.groupby("target_nav_date").fold_id.nunique().max() > 1
        reconstructed = original_metrics(
            rows.y_up, rows.p_up.to_numpy(), pd.to_datetime(rows.target_nav_date)
        )
        assert reconstructed == candidate["validation_metrics"]
        baseline = original_metrics(
            rows.y_up, rows.baseline_p_up.to_numpy(), pd.to_datetime(rows.target_nav_date)
        )
        assert baseline == result["validation_baseline_metrics"]
        for fold_id, fold in enumerate(result["validation_folds"], start=1):
            observed = rows.loc[rows.fold_id == fold_id]
            expected = samples.loc[
                samples.base_nav_date.between(
                    fold["validation"]["first_base_date"], fold["validation"]["last_base_date"]
                )
                & (samples.target_nav_date < test_start)
            ]
            assert len(observed) == len(expected) == fold["validation"]["n_rows"]
            actual_keys = set(zip(observed.fund_code, observed.base_nav_date, strict=True))
            expected_keys = set(
                zip(expected.fund_code, expected.base_nav_date.dt.strftime("%Y-%m-%d"), strict=True)
            )
            assert actual_keys == expected_keys
            assert observed.baseline_p_up.eq(fold["baseline_p_up"]).all()
            assert observed.train_last_base_date.eq(fold["train"]["last_base_date"]).all()
            assert observed.train_last_target_date.eq(fold["train"]["last_target_date"]).all()
            assert (observed.train_last_target_date < observed.base_nav_date).all()


def test_optional_raw_features_are_nullable_and_do_not_change_model(research_input):
    history, sentiment = research_input
    without = run_experiment(history, sentiment=sentiment, evaluation_mode="development_only")
    with_features = run_experiment(
        history, sentiment=sentiment, evaluation_mode="development_only", include_oof_features=True
    )
    assert without["method_id"] == with_features["method_id"]
    assert without["selection"] == with_features["selection"]
    assert with_features["development_feedback"]["feature_stage"] == "pre_imputation"
    assert with_features["development_feedback"]["features_included"] is True
    json.dumps(with_features, allow_nan=False)
    merged, _ = experiment._add_sentiment(build_features(history), sentiment)
    merged = merged.set_index(["fund_code", "base_nav_date"])
    found_missing = False
    for original, candidate in zip(without["candidates"], with_features["candidates"], strict=True):
        assert candidate["validation_metrics"] == original["validation_metrics"]
        for bare, row in zip(
            original["oof_predictions"], candidate["oof_predictions"], strict=True
        ):
            assert {key: value for key, value in row.items() if key != "features"} == bare
            assert set(row["features"]) == set(candidate["feature_columns"])
            source = merged.loc[(row["fund_code"], pd.Timestamp(row["base_nav_date"]))]
            for key, value in row["features"].items():
                if pd.isna(source[key]):
                    assert value is None
                    found_missing = True
                else:
                    assert value == source[key]
    assert found_missing


@pytest.mark.parametrize("failure", ["metrics", "budget", "next_fit"])
def test_generated_oof_rows_survive_later_failure(research_input, monkeypatch, failure):
    history, _ = research_input
    original_fit, original_predict, original_metrics = (
        Pipeline.fit,
        Pipeline.predict_proba,
        experiment._metrics,
    )
    calls = {"fit": 0, "predict": 0}

    def controlled_fit(self, features, labels, *args, **kwargs):
        calls["fit"] += 1
        if failure == "next_fit" and calls["fit"] == 2:
            raise ValueError("controlled later fit failure")
        return original_fit(self, features, labels, *args, **kwargs)

    def counted_predict(self, features, *args, **kwargs):
        result = original_predict(self, features, *args, **kwargs)
        calls["predict"] += 1
        return result

    def controlled_metrics(labels, probabilities, target_dates):
        if failure == "metrics" and calls["predict"]:
            raise ValueError("controlled metric failure")
        return original_metrics(labels, probabilities, target_dates)

    monkeypatch.setattr(Pipeline, "fit", controlled_fit)
    monkeypatch.setattr(Pipeline, "predict_proba", counted_predict)
    monkeypatch.setattr(experiment, "_metrics", controlled_metrics)
    if failure == "budget":
        monkeypatch.setattr(experiment.time, "monotonic", lambda: 1300 if calls["predict"] else 0)
    with pytest.raises(ExperimentError) as caught:
        run_experiment(history, evaluation_mode="development_only")
    result = caught.value.record
    candidate = result["candidates"][0]
    assert result["status"] == candidate["status"] == "failed"
    assert result["development_feedback"]["status"] == candidate["feedback_status"] == "partial"
    assert (
        len(candidate["oof_predictions"]) == result["validation_folds"][0]["validation"]["n_rows"]
    )
    assert {row["fold_id"] for row in candidate["oof_predictions"]} == {1}
    assert not {"test_predictions", "test_metrics", "evaluated_test_cases"}.intersection(result)


@pytest.mark.parametrize("error_type", [ValueError, RuntimeError])
def test_oof_completion_is_independent_of_final_refit_failure(
    research_input, monkeypatch, error_type
):
    history, _ = research_input
    original_fit = Pipeline.fit
    fits = 0

    def controlled_fit(self, features, labels, *args, **kwargs):
        nonlocal fits
        fits += 1
        if fits == 4:
            raise error_type("controlled final fit failure")
        return original_fit(self, features, labels, *args, **kwargs)

    monkeypatch.setattr(Pipeline, "fit", controlled_fit)
    with pytest.raises(ExperimentError, match="controlled final fit") as caught:
        run_experiment(history, evaluation_mode="development_only")
    result = caught.value.record
    assert result["status"] == "failed"
    assert result["development_feedback"]["status"] == "completed"
    assert result["candidates"][0]["status"] == "completed"
    assert result["candidates"][0]["feedback_status"] == "completed"
    assert "error" not in result["candidates"][0]
    assert {row["fold_id"] for row in result["candidates"][0]["oof_predictions"]} == {1, 2, 3}


@pytest.mark.parametrize("failure", ["metrics", "first_fit"])
def test_unexpected_error_terminates_candidate_and_preserves_feedback(
    research_input, monkeypatch, failure
):
    history, _ = research_input
    original_fit, original_predict, original_metrics = (
        Pipeline.fit,
        Pipeline.predict_proba,
        experiment._metrics,
    )
    predicted = False

    def controlled_fit(self, features, labels, *args, **kwargs):
        if failure == "first_fit":
            raise RuntimeError("controlled unexpected first fit failure")
        return original_fit(self, features, labels, *args, **kwargs)

    def counted_predict(self, features, *args, **kwargs):
        nonlocal predicted
        result = original_predict(self, features, *args, **kwargs)
        predicted = True
        return result

    def controlled_metrics(labels, probabilities, target_dates):
        if failure == "metrics" and predicted:
            raise RuntimeError("controlled unexpected metric failure")
        return original_metrics(labels, probabilities, target_dates)

    monkeypatch.setattr(Pipeline, "fit", controlled_fit)
    monkeypatch.setattr(Pipeline, "predict_proba", counted_predict)
    monkeypatch.setattr(experiment, "_metrics", controlled_metrics)
    with pytest.raises(ExperimentError, match="controlled unexpected") as caught:
        run_experiment(history, evaluation_mode="development_only")
    result = caught.value.record
    candidate = result["candidates"][0]
    assert result["status"] == candidate["status"] == "failed"
    assert result["error"]["type"] == candidate["error_type"] == "RuntimeError"
    assert candidate["error"] == result["error"]["message"]
    expected_status = "partial" if failure == "metrics" else "not_started"
    assert candidate["feedback_status"] == expected_status
    assert result["development_feedback"]["status"] == expected_status
    expected_count = result["validation_folds"][0]["validation"]["n_rows"] if predicted else 0
    assert len(candidate["oof_predictions"]) == expected_count
    if predicted:
        assert {row["fold_id"] for row in candidate["oof_predictions"]} == {1}
    assert "evaluated_test_cases" not in result


def test_failed_candidate_keeps_overall_feedback_partial(research_input, monkeypatch):
    history, sentiment = research_input
    original_fit = Pipeline.fit

    def reject_external(self, features, labels, *args, **kwargs):
        if "crowd_score" in features:
            raise ValueError("controlled candidate failure")
        return original_fit(self, features, labels, *args, **kwargs)

    monkeypatch.setattr(Pipeline, "fit", reject_external)
    result = run_experiment(history, sentiment=sentiment, evaluation_mode="development_only")
    assert result["status"] == "completed"
    assert result["development_feedback"]["status"] == "partial"
    assert result["candidates"][0]["feedback_status"] == "completed"
    assert result["candidates"][1]["feedback_status"] == "not_started"
    assert result["candidates"][1]["oof_predictions"] == []


def test_holdout_changes_leave_oof_feedback_unchanged_and_full_rows_compatible(research_input):
    history, _ = research_input
    original = run_experiment(history, evaluation_mode="development_only")
    changed = history.copy()
    changed.loc[changed.nav_date >= original["split"]["test"]["first_base_date"], "unit_nav"] *= 1.2
    again = run_experiment(changed, evaluation_mode="development_only")
    assert original["method_id"] == again["method_id"]
    assert original["candidates"][0]["oof_predictions"] == again["candidates"][0]["oof_predictions"]
    full = run_experiment(history)
    assert full["candidates"][0]["oof_predictions"] == original["candidates"][0]["oof_predictions"]
    assert all(
        set(row)
        == {"fund_code", "base_nav_date", "target_nav_date", "y_up", "target_return", "p_up"}
        for row in full["test_predictions"]
    )


def test_archive_oof_keeps_research_semantics_and_early_failure_has_no_feedback(research_input):
    history, observed = research_input
    archive = observed.drop(columns="observed_at")
    archive["source_date"] = archive.base_nav_date - np.timedelta64(1, "D")
    archive["assumed_available_at"] = (
        archive.base_nav_date + np.timedelta64(12, "h")
    ).dt.tz_localize("Asia/Shanghai")
    result = run_experiment(
        history,
        sentiment=archive,
        sentiment_time_mode="archive_assumption",
        evaluation_mode="development_only",
        sentiment_provenance={
            "kind": "historical_archive",
            "retrieved_at": "2026-01-02T00:00:00+00:00",
            "manifest": {"source": "synthetic_fixture"},
            "availability_assumption": {
                "lag_calendar_days": 1,
                "available_hour": 12,
                "timezone": "Asia/Shanghai",
            },
        },
    )
    assert result["usage_restriction"] == "archival_research_only"
    assert result["point_in_time_status"] == "historical_archive_assumption"
    assert result["development_feedback"]["independent_test"] is False
    assert result["development_feedback"]["status"] == "completed"
    assert "evaluated_test_cases" not in result
    with pytest.raises(ExperimentError, match="布尔值") as caught:
        run_experiment(history, include_oof_features="true")
    assert caught.value.record["development_feedback"]["status"] == "not_started"
    assert caught.value.record["candidates"] == []
