# 功能概述：用合成净值与档案因子验证显式历史可用时间假设，不读取真实档案或运行真实研究。
# 主要职责：archive_input 固定两基金样本及可追溯来源；各测试检查自然日滞后、整点时区、
# 截止边界、获取时间与历史假设分离，确认 verified 声明不会豁免校验或自动切换模式。
# 训练测试复用 experiment.run_experiment 的现有 Pipeline、日期切分与评分，守卫保留
# 测试日期不被预测或评分；模型和清单必须保留档案限制，predict_model 在加载前拒绝。
# 代码库关系：只调用 fund_research.experiment 的同步入口与时间合并函数；既有 observed
# 模式及旧模型兼容性继续由 test_experiment.py 覆盖，不修改其 fixture 或实际账本。
# 输入输出与副作用：只创建 pytest tmp_path 内的合成 joblib/JSON；无网络、LLM 或实盘数据。

import json
from copy import deepcopy

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

import fund_research.experiment as experiment
from fund_research.experiment import ExperimentError, build_features, predict_model, run_experiment


@pytest.fixture
def archive_input():
    rng = np.random.default_rng(407)
    dates = pd.bdate_range("2023-01-02", periods=180)
    history = pd.concat(
        [
            pd.DataFrame(
                {
                    "fund_code": code,
                    "nav_date": dates,
                    "unit_nav": np.cumprod(1 + rng.normal(0, 0.01, len(dates))),
                }
            )
            for code in ("000001", "000002")
        ],
        ignore_index=True,
    )
    samples = build_features(history)
    archive = samples[["fund_code", "base_nav_date"]].copy()
    archive["source_date"] = archive["base_nav_date"] - np.timedelta64(1, "D")
    archive["assumed_available_at"] = (
        archive["base_nav_date"] + np.timedelta64(12, "h")
    ).dt.tz_localize("Asia/Shanghai")
    archive["cutoff_at"] = (archive["base_nav_date"] + np.timedelta64(23, "h")).dt.tz_localize(
        "Asia/Shanghai"
    )
    archive["log1p_epu"] = np.log1p(50 + 10 * np.sin(np.arange(len(archive)) / 9))
    source = {
        "kind": "historical_archive",
        "retrieved_at": "2026-01-02T00:00:00+00:00",
        "manifest": {"source_url": "https://example.invalid/synthetic.xlsx", "sha256": "a" * 64},
        "availability_assumption": {
            "lag_calendar_days": 1,
            "available_hour": 12,
            "timezone": "Asia/Shanghai",
        },
    }
    return history, archive, source


def _run(inputs, **kwargs):
    history, archive, source = inputs
    options = {
        "sentiment": archive,
        "sentiment_provenance": source,
        "sentiment_time_mode": "archive_assumption",
        "evaluation_mode": "development_only",
    }
    options.update(kwargs)
    return run_experiment(history, **options)


def test_archive_reuses_development_split_without_scoring_holdout(archive_input, monkeypatch):
    history, archive, source = archive_input
    price_only = run_experiment(history, evaluation_mode="development_only")
    samples = build_features(history)
    test_start = pd.Timestamp(price_only["split"]["test"]["first_base_date"])
    test_indices = set(samples.loc[samples.base_nav_date >= test_start].index)
    original_predict = Pipeline.predict_proba
    original_metrics = experiment._metrics

    def guarded_predict(self, features):
        assert test_indices.isdisjoint(features.index)
        return original_predict(self, features)

    def guarded_metrics(labels, probabilities, target_dates):
        assert (target_dates < test_start).all()
        return original_metrics(labels, probabilities, target_dates)

    monkeypatch.setattr(Pipeline, "predict_proba", guarded_predict)
    monkeypatch.setattr(experiment, "_metrics", guarded_metrics)
    result = _run(archive_input)
    assert result["split"] == price_only["split"]
    assert result["validation_folds"] == price_only["validation_folds"]
    assert result["validation_baseline_metrics"] == price_only["validation_baseline_metrics"]
    assert [item["name"] for item in result["candidates"]] == [
        "price_only",
        "price_plus_sentiment",
    ]
    assert result["candidates"][1]["feature_columns"] == experiment.PRICE_FEATURES + ["log1p_epu"]
    assert result["point_in_time_status"] == "historical_archive_assumption"
    assert result["heldout_status"] == "reserved_not_evaluated"
    assert not {"test_predictions", "test_metrics", "evaluated_test_cases"}.intersection(result)
    assert result["archive_provenance"] == source
    assert pd.Timestamp(source["retrieved_at"]) > archive["cutoff_at"].max()
    source["manifest"]["sha256"] = "changed"
    assert result["archive_provenance"]["manifest"]["sha256"] == "a" * 64


def test_archive_generic_calendar_lag_and_missing_values_preserve_samples(archive_input):
    history, archive, source = archive_input
    assumption = source["availability_assumption"]
    assumption.update(lag_calendar_days=2, available_hour=17)
    archive["source_date"] = archive["base_nav_date"] - np.timedelta64(2, "D")
    archive["assumed_available_at"] = (
        (archive["base_nav_date"] + np.timedelta64(17, "h"))
        .dt.tz_localize("Asia/Shanghai")
        .dt.tz_convert("UTC")
    )
    monday = archive.loc[archive.base_nav_date.dt.dayofweek == 0].iloc[0]
    assert monday.source_date.dayofweek == 5
    archive.loc[0, "log1p_epu"] = np.nan
    supplied = archive.drop(index=1)
    samples = build_features(history)
    merged, features = experiment._add_sentiment(
        samples,
        supplied,
        time_mode="archive_assumption",
        availability_assumption=experiment._archive_context(source),
    )
    assert features == ["log1p_epu"]
    pd.testing.assert_frame_equal(merged[samples.columns], samples)
    assert merged.loc[:1, "log1p_epu"].isna().all()
    assert merged.loc[1, "assumed_available_at"] is pd.NaT


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("source_date", "2023-01-09", "自然日滞后"),
        ("assumed_available_at", "2023-01-09T11:00:00+08:00", "可用日期/小时"),
        ("assumed_available_at", "2023-01-09T12:01:00+08:00", "可用日期/小时"),
        ("assumed_available_at", "2023-01-09T12:00:00", "带时区"),
        ("cutoff_at", "2023-01-09T11:00:00+08:00", "晚于 cutoff_at"),
        ("cutoff_at", "2023-01-10T00:00:00+08:00", "目标净值日期"),
        ("observed_at", "2023-01-09T12:00:00+08:00", "不能携带 observed_at"),
    ],
)
def test_archive_rejects_invalid_row_times_even_if_claimed_verified(
    archive_input, field, value, error
):
    _, archive, source = archive_input
    source["verified"] = True
    if field in archive:
        archive[field] = archive[field].astype(object)
    archive.loc[0, field] = value
    with pytest.raises(ExperimentError, match=error) as caught:
        _run(archive_input)
    assert caught.value.record["status"] == "failed"
    assert caught.value.record["archive_provenance"] == source
    assert caught.value.record["usage_restriction"] == "archival_research_only"
    assert "evaluated_test_cases" not in caught.value.record


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("kind", "ledger_snapshots", "kind 必须为 historical_archive"),
        ("manifest", {}, "非空 manifest"),
        ("retrieved_at", "2099-01-01T00:00:00+00:00", "不能晚于当前时间"),
        ("retrieved_at", "2026-01-01T00:00:00", "带时区"),
        ("lag_calendar_days", 0, "正整数"),
        ("lag_calendar_days", True, "正整数"),
        ("available_hour", 24, "0..23"),
        ("available_hour", False, "0..23"),
        ("timezone", "UTC", "必须为 Asia/Shanghai"),
    ],
)
def test_archive_requires_explicit_valid_source(archive_input, field, value, error):
    source = archive_input[2]
    if field in {"lag_calendar_days", "available_hour", "timezone"}:
        source["availability_assumption"][field] = value
    else:
        source[field] = value
    with pytest.raises(ExperimentError, match=error) as caught:
        _run(archive_input)
    assert caught.value.record["sentiment_provenance"] == source
    assert "evaluated_test_cases" not in caught.value.record


def test_archive_mode_is_never_inferred_or_allowed_in_full_evaluation(archive_input):
    history, archive, source = archive_input
    with pytest.raises(ExperimentError, match="显式 sentiment_time_mode"):
        run_experiment(history, sentiment=archive, evaluation_mode="development_only")
    disguised = archive.drop(columns=["source_date", "assumed_available_at"])
    disguised["observed_at"] = disguised["cutoff_at"]
    with pytest.raises(ExperimentError, match="historical_archive 来源需要显式"):
        run_experiment(history, sentiment=disguised, sentiment_provenance=source)
    with pytest.raises(ExperimentError, match="仅允许 evaluation_mode=development_only"):
        _run(archive_input, evaluation_mode="full")
    with pytest.raises(ExperimentError, match="candidate_set=default"):
        _run(archive_input, candidate_set="extended")
    with pytest.raises(ExperimentError, match="必须提供档案特征"):
        _run(archive_input, sentiment=None)
    with pytest.raises(ExperimentError, match="来源对象"):
        _run(archive_input, sentiment_provenance=None)


def test_archive_artifacts_reject_forward_inference_even_if_price_model_wins(
    archive_input, tmp_path, monkeypatch
):
    output = tmp_path / "archive.joblib"
    result = _run(archive_input, model_output=output, max_candidates=1)
    manifest = json.loads(output.with_name(output.name + ".json").read_text())
    bundle = joblib.load(output)
    assert result["selection"]["method"] == "price_only"
    for artifact in (manifest, bundle):
        assert artifact["sentiment_time_mode"] == "archive_assumption"
        assert artifact["usage_restriction"] == "archival_research_only"
        assert artifact["archive_provenance"] == archive_input[2]
        assert artifact["availability_assumption"] == archive_input[2]["availability_assumption"]
        assert artifact["training_sentiment_provenance"] == {"kind": "not_used_by_selected_model"}

    def forbidden_load(*args, **kwargs):
        pytest.fail("已标明档案限制的模型不应进入 joblib.load")

    monkeypatch.setattr(joblib, "load", forbidden_load)
    with pytest.raises(ValueError, match="archival_research_only"):
        predict_model(output, archive_input[0])
    monkeypatch.undo()
    # 清单丢失新字段时，模型内嵌的限制仍阻止它被误认为旧版普通模型。
    legacy_manifest = deepcopy(manifest)
    for field in (
        "sentiment_time_mode",
        "usage_restriction",
        "availability_assumption",
        "archive_provenance",
    ):
        legacy_manifest.pop(field)
    output.with_name(output.name + ".json").write_text(json.dumps(legacy_manifest))
    with pytest.raises(ValueError, match="archival_research_only"):
        predict_model(output, archive_input[0])
