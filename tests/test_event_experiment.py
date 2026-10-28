# 功能概述：用合成净值和公告档案验证 event_mask 与现有实验流程的集成，不读取真实研究数据。
# 主要职责：event_input 构造固定的多基金样本和事件；测试核对原候选、频率基线、样本标签
# 与时间折保持一致，SimpleImputer 只拟合训练行，保留测试区间不参与预测或评分。
# 产物测试区分原价格/遮蔽价格输入，验证来源与源码指纹、档案专用限制、失败元数据与 OOF 留存；
# 特征纯函数的时间假设和遮蔽细节由 test_event_features.py 负责，此处不重复实现算法。
# 代码库关系：调用 event_features.mask_event_features 和 experiment.run_experiment，
# 复用 sklearn Pipeline，并验证 predict_model 拒绝两种档案研究产物。
# 输入输出与副作用：仅在 pytest tmp_path 写合成 joblib/清单；无网络、LLM、真实行情或训练任务。

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

import fund_research.event_features as event_features
import fund_research.experiment as experiment
from fund_research.experiment import ExperimentError, build_features, predict_model, run_experiment


@pytest.fixture
def event_input():
    rng = np.random.default_rng(610)
    dates = pd.bdate_range("2023-01-02", periods=180)
    frames = []
    for code in ("000001", "161725"):
        values = np.cumprod(1 + rng.normal(0, 0.014, len(dates)))
        if code == "161725":
            for index in (30, 80, 120, 165):
                values[index:] *= 0.7
        frames.append(pd.DataFrame({"fund_code": code, "nav_date": dates, "unit_nav": values}))
    history = pd.concat(frames, ignore_index=True)
    archive = {
        "kind": "historical_event_announcements",
        "availability_assumption": {
            "lag_calendar_days": 0,
            "available_hour": 23,
            "cutoff_hour": 23,
            "timezone": "Asia/Shanghai",
        },
        "events": [
            {
                "fund_code": "161725",
                "event_date": dates[index].date().isoformat(),
                "source_date": dates[index].date().isoformat(),
                "source_url": f"https://www.cmfchina.com/main/xxpl/jjgg/synthetic-{index}.html",
                "source_role": "business_announcement",
                "retrieved_at": "2026-01-02T00:00:00+00:00",
                "response_sha256": "a" * 64,
            }
            for index in (30, 80, 120, 165)
        ],
    }
    return history, archive


def _run(inputs, **kwargs):
    history, archive = inputs
    options = {
        "candidate_set": "event_mask",
        "evaluation_mode": "development_only",
        "event_archive": archive,
    }
    options.update(kwargs)
    return run_experiment(history, **options)


def _json_hash(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    ).hexdigest()


def test_event_mask_preserves_samples_baseline_and_fold_fitted_imputer(event_input, monkeypatch):
    history, archive = event_input
    original_history = history.copy(deep=True)
    base = build_features(history)
    extended, _ = event_features.mask_event_features(history, base, archive)
    pd.testing.assert_frame_equal(extended[base.columns], base)
    baseline = run_experiment(
        history, evaluation_mode="development_only", include_oof_features=True
    )
    assert "event_feature_code_hash" not in baseline
    test_start = pd.Timestamp(baseline["split"]["test"]["first_base_date"])
    forbidden_indices = set(base.index[base.base_nav_date >= test_start])
    original_imputer_fit, original_predict, original_metrics = (
        SimpleImputer.fit,
        Pipeline.predict_proba,
        experiment._metrics,
    )
    imputer_rows, predictions = [], []

    def train_only_imputer(self, features, labels=None, **kwargs):
        assert forbidden_indices.isdisjoint(features.index)
        imputer_rows.append(set(features.index))
        fitted = original_imputer_fit(self, features, labels, **kwargs)
        np.testing.assert_allclose(self.statistics_, features.median().to_numpy())
        return fitted

    def development_predict(self, features, *args, **kwargs):
        assert forbidden_indices.isdisjoint(features.index)
        predictions.append(list(features.columns))
        return original_predict(self, features, *args, **kwargs)

    def development_metrics(labels, probabilities, target_dates):
        assert (target_dates < test_start).all()
        return original_metrics(labels, probabilities, target_dates)

    monkeypatch.setattr(SimpleImputer, "fit", train_only_imputer)
    monkeypatch.setattr(Pipeline, "predict_proba", development_predict)
    monkeypatch.setattr(experiment, "_metrics", development_metrics)
    result = _run(event_input, include_oof_features=True)
    assert result["split"] == baseline["split"]
    assert result["validation_folds"] == baseline["validation_folds"]
    assert result["validation_baseline_metrics"] == baseline["validation_baseline_metrics"]
    assert result["candidates"][0] == baseline["candidates"][0]
    assert [row["name"] for row in result["candidates"]] == ["price_only", "masked_price"]
    assert result["candidates"][1]["feature_columns"] == list(event_features.MASKED_PRICE_FEATURES)
    assert all(row["estimator"] == "logistic" for row in result["candidates"])
    assert len(imputer_rows) == 7 and len(predictions) == 6
    for fold_index, fold in enumerate(result["validation_folds"]):
        train_indices = set(
            base.index[
                base.base_nav_date.between(
                    fold["train"]["first_base_date"], fold["train"]["last_base_date"]
                )
                & (base.target_nav_date < fold["validation"]["first_base_date"])
            ]
        )
        assert imputer_rows[fold_index] == imputer_rows[fold_index + 3] == train_indices
    assert imputer_rows[-1] == set(
        base.index[(base.base_nav_date < test_start) & (base.target_nav_date < test_start)]
    )
    assert any(
        value is None
        for row in result["candidates"][1]["oof_predictions"]
        for value in row["features"].values()
    )
    assert not {"test_metrics", "test_predictions", "evaluated_test_cases"}.intersection(result)
    assert result["sentiment_status"] == "not_applicable_event_mask"
    assert result["usage_restriction"] == "archival_research_only"
    assert result["point_in_time_status"] == "historical_archive_assumption"
    pd.testing.assert_frame_equal(history, original_history)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"evaluation_mode": "full"}, "development_only"),
        ({"sentiment": pd.DataFrame()}, "不接收 sentiment"),
        ({"sentiment_provenance": {}}, "不接收 sentiment"),
        ({"sentiment_time_mode": "archive_assumption"}, "sentiment_time_mode=observed"),
        ({"event_archive": None}, "必须提供非空 event_archive"),
        ({"event_archive": []}, "必须提供非空 event_archive"),
        ({"candidate_set": "default"}, "只能用于显式"),
        ({"candidate_set": "extended"}, "只能用于显式"),
    ],
)
def test_event_archive_is_never_ignored_or_mixed_with_sentiment(event_input, override, message):
    with pytest.raises(ExperimentError, match=message) as caught:
        _run(event_input, **override)
    assert caught.value.record["status"] == "failed"
    assert caught.value.record["event_archive"] == override.get("event_archive", event_input[1])
    assert "evaluated_test_cases" not in caught.value.record


@pytest.mark.parametrize("selected", ["price_only", "masked_price"])
def test_event_artifacts_trace_sources_and_reject_forward_prediction(
    event_input, tmp_path, monkeypatch, selected
):
    original_predict, original_metrics = Pipeline.predict_proba, experiment._metrics
    masked = False

    def tagged_predict(self, features, *args, **kwargs):
        nonlocal masked
        masked = list(features.columns) == list(event_features.MASKED_PRICE_FEATURES)
        return original_predict(self, features, *args, **kwargs)

    def choose_masked(labels, probabilities, target_dates):
        metrics = original_metrics(labels, probabilities, target_dates)
        if masked:
            metrics["brier_score"] = 0.0
        return metrics

    if selected == "masked_price":
        monkeypatch.setattr(Pipeline, "predict_proba", tagged_predict)
        monkeypatch.setattr(experiment, "_metrics", choose_masked)
    output = tmp_path / "event-model.joblib"
    result = _run(
        event_input, max_candidates=1 if selected == "price_only" else 2, model_output=output
    )
    assert result["selection"]["method"] == selected
    if selected == "price_only":
        assert result["candidates_skipped_by_budget"] == ["masked_price"]
    assert result["data_hashes"]["event_archive"] == _json_hash(event_input[1])
    assert result["data_hashes"]["event_feature_metadata"] == _json_hash(
        result["event_feature_metadata"]
    )
    assert (
        result["event_feature_code_hash"]
        == hashlib.sha256(Path(event_features.__file__).read_bytes()).hexdigest()
    )
    manifest = json.loads(output.with_name(output.name + ".json").read_text())
    bundle = joblib.load(output)
    for artifact in (manifest, bundle):
        assert artifact["usage_restriction"] == "archival_research_only"
        assert artifact["point_in_time_status"] == "historical_archive_assumption"
        assert artifact["event_archive"] == event_input[1]
        assert artifact["event_feature_metadata"] == result["event_feature_metadata"]
        assert artifact["event_feature_code_hash"] == result["event_feature_code_hash"]
        assert artifact["event_archive_sha256"] == result["data_hashes"]["event_archive"]
        assert (
            artifact["event_feature_metadata_sha256"]
            == result["data_hashes"]["event_feature_metadata"]
        )
        assert artifact["feature_spec"]["price"] == (
            experiment.PRICE_FEATURES if selected == "price_only" else []
        )
        assert artifact["feature_spec"]["masked_price"] == (
            list(event_features.MASKED_PRICE_FEATURES) if selected == "masked_price" else []
        )
        if selected == "masked_price":
            assert (
                artifact["feature_spec"]["event_source"]["event_archive_sha256"]
                == result["data_hashes"]["event_archive"]
            )
        else:
            assert artifact["feature_spec"]["event_source"] is None

    def refuse_load(*args, **kwargs):
        pytest.fail("档案研究产物应在反序列化前被拒绝")

    monkeypatch.setattr(joblib, "load", refuse_load)
    with pytest.raises(ValueError, match="archival_research_only"):
        predict_model(output, event_input[0])


def test_source_fingerprint_changes_method_identity_without_changing_probabilities(event_input):
    result = _run(event_input)
    changed = deepcopy(event_input[1])
    changed["events"][0]["response_sha256"] = "b" * 64
    again = _run((event_input[0], changed))
    assert result["method_id"] != again["method_id"]
    assert result["data_hashes"]["event_archive"] != again["data_hashes"]["event_archive"]
    for first, second in zip(result["candidates"], again["candidates"], strict=True):
        assert first["oof_predictions"] == second["oof_predictions"]


def test_event_code_fingerprint_changes_method_identity(event_input, monkeypatch):
    result = _run(event_input)
    source_path = Path(event_features.__file__)
    original_read = Path.read_bytes
    changed_source = original_read(source_path) + b"\n# synthetic source fingerprint change\n"

    def changed_read(path):
        return changed_source if path == source_path else original_read(path)

    monkeypatch.setattr(Path, "read_bytes", changed_read)
    again = _run(event_input)
    assert again["event_feature_code_hash"] == hashlib.sha256(changed_source).hexdigest()
    assert result["event_feature_code_hash"] != again["event_feature_code_hash"]
    assert result["code_hash"] == again["code_hash"]
    assert result["data_hashes"] == again["data_hashes"]
    assert result["method_id"] != again["method_id"]
    assert result["candidates"] == again["candidates"]


def test_training_failure_preserves_event_metadata_and_input_snapshot(event_input, monkeypatch):
    def failed_fit(*args, **kwargs):
        raise RuntimeError("controlled event training failure")

    monkeypatch.setattr(Pipeline, "fit", failed_fit)
    with pytest.raises(ExperimentError, match="controlled event") as caught:
        _run(event_input)
    result = caught.value.record
    assert result["event_archive"] == event_input[1]
    assert result["event_feature_metadata"]
    assert (
        result["event_feature_code_hash"]
        == hashlib.sha256(Path(event_features.__file__).read_bytes()).hexdigest()
    )
    assert result["data_hashes"]["event_archive"] == _json_hash(event_input[1])
    assert result["candidates"][0]["feedback_status"] == "not_started"
    assert result["candidates"][0]["status"] == "failed"
    event_input[1]["events"][0]["response_sha256"] = "changed"
    assert result["event_archive"]["events"][0]["response_sha256"] == "a" * 64


def test_feature_module_cannot_change_fixed_sample_labels(event_input, monkeypatch):
    original = event_features.mask_event_features

    def changed_label(history, samples, archive):
        extended, metadata = original(history, samples, archive)
        extended.loc[extended.index[0], "y_up"] = 1 - extended.loc[extended.index[0], "y_up"]
        return extended, metadata

    monkeypatch.setattr(event_features, "mask_event_features", changed_label)
    with pytest.raises(ExperimentError, match="改变了原样本") as caught:
        _run(event_input)
    assert caught.value.record["event_feature_metadata"]
    assert caught.value.record["candidates"] == []
