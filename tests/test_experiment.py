# 功能概述：使用合成净值验证非 LLM 实验的时间边界、模型选择与失败记录，不访问行情服务。
# 主要职责：history fixture 构造多基金同日样本；各测试检查未来净值隔离、按日期清除
# 跨界标签、舆情截止限制、测试集不参与候选选择，以及不足样本和单类别训练的失败留存。
# 不规则基金日历测试还检查目标日期等权评分，以及长间隔标签不会跨入下一验证区间。
# 模型推理测试验证训练产物加载、最新无标签数据推理、舆情关联键与历史日期拒绝行为。
# 截止时间测试拒绝未来观察；测试阶段故障注入验证已访问案例在失败记录中仍可识别。
# 扩展候选测试验证 ta 的预热不改变原有样本、开发模式不预测或评分保留日期，以及
# 技术模型最新特征完整性和旧价格模型兼容性；所有模型与数据仍只在测试目录内生成。
# 代码库关系：直接调用 fund_research.experiment 的公开入口；joblib 仅读取本测试临时
# 目录内产生的模型，验证模型只由开发集拟合且可接受新特征，不加载外部不可信文件。
# 输入输出与副作用：测试只使用固定随机种子和 pytest tmp_path；无网络、LLM 或长期任务。

import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from fund_research.experiment import (
    PRICE_FEATURES,
    TECHNICAL_FEATURES,
    ExperimentError,
    build_features,
    predict_model,
    run_experiment,
)


@pytest.fixture
def history():
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2023-01-02", periods=160)
    rows = []
    for fund in ("000001", "000002"):
        navs = np.cumprod(1 + rng.normal(0, 0.012, len(dates)))
        rows.extend(
            {"fund_code": fund, "nav_date": date, "unit_nav": nav}
            for date, nav in zip(dates, navs, strict=True)
        )
    return pd.DataFrame(rows)


def _sentiment(history):
    samples = build_features(history)
    frame = samples[["fund_code", "base_nav_date"]].copy()
    frame["cutoff_at"] = pd.to_datetime(
        frame["base_nav_date"].dt.strftime("%Y-%m-%dT23:00:00+08:00")
    )
    frame["observed_at"] = pd.to_datetime(
        frame["base_nav_date"].dt.strftime("%Y-%m-%dT22:00:00+08:00")
    )
    frame["panic_mentions"] = np.arange(len(frame)) % 7
    return frame


def test_future_nav_changes_labels_but_not_past_features(history):
    original = build_features(history)
    boundary = pd.Timestamp("2023-05-01")
    changed_history = history.copy()
    changed_history.loc[changed_history.nav_date >= boundary, "unit_nav"] *= 3
    changed = build_features(changed_history)
    before = original.base_nav_date < boundary
    pd.testing.assert_frame_equal(
        original.loc[before, PRICE_FEATURES], changed.loc[before, PRICE_FEATURES]
    )
    boundary_label = before & (original.target_nav_date >= boundary)
    assert not original.loc[boundary_label, "target_return"].equals(
        changed.loc[boundary_label, "target_return"]
    )


def test_temporal_split_model_and_reproducible_metrics(history, tmp_path):
    output = tmp_path / "model.joblib"
    result = run_experiment(history, model_output=output)
    again = run_experiment(history)
    assert result["status"] == "completed"
    assert result["mode"] == "historical_replay"
    assert result["point_in_time_status"] == "calendar_causality_only"
    assert result["selection"] == again["selection"]
    assert result["test_metrics"] == again["test_metrics"]
    for fold in result["validation_folds"]:
        assert fold["train"]["last_target_date"] < fold["validation"]["first_base_date"]
        assert fold["train"]["n_rows"] == 2 * fold["train"]["n_dates"]
        assert fold["validation"]["n_rows"] == 2 * fold["validation"]["n_dates"]
    assert (
        result["split"]["development"]["last_target_date"]
        < result["split"]["test"]["first_base_date"]
    )
    saved = joblib.load(output)
    assert saved["trained_on_test"] is False
    assert saved["training_range"] == result["split"]["development"]
    probabilities = saved["pipeline"].predict_proba(
        build_features(history).tail(2)[saved["feature_columns"]]
    )
    assert probabilities.shape == (2, 2)
    json.dumps(result, allow_nan=False)


def test_test_labels_do_not_choose_method(history):
    sentiment = _sentiment(history)
    original = run_experiment(history, sentiment=sentiment)
    changed = history.copy()
    test_start = pd.Timestamp(original["split"]["test"]["first_base_date"])
    mask = changed.nav_date >= test_start
    changed.loc[mask, "unit_nav"] *= np.linspace(1.1, 2.0, mask.sum())
    result = run_experiment(changed, sentiment=sentiment)
    assert result["selection"] == original["selection"]
    assert [candidate["validation_brier_score"] for candidate in result["candidates"]] == [
        candidate["validation_brier_score"] for candidate in original["candidates"]
    ]


@pytest.mark.parametrize("violation", ["late_observation", "target_day_cutoff", "naive_time"])
def test_rejects_sentiment_outside_point_in_time_boundary(history, violation):
    sentiment = _sentiment(history)
    if violation == "late_observation":
        sentiment.loc[0, "observed_at"] = sentiment.loc[0, "cutoff_at"].replace(second=1)
    elif violation == "target_day_cutoff":
        target = build_features(history).iloc[0].target_nav_date
        sentiment.loc[0, "cutoff_at"] = target.tz_localize("Asia/Shanghai")
    else:
        sentiment["observed_at"] = sentiment["observed_at"].dt.tz_localize(None)
    with pytest.raises(ExperimentError) as error:
        run_experiment(history, sentiment=sentiment)
    assert error.value.record["status"] == "failed"
    assert error.value.record["error"]["type"] == "ValueError"


def test_failure_and_candidate_limits_are_explicit(history):
    with pytest.raises(ExperimentError, match="日期不足") as error:
        run_experiment(history.groupby("fund_code").head(15))
    assert error.value.record["data_hashes"]["history"]
    monotonic = history.copy()
    monotonic["unit_nav"] = monotonic.groupby("fund_code").cumcount() + 1
    with pytest.raises(ExperimentError, match="所有候选均失败") as error:
        run_experiment(monotonic)
    assert error.value.record["candidates"][0]["status"] == "failed"
    result = run_experiment(history, sentiment=_sentiment(history), max_candidates=1)
    assert len(result["candidates"]) == 1
    assert result["candidates_skipped_by_budget"] == ["price_plus_sentiment"]


def test_duplicate_nav_revisions_and_budget_fail_without_silent_repair(history):
    with pytest.raises(ExperimentError, match="重复记录"):
        run_experiment(pd.concat([history, history.head(1)]))
    with pytest.raises(ExperimentError, match="预算") as error:
        run_experiment(history, max_seconds=1e-12)
    assert error.value.record["status"] == "failed"
    assert "evaluated_test_cases" not in error.value.record


def test_uneven_fund_calendars_score_target_dates_equally_and_purge_labels(history):
    # 第二只基金每七条保留一条，制造同一目标日期样本数量不等和长间隔标签。
    sparse_history = pd.concat(
        [history[history.fund_code == "000001"], history[history.fund_code == "000002"].iloc[::7]]
    )
    result = run_experiment(sparse_history)
    predictions = pd.DataFrame(result["test_predictions"])
    assert predictions.groupby("target_nav_date").size().nunique() > 1
    predictions["squared_error"] = (predictions.p_up - predictions.y_up) ** 2
    predictions["correct"] = (predictions.p_up >= 0.5) == predictions.y_up
    expected_brier = predictions.groupby("target_nav_date").squared_error.mean().mean()
    expected_accuracy = predictions.groupby("target_nav_date").correct.mean().mean()
    metrics = result["test_metrics"]["selected"]
    assert metrics["brier_score"] == pytest.approx(expected_brier)
    assert metrics["direction_accuracy"] == pytest.approx(expected_accuracy)
    assert metrics["brier_score"] != pytest.approx(predictions.squared_error.mean())
    assert metrics["n_target_dates"] == predictions.target_nav_date.nunique()
    assert metrics["weighting"] == "equal_target_dates"
    for candidate in result["candidates"]:
        assert candidate["validation_metrics"]["weighting"] == "equal_target_dates"
    for fold in result["validation_folds"]:
        assert fold["train"]["last_target_date"] < fold["validation"]["first_base_date"]
        assert fold["baseline"]["weighting"] == "equal_target_dates"
    assert (
        result["split"]["development"]["last_target_date"]
        < result["split"]["test"]["first_base_date"]
    )


def test_saved_model_predicts_latest_unlabelled_rows_without_refit(history, tmp_path, monkeypatch):
    output = tmp_path / "model.joblib"
    training = run_experiment(history, model_output=output)

    def refuse_refit(*args, **kwargs):
        raise AssertionError("推理不能重新训练 Pipeline")

    monkeypatch.setattr("sklearn.pipeline.Pipeline.fit", refuse_refit)
    result = predict_model(output, history, sentiment=pd.DataFrame({"unrelated": [1]}))
    assert result["method_id"] == training["method_id"]
    assert result["model_sha256"] == training["model_sha256"]
    assert result["sentiment_status"] == "not_required_ignored"
    assert result["formal_prediction_recorded"] is False
    assert result["target_date_status"] == "not_assigned"
    assert result["point_in_time_status"] == "unverified_missing_nav_observed_at"
    assert pd.Timestamp(result["information_cutoff"]).tzinfo is not None
    assert len(result["predictions"]) == history.fund_code.nunique()
    for prediction in result["predictions"]:
        assert (
            prediction["base_nav_date"]
            == history.loc[history.fund_code == prediction["fund_code"], "nav_date"]
            .max()
            .date()
            .isoformat()
        )
        assert 0 <= prediction["p_up"] <= 1
        assert "target_nav_date" not in prediction
    json.dumps(result, allow_nan=False)


def test_model_prediction_rejects_short_history_training_dates_and_unknown_model(history, tmp_path):
    output = tmp_path / "model.joblib"
    training = run_experiment(history, model_output=output)
    with pytest.raises(ValueError, match="至少需要 6 条"):
        predict_model(output, history.groupby("fund_code").tail(5))
    with pytest.raises(ValueError, match="晚于模型训练范围"):
        predict_model(
            output,
            history[history.nav_date <= training["split"]["development"]["last_target_date"]],
        )
    output.write_bytes(output.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="SHA256"):
        predict_model(output, history)
    manifest = output.with_name(output.name + ".json")
    manifest.unlink()
    with pytest.raises(ValueError, match="缺少本项目生成的模型清单"):
        predict_model(output, history)


def test_model_prediction_requires_current_sentiment_keys_and_complete_features(history, tmp_path):
    # 测试专用完美信号只用于稳定选中舆情模型，不能作为有效金融预测证据。
    sentiment = _sentiment(history)
    sentiment["synthetic_signal"] = build_features(history)["y_up"].to_numpy()
    output = tmp_path / "sentiment.joblib"
    training = run_experiment(history, sentiment=sentiment, model_output=output)
    assert training["selection"]["method"] == "price_plus_sentiment"
    with pytest.raises(ValueError, match="需要舆情特征"):
        predict_model(output, history)
    latest = (
        history.groupby("fund_code", sort=False)
        .tail(1)[["fund_code", "nav_date"]]
        .rename(columns={"nav_date": "base_nav_date"})
    )
    latest["panic_mentions"] = 3
    latest["synthetic_signal"] = 1
    latest["observed_at"] = latest.base_nav_date.dt.strftime("%Y-%m-%dT22:00:00+08:00")
    latest["cutoff_at"] = latest.base_nav_date.dt.strftime("%Y-%m-%dT23:00:00+08:00")
    with pytest.raises(ValueError, match="舆情缺少模型需要"):
        predict_model(output, history, sentiment=latest.drop(columns="synthetic_signal"))
    with pytest.raises(ValueError, match="恰好匹配"):
        predict_model(output, history, sentiment=latest.iloc[:1])
    wrong_dates = latest.copy()
    wrong_dates["base_nav_date"] = "2023-01-01"
    with pytest.raises(ValueError, match="恰好匹配"):
        predict_model(output, history, sentiment=wrong_dates)
    result = predict_model(output, history, sentiment=latest)
    assert result["sentiment_status"] == "used"
    assert all("cutoff_at" in prediction for prediction in result["predictions"])
    future_sentiment = latest.copy()
    future_sentiment["observed_at"] = "2099-01-01T21:00:00+08:00"
    future_sentiment["cutoff_at"] = "2099-01-01T23:00:00+08:00"
    with pytest.raises(ValueError, match="晚于本次信息截止"):
        predict_model(output, history, sentiment=future_sentiment)
    future_sentiment["observed_at"] = latest["observed_at"]
    with pytest.raises(ValueError, match="cutoff_at 晚于本次信息截止"):
        predict_model(output, history, sentiment=future_sentiment)


@pytest.mark.parametrize("failure", ["budget_after_metrics", "metric_exception"])
def test_test_access_is_recorded_even_when_evaluation_fails(history, monkeypatch, failure):
    import fund_research.experiment as experiment

    completed = run_experiment(history)
    first_test_target = min(row["target_nav_date"] for row in completed["test_predictions"])
    expected_cases = [
        {"fund_code": row["fund_code"], "target_nav_date": row["target_nav_date"]}
        for row in completed["test_predictions"]
    ]
    original_metrics = experiment._metrics
    test_seen = False

    def controlled_metrics(labels, probabilities, target_dates):
        nonlocal test_seen
        if target_dates.min() >= pd.Timestamp(first_test_target):
            test_seen = True
            if failure == "metric_exception":
                raise RuntimeError("controlled test metric failure")
        return original_metrics(labels, probabilities, target_dates)

    monkeypatch.setattr(experiment, "_metrics", controlled_metrics)
    if failure == "budget_after_metrics":
        monkeypatch.setattr(experiment.time, "monotonic", lambda: 1300 if test_seen else 0)
    with pytest.raises(ExperimentError) as error:
        run_experiment(history, max_seconds=1200)
    record = error.value.record
    assert record["status"] == "failed"
    assert record["evaluated_test_cases"] == expected_cases
    assert "test_predictions" not in record
    if failure == "budget_after_metrics":
        assert "test_metrics" in record
        assert record["error"]["type"] == "TimeoutError"
    else:
        assert record["error"]["type"] == "RuntimeError"


def test_model_prediction_checks_information_cutoff_and_nav_observation_times(history, tmp_path):
    output = tmp_path / "model.joblib"
    run_experiment(history, model_output=output)
    with pytest.raises(ValueError, match="不能晚于当前时间"):
        predict_model(output, history, information_cutoff=pd.Timestamp("2099-01-01T00:00:00Z"))
    with pytest.raises(ValueError, match="带时区"):
        predict_model(output, history, information_cutoff=pd.Timestamp("2024-01-01"))
    with pytest.raises(ValueError, match="最新基础净值日期"):
        predict_model(output, history, information_cutoff=pd.Timestamp("2023-08-01T23:00:00+08:00"))
    observed = history.copy()
    observed["observed_at"] = "2099-01-01T00:00:00Z"
    with pytest.raises(ValueError, match="行情 observed_at 晚于本次信息截止"):
        predict_model(output, observed)
    observed["observed_at"] = "2023-12-01T00:00:00"
    with pytest.raises(ValueError, match="带时区"):
        predict_model(output, observed)
    observed["observed_at"] = "2023-12-01T00:00:00Z"
    result = predict_model(
        output, observed, information_cutoff=pd.Timestamp("2024-01-01T00:00:00Z")
    )
    assert result["point_in_time_status"] == "observation_cutoff_checked"
    assert result["information_cutoff"] == "2024-01-01T00:00:00+00:00"


def test_ta_warmup_keeps_original_samples_and_uses_no_future_nav(history):
    basic = build_features(history)
    technical = build_features(history, include_technical=True)
    pd.testing.assert_frame_equal(basic, technical[basic.columns])
    assert technical.groupby("fund_code").head(10)[TECHNICAL_FEATURES].isna().any().all()
    future_history = history.copy()
    boundary = pd.Timestamp("2023-05-01")
    future_history.loc[future_history.nav_date >= boundary, "unit_nav"] *= 2
    changed = build_features(future_history, include_technical=True)
    before = technical.base_nav_date < boundary
    pd.testing.assert_frame_equal(
        technical.loc[before, PRICE_FEATURES + TECHNICAL_FEATURES],
        changed.loc[before, PRICE_FEATURES + TECHNICAL_FEATURES],
    )


def test_extended_development_only_preserves_holdout_without_prediction_or_scoring(
    history, tmp_path, monkeypatch
):
    import fund_research.experiment as experiment

    original = run_experiment(history)
    sample_dates = build_features(history).base_nav_date
    test_start = pd.Timestamp(original["split"]["test"]["first_base_date"])
    original_predict = experiment.Pipeline.predict_proba
    original_metrics = experiment._metrics

    def development_predict(pipeline, features, *args, **kwargs):
        assert (sample_dates.loc[features.index] < test_start).all()
        return original_predict(pipeline, features, *args, **kwargs)

    def development_metrics(labels, probabilities, target_dates):
        assert (target_dates < test_start).all()
        return original_metrics(labels, probabilities, target_dates)

    monkeypatch.setattr(experiment.Pipeline, "predict_proba", development_predict)
    monkeypatch.setattr(experiment, "_metrics", development_metrics)
    output = tmp_path / "development.joblib"
    result = run_experiment(
        history, candidate_set="extended", evaluation_mode="development_only", model_output=output
    )
    assert result["split"] == original["split"]
    assert [candidate["name"] for candidate in result["candidates"]] == [
        "price_only",
        "price_tree",
        "technical_tree",
    ]
    assert result["heldout_status"] == "reserved_not_evaluated"
    for name in ("test_metrics", "test_predictions", "evaluated_test_cases"):
        assert name not in result
    for candidate in result["candidates"]:
        assert candidate["status"] == "completed"
        assert [fold["n"] for fold in candidate["folds"]] == [
            fold["validation"]["n_rows"] for fold in original["validation_folds"]
        ]
        if candidate["name"] != "price_only":
            assert candidate["estimator_parameters"] == {
                "max_iter": 100,
                "max_leaf_nodes": 7,
                "min_samples_leaf": 50,
                "l2_regularization": 1,
                "learning_rate": 0.05,
                "early_stopping": False,
                "random_state": 0,
            }
    saved = joblib.load(output)
    assert saved["evaluation_mode"] == "development_only"
    assert saved["candidate_set"] == "extended"
    assert saved["training_range"] == result["split"]["development"]
    changed = history.copy()
    changed.loc[changed.nav_date >= test_start, "unit_nav"] *= 1.5
    changed_result = run_experiment(
        changed, candidate_set="extended", evaluation_mode="development_only"
    )
    assert changed_result["selection"] == result["selection"]
    assert changed_result["method_id"] == result["method_id"]
    limited = run_experiment(
        history, candidate_set="extended", evaluation_mode="development_only", max_candidates=1
    )
    assert len(limited["candidates"]) == 1
    assert limited["candidates_skipped_by_budget"] == ["price_tree", "technical_tree"]


def test_development_recommendation_retains_better_frequency_baseline(history, monkeypatch):
    from sklearn.dummy import DummyClassifier
    from sklearn.pipeline import Pipeline

    import fund_research.experiment as experiment

    monkeypatch.setattr(
        experiment,
        "_pipeline",
        lambda estimator="logistic": Pipeline(
            [("classifier", DummyClassifier(strategy="constant", constant=1))]
        ),
    )
    result = run_experiment(history, evaluation_mode="development_only")
    assert result["validation_baseline_brier_score"] < result["selection"]["value"]
    assert result["recommendation"] == "retain_frequency_baseline"
    assert "evaluated_test_cases" not in result


@pytest.mark.parametrize("artifact_kind", ["legacy_price", "technical"])
def test_legacy_and_technical_artifacts_predict_with_required_latest_features(
    history, tmp_path, artifact_kind
):
    import fund_research.experiment as experiment

    output = tmp_path / "model.joblib"
    result = run_experiment(history, model_output=output, evaluation_mode="development_only")
    bundle = joblib.load(output)
    manifest_path = output.with_name(output.name + ".json")
    manifest = json.loads(manifest_path.read_text())
    metadata_fields = [
        "candidate_name",
        "candidate_set",
        "evaluation_mode",
        "estimator",
        "estimator_parameters",
        "feature_spec",
        "recommendation",
        "recommendation_basis",
    ]
    if artifact_kind == "legacy_price":
        for field in metadata_fields:
            bundle.pop(field)
            manifest.pop(field)
    else:
        # 直接生成已知的 sklearn 技术模型测试产物，避免让随机胜负决定是否覆盖此分支。
        samples = build_features(history, include_technical=True)
        development = samples[
            samples.target_nav_date
            <= pd.Timestamp(result["split"]["development"]["last_target_date"])
        ]
        columns = PRICE_FEATURES + TECHNICAL_FEATURES
        pipeline = experiment._pipeline("hist_gradient_boosting")
        with experiment.threadpool_limits(limits=1):
            pipeline.fit(development[columns], development.y_up)
        bundle["pipeline"] = pipeline
        for field, value in {
            "feature_columns": columns,
            "candidate_name": "technical_tree",
            "candidate_set": "extended",
            "estimator": "hist_gradient_boosting",
            "estimator_parameters": experiment.TREE_PARAMETERS,
            "feature_spec": {
                "price": PRICE_FEATURES,
                "technical": TECHNICAL_FEATURES,
                "sentiment": [],
            },
        }.items():
            bundle[field] = value
            manifest[field] = value
    joblib.dump(bundle, output, compress=3)
    manifest["model_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    prediction = predict_model(output, history)
    assert len(prediction["predictions"]) == history.fund_code.nunique()
    if artifact_kind == "technical":
        assert prediction["feature_columns"] == PRICE_FEATURES + TECHNICAL_FEATURES
        with pytest.raises(ValueError, match="技术指标特征不足"):
            predict_model(output, history.groupby("fund_code").tail(20))
    else:
        assert prediction["feature_columns"] == PRICE_FEATURES
        assert prediction["candidate_name"] == "not_recorded"
