"""功能概述：只用生成的行情与中文文本验证日频文本研究原型。

主要职责：synthetic 构造四基金日期面板；测试来源缺失、重复保留、日期分折与
跨界标签 purge，检查训练折词表/IDF 与价格缩放不读验证折，验证同样本价格对照、
概率类别映射、收敛警告及空词表的失败记录。词表审计通过 sklearn 原方法采样，
不会改参数或按合成结果选择候选。断言关注泄漏与失败保留，不验证真实预测能力。
固定验证窗口与expression_列复用同一时间切分，检查同日四基金不分开和purge。
数值 HGB 扩展沿用相同训练折检查，并核对原固定树参数与文本/未知估计器拒绝。
文本C扩展验证默认结果兼容、每折实际fit参数及非法值在拟合前拒绝，纯行情不受影响。
代码库关系：importlib 仅载入相邻 text_baseline.py；所有拟合使用本文件合成数据，
价格特征和评分复用 experiment，测试不读取真实 NAV、语料、冻结或历史结果。
输入输出与副作用：无网络、模型 API、磁盘数据或正式模型写入；monkeypatch 仅在
单个同步测试内生效。生成日期只是合成标识，不表示解封任何真实研究日期。
"""

from __future__ import annotations

import importlib.util
import json
import warnings
from collections import Counter
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from fund_research import experiment

SPEC = importlib.util.spec_from_file_location(
    "text_baseline_tests_driver", Path(__file__).with_name("text_baseline.py")
)
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)


@pytest.fixture
def synthetic():
    dates = pd.bdate_range("2000-01-03", periods=180)
    records = []
    for index, fund in enumerate(("synthetic_a", "synthetic_b", "synthetic_c", "synthetic_d")):
        daily = 0.005 * np.sin(np.arange(len(dates)) / (2.7 + index)) + 0.0001
        values = np.cumprod(1 + daily)
        records.extend(
            {"fund_code": fund, "nav_date": day, "unit_nav": float(value)}
            for day, value in zip(dates, values, strict=True)
        )
    samples = experiment.build_features(pd.DataFrame(records))
    dates = sorted(samples.base_nav_date.unique())
    daily_text = {
        day: ("市场调整需要谨慎 快跑 快跑" if i % 3 else "行业复苏值得关注 等待机会")
        for i, day in enumerate(dates)
    }
    samples[driver.TEXT_COLUMN] = samples.base_nav_date.map(daily_text)
    samples[driver.SOURCE_COLUMN] = True
    return samples


@pytest.mark.parametrize("value", [False, True, 0, -1, float("nan"), float("inf"), "0.1", None])
def test_invalid_text_regularization_rejected_before_build(synthetic, monkeypatch, value):
    monkeypatch.setattr(driver, "build_pipeline", lambda **kw: pytest.fail("unexpected fit"))
    with pytest.raises(ValueError, match="text_logistic_c"):
        driver.evaluate_development(synthetic, text_logistic_c=value)


@pytest.mark.parametrize("estimator", ["logistic", "hist_gradient_boosting"])
def test_numeric_model_rejects_text_regularization(synthetic, estimator):
    with pytest.raises(ValueError, match="仅用于文本"):
        driver.evaluate_development(
            synthetic, include_text=False, estimator=estimator, text_logistic_c=0.1
        )


def test_explicit_default_text_c_keeps_predictions_and_actual_fit_uses_requested_c(
    synthetic, monkeypatch
):
    original = LogisticRegression.fit
    seen = []

    def capture(self, x, y, *args, **kwargs):
        seen.append(self.C)
        return original(self, x, y, *args, **kwargs)

    monkeypatch.setattr(LogisticRegression, "fit", capture)
    default = driver.evaluate_development(synthetic)
    explicit = driver.evaluate_development(synthetic, text_logistic_c=1.0)
    assert default["status"] == explicit["status"] == "completed"
    for key in ("oof_predictions", "validation_metrics", "folds", "classifier_parameters"):
        assert default[key] == explicit[key]
    assert seen == [1.0] * 6
    seen.clear()
    stronger = driver.evaluate_development(synthetic, text_logistic_c=0.1)
    assert stronger["status"] == "completed"
    assert seen == [0.1] * 3
    assert stronger["classifier_parameters"]["C"] == 0.1
    assert [r["p_up"] for r in stronger["oof_predictions"]] != [
        r["p_up"] for r in default["oof_predictions"]
    ]
    assert driver.build_pipeline(include_text=False).named_steps["classifier"].C == 1.0


def test_shared_text_and_source_empty_are_preserved_without_mutating_input(synthetic):
    synthetic.loc[0, driver.TEXT_COLUMN] = ""
    original = synthetic.copy(deep=True)
    validated = driver.validate_samples(synthetic)
    assert len(validated) == len(original)
    assert validated.loc[0, driver.TEXT_COLUMN] == ""
    assert validated.loc[1:3, driver.TEXT_COLUMN].nunique() == 1
    assert "快跑 快跑" in " ".join(validated[driver.TEXT_COLUMN])
    pd.testing.assert_frame_equal(synthetic, original)


@pytest.mark.parametrize("value", [False, None, 1, "True", np.nan])
def test_missing_source_is_not_silently_empty_text(synthetic, value):
    synthetic[driver.SOURCE_COLUMN] = synthetic[driver.SOURCE_COLUMN].astype(object)
    synthetic.loc[0, driver.SOURCE_COLUMN] = value
    with pytest.raises(ValueError, match="source_row_present"):
        driver.validate_samples(synthetic)


@pytest.mark.parametrize("value", [None, np.nan, 7, b"text", "\ud800"])
def test_text_must_be_valid_original_string(synthetic, value):
    synthetic.loc[0, driver.TEXT_COLUMN] = value
    with pytest.raises(ValueError, match="daily_text"):
        driver.validate_samples(synthetic)


@pytest.mark.parametrize("column", [driver.TEXT_COLUMN, driver.SOURCE_COLUMN, "target_return"])
def test_missing_columns_rejected_before_fit(synthetic, monkeypatch, column):
    monkeypatch.setattr(driver, "build_pipeline", lambda **kwargs: pytest.fail("must not fit"))
    with pytest.raises(ValueError, match="缺少字段"):
        driver.evaluate_development(synthetic.drop(columns=column))


@pytest.mark.parametrize(
    "change",
    [
        "base_duplicate",
        "target_duplicate",
        "target_past",
        "nan_price",
        "label_mismatch",
        "bool_label",
        "intraday",
        "timezone",
    ],
)
def test_bad_dates_prices_and_labels_rejected(synthetic, change):
    if change == "base_duplicate":
        synthetic.loc[4, "base_nav_date"] = synthetic.loc[0, "base_nav_date"]
    elif change == "target_duplicate":
        synthetic.loc[4, "target_nav_date"] = synthetic.loc[0, "target_nav_date"]
    elif change == "target_past":
        synthetic.loc[0, "target_nav_date"] = synthetic.loc[0, "base_nav_date"]
    elif change == "nan_price":
        synthetic.loc[0, "return_1"] = np.nan
    elif change == "label_mismatch":
        synthetic.loc[0, "y_up"] = 1 - synthetic.loc[0, "y_up"]
    elif change == "bool_label":
        synthetic["y_up"] = synthetic.y_up.astype(object)
        synthetic.loc[0, "y_up"] = True
    elif change == "intraday":
        synthetic.loc[0, "base_nav_date"] = synthetic.loc[
            0, "base_nav_date"
        ].to_pydatetime() + timedelta(hours=1)
    elif change == "timezone":
        synthetic["base_nav_date"] = synthetic.base_nav_date.dt.tz_localize("UTC")
    with pytest.raises(ValueError):
        driver.validate_samples(synthetic)


def test_same_date_funds_stay_together_and_straddling_target_is_purged(synthetic):
    initial = driver.make_folds(synthetic)
    first_validation = initial[0][1].base_nav_date.min()
    # 周末标签是刻意的跨界合成样本，不与同基金已有工作日标签重复。
    crossing_target = first_validation.to_pydatetime() + timedelta(
        days=(5 - first_validation.weekday()) % 7
    )
    synthetic.loc[0, "target_nav_date"] = crossing_target
    folds = driver.make_folds(synthetic)
    assert len(folds) == 3
    assert 0 not in folds[0][0].index
    seen = set()
    for train, validation in folds:
        assert train.target_nav_date.max() < validation.base_nav_date.min()
        assert set(train.base_nav_date).isdisjoint(validation.base_nav_date)
        assert set(validation.base_nav_date).isdisjoint(seen)
        seen.update(validation.base_nav_date)
        assert (validation.groupby("base_nav_date").size() == 4).all()
        assert set(validation.fund_code) == set(synthetic.fund_code)
    assert len(seen) < synthetic.base_nav_date.nunique()


@pytest.mark.parametrize(
    "kwargs",
    [{"n_splits": True}, {"n_splits": 1}, {"min_train_dates": 0}, {"min_train_dates": 200}],
)
def test_invalid_or_unusable_split_does_not_fit(synthetic, monkeypatch, kwargs):
    monkeypatch.setattr(driver, "build_pipeline", lambda **options: pytest.fail("must not fit"))
    with pytest.raises(ValueError):
        driver.evaluate_development(synthetic, **kwargs)


def test_word_vocabulary_idf_and_scaling_fit_only_training_documents(synthetic, monkeypatch):
    first_validation = driver.make_folds(synthetic)[0][1].base_nav_date.min()
    future = synthetic.base_nav_date >= first_validation
    synthetic.loc[future, driver.TEXT_COLUMN] += " 龘靐齉未来专属"
    synthetic.loc[future, "return_1"] += 100
    folds = driver.make_folds(synthetic)
    captures, pipelines = [], []
    original_text_fit = TfidfVectorizer.fit_transform
    original_build = driver.build_pipeline

    def capture_fit(self, raw_documents, y=None):
        documents = list(raw_documents)
        matrix = original_text_fit(self, documents, y)
        captures.append((self, documents, self.vocabulary_.copy(), self.idf_.copy()))
        return matrix

    def capture_build(**kwargs):
        pipeline = original_build(**kwargs)
        pipelines.append(pipeline)
        return pipeline

    monkeypatch.setattr(TfidfVectorizer, "fit_transform", capture_fit)
    monkeypatch.setattr(driver, "build_pipeline", capture_build)
    result = driver.evaluate_development(synthetic)
    assert result["status"] == "completed", result["error"]
    assert len(captures) == len(pipelines) == 3
    assert len({id(item[0]) for item in captures}) == 3
    assert "龘靐" not in captures[0][2]
    for (vectorizer, documents, vocabulary, idf), pipeline, (train, validation) in zip(
        captures, pipelines, folds, strict=True
    ):
        assert documents == train[driver.TEXT_COLUMN].tolist()
        # 完整基金面板的每份日原文仍出现四次；没有把重复出现去掉。
        assert all(count % 4 == 0 for count in Counter(documents).values())
        analyzer = vectorizer.build_analyzer()
        frequencies = Counter(token for document in documents for token in set(analyzer(document)))
        for token, index in vocabulary.items():
            assert idf[index] == pytest.approx(
                np.log((1 + len(documents)) / (1 + frequencies[token])) + 1
            )
        vectorizer.transform(validation[driver.TEXT_COLUMN])
        np.testing.assert_array_equal(vectorizer.idf_, idf)
        assert vectorizer.vocabulary_ == vocabulary
        scaler = pipeline.named_steps["features"].named_transformers_["price"].named_steps["scaler"]
        np.testing.assert_allclose(scaler.mean_, train[experiment.PRICE_FEATURES].mean().to_numpy())
    assert (
        pipelines[0]
        .named_steps["features"]
        .named_transformers_["price"]
        .named_steps["scaler"]
        .mean_[0]
        < 1
    )


def test_same_cases_price_control_metrics_and_serializable_output(synthetic):
    before = synthetic.copy(deep=True)
    text = driver.evaluate_development(synthetic)
    price = driver.evaluate_development(synthetic, include_text=False)
    assert text["status"] == price["status"] == "completed"

    def key(row):
        return (
            row["fund_code"],
            row["base_nav_date"],
            row["target_nav_date"],
            row["fold_id"],
        )

    assert list(map(key, text["oof_predictions"])) == list(map(key, price["oof_predictions"]))
    assert text["references"] == price["references"]
    assert text["references"]["constant_half"]["brier_score"] == pytest.approx(0.25)
    for result in (text, price):
        assert result["split"]["new_holdout_created"] is False
        cases = pd.DataFrame(result["oof_predictions"])
        expected = experiment._metrics(
            cases.y_up, cases.p_up.to_numpy(), pd.to_datetime(cases.target_nav_date)
        )
        assert result["validation_metrics"] == expected
        assert result["validation_metrics"]["n"] == len(cases)
        assert result["evaluation_mode"] == "development_only"
        assert result["promotion"] == "no_auto_promotion"
        assert json.loads(json.dumps(result, ensure_ascii=False, allow_nan=False)) == result
    assert all(len(fold["text_diagnostics"]["idf_sha256"]) == 64 for fold in text["folds"])
    assert all(fold["text_diagnostics"] is None for fold in price["folds"])
    pd.testing.assert_frame_equal(synthetic, before)


def test_numeric_branch_reuses_existing_preprocessing_and_sparse_merge(synthetic):
    train, validation = driver.make_folds(synthetic)[0]
    pipeline = driver.build_pipeline()
    pipeline.fit(train, train.y_up)
    merged = pipeline.named_steps["features"].transform(validation)
    assert sparse.issparse(merged)
    assert merged.shape[1] > len(experiment.PRICE_FEATURES)
    numeric = (
        pipeline.named_steps["features"]
        .named_transformers_["price"]
        .transform(validation[experiment.PRICE_FEATURES])
    )
    expected = experiment._pipeline("logistic")[:-1].fit_transform(train[experiment.PRICE_FEATURES])
    np.testing.assert_allclose(
        numeric,
        experiment._pipeline("logistic")[:-1]
        .fit(train[experiment.PRICE_FEATURES])
        .transform(validation[experiment.PRICE_FEATURES]),
    )
    np.testing.assert_allclose(expected.mean(axis=0), 0, atol=1e-12)
    classifier = pipeline.named_steps["classifier"]
    assert (
        classifier.C,
        classifier.max_iter,
        classifier.solver,
        classifier.l1_ratio,
        classifier.random_state,
    ) == (1.0, 2000, "lbfgs", 0.0, 0)


@pytest.mark.parametrize("failure_fold", [1, 2])
def test_convergence_warning_is_failed_without_retries_or_full_scores(
    synthetic, monkeypatch, failure_fold
):
    fit = LogisticRegression.fit
    calls = 0

    def warn_fit(self, X, y, **kwargs):
        nonlocal calls
        calls += 1
        if calls == failure_fold:
            warnings.warn("synthetic convergence failure", ConvergenceWarning, stacklevel=2)
        return fit(self, X, y, **kwargs)

    monkeypatch.setattr(LogisticRegression, "fit", warn_fit)
    result = driver.evaluate_development(synthetic)
    assert calls == failure_fold
    assert result["status"] == ("failed" if failure_fold == 1 else "partial")
    assert result["validation_metrics"] is None and result["references"] is None
    assert result["error"]["error_type"] == "ConvergenceWarning"
    assert result["error"]["convergence_warning"] is True
    assert result["error"]["message"] == "synthetic convergence failure"
    assert len(result["folds"]) == failure_fold
    assert result["folds"][-1]["status"] == "failed"
    assert {row["fold_id"] for row in result["oof_predictions"]} == (
        {1} if failure_fold == 2 else set()
    )


def test_all_empty_training_text_records_failure_without_fallback(synthetic):
    synthetic[driver.TEXT_COLUMN] = ""
    result = driver.evaluate_development(synthetic)
    assert result["status"] == "failed"
    assert result["error"]["error_type"] == "ValueError"
    assert "empty vocabulary" in result["error"]["message"]
    assert result["oof_predictions"] == []
    assert result["validation_metrics"] is None


@pytest.mark.parametrize(
    "classes, probabilities, expected",
    [([1, 0], [0.8, 0.2], 0.8), ([0], [1.0], 0.0), ([1], [1.0], 1.0)],
)
def test_evaluator_uses_explicit_class_probability_mapping(
    synthetic, monkeypatch, classes, probabilities, expected
):
    class FixedClassifier:
        classes_ = np.array(classes)

        def fit(self, x, y):
            return self

        def predict_proba(self, x):
            return np.tile(probabilities, (len(x), 1))

    monkeypatch.setattr(driver, "build_pipeline", lambda **kwargs: FixedClassifier())
    result = driver.evaluate_development(synthetic, include_text=False)
    assert result["status"] == "completed"
    assert all(row["p_up"] == expected for row in result["oof_predictions"])


@pytest.mark.parametrize("error_type", [RuntimeError, TimeoutError])
def test_final_aggregation_failure_keeps_all_completed_oof(synthetic, monkeypatch, error_type):
    original = experiment._metrics
    calls = 0

    def fail_overall(labels, probabilities, target_dates):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise error_type("synthetic final aggregation failure")
        return original(labels, probabilities, target_dates)

    monkeypatch.setattr(experiment, "_metrics", fail_overall)
    result = driver.evaluate_development(synthetic, include_text=False)
    assert calls == 4
    assert result["status"] == "partial"
    assert result["validation_metrics"] is None and result["references"] is None
    assert result["error"]["stage"] == "aggregation"
    assert result["error"]["error_type"] == error_type.__name__
    assert len(result["folds"]) == 3 and all(
        fold["status"] == "completed" for fold in result["folds"]
    )
    assert len(result["oof_predictions"]) == sum(
        len(val) for _, val in driver.make_folds(synthetic)
    )


def test_serialization_failure_keeps_cases_and_removes_invalid_scores(synthetic, monkeypatch):
    original = experiment._metrics

    def invalid_metric(*args):
        return {**original(*args), "brier_score": float("nan")}

    monkeypatch.setattr(experiment, "_metrics", invalid_metric)
    result = driver.evaluate_development(synthetic, include_text=False)
    assert result["status"] == "partial"
    assert result["error"]["stage"] == "serialization"
    assert result["validation_metrics"] is None and result["references"] is None
    assert len(result["oof_predictions"]) == sum(
        len(val) for _, val in driver.make_folds(synthetic)
    )
    assert all(fold["metrics"] is None for fold in result["folds"])
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("column", ["y_up", "target_return", "daily_text", "fund_code"])
def test_numeric_extension_rejects_metadata(synthetic, column):
    with pytest.raises(ValueError, match="lex_"):
        driver.evaluate_development(synthetic, include_text=False, extra_numeric_columns=(column,))


@pytest.mark.parametrize("estimator", ["logistic", "hist_gradient_boosting"])
def test_numeric_extension_retains_alignment_and_training_only_imputation(
    synthetic, monkeypatch, estimator
):
    from sklearn.impute import SimpleImputer

    synthetic["lex_signal"] = np.arange(len(synthetic), dtype=float)
    synthetic.loc[::7, "lex_signal"] = np.nan
    shuffled = synthetic.sample(frac=1, random_state=0)
    expected = driver.validate_samples(shuffled, extra_numeric_columns=("lex_signal",))
    folds = driver.make_folds(expected, extra_numeric_columns=("lex_signal",))
    fitted = []
    original = SimpleImputer.fit

    def capture(self, X, y=None):
        fitted.append(X.copy())
        return original(self, X, y)

    monkeypatch.setattr(SimpleImputer, "fit", capture)
    result = driver.evaluate_development(
        shuffled, include_text=False, extra_numeric_columns=("lex_signal",), estimator=estimator
    )
    assert result["status"] == "completed"
    assert len(fitted) == 3
    for actual, (train, validation) in zip(fitted, folds, strict=True):
        pd.testing.assert_frame_equal(actual, train[experiment.PRICE_FEATURES + ["lex_signal"]])
        assert train.target_nav_date.max() < validation.base_nav_date.min()
    assert result["extra_numeric_columns"] == ["lex_signal"]
    assert result["estimator"] == estimator
    if estimator == "hist_gradient_boosting":
        assert result["classifier_parameters"] == experiment.TREE_PARAMETERS
    assert len(result["oof_predictions"]) == sum(len(v) for t, v in folds)


def test_numeric_extension_rejects_infinite_and_text_combination(synthetic):
    synthetic["lex_signal"] = np.inf
    with pytest.raises(ValueError, match="无穷"):
        driver.evaluate_development(
            synthetic, include_text=False, extra_numeric_columns=("lex_signal",)
        )
    with pytest.raises(ValueError, match="include_text=False"):
        driver.evaluate_development(synthetic, extra_numeric_columns=("lex_signal",))


@pytest.mark.parametrize(
    "estimator,include_text", [("unknown", False), ("hist_gradient_boosting", True)]
)
def test_invalid_estimator_configuration_rejected_before_fit(
    synthetic, monkeypatch, estimator, include_text
):
    monkeypatch.setattr(driver, "build_pipeline", lambda **kw: pytest.fail("unexpected fit"))
    with pytest.raises(ValueError, match="estimator|include_text=False"):
        driver.evaluate_development(synthetic, estimator=estimator, include_text=include_text)


def test_tree_reuses_existing_pipeline_parameters():
    from sklearn.ensemble import HistGradientBoostingClassifier

    pipeline = driver.build_pipeline(include_text=False, estimator="hist_gradient_boosting")
    assert isinstance(pipeline.named_steps["classifier"], HistGradientBoostingClassifier)
    assert list(pipeline.named_steps) == ["imputer", "classifier"]
    assert (
        pipeline.named_steps["classifier"].get_params()
        == experiment._pipeline("hist_gradient_boosting").named_steps["classifier"].get_params()
    )


def test_fixed_validation_windows_and_expression_columns(synthetic):
    synthetic["expression_probability_mean"] = np.linspace(0.1, 0.9, len(synthetic))
    columns = ("expression_probability_mean",)
    folds = driver.make_folds(
        synthetic,
        n_splits=2,
        min_train_dates=100,
        validation_dates=30,
        extra_numeric_columns=columns,
    )
    for train, validation in folds:
        assert validation.base_nav_date.nunique() == 30
        assert validation.groupby("base_nav_date").size().eq(4).all()
        assert train.target_nav_date.max() < validation.base_nav_date.min()
        assert train.base_nav_date.nunique() >= 100
    result = driver.evaluate_development(
        synthetic,
        n_splits=2,
        min_train_dates=100,
        validation_dates=30,
        include_text=False,
        extra_numeric_columns=columns,
    )
    assert result["status"] == "completed"
    assert len(result["oof_predictions"]) == 240
    assert result["split"]["validation_dates"] == 30
    with pytest.raises(ValueError, match="训练日期不足"):
        driver.make_folds(synthetic, n_splits=2, min_train_dates=160, validation_dates=30)


@pytest.mark.parametrize("value", [True, 0, -1, 3.5, "30"])
def test_invalid_validation_window_rejected(synthetic, value):
    with pytest.raises(ValueError, match="validation_dates"):
        driver.make_folds(synthetic, validation_dates=value)
