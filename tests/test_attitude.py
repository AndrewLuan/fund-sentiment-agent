"""验证情绪分类的训练折隔离、重复保留和失败记录，不读取真实语料或行情。

fixture 生成三类中文标题；通过 sklearn fit_transform 的真实输入检查词表不见验证折，
将整个候选替换为失败来验证既有 OOF 保留。标签含义仅供合成接口测试。
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from fund_research import attitude


@pytest.fixture
def samples():
    return pd.DataFrame(
        [
            {"title": f"{text} 第{i}条", "label": label}
            for i in range(18)
            for label, text in enumerate(
                ["行情下跌准备离场", "行情上涨保持看好", "交易费用如何查询"]
            )
        ]
    )


def test_duplicates_retained_and_grouped(samples):
    frame = pd.concat([samples, samples.iloc[:6]], ignore_index=True)
    original = frame.copy(deep=True)
    folds = attitude.make_folds(frame)
    seen = []
    for train, validation in folds:
        assert set(frame.iloc[train].title).isdisjoint(frame.iloc[validation].title)
        seen.extend(validation.tolist())
    assert sorted(seen) == list(range(len(frame)))
    pd.testing.assert_frame_equal(frame, original)


def test_only_training_text_fits_vectorizer_and_scores_match(samples, monkeypatch):
    captures = []
    original = TfidfVectorizer.fit_transform

    def capture(self, texts, y=None):
        captures.append(list(texts))
        return original(self, texts, y)

    monkeypatch.setattr(TfidfVectorizer, "fit_transform", capture)
    folds = attitude.make_folds(samples)
    result = attitude.evaluate_development(samples)
    assert result["status"] == "completed"
    assert captures == [samples.iloc[train].title.tolist() for train, _ in folds]
    assert result["chronological_validation"] is False
    for candidate in result["candidates"]:
        rows = candidate["oof_predictions"]
        assert [r["row_id"] for r in rows] == list(range(len(samples)))
        p = np.array([r["probabilities"] for r in rows])
        assert candidate["metrics"] == attitude.metrics(samples.label, p)
    prior = result["candidates"][0]["oof_predictions"]
    for train, validation in folds:
        expected = (
            samples.iloc[train].label.value_counts(normalize=True).reindex([0, 1, 2]).to_numpy()
        )
        for index in validation:
            np.testing.assert_allclose(prior[index]["probabilities"], expected)


@pytest.mark.parametrize("value", [None, "", "   ", 123])
def test_invalid_text_rejected(samples, value):
    samples.loc[0, "title"] = value
    with pytest.raises(ValueError, match="title"):
        attitude.evaluate_development(samples)


@pytest.mark.parametrize("value", [True, "1", 1.5, 3])
def test_invalid_label_rejected(samples, value):
    samples["label"] = samples.label.astype(object)
    samples.loc[0, "label"] = value
    with pytest.raises(ValueError, match="label"):
        attitude.evaluate_development(samples)


def test_failed_second_candidate_keeps_completed_prior(samples, monkeypatch):
    original = attitude.build_candidate

    def fail(name):
        if name == "char_tfidf_logistic":
            raise RuntimeError("synthetic")
        return original(name)

    monkeypatch.setattr(attitude, "build_candidate", fail)
    result = attitude.evaluate_development(samples)
    assert result["status"] == "failed"
    assert len(result["candidates"][0]["oof_predictions"]) == len(samples)
    assert result["candidates"][1]["oof_predictions"] == []
    assert result["candidates"][1]["metrics"] is None


def test_missing_class_not_reinterpreted(samples):
    with pytest.raises(ValueError, match="三个"):
        attitude.make_folds(samples[samples.label != 2])
