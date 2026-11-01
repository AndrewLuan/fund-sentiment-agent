"""暂定投资表达分类的同步合成测试，不读取论坛或基金资料。

验证日期/原文泄漏拒绝、未知标签覆盖、重复保留、稀少类别拒绝、测试标签不影响
已拟合概率，以及模型失败时保留先完成基线。复用真实 sklearn 小型流水线；不联网。
"""

import numpy as np
import pandas as pd
import pytest

from fund_research import expression


@pytest.fixture
def samples():
    texts = {
        "finance_other": "账户开户教程说明",
        "investor_expression": "我买入基金打算持有",
        "nonfinancial": "开发工程师岗位招聘",
    }
    train = pd.DataFrame(
        [
            {
                "topic_id": i * 3 + j + 1,
                "source_date": "2020-01-01",
                "text": text + str(j),
                "label": label,
            }
            for i, (label, text) in enumerate(texts.items())
            for j in range(3)
        ]
    )
    test = pd.DataFrame(
        [
            {
                "topic_id": 100 + i,
                "source_date": "2020-02-01",
                "text": text + "测试",
                "label": label,
            }
            for i, (label, text) in enumerate(texts.items())
        ]
    )
    return train, test


def test_unknown_not_negative_and_within_train_duplicates_retained(samples):
    train, test = samples
    train = pd.concat([train, train.iloc[:1].assign(topic_id=20)], ignore_index=True)
    test = pd.concat(
        [test, test.iloc[:1].assign(topic_id=200, text="无法判断", label="unresolved")],
        ignore_index=True,
    )
    result = expression.evaluate_expression_split(train, test)
    assert result["status"] == "completed"
    assert result["coverage"]["train_total"] == 10
    assert result["coverage"]["test_total"] == 4
    assert result["coverage"]["test_labeled"] == 3
    for candidate in result["candidates"]:
        assert [p["topic_id"] for p in candidate["predictions"]] == [100, 101, 102]
        assert candidate["metrics"]["n"] == 3
    assert result["fund_return_prediction"] is False


@pytest.mark.parametrize("change", ["date", "text", "topic"])
def test_cross_split_leakage_rejected(samples, change):
    train, test = samples
    if change == "date":
        test.loc[0, "source_date"] = train.source_date.iloc[0]
    elif change == "text":
        test.loc[0, "text"] = train.text.iloc[0]
    else:
        test.loc[0, "topic_id"] = train.topic_id.iloc[0]
    with pytest.raises(ValueError):
        expression.evaluate_expression_split(train, test)


def test_sparse_class_not_replaced_with_unknown_or_other_label(samples):
    train, test = samples
    train.loc[0, "label"] = "unresolved"
    with pytest.raises(ValueError, match="至少三条"):
        expression.evaluate_expression_split(train, test)


def test_test_labels_do_not_change_vocabulary_or_predictions(samples):
    train, test = samples
    before = expression.evaluate_expression_split(train, test)
    changed = test.copy()
    changed.label = changed.label.tolist()[1:] + changed.label.tolist()[:1]
    after = expression.evaluate_expression_split(train, changed)
    assert before["test_sha256"] != after["test_sha256"]
    assert (
        before["candidates"][1]["vocabulary_sha256"] == after["candidates"][1]["vocabulary_sha256"]
    )
    for a, b in zip(before["candidates"], after["candidates"], strict=True):
        np.testing.assert_allclose(
            [x["probabilities"] for x in a["predictions"]],
            [x["probabilities"] for x in b["predictions"]],
        )


def test_failed_classifier_keeps_completed_reference(samples, monkeypatch):
    original = expression.build_candidate

    def broken(name):
        if name == "char_tfidf_logistic":
            raise RuntimeError("synthetic failure")
        return original(name)

    monkeypatch.setattr(expression, "build_candidate", broken)
    result = expression.evaluate_expression_split(*samples)
    assert result["status"] == "failed"
    assert result["candidates"][0]["status"] == "completed"
    assert result["candidates"][1]["status"] == "failed"
    assert result["candidates"][1]["predictions"] == []


@pytest.mark.parametrize(
    "column,value",
    [("source_date", "20200101"), ("text", " "), ("label", "bullish"), ("topic_id", True)],
)
def test_invalid_fields_and_old_taxonomy_rejected(samples, column, value):
    train, test = samples
    train[column] = train[column].astype(object)
    train.loc[0, column] = value
    with pytest.raises(ValueError):
        expression.evaluate_expression_split(train, test)
