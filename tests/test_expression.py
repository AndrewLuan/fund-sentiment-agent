"""暂定投资表达分类的同步合成测试，不读取论坛或基金资料。

验证日期/原文泄漏拒绝、未知标签覆盖、重复保留、稀少类别拒绝、测试标签不影响
已拟合概率，以及模型失败时保留先完成基线。复用真实 sklearn 小型流水线；不联网。
类别平衡仅消费确定训练标签，测试标签变化不改变概率，频率基线保持原训练比例。
固定ComplementNB与原模型共享词表，测试标签不影响其概率，拒绝混用权重或未知选项。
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


@pytest.mark.parametrize(
    "options", [{}, {"class_weight": "balanced"}, {"candidate_set": "include_complement"}]
)
def test_test_labels_do_not_change_vocabulary_or_predictions(samples, options):
    train, test = samples
    before = expression.evaluate_expression_split(train, test, **options)
    changed = test.copy()
    changed.label = changed.label.tolist()[1:] + changed.label.tolist()[:1]
    after = expression.evaluate_expression_split(train, changed, **options)
    assert before["test_sha256"] != after["test_sha256"]
    assert (
        before["candidates"][1]["vocabulary_sha256"] == after["candidates"][1]["vocabulary_sha256"]
    )
    for a, b in zip(before["candidates"], after["candidates"], strict=True):
        np.testing.assert_allclose(
            [x["probabilities"] for x in a["predictions"]],
            [x["probabilities"] for x in b["predictions"]],
        )


def test_balancing_uses_training_counts_and_preserves_prior(samples):
    train, test = samples
    train = pd.concat([train, train.iloc[:3].assign(topic_id=[20, 21, 22])], ignore_index=True)
    plain = expression.evaluate_expression_split(train, test)
    balanced = expression.evaluate_expression_split(train, test, class_weight="balanced")
    assert balanced["training_class_weights"] == pytest.approx(
        {
            "finance_other": 2 / 3,
            "investor_expression": 4 / 3,
            "nonfinancial": 4 / 3,
        }
    )
    assert plain["candidates"][0] == balanced["candidates"][0]
    assert (
        plain["candidates"][1]["vocabulary_sha256"]
        == balanced["candidates"][1]["vocabulary_sha256"]
    )
    assert not np.allclose(
        [p["probabilities"] for p in plain["candidates"][1]["predictions"]],
        [p["probabilities"] for p in balanced["candidates"][1]["predictions"]],
    )


@pytest.mark.parametrize("weight", [True, 0, "auto", {"investor_expression": 2}])
def test_unsupported_weight_rejected_before_fit(samples, weight):
    with pytest.raises(ValueError, match="类别权重"):
        expression.evaluate_expression_split(*samples, class_weight=weight)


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


def test_complement_preserves_references_and_training_vocabulary(samples):
    plain = expression.evaluate_expression_split(*samples)
    result = expression.evaluate_expression_split(*samples, candidate_set="include_complement")
    assert result["status"] == "completed"
    assert result["candidates"][:2] == plain["candidates"]
    original, complement = result["candidates"][1:]
    assert complement["name"] == "char_tfidf_complement"
    assert complement["vocabulary_sha256"] == original["vocabulary_sha256"]
    assert complement["vocabulary_size"] == original["vocabulary_size"]
    for row in complement["predictions"]:
        assert sum(row["probabilities"]) == pytest.approx(1)
        assert all(0 <= p <= 1 for p in row["probabilities"])


@pytest.mark.parametrize("candidate_set", [None, True, "include_unigrams"])
def test_unsupported_candidate_set_rejected(samples, candidate_set):
    with pytest.raises(ValueError, match="候选集合"):
        expression.evaluate_expression_split(*samples, candidate_set=candidate_set)


def test_complement_cannot_silently_combine_balanced_weights(samples):
    with pytest.raises(ValueError, match="同时改变"):
        expression.evaluate_expression_split(
            *samples, candidate_set="include_complement", class_weight="balanced"
        )
