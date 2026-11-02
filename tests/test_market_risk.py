"""广义风险迁移的同步合成测试；不读取真实帖子、标签或基金资料。

检查标签Schema、未知行泄漏、少数类数量及重复保留。真实小型sklearn拟合验证
概率顺序、只在训练文本学习词表、后续标签不影响拟合结果；故障保留先完成候选。
显式权重对照检查训练频率推导的权重、与未加权候选相同的词表及不同概率。
本测试只验证计算契约，不将合成分数解释为识别能力或基金预测成绩。
"""

import numpy as np
import pandas as pd
import pytest

from fund_research import expression, market_risk


@pytest.fixture
def samples():
    train = pd.DataFrame(
        [
            dict(topic_id=i * 3 + j + 1, source_date="2015-01-01", text=text + str(j), label=label)
            for i, (label, text) in enumerate(
                {"absent": "开发招聘工程师", "present": "风险很大可能亏钱"}.items()
            )
            for j in range(3)
        ]
    )
    later = pd.DataFrame(
        [
            dict(topic_id=100, source_date="2018-01-01", text="风险很大 新语境", label="present"),
            dict(topic_id=101, source_date="2018-01-02", text="开发招聘 新语境", label="absent"),
            dict(topic_id=102, source_date="2018-01-03", text="图片没有文字", label="unresolved"),
        ]
    )
    return train, later


@pytest.mark.parametrize("field,value", [("label", "investor_expression"), ("topic_id", True)])
def test_strict_independent_schema(samples, field, value):
    train, later = samples
    train[field] = train[field].astype(object)
    train.loc[0, field] = value
    with pytest.raises(ValueError):
        market_risk.prepare_split(train, later)


@pytest.mark.parametrize("field", ["topic_id", "text", "source_date"])
def test_unknown_later_rows_still_checked_for_leakage(samples, field):
    train, later = samples
    later.loc[2, field] = train.loc[0, field]
    with pytest.raises(ValueError):
        market_risk.prepare_split(train, later)


def test_sparse_training_cannot_be_repaired_by_later_positives(samples):
    train, later = samples
    train.loc[3, "label"] = "unresolved"
    with pytest.raises(ValueError, match="至少三条"):
        market_risk.evaluate_transfer(train, later)


@pytest.mark.parametrize("candidate_set", ["fixed", "weight_comparison"])
def test_binary_probabilities_unknown_coverage_and_label_independence(
    samples, monkeypatch, candidate_set
):
    train, later = samples
    train = pd.concat([train, train.iloc[:1].assign(topic_id=9)], ignore_index=True)
    original = expression.build_candidate
    estimators = []

    def capture(name):
        estimator = original(name)
        estimators.append(estimator)
        return estimator

    monkeypatch.setattr(expression, "build_candidate", capture)
    result = market_risk.evaluate_transfer(train, later, candidate_set=candidate_set)
    assert result["status"] == "completed"
    assert result["task"] == market_risk.TASK
    assert result["evaluation_status"] == "development_reuse"
    assert result["labels"] == ["absent", "present"]
    assert result["coverage"]["train_labeled"] == 7
    assert result["coverage"]["test_total"] == 3
    assert result["coverage"]["test_labeled"] == 2
    assert result["fund_return_prediction"] is False
    for candidate, estimator in zip(result["candidates"], estimators, strict=True):
        if hasattr(estimator, "named_steps"):
            assert "语境" not in estimator.named_steps["text"].vocabulary_
        actual = np.array([p["probabilities"] for p in candidate["predictions"]])
        expected = estimator.predict_proba(later.iloc[:2].text)
        expected = expected[:, [list(estimator.classes_).index(c) for c in market_risk.LABELS]]
        np.testing.assert_allclose(actual, expected)
    later.loc[:1, "label"] = ["absent", "present"]
    changed = market_risk.evaluate_transfer(train, later, candidate_set=candidate_set)
    for before, after in zip(result["candidates"], changed["candidates"], strict=True):
        assert [p["probabilities"] for p in before["predictions"]] == [
            p["probabilities"] for p in after["predictions"]
        ]
        assert before.get("vocabulary_sha256") == after.get("vocabulary_sha256")
    if candidate_set == "weight_comparison":
        unweighted, balanced = result["candidates"][1:]
        assert unweighted["classifier_class_weight"] is None
        assert balanced["classifier_class_weight"] == "balanced"
        assert balanced["training_class_weights"] == pytest.approx(
            {"absent": 7 / 8, "present": 7 / 6}
        )
        assert unweighted["vocabulary_sha256"] == balanced["vocabulary_sha256"]
        assert (
            unweighted["predictions"][0]["probabilities"]
            != balanced["predictions"][0]["probabilities"]
        )


def test_unknown_candidate_set_rejected(samples):
    with pytest.raises(ValueError, match="候选集合"):
        market_risk.evaluate_transfer(*samples, candidate_set="tune_on_later_labels")


def test_failure_keeps_completed_prior(samples, monkeypatch):
    original = expression.build_candidate

    def fail(name):
        if name == "char_tfidf_logistic":
            raise RuntimeError("synthetic failure")
        return original(name)

    monkeypatch.setattr(expression, "build_candidate", fail)
    result = market_risk.evaluate_transfer(*samples)
    assert result["status"] == "failed"
    assert result["candidates"][0]["status"] == "completed"
    assert result["candidates"][0]["predictions"]
    assert result["candidates"][1]["error"]["message"] == "synthetic failure"
