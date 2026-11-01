"""训练诊断的同步合成测试，不读取论坛、净值或外部评价标签。

验证唯一日期切分与gap、未知标签覆盖、跨折泄漏和类别稀少拒绝；实际运行
sklearn小模型，检查训练分数明确标为重代入、行身份可追踪，以及失败留存。
固定单字对照只能改变ngram_range；增加候选不得改变原对照的分数与预测。
ComplementNB对照保留原向量器参数，实际概率必须有效，原两项输出不变。
"""

import pandas as pd
import pytest
from sklearn.naive_bayes import ComplementNB

from fund_research import expression_diagnostics as diagnostics


@pytest.fixture
def samples():
    texts = {
        "finance_other": "开户教程说明",
        "investor_expression": "我买基金持有",
        "nonfinancial": "招聘开发岗位",
    }
    return pd.DataFrame(
        [
            {
                "topic_id": day * 3 + label_index + 1,
                "source_date": date.date().isoformat(),
                "text": f"{text} 日期{day}",
                "label": label,
            }
            for day, date in enumerate(pd.date_range("2020-01-01", periods=30))
            for label_index, (label, text) in enumerate(texts.items())
        ]
    )


def test_same_day_rows_stay_together_unknown_coverage_and_gap(samples):
    samples.loc[0, "label"] = "unresolved"
    resolved, folds, audit = diagnostics.prepare_training(samples)
    assert len(resolved) == len(samples) - 1
    for (train, valid), info in zip(folds, audit, strict=True):
        assert set(resolved.iloc[train].source_date).isdisjoint(resolved.iloc[valid].source_date)
        assert info["train_last_date"] < info["gap_dates"][0] < info["validation_first_date"]
        assert len(info["gap_dates"]) == 1
        assert set(info["train_ids"]) == set(resolved.iloc[train].topic_id)
        assert set(info["validation_ids"]) == set(resolved.iloc[valid].topic_id)
    assert audit[0]["train_input_rows"] == len(folds[0][0]) + 1


@pytest.mark.parametrize("field", ["text", "topic_id"])
def test_cross_fold_overlap_rejected(samples, field):
    samples.loc[31, field] = samples.loc[0, field]
    with pytest.raises(ValueError, match="跨诊断"):
        diagnostics.prepare_training(samples)


def test_sparse_first_fold_not_fixed_by_using_later_rows(samples):
    samples.loc[
        (samples.source_date < "2020-01-10") & (samples.label == "investor_expression"), "label"
    ] = "unresolved"
    with pytest.raises(ValueError, match="至少三条"):
        diagnostics.prepare_training(samples)


def test_scores_and_train_predictions_are_explicit_resubstitution(samples):
    result = diagnostics.evaluate_training(samples)
    assert result["status"] == "completed"
    assert result["evaluation_mode"] == "training_only_diagnostics"
    assert result["fund_return_prediction"] is False
    for candidate in result["candidates"]:
        assert candidate["full_training"]["role"] == "resubstitution_not_validation"
        assert [
            p["topic_id"] for p in candidate["full_training"]["predictions"]
        ] == samples.topic_id.tolist()
        for fold, info in zip(candidate["cv"], result["folds"], strict=True):
            assert [p["topic_id"] for p in fold["validation_predictions"]] == info["validation_ids"]
            assert 0 <= fold["validation_metrics"]["investor_expression_recall"] <= 1
            assert fold["validation_metrics"]["log_loss"] >= 0


def test_failure_preserves_completed_reference(samples, monkeypatch):
    original = diagnostics.build_candidate

    def fail(name):
        if name == "char_tfidf_logistic":
            raise RuntimeError("synthetic diagnostic failure")
        return original(name)

    monkeypatch.setattr(diagnostics, "build_candidate", fail)
    result = diagnostics.evaluate_training(samples)
    assert result["status"] == "failed"
    assert result["candidates"][0]["status"] == "completed"
    assert result["candidates"][1]["full_training"] is None
    assert result["candidates"][1]["error"]["message"] == "synthetic diagnostic failure"


def test_unigram_variant_changes_only_text_range_and_keeps_references(samples):
    original = diagnostics.build_diagnostic_candidate("char_tfidf_logistic")
    variant = diagnostics.build_diagnostic_candidate("char_1_4_tfidf_logistic")
    before, after = original.get_params(), variant.get_params()
    differences = [k for k in before if "__" in k and before[k] != after[k]]
    assert differences == ["text__ngram_range"]
    variant.fit(samples.text, samples.label)
    assert "我" in variant.named_steps["text"].vocabulary_
    plain = diagnostics.evaluate_training(samples)
    compared = diagnostics.evaluate_training(samples, candidate_set="include_unigrams")
    assert compared["status"] == "completed"
    assert compared["candidates"][:2] == plain["candidates"]
    assert compared["candidates"][2]["name"] == "char_1_4_tfidf_logistic"
    assert compared["folds"] == plain["folds"]


def test_complement_variant_keeps_vectorizer_and_reference_predictions(samples):
    original = diagnostics.build_diagnostic_candidate("char_tfidf_logistic")
    variant = diagnostics.build_diagnostic_candidate("char_tfidf_complement")
    assert isinstance(variant.named_steps["classifier"], ComplementNB)
    assert variant.named_steps["text"].get_params() == original.named_steps["text"].get_params()
    plain = diagnostics.evaluate_training(samples)
    compared = diagnostics.evaluate_training(samples, candidate_set="include_complement")
    assert compared["status"] == "completed"
    assert compared["candidates"][:2] == plain["candidates"]
    assert compared["candidates"][2]["name"] == "char_tfidf_complement"
    assert compared["folds"] == plain["folds"]
    for fold in compared["candidates"][2]["cv"]:
        for prediction in fold["validation_predictions"]:
            assert all(0 <= value <= 1 for value in prediction["probabilities"])
            assert sum(prediction["probabilities"]) == pytest.approx(1)


@pytest.mark.parametrize("candidate_set", [None, True, "search"])
def test_unknown_candidate_set_is_not_silently_accepted(samples, candidate_set):
    with pytest.raises(ValueError, match="候选集合"):
        diagnostics.evaluate_training(samples, candidate_set=candidate_set)
