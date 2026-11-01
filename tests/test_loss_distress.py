"""亏损焦虑诊断的同步合成测试，不读取实际标注或基金结果。

检查独立标签Schema、未知日期保留、同日分组、跨折重叠和类别不足拒绝；复用
sklearn实拟合确认概率列、正类指标及训练词表边界。故障注入验证已完成候选保留，
没有外部网络、额外模型服务或真实研究拟合。
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import confusion_matrix

from fund_research import expression_diagnostics as shared
from fund_research import loss_distress as diagnostics


@pytest.fixture
def samples():
    return pd.DataFrame(
        [
            dict(
                topic_id=day * 2 + i + 1,
                source_date=date.date().isoformat(),
                text=f"{text} 日期{day}" + ("未来新词" if day >= 20 else ""),
                label=label,
            )
            for day, date in enumerate(pd.date_range("2020-01-01", periods=30))
            for i, (label, text) in enumerate(
                {"absent": "开发招聘技术岗位", "present": "我亏钱很难受"}.items()
            )
        ]
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("label", "investor_expression"),
        ("topic_id", True),
        ("source_date", "2020-1-1"),
        ("text", " "),
    ],
)
def test_schema_is_independent_and_strict(samples, field, value):
    samples[field] = samples[field].astype(object)
    samples.loc[0, field] = value
    with pytest.raises(ValueError):
        diagnostics.prepare_training(samples)


def test_unknown_only_date_remains_in_partition(samples):
    samples.loc[samples.source_date == "2020-01-11", "label"] = "unresolved"
    resolved, folds, audit = diagnostics.prepare_training(samples)
    assert len(resolved) == 58
    assert audit[0]["gap_dates"] == ["2020-01-10"]
    assert audit[0]["validation_first_date"] == "2020-01-11"
    assert audit[0]["validation_input_rows"] == 20
    assert len(folds[0][1]) == 18
    for train, valid in folds:
        assert set(resolved.iloc[train].source_date).isdisjoint(resolved.iloc[valid].source_date)


@pytest.mark.parametrize("field", ["text", "topic_id"])
def test_cross_fold_overlap_is_rejected_even_for_unknown(samples, field):
    samples.loc[20, field] = samples.loc[0, field]
    samples.loc[20, "label"] = "unresolved"
    with pytest.raises(ValueError, match="跨诊断"):
        diagnostics.prepare_training(samples)


def test_later_positives_do_not_fix_sparse_training(samples):
    samples.loc[(samples.source_date < "2020-01-10") & samples.label.eq("present"), "label"] = (
        "unresolved"
    )
    with pytest.raises(ValueError, match="至少三条"):
        diagnostics.evaluate_training(samples)


def test_real_binary_scores_and_training_only_vocabulary(samples, monkeypatch):
    original = shared.cross_validate
    seen = []

    def checked(*args, **kwargs):
        result = original(*args, **kwargs)
        for estimator in result["estimator"]:
            if hasattr(estimator, "named_steps"):
                assert "未来" not in estimator.named_steps["text"].vocabulary_
                seen.append(estimator)
        return result

    monkeypatch.setattr(shared, "cross_validate", checked)
    result = diagnostics.evaluate_training(samples)
    assert result["status"] == "completed"
    assert len(seen) == 4
    assert result["labels"] == ["absent", "present"]
    assert result["fund_return_prediction"] is False
    assert result["auto_adoption"] is False
    for candidate in result["candidates"]:
        assert candidate["full_training"]["role"] == "resubstitution_not_validation"
        for fold, audit in zip(candidate["cv"], result["folds"], strict=True):
            rows = fold["validation_predictions"]
            assert [p["topic_id"] for p in rows] == audit["validation_ids"]
            for row in rows:
                assert len(row["probabilities"]) == 2
                assert sum(row["probabilities"]) == pytest.approx(1)
                assert row["predicted_label"] == result["labels"][np.argmax(row["probabilities"])]
            metrics = fold["validation_metrics"]
            assert (
                metrics["confusion_matrix"]
                == confusion_matrix(
                    [r["label"] for r in rows],
                    [r["predicted_label"] for r in rows],
                    labels=result["labels"],
                ).tolist()
            )
            assert 0 <= metrics["present_recall"] <= 1
            assert 0 <= metrics["present_precision"] <= 1
            assert "investor_expression_recall" not in metrics


def test_completed_prior_survives_later_failure(samples, monkeypatch):
    original = shared.build_candidate

    def fail(name):
        if name == "char_tfidf_logistic":
            raise RuntimeError("synthetic binary failure")
        return original(name)

    monkeypatch.setattr(shared, "build_candidate", fail)
    result = diagnostics.evaluate_training(samples)
    assert result["status"] == "failed"
    assert result["candidates"][0]["status"] == "completed"
    assert result["candidates"][0]["cv"][0]["validation_metrics"]["confusion_matrix"]
    assert result["candidates"][1]["error"]["message"] == "synthetic binary failure"
    assert len(result["candidates"]) == 2
