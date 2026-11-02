"""同步检查广域案例诊断与时间切分入口的边界，使用合成文本。

比较两个入口在相同文本上的真实 sklearn 概率，核实未知日期保留、审阅标签
不会参与训练、未知行仍参与泄漏检查、重复原文保留及失败后的部分结果。
没有网络、真实来源或金融评分；测试成绩不代表语义能力。
"""

import numpy as np
import pandas as pd
import pytest

from fund_research import expression, market_risk
from fund_research import market_risk_cases as cases


@pytest.fixture
def records():
    train = [
        dict(case_id=str(i * 3 + j + 1), text=text + str(j), label=label, source_date="2015-01-01")
        for i, (label, text) in enumerate(
            {"absent": "招聘开发技术", "present": "风险很大亏钱"}.items()
        )
        for j in range(3)
    ]
    review = [
        dict(case_id="100", text="风险很大新语境", label="present", source_date=None),
        dict(case_id="101", text="招聘开发新语境", label="absent", source_date="2014-01-01"),
        dict(case_id="102", text="未明语境", label="unresolved"),
    ]
    return train, review


def test_unknown_dates_and_known_earlier_dates_are_not_temporal_validation(records):
    train, review = records
    result = cases.evaluate_reviewed_cases(train, review)
    assert result["status"] == "completed"
    assert result["temporal_validation"] is False
    assert result["source_chronology"] == "not_evaluated"
    assert "date_boundary" not in result
    assert result["coverage"]["review_unknown_dates"] == 2
    assert result["unresolved_case_ids"] == ["102"]
    for candidate in result["candidates"]:
        assert candidate["predictions"][0]["source_date"] is None
        assert candidate["predictions"][1]["source_date"] == "2014-01-01"
    dated_train = pd.DataFrame(train).rename(columns={"case_id": "topic_id"})
    dated_review = pd.DataFrame(review).rename(columns={"case_id": "topic_id"})
    for frame in (dated_train, dated_review):
        frame["topic_id"] = frame.topic_id.astype(int)
    with pytest.raises(ValueError):
        market_risk.prepare_split(dated_train, dated_review)
    dated_review["source_date"] = "2014-01-01"
    with pytest.raises(ValueError, match="日期必须严格分开"):
        market_risk.prepare_split(dated_train, dated_review)
    dated_review["source_date"] = "2018-01-01"
    legacy = market_risk.evaluate_transfer(dated_train, dated_review)
    for a, b in zip(result["candidates"], legacy["candidates"], strict=True):
        assert a["metrics"] == b["metrics"]
        assert [x["probabilities"] for x in a["predictions"]] == [
            x["probabilities"] for x in b["predictions"]
        ]


@pytest.mark.parametrize("field", ["case_id", "text"])
def test_unresolved_overlap_cannot_bypass_checks(records, field):
    train, review = records
    review[2][field] = train[0][field]
    with pytest.raises(ValueError, match="跨训练"):
        cases.evaluate_reviewed_cases(train, review)


def test_duplicates_and_review_label_independence(records):
    train, review = records
    train.append({**train[0], "case_id": "9"})
    first = cases.evaluate_reviewed_cases(train, review)
    assert first["coverage"]["train_labeled"] == 7
    review[0]["label"], review[1]["label"] = "absent", "present"
    changed = cases.evaluate_reviewed_cases(train, review)
    for a, b in zip(first["candidates"], changed["candidates"], strict=True):
        np.testing.assert_array_equal(
            [x["probabilities"] for x in a["predictions"]],
            [x["probabilities"] for x in b["predictions"]],
        )
        assert a.get("vocabulary_sha256") == b.get("vocabulary_sha256")
    review.append(review[0].copy())
    with pytest.raises(ValueError, match="ID重复"):
        cases.prepare_cases(train, review)


def test_sparse_or_unscorable_cases_fail_before_fit(records):
    train, review = records
    train[0]["label"] = "unresolved"
    with pytest.raises(ValueError, match="至少三条"):
        cases.prepare_cases(train, review)
    train[0]["label"] = "absent"
    for row in review:
        row["label"] = "unresolved"
    with pytest.raises(ValueError, match="没有可评分"):
        cases.prepare_cases(train, review)


def test_failure_keeps_completed_candidates(records, monkeypatch):
    original = expression.build_candidate

    def fail(name):
        if name == "char_tfidf_logistic":
            raise RuntimeError("synthetic failure")
        return original(name)

    monkeypatch.setattr(expression, "build_candidate", fail)
    result = cases.evaluate_reviewed_cases(*records)
    assert result["status"] == "failed"
    assert result["candidates"][0]["predictions"][0]["case_id"] == "100"
    assert result["candidates"][1]["error"]["message"] == "synthetic failure"
