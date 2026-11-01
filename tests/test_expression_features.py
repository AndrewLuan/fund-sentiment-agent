"""用合成文本验证投资表达概率到日频特征的交接，不读取真实论坛或净值。

检查重复保留、前1000字符、时区日期与次自然日规则；增加未来事件不得改变
既有概率/日频值。日期或主题泄漏、非main输入和稀少类别均在拟合前拒绝。
"""

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from fund_research.expression_features import prepare_daily


@pytest.fixture
def inputs():
    train = pd.DataFrame(
        [
            dict(topic_id=1 + 3 * i + j, source_date="2020-01-01", text=text + str(j), label=label)
            for i, (label, text) in enumerate(
                [
                    ("finance_other", "开户教程"),
                    ("investor_expression", "我买基金"),
                    ("nonfinancial", "招聘工程师"),
                ]
            )
            for j in range(3)
        ]
    )
    events = pd.DataFrame(
        [
            dict(
                line=i + 1,
                raw_line_sha256="a" * 64,
                topic_id=100 + i,
                url="https://example.org",
                part="main",
                part_index=0,
                source_created_at=None,
                parent_modified_at=None,
                assumed_source_available_at=datetime(2020, 1, 2, 17, tzinfo=timezone.utc),
                text="我打算买基金" + "啊" * 1000,
            )
            for i in range(2)
        ]
    )
    return train, events


def test_repetition_prefix_and_future_independence(inputs):
    train, events = inputs
    before = prepare_daily(train, events)
    row = before["daily"][0]
    assert row["event_count"] == 2
    assert row["expression_log_posts"] == pytest.approx(np.log1p(2))
    assert row["source_date"].startswith("2020-01-03")
    assert row["base_nav_date"].startswith("2020-01-04")
    assert row["assumed_available_at"].startswith("2020-01-04T04:00:00")
    assert row["daily_text"] == "\n".join([events.text.iloc[0][:1000]] * 2)
    assert row["expression_probability_mean"] == pytest.approx(
        before["events"][0]["probabilities"][1]
    )
    later = events.iloc[:1].assign(
        topic_id=200,
        line=3,
        text="未来全新材料",
        assumed_source_available_at=datetime(2020, 2, 1, tzinfo=timezone.utc),
    )
    after = prepare_daily(train, pd.concat([events, later], ignore_index=True))
    assert before["events"] == after["events"][:2]
    assert before["daily"][0] == after["daily"][0]
    assert before["vocabulary_sha256"] == after["vocabulary_sha256"]


@pytest.mark.parametrize("change", ["date", "topic", "part", "naive", "empty", "class"])
def test_invalid_scope_rejected(inputs, change):
    train, events = inputs
    if change == "date":
        events["assumed_source_available_at"] = datetime(2020, 1, 1, tzinfo=timezone.utc)
    elif change == "topic":
        events.loc[0, "topic_id"] = 1
    elif change == "part":
        events.loc[0, "part"] = "supplement"
    elif change == "naive":
        events["assumed_source_available_at"] = datetime(2020, 1, 2)
    elif change == "empty":
        events.loc[0, "text"] = " "
    else:
        train.loc[0, "label"] = "unresolved"
    with pytest.raises(ValueError):
        prepare_daily(train, events)
