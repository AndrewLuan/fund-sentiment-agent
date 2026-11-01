"""用合成标题与计数检查固定词典特征的空日、未知值及输入关系。

验证原顺序和重复文本计数保留；错误输入整体拒绝，不读取实际档案或训练。
"""

from copy import deepcopy

import numpy as np
import pytest

from fund_research.lexicon_features import build_lexicon_features


def row(day="2000-01-01", n=2, text="上涨\n上涨"):
    return dict(
        fund_code="synthetic",
        base_nav_date=day,
        title_count=n,
        daily_text=text,
        source_row_present=True,
        source_row_refs=[{"excel_row": i + 1} for i in range(n)],
    )


def count(words=3, pos=2, neg=0):
    return dict(words=words, sentences=1 if words else 0, pos=pos, neg=neg)


def test_repetitions_order_zero_day_and_no_hits_are_distinct():
    rows = [row("2000-01-03"), row("2000-01-01", 0, ""), row("2000-01-02", 1, "公告")]
    original = deepcopy(rows)
    result = build_lexicon_features(rows, [count(), count(0, 0), count(1, 0)])
    assert result.base_nav_date.dt.day.tolist() == [3, 1, 2]
    assert result.lex_log_titles.tolist() == [np.log1p(2), 0, np.log1p(1)]
    assert result.loc[0, "lex_balance"] == 1
    assert result.loc[0, "lex_hit_rate"] == 2 / 3
    assert np.isnan(result.loc[1, "lex_balance"]) and np.isnan(result.loc[1, "lex_hit_rate"])
    assert np.isnan(result.loc[2, "lex_balance"]) and result.loc[2, "lex_hit_rate"] == 0
    assert rows == original


@pytest.mark.parametrize(
    "change",
    [
        dict(source_row_present=False),
        dict(daily_text=None),
        dict(title_count=1),
        dict(base_nav_date=None),
    ],
)
def test_invalid_source_or_relationship_rejected(change):
    item = row()
    item.update(change)
    with pytest.raises(ValueError):
        build_lexicon_features([item], [count()])


@pytest.mark.parametrize("bad", [count(1, 2), count(-1, 0), count(True, 0)])
def test_invalid_counts_rejected(bad):
    with pytest.raises(ValueError):
        build_lexicon_features([row()], [bad])


def test_missing_rows_and_duplicate_keys_rejected():
    with pytest.raises(ValueError):
        build_lexicon_features([row()], [])
    with pytest.raises(ValueError, match="重复"):
        build_lexicon_features([row(), row()], [count(), count()])
    with pytest.raises(ValueError, match="零标题日"):
        build_lexicon_features([row(n=0, text="")], [count()])
