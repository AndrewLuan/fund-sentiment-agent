"""队列价格上下文的同步因果性与缺失语义测试，复用合成净值和原价格入口。

验证未来净值改变不影响较早快照、异步来源日期不拼成同日队列、过旧快照不填零，
并核对固定两基金例子的均值、下跌比例和交互。无金融接口或真实语料。
"""

import numpy as np
import pandas as pd
import pytest

from fund_research.cohort_context import FEATURES, build_cohort_context


@pytest.fixture
def history():
    return pd.DataFrame(
        [
            {"fund_code": code, "nav_date": date, "unit_nav": (1 + rate) ** i}
            for code, rate in [("000001", 0.1), ("000002", -0.1)]
            for i, date in enumerate(pd.date_range("2020-01-01", periods=10))
        ]
    )


def build(frame, **kwargs):
    return build_cohort_context(frame, fund_codes=("000001", "000002"), **kwargs)


def test_known_cohort_values_and_one_calendar_day_lag(history):
    factors, audit = build(history)
    rows = factors[factors.base_nav_date == "2020-01-03"]
    assert len(rows) == 2
    assert rows.source_date.eq(pd.Timestamp("2020-01-02")).all()
    np.testing.assert_allclose(rows[list(FEATURES[:3])], [[0, 0.5, 0.1]] * 2, atol=1e-14)
    np.testing.assert_allclose(rows[FEATURES[3]], [0.05, -0.05])
    assert audit.iloc[0].status == "incomplete"
    assert factors.base_nav_date.max() == pd.Timestamp("2020-01-10")


def test_future_changes_do_not_change_earlier_snapshots(history):
    before, _ = build(history)
    changed = history.copy()
    changed.loc[changed.nav_date >= "2020-01-07", "unit_nav"] *= 3
    after, _ = build(changed)
    pd.testing.assert_frame_equal(
        before[before.base_nav_date <= "2020-01-07"],
        after[after.base_nav_date <= "2020-01-07"],
    )
    assert not before.equals(after)


def test_different_latest_nav_dates_do_not_make_false_complete_cohort(history):
    missing = history[~((history.fund_code == "000002") & (history.nav_date == "2020-01-05"))]
    factors, audit = build(missing)
    assert not factors.base_nav_date.eq(pd.Timestamp("2020-01-06")).any()
    assert audit.loc[audit.source_date == "2020-01-05", "status"].item() == "unequal_nav_dates"
    assert audit.loc[audit.source_date == "2020-01-05", "nav_date_000002"].item() == pd.Timestamp(
        "2020-01-04"
    )


def test_calendar_carry_has_age_limit(history):
    sparse = history[
        history.nav_date.isin(pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-10"]))
    ]
    factors, audit = build(sparse, max_nav_age_days=3)
    assert factors.base_nav_date.eq(pd.Timestamp("2020-01-06")).any()
    assert not factors.base_nav_date.eq(pd.Timestamp("2020-01-07")).any()
    assert audit.loc[audit.source_date == "2020-01-06", "status"].item() == "stale"


def test_missing_fund_and_duplicate_nav_rejected(history):
    with pytest.raises(ValueError, match="队列"):
        build(history[history.fund_code == "000001"])
    with pytest.raises(ValueError, match="重复"):
        build(pd.concat([history, history.iloc[:1]], ignore_index=True))
