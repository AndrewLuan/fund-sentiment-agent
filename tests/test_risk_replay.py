"""用合成净值验证稀疏日信号回放，不访问网络或真实研究账户。

覆盖缺失与零信号分离、固定修正的等价对照、日期等权评分、严格标签截止、
未来收益扰动不改变已有概率，以及输入日期/比例/基金共同日拒绝条件。
测试只调用 risk_replay 与原 frequency/experiment 模块，不写预测或训练产物。
"""

import json
from datetime import timedelta

import pandas as pd
import pytest

from fund_research.risk_replay import CANDIDATES, REFERENCE, evaluate_risk_window


@pytest.fixture
def case():
    dates = pd.bdate_range("2024-01-02", periods=270)
    rows = [
        dict(
            fund_code=fund,
            nav_date=day,
            unit_nav=float(1 + (i + offset) % 3 / 10),
            observed_at="2025-03-01T12:00:00Z",
            source="synthetic-test",
        )
        for offset, fund in enumerate(["000001", "000002"])
        for i, day in enumerate(dates)
    ]
    signals = [
        dict(
            source_date=str(day.date() - timedelta(days=1)),
            base_date=str(day.date()),
            risk_share=value,
        )
        for day, value in zip(dates[-4:-1], [None, 0, 1], strict=True)
    ]
    return pd.DataFrame(rows), signals


def test_sparse_signal_common_dates_and_constant_control(case):
    history, signals = case
    original = history.copy(deep=True)
    result = evaluate_risk_window(history, signals)
    pd.testing.assert_frame_equal(original, history)
    assert result["signal_dates"] == 2
    assert result["planned_dates"] == 3
    assert result["unique_signal_values"] == [0.0, 1.0]
    assert set(result["metrics"]) == set(CANDIDATES)
    rows = result["development_predictions"]
    assert len(rows) == 6
    for row in rows[:2]:
        assert row["risk_share"] is None
        assert row["prior_minus_0.1_risk_share"] is None
    for row in rows[2:4]:
        assert row["prior_minus_0.1_risk_share"] == row[REFERENCE]
        assert row["prior_plus_0.1_risk_share"] == row[REFERENCE]
    for row in rows[4:]:
        assert row["prior_minus_0.1_risk_share"] == row["prior_minus_0.1"]
        assert row["prior_plus_0.1_risk_share"] == row["prior_plus_0.1"]
    assert set(result["changed_probability_dates"].values()) == {1}
    for window in result["windows"]:
        assert len(window["training_target_dates"]) == 252
        assert max(window["training_target_dates"]) < window["base_nav_date"]
    assert result["auto_adoption"] is False
    json.dumps(result, allow_nan=False)


def test_future_outcome_changes_scores_not_predictions(case):
    history, signals = case
    signal = [signals[-1]]
    first = evaluate_risk_window(history, signal)
    changed = history.copy()
    last = changed.nav_date.eq(changed.nav_date.max())
    # 让当前目标收益同向上涨，而不改变截止前训练标签。
    changed.loc[last, "unit_nav"] = 100
    second = evaluate_risk_window(changed, signal)
    for a, b in zip(
        first["development_predictions"], second["development_predictions"], strict=True
    ):
        assert {key: a[key] for key in CANDIDATES} == {key: b[key] for key in CANDIDATES}
    assert (
        first["windows"][0]["training_samples_sha256"]
        == second["windows"][0]["training_samples_sha256"]
    )
    assert first["metrics"] != second["metrics"]


@pytest.mark.parametrize("value", [True, -0.1, 1.1, float("nan")])
def test_bad_risk_is_rejected(case, value):
    history, signals = case
    with pytest.raises(ValueError):
        evaluate_risk_window(history, [dict(signals[-1], risk_share=value)])


def test_missing_signal_and_bad_dates_are_rejected_before_prices(case):
    _, signals = case
    for values in [
        [],
        [dict(signals[-1], risk_share=None)],
        [signals[-1], signals[-1]],
        [dict(signals[-1], source_date=signals[-1]["base_date"])],
        [dict(source_date="2025-12-31", base_date="2026-01-01", risk_share=0)],
    ]:
        with pytest.raises(ValueError):
            evaluate_risk_window(None, values)


def test_incomplete_target_cohort_is_not_silently_dropped(case):
    history, signals = case
    missing = history.loc[
        ~(history.fund_code.eq("000002") & history.nav_date.eq(history.nav_date.max()))
    ]
    with pytest.raises(ValueError, match="次日标签"):
        evaluate_risk_window(missing, [signals[-1]])
