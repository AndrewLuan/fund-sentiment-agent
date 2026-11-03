"""用合成净值验证星期研究适配器的日期、标签和训练边界。

fixture 重建小范围旧结果；prepare 必须拒绝缺行或标签改写。
特征测试改变目标日期/标签，确保星期只由基础日期决定；预处理测试检查
scaler 只学习训练价格。训练窗口测试将截止后标签翻转，预测应保持一致。
测试同步离线执行，不读取真实基金或写入研究账本。
"""

import numpy as np
import pandas as pd
import pytest
import run_weekday_price_research as research


@pytest.fixture
def inputs():
    dates = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(4)
    history = pd.concat(
        [
            pd.DataFrame(
                {
                    "fund_code": code,
                    "nav_date": dates,
                    "unit_nav": np.exp(np.cumsum(rng.normal(0, 0.01, len(dates)))),
                }
            )
            for code in ["000001", "000002"]
        ],
        ignore_index=True,
    )
    samples = research.experiment.build_features(history)
    cases = samples.loc[samples.target_nav_date.isin(samples.target_nav_date.unique()[-2:])].copy()
    original = {
        "status": "completed",
        "evaluation_status": "development_reuse",
        "development_predictions": cases[research.KEYS + ["y_up", "target_return"]].to_dict(
            "records"
        ),
        "windows": [
            {
                "base_nav_date": str(d.date()),
                "recent": research.experiment._range(
                    research.daily.training_for_day(samples, d)[1]
                ),
            }
            for d in cases.base_nav_date.unique()
        ],
    }
    source = {
        "fund_codes": ["000001", "000002"],
        "development_last_target_date": str(dates[-1].date()),
        "expected_cases": 4,
        "expected_target_dates": 2,
    }
    return history, original, source


def test_weekday_uses_only_base_date(inputs):
    samples, cases, _ = research.prepare(*inputs)
    old = research.features(cases)
    cases["target_nav_date"] = pd.Timestamp("2099-01-01")
    cases["y_up"] = 1 - cases.y_up
    pd.testing.assert_frame_equal(old, research.features(cases))
    assert old.base_weekday.tolist() == cases.base_nav_date.dt.dayofweek.tolist()
    assert len(samples) > len(cases)


def test_preprocessing_only_learns_training_prices(inputs):
    samples, cases, _ = research.prepare(*inputs)
    train = research.daily.training_for_day(samples, cases.base_nav_date.min())[1]
    x = research.features(train)
    model = research.pipeline().fit(x, train.y_up)
    numeric = model.named_steps["features"].named_transformers_["price"]
    np.testing.assert_allclose(
        numeric.named_steps["scaler"].mean_, x[research.experiment.PRICE_FEATURES].mean()
    )
    current = research.features(cases)
    current["base_weekday"] = 6
    current["return_1"] = 1e6
    assert np.isfinite(model.predict_proba(current)).all()
    np.testing.assert_allclose(
        numeric.named_steps["scaler"].mean_, x[research.experiment.PRICE_FEATURES].mean()
    )


def test_current_labels_are_excluded(inputs):
    samples, cases, _ = research.prepare(*inputs)
    day = cases.base_nav_date.min()
    _, old = research.daily.training_for_day(samples, day)
    changed = samples.copy()
    changed.loc[changed.target_nav_date.ge(day), "y_up"] = 1 - changed.y_up
    _, new = research.daily.training_for_day(changed, day)
    pd.testing.assert_frame_equal(old, new)
    assert old.target_nav_date.max() < day and old.target_nav_date.nunique() == 252


@pytest.mark.parametrize("damage", ["label", "missing", "reserved"])
def test_prepare_rejects_changed_inputs(inputs, damage):
    history, original, source = inputs
    if damage == "label":
        original["development_predictions"][0]["y_up"] ^= 1
    elif damage == "missing":
        original["development_predictions"].pop()
    else:
        history.loc[0, "nav_date"] = pd.Timestamp("2026-01-01")
    with pytest.raises(ValueError):
        research.prepare(history, original, source)


def test_changed_price_reference_stops_before_scoring(inputs, tmp_path):
    samples, cases, windows = research.prepare(*inputs)
    cases[research.PRICE] = 0.0
    cases[research.PRIOR] = 0.5
    protocol = {"evaluation": {"baseline_reproduction_atol": 1e-12}}
    path = tmp_path / "progress.jsonl"
    with pytest.raises(AssertionError):
        research.evaluate((samples, cases, windows, protocol), progress_path=path)
    assert path.read_bytes() == b""
