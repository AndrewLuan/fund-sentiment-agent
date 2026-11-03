"""用合成已保存概率检验滚动修正的时间边界与单类别行为。

windows 必须排除基础日当天及之后的标签；predict_window 复用 sklearn，
当前案例的标签变化不得改变其预测，已结束标签改变应影响频率参照。
这些同步测试不访问真实基金、账本、网络或持久化研究运行器。
"""

import numpy as np
import pandas as pd
import pytest
import run_rolling_probability_research as research


@pytest.fixture
def frame():
    return pd.DataFrame(
        [
            {
                "base_nav_date": f"2020-01-{d:02}",
                "target_nav_date": f"2020-01-{d + 1:02}",
                "fund_code": f"{f:06}",
                "y_up": (d + f) % 2,
                research.INPUT: 0.3 + f * 0.4,
            }
            for d in range(1, 9)
            for f in range(2)
        ]
    )


def test_strict_cutoff_and_warmup(frame):
    batches = list(research.windows(frame, 3))
    assert [d for d, _, _ in batches] == [f"2020-01-{d:02}" for d in range(5, 9)]
    for day, train, current in batches:
        assert train.target_nav_date.max() < day
        assert train.target_nav_date.nunique() == 3
        assert len(train) == 6 and len(current) == 2


def test_current_and_future_labels_cannot_change_prediction(frame):
    settings = {
        "clip_epsilon": 1e-6,
        "C": 1.0,
        "solver": "lbfgs",
        "max_iter": 2000,
        "random_state": 0,
    }
    day, train, current = next(research.windows(frame, 3))
    original = research.predict_window(train, current, settings)
    changed = frame.copy()
    changed.loc[changed.target_nav_date >= day, "y_up"] = 1
    _, new_train, new_current = next(research.windows(changed, 3))
    pd.testing.assert_frame_equal(train, new_train)
    result = research.predict_window(new_train, new_current, settings)
    np.testing.assert_array_equal(original[0], result[0])
    np.testing.assert_array_equal(original[1], result[1])
    assert original[2] == result[2]


@pytest.mark.parametrize("label", [0, 1])
def test_single_class_uses_package_prior(frame, label):
    _, train, current = next(research.windows(frame, 3))
    train["y_up"] = label
    # 边界概率由固定裁剪交给logit，不能出现无穷输入。
    train[research.INPUT] = 0.0
    current[research.INPUT] = 1.0
    p, prior, audit = research.predict_window(train, current, {"clip_epsilon": 1e-6})
    np.testing.assert_array_equal(p, [label, label])
    np.testing.assert_array_equal(prior, [label, label])
    assert audit["single_class_fallback"] is True
