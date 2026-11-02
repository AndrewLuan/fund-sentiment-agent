"""验证近期价格研究的时间窗口，不运行真实历史实验。

通过项目既有研究模块路径加载适配函数，使用合成多基金、不齐整日期记录验证
252目标日按日期选择而非按行截断；旧日期变化不影响所选输入，跨界标签明确拒绝。
不读取研究数据、拟合模型或修改账本，实际模型与评分仍由既有 sklearn 入口覆盖。
"""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def adapter(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "autoresearch/classic-261028-2237"
    monkeypatch.syspath_prepend(str(root))
    spec = importlib.util.spec_from_file_location(
        "recent_price_window_test", root / "run_recent_price_research.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_window_uses_dates_and_excludes_old_inputs(adapter):
    dates = pd.date_range("2020-01-01", periods=300)
    train = pd.DataFrame(
        [
            {"fund_code": fund, "target_nav_date": day, "y_up": i % 2, "return_1": i / 100}
            for i, day in enumerate(dates)
            for fund in (["000001"] if i % 3 else ["000001", "000002"])
        ]
    )
    validation = pd.DataFrame({"base_nav_date": [pd.date_range(dates[-1], periods=2)[-1]]})
    selected = adapter.recent_training(train, validation)
    assert selected.target_nav_date.nunique() == 252 and len(selected) > 252
    assert set(selected.target_nav_date) == set(dates[-252:])
    changed = train.copy()
    changed.loc[changed.target_nav_date < dates[-252], ["return_1", "y_up"]] = 99
    pd.testing.assert_frame_equal(selected, adapter.recent_training(changed, validation))
    with pytest.raises(ValueError, match="跨界"):
        adapter.recent_training(train, pd.DataFrame({"base_nav_date": [dates[-1]]}))
    with pytest.raises(ValueError, match="不足252"):
        adapter.recent_training(train.loc[train.target_nav_date.isin(dates[-251:])], validation)
