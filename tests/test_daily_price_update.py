"""验证按日更新的标签可用边界和失败时完成日期的留存。

使用合成净值和真实 sklearn Pipeline 检查未来净值变化不会改变较早预测，旧标签
只能在严格截止后进入后续训练。故障注入在第二日拟合时抛错，检查 jsonlines 只保留
完整首日且已有进度文件不被覆盖。全部文件位于 tmp_path，无真实资料、网络或异步等待。
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from fund_research import experiment


@pytest.fixture
def adapter(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "autoresearch/classic-261028-2237"
    monkeypatch.syspath_prepend(str(root))
    spec = importlib.util.spec_from_file_location(
        "daily_price_test", root / "run_daily_price_research.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def inputs():
    dates = pd.bdate_range("2020-01-01", periods=340)
    history = pd.concat(
        [
            pd.DataFrame(
                {
                    "fund_code": code,
                    "nav_date": dates,
                    "unit_nav": np.cumprod(1 + 0.01 * np.sin(np.arange(340) + offset)),
                }
            )
            for code, offset in [("000001", 0), ("000002", 0.8)]
        ],
        ignore_index=True,
    )
    samples = experiment.build_features(history)
    cases = samples.loc[samples.base_nav_date.isin(dates[330:332])].assign(fold_id=1)
    return history, (samples, cases, {"metrics": {}}, {})


def test_earlier_prediction_is_invariant_to_future_nav(adapter, inputs):
    history, initial = inputs
    first_day = initial[1].base_nav_date.min()
    changed = history.copy()
    changed.loc[changed.nav_date > first_day, "unit_nav"] *= 1.4
    samples = experiment.build_features(changed)
    cases = samples.loc[samples.base_nav_date.isin(initial[1].base_nav_date)].assign(fold_id=1)
    before = adapter.evaluate(initial)
    after = adapter.evaluate((samples, cases, {"metrics": {}}, {}))
    for old, new in zip(
        before["development_predictions"], after["development_predictions"], strict=True
    ):
        if old["base_nav_date"] == str(first_day.date()):
            assert old["target_return"] != new["target_return"]
            for name in adapter.NAMES:
                assert old[name] == pytest.approx(new[name], abs=1e-12, rel=0)


def test_newly_eligible_labels_enter_only_later_training(adapter, inputs):
    _, (samples, cases, _, _) = inputs
    first, second = sorted(cases.base_nav_date.unique())
    old, _ = adapter.training_for_day(samples, first)
    new, recent = adapter.training_for_day(samples, second)
    assert old.target_nav_date.max() < first
    assert new.target_nav_date.max() < second
    assert not old.target_nav_date.eq(first).any()
    assert new.target_nav_date.eq(first).any()
    assert recent.target_nav_date.nunique() == 252


def test_failure_preserves_completed_day_and_does_not_overwrite(
    adapter, inputs, tmp_path, monkeypatch
):
    _, data = inputs
    path = tmp_path / "progress.jsonl"
    fit = Pipeline.fit
    calls = 0

    def interrupted(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("second day interrupted")
        return fit(self, *args, **kwargs)

    monkeypatch.setattr(Pipeline, "fit", interrupted)
    with pytest.raises(RuntimeError, match="second day"):
        adapter.evaluate(data, progress_path=path)
    original = path.read_bytes()
    records = [json.loads(line) for line in original.splitlines()]
    assert len(records) == 1 and len(records[0]["predictions"]) == 2
    assert records[0]["window"]["base_nav_date"] == str(data[1].base_nav_date.min().date())
    with pytest.raises(FileExistsError):
        adapter.evaluate(data, progress_path=path)
    assert path.read_bytes() == original and calls == 3
