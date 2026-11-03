"""离线验证近期频率入口的截止、共同窗口、标签与只读CLI交接。

history 构造两基金的合成净值及获取时间；测试明确预期计数，检查零收益不涨、
最新基础日标签排除、基金缺失/异步日期不静默缩样本、时间和参数拒绝。
CLI 在临时目录运行，确认输入哈希、前导零、概率以及不创建账本或模型。
只测试 fund_research.frequency/cli；不访问市场、真实研究账本或外部模型。
"""

import json
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from fund_research.cli import app
from fund_research.frequency import predict_frequency

CONFIG = Path(__file__).resolve().parents[1] / "config/project.toml"
CUTOFF = pd.Timestamp("2025-02-01T00:00:00Z")


@pytest.fixture
def history():
    dates = pd.bdate_range("2025-01-02", periods=12)
    # 最近3个合格目标日是下标8、9、10；两基金分别涨1次和2次。
    values = {
        "000001": [1, 2, 1, 2, 1, 2, 1, 2, 3, 3, 2, 100],
        "000002": [1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 3, 100],
    }
    return pd.DataFrame(
        [
            {
                "fund_code": fund,
                "nav_date": day,
                "unit_nav": float(nav),
                "observed_at": "2025-01-20T12:00:00Z",
                "source": "synthetic-test",
            }
            for fund, navs in values.items()
            for day, nav in zip(dates, navs, strict=True)
        ]
    )


def test_exact_recent_window_zero_is_not_up_and_latest_label_excluded(history):
    original = history.copy(deep=True)
    result = predict_frequency(history, lookback_dates=3, information_cutoff=CUTOFF)
    dates = sorted(history.nav_date.unique())
    assert result["training_target_dates"] == [str(pd.Timestamp(d).date()) for d in dates[8:11]]
    assert result["training_up_labels"] == 3
    assert result["training_range"]["n_rows"] == 6
    assert [x["p_up"] for x in result["predictions"]] == [0.5, 0.5]
    assert result["protocol"]["cohort_fund_codes"] == ["000001", "000002"]
    assert result["formal_prediction_recorded"] is False
    assert result["target_date_status"] == "not_assigned"
    pd.testing.assert_frame_equal(history, original)
    changed = history.copy()
    changed.loc[changed.nav_date.eq(changed.nav_date.max()), "unit_nav"] = 0.1
    again = predict_frequency(changed, lookback_dates=3, information_cutoff=CUTOFF)
    assert again["predictions"] == result["predictions"]
    assert again["training_samples_sha256"] == result["training_samples_sha256"]


@pytest.mark.parametrize("up", [False, True])
def test_single_class_window_has_defined_empirical_probability(history, up):
    history["unit_nav"] = history.groupby("fund_code").cumcount() + 1 if up else 1.0
    result = predict_frequency(history, lookback_dates=3, information_cutoff=CUTOFF)
    assert [p["p_up"] for p in result["predictions"]] == [float(up)] * 2


@pytest.mark.parametrize("lookback", [0, -1, True, 1.5, 252])
def test_invalid_or_insufficient_window_is_not_shortened(history, lookback):
    with pytest.raises(ValueError):
        predict_frequency(history, lookback_dates=lookback, information_cutoff=CUTOFF)


@pytest.mark.parametrize("removed_offset", [0, 2, 4])
def test_cohort_calendar_gaps_are_not_silently_ignored(history, removed_offset):
    # 0:最新日错位；2:窗口内少基金；4:首个目标日的收益起点不同。
    dates = sorted(history.nav_date.unique())
    drop = history.fund_code.eq("000001") & history.nav_date.eq(dates[-1 - removed_offset])
    with pytest.raises(ValueError, match="最新净值日期|覆盖不完整|收益起点不一致"):
        predict_frequency(history.loc[~drop], lookback_dates=3, information_cutoff=CUTOFF)


@pytest.mark.parametrize("cutoff", ["2025-02-01", "2099-01-01T00:00:00Z", "2025-01-20T11:00:00Z"])
def test_cutoff_rejects_naive_future_or_late_observations(history, cutoff):
    with pytest.raises(ValueError):
        predict_frequency(history, lookback_dates=3, information_cutoff=pd.Timestamp(cutoff))


def test_required_observation_contract_and_empty_history(history):
    with pytest.raises(ValueError, match="行情缺少列"):
        predict_frequency(history.drop(columns="observed_at"), lookback_dates=3)
    with pytest.raises(ValueError, match="非空"):
        predict_frequency(history.iloc[:0], lookback_dates=3)


def test_cli_preserves_hash_and_does_not_create_ledger_or_model(history, tmp_path):
    nav = tmp_path / "nav.csv"
    history.to_csv(nav, index=False)
    payload = nav.read_bytes()
    data = tmp_path / "ledger"
    args = [
        "--config",
        str(CONFIG),
        "--data-dir",
        str(data),
        "frequency-predict",
        str(nav),
        "--lookback-dates",
        "3",
        "--information-cutoff",
        CUTOFF.isoformat(),
    ]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["data_snapshot_sha256"] == sha256(payload).hexdigest()
    assert report["predictions"][0]["fund_code"] == "000001"
    assert report["predictions"][0]["p_up"] == 0.5
    assert not data.exists()
    assert list(tmp_path.iterdir()) == [nav]
    assert nav.read_bytes() == payload
