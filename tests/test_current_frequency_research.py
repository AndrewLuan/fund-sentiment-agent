"""用合成净值核验当前队列频率研究的日期隔离、面板与概率计算。

测试通过文件路径加载研究适配器 evaluate，使用短窗口及固定运行截止，检查
合并和逐基金手算、单一类别、标签清洗与评价上界。全部输入在内存生成，
不读取真实行情、不运行训练器、不登记账本或操作网络与账户。
"""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

PATH = (
    Path(__file__).resolve().parents[1]
    / "autoresearch/classic-261028-2237/run_current_frequency_research.py"
)
spec = importlib.util.spec_from_file_location("current_frequency_research", PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture_data():
    days = pd.date_range("2020-01-01", periods=15)
    rows = []
    for code, factor in [("000001", 1.02), ("000002", 0.98)]:
        for i, day in enumerate(days):
            rows.append(
                {
                    "fund_code": code,
                    "nav_date": day,
                    "unit_nav": factor**i,
                    "observed_at": "2021-01-01T00:00:00Z",
                    "source": "synthetic",
                }
            )
    protocol = {
        "source": {"fund_codes": ["000001", "000002"]},
        "evaluation": {
            "mode": "development_only",
            "time_mode": "archive_assumption",
            "auto_adoption": False,
            "run_cutoff": "2022-01-01T00:00:00Z",
            "evaluation_start": "2020-01-11",
            "evaluation_end": "2020-01-13",
            "expected_cases": 6,
            "expected_dates": 3,
        },
        "candidate": {"lookback_dates": 3},
        "bootstrap": {"block_size": 20, "reps": 2000, "seed": 0, "confidence_level": 0.95},
    }
    return pd.DataFrame(rows), protocol


def test_hand_calculation_and_strict_label_purge():
    history, protocol = fixture_data()
    result = module.evaluate(history, protocol)
    assert result["paired_comparison"]["status"] == "insufficient_target_dates"
    for row in result["paired_cases"]:
        assert row["pooled_p_up"] == 0.5
        assert row["fund_p_up"] == (1 if row["fund_code"] == "000001" else 0)
    for window in result["windows"]:
        assert len(window["training_target_dates"]) == 3
        assert max(window["training_target_dates"]) < window["base_nav_date"]


def test_later_values_and_end_cannot_change_earlier_probabilities():
    history, protocol = fixture_data()
    first = module.evaluate(history, protocol)
    changed = history.copy()
    changed.loc[changed.nav_date.gt("2020-01-10"), "unit_nav"] *= 4
    second = module.evaluate(changed, protocol)
    assert [x["fund_p_up"] for x in first["paired_cases"][:2]] == [
        x["fund_p_up"] for x in second["paired_cases"][:2]
    ]
    later = history.copy()
    later.loc[later.nav_date.gt("2020-01-13"), "unit_nav"] *= 99
    assert module.evaluate(later, protocol)["paired_cases"] == first["paired_cases"]


def test_missing_date_panel_and_wrong_fund_fail():
    history, protocol = fixture_data()
    with pytest.raises(ValueError, match="覆盖不完整|面板"):
        module.evaluate(
            history.loc[~((history.fund_code == "000001") & (history.nav_date == "2020-01-09"))],
            protocol,
        )
    with pytest.raises(ValueError, match="基金集合"):
        module.evaluate(history.loc[history.fund_code == "000001"], protocol)


def test_different_start_dates_allowed_with_complete_recent_window():
    history, protocol = fixture_data()
    longer = pd.DataFrame(
        [
            {
                "fund_code": "000001",
                "nav_date": day,
                "unit_nav": 0.9,
                "observed_at": "2021-01-01T00:00:00Z",
                "source": "synthetic",
            }
            for day in pd.date_range("2019-12-25", periods=7)
        ]
    )
    result = module.evaluate(pd.concat([longer, history], ignore_index=True), protocol)
    assert len(result["paired_cases"]) == 6
    assert set(result["metrics"]) == {"pooled_frequency", "fund_frequency", "constant_half"}


def test_observation_after_run_cutoff_rejected():
    history, protocol = fixture_data()
    history.loc[0, "observed_at"] = "2023-01-01T00:00:00Z"
    with pytest.raises(ValueError, match="获取时间|observed_at"):
        module.evaluate(history, protocol)


def test_incomplete_evaluation_target_and_non_date_rejected():
    history, protocol = fixture_data()
    missing = history.loc[~((history.fund_code == "000001") & (history.nav_date == "2020-01-11"))]
    with pytest.raises(ValueError):
        module.evaluate(missing, protocol)
    protocol["evaluation"]["evaluation_end"] = "2020-01-13T12:00:00"
    with pytest.raises(ValueError):
        module.evaluate(history, protocol)


def test_load_checks_freeze_and_retains_cutoff(tmp_path, monkeypatch):
    import hashlib
    import json

    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "REQUIRED", {"source.py"})
    (tmp_path / "source.py").write_text("source")
    (tmp_path / "nav.csv").write_text(
        "fund_code,nav_date,unit_nav,observed_at,source\n000001,2020-01-01,1,2021-01-01T00:00:00Z,x\n"
    )

    def digest(path):
        return hashlib.sha256((tmp_path / path).read_bytes()).hexdigest()

    (tmp_path / "prep.json").write_text(
        json.dumps(
            {
                "source_snapshot": "nav.csv",
                "source_sha256_before": digest("nav.csv"),
                "source_sha256_after": digest("nav.csv"),
                "evaluation_target_range": ["2020-01-01", "2020-01-01"],
                "eligible_target_dates_count": 1,
                "eligible_cases": 1,
                "all_evaluation_dates": ["2020-01-01"],
            }
        )
    )
    cutoff = "2022-01-01T00:00:00Z"
    protocol_path = tmp_path / "protocol.toml"
    protocol_path.write_text(
        f'''[source]\nnav="nav.csv"\nsha256="{digest("nav.csv")}"\npreparation="prep.json"\npreparation_sha256="{digest("prep.json")}"\nfund_codes=["000001"]\n[candidate]\nlookback_dates=252\nnames=["pooled_frequency","fund_frequency","constant_half"]\nwindow_search=false\nprobability_blending=false\n[evaluation]\nmode="development_only"\ntime_mode="archive_assumption"\nauto_adoption=false\nindependent_validation=false\nprimary_metric="brier_score"\nweighting="equal_target_dates"\nmax_seconds=120\nrun_cutoff="{cutoff}"\nexpected_cases=1\nexpected_dates=1\nevaluation_start="2020-01-01"\nevaluation_end="2020-01-01"\nreserved_from="2020-01-02"\n[bootstrap]\nblock_size=20\nreps=2000\nseed=0\nconfidence_level=0.95\n'''
    )
    data = tmp_path / "run"
    data.mkdir()
    files = {name: digest(name) for name in ["source.py", "nav.csv", "prep.json", "protocol.toml"]}

    def freeze(mapping):
        (data / "run-freeze.json").write_text(
            json.dumps({"method_id": "fixture", "files": mapping})
        )

    freeze(files)
    (_, loaded, expected), _ = module.load(data, protocol_path)
    assert expected == ["2020-01-01"]
    assert loaded["evaluation"]["run_cutoff"] == cutoff
    for missing_name in ["source.py", "protocol.toml"]:
        freeze({k: v for k, v in files.items() if k != missing_name})
        with pytest.raises(ValueError, match="不完整"):
            module.load(data, protocol_path)
    freeze(files)
    (tmp_path / "nav.csv").write_text("changed")
    with pytest.raises(ValueError, match="哈希"):
        module.load(data, protocol_path)
    (tmp_path / "nav.csv").write_text(
        "fund_code,nav_date,unit_nav,observed_at,source\n000001,2020-01-01,1,2021-01-01T00:00:00Z,x\n"
    )
    (tmp_path / "source.py").write_text("changed")
    with pytest.raises(ValueError, match="哈希"):
        module.load(data, protocol_path)


def test_case_count_preflight_precedes_frequency(monkeypatch):
    history, protocol = fixture_data()
    protocol["evaluation"]["expected_cases"] += 1
    monkeypatch.setattr(
        module.frequency, "predict_frequency", lambda *a, **k: pytest.fail("should not run")
    )
    with pytest.raises(ValueError, match="评价案例或日期数"):
        module.evaluate(history, protocol)


def test_same_count_different_target_dates_rejected_before_frequency(monkeypatch):
    history, protocol = fixture_data()
    monkeypatch.setattr(
        module.frequency, "predict_frequency", lambda *a, **k: pytest.fail("should not run")
    )
    with pytest.raises(ValueError, match="准备清单"):
        module.evaluate(history, protocol, ["2020-01-10", "2020-01-11", "2020-01-13"])
