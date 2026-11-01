"""论坛研究入口的同步合成测试：验证共同日期、缺失舆情和失败结果留存。

small 构造临时净值与日频文本；不读取真实归档或训练。测试已有边界拒绝重复
运行、冻结输入校验先于模型、晚到文本拒绝，以及异常后保存已有折的案例。
"""

import json
from hashlib import sha256

import pandas as pd
import pytest
import run_forum_text_research as driver


@pytest.fixture
def small(tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    nav = pd.DataFrame(
        [
            {"fund_code": code, "nav_date": day, "unit_nav": 1 + i / 100}
            for code in ("000001", "000002")
            for i, day in enumerate(pd.date_range("2020-01-01", periods=20))
        ]
    )
    nav.to_csv(tmp_path / "nav.csv", index=False)
    daily = [
        {
            "base_nav_date": day,
            "assumed_available_at": day + "T12:00:00+08:00",
            "daily_text": "示例文本",
            "source_row_present": True,
        }
        for day in ("2020-01-08", "2020-01-10", "2020-01-19")
    ]
    (tmp_path / "daily.jsonl").write_text("\n".join(json.dumps(x) for x in daily))
    protocol = {
        "cohort": {
            "nav": "nav.csv",
            "nav_sha256": sha256((tmp_path / "nav.csv").read_bytes()).hexdigest(),
            "reserved_from": "2026-01-01",
            "last_target_date": "2020-01-18",
            "first_base_date": "2020-01-01",
            "last_base_date": "2020-01-17",
            "fund_codes": ["000001", "000002"],
        }
    }
    return tmp_path, protocol


def test_only_common_text_dates_and_no_targets_past_boundary(small):
    data, protocol = small
    samples = driver.build_samples(data, protocol)
    assert len(samples) == 4
    assert (
        samples.base_nav_date.dt.strftime("%Y-%m-%d").tolist()
        == ["2020-01-08"] * 2 + ["2020-01-10"] * 2
    )
    assert samples.target_nav_date.max() == pd.Timestamp("2020-01-11")


def test_late_text_rejected(small):
    data, protocol = small
    path = data / "daily.jsonl"
    path.write_text(path.read_text().replace("T12:00:00", "T23:59:00"))
    with pytest.raises(ValueError, match="晚于截止"):
        driver.build_samples(data, protocol)


def test_changed_nav_rejected_before_features(small):
    data, protocol = small
    with (data / "nav.csv").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="净值身份改变"):
        driver.build_samples(data, protocol)


def test_prior_run_prevents_training(tmp_path, monkeypatch):
    (tmp_path / "started.json").write_text("old")
    monkeypatch.setattr(driver, "load_contract", lambda *a: pytest.fail("unexpected read"))
    with pytest.raises(ValueError, match="已有运行"):
        driver.main(tmp_path)


def test_exception_preserves_partial_cases(tmp_path, monkeypatch):
    (tmp_path / "run-freeze.json").write_text("{}")
    monkeypatch.setattr(driver, "load_contract", lambda *a, **k: (object(), {}))

    def fail(*args, result_state, **kwargs):
        result_state.update(status="failed", candidates=[{"oof_predictions": [{"p_up": 0.4}]}])
        raise RuntimeError("synthetic interruption")

    monkeypatch.setattr(driver.shared, "evaluate", fail)
    with pytest.raises(RuntimeError, match="synthetic"):
        driver.main(tmp_path)
    saved = json.loads((tmp_path / "failure.json").read_text())
    assert saved["partial_result"]["candidates"][0]["oof_predictions"] == [{"p_up": 0.4}]
    assert not (tmp_path / "result.json").exists()
