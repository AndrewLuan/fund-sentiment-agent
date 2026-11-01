"""分类研究入口的同步边界测试：用临时目录验证防重跑、坏冻结和失败候选留存。

不读取真实标题或价格，不改变分类器参数；计算入口仅在失败留存测试中替换。
"""

import json

import pytest
import run_attitude_research as driver


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    monkeypatch.setattr(driver, "DATA", tmp_path)
    return tmp_path


@pytest.mark.parametrize("name", ["fit-started.json", "fit-result.json", "fit-failure.json"])
def test_existing_attempt_never_refits(sandbox, monkeypatch, name):
    (sandbox / name).write_text("original")
    monkeypatch.setattr(driver, "load_samples", lambda: pytest.fail("must not load"))
    with pytest.raises(ValueError, match="拒绝重跑"):
        driver.main()
    assert (sandbox / name).read_text() == "original"


def test_changed_source_rejected_before_read(sandbox):
    (sandbox / "raw").write_text("changed")
    (sandbox / "run-freeze.json").write_text(json.dumps({"files": {"raw": "0" * 64}}))
    with pytest.raises(ValueError, match="SHA256"):
        driver.load_samples()


def test_candidate_failure_retains_prior_oof(sandbox, monkeypatch):
    monkeypatch.setattr(driver, "load_samples", lambda: (object(), {"method_id": "synthetic"}))
    output = {"status": "failed", "candidates": [{"oof_predictions": [{"row_id": 0}]}]}
    monkeypatch.setattr(driver.attitude, "evaluate_development", lambda samples: output)
    with pytest.raises(ValueError, match="未全部完成"):
        driver.main()
    saved = json.loads((sandbox / "fit-failure.json").read_text())
    assert saved["candidates"] == output["candidates"]
    assert saved["method_id"] == "synthetic"
    assert not (sandbox / "fit-result.json").exists()
