"""用临时文件验证持仓标题入口的运行边界，不读取实际档案或重新训练。

检查已有记录拒绝重跑、输入哈希异常阻止评估、评估失败与异常保留部分案例，
以及完成结果的独占落盘。模型算法和切分由既有测试覆盖，本文件只验证薄入口。
"""

import json

import pytest
import run_holdings_text_research as driver


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "DATA", tmp_path)
    monkeypatch.setattr(driver, "PROJECT", tmp_path)
    (tmp_path / "run-freeze.json").write_text("{}")
    monkeypatch.setattr(driver, "load_contract", lambda: (object(), {}))
    return tmp_path


@pytest.mark.parametrize("name", ["started.json", "result.json", "failure.json"])
def test_existing_record_prevents_any_evaluation(sandbox, monkeypatch, name):
    (sandbox / name).write_text("old")
    monkeypatch.setattr(driver.generic, "evaluate", lambda *a, **k: pytest.fail("unexpected fit"))
    with pytest.raises(ValueError, match="拒绝重跑"):
        driver.main()
    assert (sandbox / name).read_text() == "old"


@pytest.mark.parametrize("raises", [False, True])
def test_failure_preserves_partial_feedback(sandbox, monkeypatch, raises):
    def evaluate(*args, result_state, **kwargs):
        result_state.update(
            status="failed",
            error="synthetic failure",
            candidates=[{"oof_predictions": [{"p_up": 0.4}]}],
        )
        if raises:
            raise RuntimeError("synthetic interruption")

    monkeypatch.setattr(driver.generic, "evaluate", evaluate)
    with pytest.raises((ValueError, RuntimeError)):
        driver.main()
    saved = json.loads((sandbox / "failure.json").read_text())
    assert saved["partial_result"]["candidates"][0]["oof_predictions"] == [{"p_up": 0.4}]
    assert (sandbox / "started.json").exists()
    assert not (sandbox / "result.json").exists()


def test_completed_result_saved_once(sandbox, monkeypatch):
    def evaluate(*args, result_state, **kwargs):
        result_state.update(status="completed", candidates=[], comparison={})

    monkeypatch.setattr(driver.generic, "evaluate", evaluate)
    result = driver.main()
    assert json.loads((sandbox / "result.json").read_text()) == result
    assert not (sandbox / "failure.json").exists()
    with pytest.raises(ValueError, match="拒绝重跑"):
        driver.main()


def test_changed_frozen_input_rejected_before_sample_read(tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "DATA", tmp_path)
    monkeypatch.setattr(driver, "PROJECT", tmp_path)
    (tmp_path / "input.txt").write_text("modified")
    (tmp_path / "run-freeze.json").write_text(
        json.dumps({"frozen_sha256": {"input.txt": "0" * 64}})
    )
    with pytest.raises(ValueError, match="冻结输入改变"):
        driver.load_contract()
    assert not (tmp_path / "started.json").exists()
