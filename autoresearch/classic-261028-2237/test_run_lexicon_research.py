"""用临时目录验证词典实验入口的独占运行、冻结绑定与失败保留。

复用同一 runner 测试新目录与显式树候选的传递，防止结果写回旧目录；不训练或
读取真实样本。mock 只替代计算，文件锁和输出路径使用真实临时文件。
"""

import json
from pathlib import Path

import pytest
import run_lexicon_research as driver


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "DATA", tmp_path)
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    (tmp_path / "run-freeze.json").write_text("{}")
    monkeypatch.setattr(driver, "load_samples", lambda **kw: (object(), {"method_id": "synthetic"}))
    return tmp_path


@pytest.mark.parametrize("name", ["fit-started.json", "fit-result.json", "fit-failure.json"])
def test_existing_run_blocks_fit(sandbox, monkeypatch, name):
    (sandbox / name).write_text("original")
    monkeypatch.setattr(
        driver.shared.prototype,
        "evaluate_development",
        lambda *a, **k: pytest.fail("unexpected fit"),
    )
    with pytest.raises(ValueError, match="拒绝重跑"):
        driver.main()
    assert (sandbox / name).read_text() == "original"


def test_partial_cases_saved_on_failed_candidate(sandbox, monkeypatch):
    monkeypatch.setattr(
        driver.shared.prototype,
        "evaluate_development",
        lambda *a, **k: {
            "status": "partial",
            "oof_predictions": [{"p_up": 0.3}],
            "error": "synthetic",
        },
    )
    with pytest.raises(ValueError, match="失败"):
        driver.main()
    result = json.loads((sandbox / "fit-failure.json").read_text())
    assert result["candidates"][0]["oof_predictions"] == [{"p_up": 0.3}]
    assert not (sandbox / "fit-result.json").exists()


def test_changed_input_rejected_before_sample_read(tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "DATA", tmp_path)
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    (tmp_path / "raw").write_text("changed")
    (tmp_path / "run-freeze.json").write_text(json.dumps({"files": {"raw": "0" * 64}}))
    with pytest.raises(ValueError, match="冻结文件改变"):
        driver.load_samples()


def test_new_directory_and_estimator_do_not_touch_default(sandbox, monkeypatch):
    new = sandbox / "tree"
    new.mkdir()
    (new / "run-freeze.json").write_text("{}")

    def load(*, data_dir):
        assert data_dir == new
        return object(), {"method_id": "tree-method", "estimator": "hist_gradient_boosting"}

    def evaluate(*args, **kwargs):
        assert kwargs["estimator"] == "hist_gradient_boosting"
        return {"status": "partial", "oof_predictions": [], "error": "synthetic failure"}

    monkeypatch.setattr(driver, "load_samples", load)
    monkeypatch.setattr(driver.shared.prototype, "evaluate_development", evaluate)
    monkeypatch.chdir(sandbox)
    with pytest.raises(ValueError, match="失败"):
        driver.main(data_dir=Path("tree"))
    result = json.loads((new / "fit-failure.json").read_text())
    assert result["estimator"] == "hist_gradient_boosting"
    assert result["method_id"] == "tree-method"
    assert not (sandbox / "fit-started.json").exists()
    assert not (sandbox / "fit-failure.json").exists()


@pytest.mark.parametrize("change", ["estimator", "parameters", "missing_binding"])
def test_invalid_estimator_or_binding_blocks_before_sample_read(tmp_path, monkeypatch, change):
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    monkeypatch.setattr(driver, "OLD", tmp_path / "old")
    preflight = {
        "estimator": "hist_gradient_boosting",
        "classifier": driver.shared.experiment.TREE_PARAMETERS.copy(),
        "features_path": "features.json",
    }
    if change == "estimator":
        preflight["estimator"] = "logistic"
    elif change == "parameters":
        preflight["classifier"]["early_stopping"] = True
    (tmp_path / "evaluation-preflight.json").write_text(json.dumps(preflight))
    (tmp_path / "run-freeze.json").write_text(
        json.dumps({"files": {}, "estimator": "hist_gradient_boosting"})
    )
    with pytest.raises(ValueError, match="估计器|树参数|冻结绑定"):
        driver.load_samples(data_dir=tmp_path)
