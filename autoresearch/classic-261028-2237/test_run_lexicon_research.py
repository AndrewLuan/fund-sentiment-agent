"""用临时目录验证词典实验入口的独占运行与失败保留，不训练真实样本。"""

import json

import pytest
import run_lexicon_research as driver


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "DATA", tmp_path)
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    (tmp_path / "run-freeze.json").write_text("{}")
    monkeypatch.setattr(driver, "load_samples", lambda: (object(), {"method_id": "synthetic"}))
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
