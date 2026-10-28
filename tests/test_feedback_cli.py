"""离线验证实验到开发案例复盘的 CLI 交接。

用合成净值产生开发折预测，核对原始特征选项、结果字节哈希和摘要输出。
CliRunner 将所有账本写入临时目录；复盘只读既有 JSON，不新增实验、模型或网络请求。
"""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from fund_research.cli import app

CONFIG = Path(__file__).resolve().parents[1] / "config/project.toml"


def test_experiment_to_case_report_preserves_source_and_does_not_fit_again(tmp_path, monkeypatch):
    dates = pd.bdate_range("2020-01-01", periods=100)
    nav = tmp_path / "nav.csv"
    pd.DataFrame(
        {
            "fund_code": "000001",
            "nav_date": dates,
            "unit_nav": np.cumprod(1 + 0.01 * np.sin(np.arange(len(dates)))),
        }
    ).to_csv(nav, index=False)
    runner = CliRunner()
    arguments = ["--config", str(CONFIG), "--data-dir", str(tmp_path / "ledger")]
    generated = runner.invoke(
        app,
        [
            *arguments,
            "experiment",
            str(nav),
            "--hypothesis",
            "检查离线案例交接",
            "--min-train-dates",
            "5",
            "--evaluation-mode",
            "development_only",
            "--include-oof-features",
        ],
    )
    assert generated.exit_code == 0, generated.output
    saved = json.loads(generated.stdout)
    assert saved["result"]["development_feedback"]["features_included"] is True
    assert saved["result"]["candidates"][0]["oof_predictions"][0]["features"]
    assert "test_predictions" not in saved["result"]
    source = tmp_path / "result.json"
    payload = generated.stdout.encode("utf-8")
    source.write_bytes(payload)
    ledger = tmp_path / "ledger" / "experiments.jsonl"
    original_ledger = ledger.read_bytes()

    def forbid_fit(*args, **kwargs):
        raise AssertionError("case-report must not fit or predict")

    monkeypatch.setattr("sklearn.pipeline.Pipeline.fit", forbid_fit)
    monkeypatch.setattr("sklearn.pipeline.Pipeline.predict_proba", forbid_fit)
    complete = runner.invoke(app, [*arguments, "case-report", str(source)])
    assert complete.exit_code == 0, complete.output
    report = json.loads(complete.stdout)
    assert report["source_sha256"] == sha256(payload).hexdigest()
    assert report["source_ledger_record_id"] == saved["experiment_id"]
    assert report["cases_included"] is True
    assert report["candidates"][0]["cases"]
    compact = runner.invoke(app, [*arguments, "case-report", str(source), "--summary-only"])
    assert compact.exit_code == 0, compact.output
    summary = json.loads(compact.stdout)
    assert summary["cases_included"] is False
    assert all("cases" not in item for item in summary["candidates"])
    expected = {**report, "cases_included": False}
    for candidate in expected["candidates"]:
        candidate.pop("cases")
    assert summary == expected
    assert source.read_bytes() == payload
    assert ledger.read_bytes() == original_ledger


@pytest.mark.parametrize("record", [[], {"result": []}, {"status": "completed"}])
def test_case_report_rejects_invalid_or_legacy_results(tmp_path, record):
    source = tmp_path / "invalid.json"
    source.write_text(json.dumps(record), encoding="utf-8")
    result = CliRunner().invoke(app, ["--config", str(CONFIG), "case-report", str(source)])
    assert result.exit_code != 0
    assert "Error" in result.output
