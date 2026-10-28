"""验证推理到正式预测的 CLI 交接保留实际输入，而不混入其他基金的来源。

使用 Typer、pytest 和推理替身隔离模型计算；在计算期间替换原文件，检查输出哈希
仍对应已经读取的净值字节。来源按基金/日期匹配，未使用的舆情不进入预测依赖。
全部材料只在临时目录生成；不访问网络、不登记预测、不调用 LLM。
"""

import json
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from fund_research import cli, experiment


@pytest.mark.parametrize("sentiment_status", ["used", "not_required_ignored"])
def test_inference_handoff_uses_exact_nav_bytes_and_only_used_fund_sources(
    tmp_path, monkeypatch, sentiment_status
):
    nav = tmp_path / "nav.csv"
    payload = b"fund_code,nav_date,unit_nav\n000001,2020-01-02,1.25\n"
    nav.write_bytes(payload)
    provenance = {
        "kind": "ledger_snapshots",
        "snapshots": [
            {
                "snapshot_id": "first-snapshot",
                "manifest": {
                    "fund_code": "000001",
                    "base_nav_date": "2020-01-02",
                    "evidence_ids": ["first-evidence"],
                },
            },
            {
                "snapshot_id": "another-fund",
                "manifest": {
                    "fund_code": "000002",
                    "base_nav_date": "2020-01-02",
                    "evidence_ids": ["other-fund-evidence"],
                },
            },
            {
                "snapshot_id": "another-date",
                "manifest": {
                    "fund_code": "000001",
                    "base_nav_date": "2020-01-03",
                    "evidence_ids": ["later-evidence"],
                },
            },
        ],
    }
    monkeypatch.setattr(cli, "resolve_sentiment", lambda *args: (pd.DataFrame(), provenance))

    def calculate(model, history, **kwargs):
        assert history.fund_code.tolist() == ["000001"]
        assert history.unit_nav.tolist() == [1.25]
        assert kwargs["sentiment_provenance"] == provenance
        nav.write_text("file changed during calculation\n")
        return {
            "sentiment_status": sentiment_status,
            "predictions": [{"fund_code": "000001", "base_nav_date": "2020-01-02", "p_up": 0.4}],
            "formal_prediction_recorded": False,
        }

    monkeypatch.setattr(experiment, "predict_model", calculate)
    config = Path(__file__).resolve().parents[1] / "config" / "project.toml"
    response = CliRunner().invoke(
        cli.app,
        [
            "--config",
            str(config),
            "--data-dir",
            str(tmp_path / "ledger"),
            "model-predict",
            "candidate.joblib",
            str(nav),
        ],
    )
    assert response.exit_code == 0, response.output
    result = json.loads(response.stdout)
    assert result["data_snapshot_sha256"] == sha256(payload).hexdigest()
    assert result["data_snapshot_sha256"] != sha256(nav.read_bytes()).hexdigest()
    prediction = result["predictions"][0]
    assert prediction["sentiment_snapshot_ids"] == (
        ["first-snapshot"] if sentiment_status == "used" else []
    )
    assert prediction["evidence_ids"] == (["first-evidence"] if sentiment_status == "used" else [])
    assert result["formal_prediction_recorded"] is False
    assert not (tmp_path / "ledger" / "predictions.jsonl").exists()
