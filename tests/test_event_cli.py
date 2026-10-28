"""验证业务公告档案通过 CLI 进入开发研究，并将成功和拒绝结果保存到隔离账本。

使用固定合成净值、Typer CliRunner 和现有 sklearn 入口；检查参数交接、来源保留、
OOF 缺值输出与档案产物的推理边界。只写 tmp_path，不请求网络或使用真实基金数据。
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from fund_research.cli import app


@pytest.mark.parametrize("mode", ["valid", "full", "wrong_candidate"])
def test_event_archive_cli_persists_source_and_development_boundary(tmp_path, mode):
    dates = pd.bdate_range("2020-01-01", periods=100)
    values = np.cumprod(1 + 0.01 * np.sin(np.arange(100)))
    values[45:] *= 0.7
    nav = tmp_path / "nav.csv"
    pd.DataFrame({"fund_code": "000001", "nav_date": dates, "unit_nav": values}).to_csv(
        nav, index=False
    )
    archive = {
        "kind": "historical_event_announcements",
        "availability_assumption": {
            "lag_calendar_days": 0,
            "available_hour": 23,
            "cutoff_hour": 23,
            "timezone": "Asia/Shanghai",
        },
        "events": [
            {
                "fund_code": "000001",
                "event_date": dates[45].date().isoformat(),
                "source_date": dates[45].date().isoformat(),
                "source_url": "https://example.com/synthetic-event",
                "source_role": "business_announcement",
                "retrieved_at": "2024-01-01T00:00:00+00:00",
                "response_sha256": "a" * 64,
            }
        ],
    }
    archive_path = tmp_path / "events.json"
    archive_path.write_text(json.dumps(archive), encoding="utf-8")
    model = tmp_path / "candidate.joblib"
    config = Path(__file__).resolve().parents[1] / "config" / "project.toml"
    runner = CliRunner()
    common = ["--config", str(config), "--data-dir", str(tmp_path / "ledger")]
    response = runner.invoke(
        app,
        common
        + [
            "experiment",
            str(nav),
            "--hypothesis",
            "synthetic event masking boundary",
            "--candidate-set",
            "default" if mode == "wrong_candidate" else "event_mask",
            "--evaluation-mode",
            "full" if mode == "full" else "development_only",
            "--event-archive",
            str(archive_path),
            "--min-train-dates",
            "5",
            "--n-splits",
            "2",
            "--include-oof-features",
            "--model-output",
            str(model),
        ],
    )
    result = json.loads(response.stdout)["result"]
    assert result["event_archive"] == archive
    records = runner.invoke(app, common + ["records", "experiments"])
    assert records.exit_code == 0, records.output
    assert json.loads(records.stdout)[0]["result"] == result
    if mode != "valid":
        assert response.exit_code == 1
        assert result["status"] == "failed"
        assert not model.exists()
        return
    assert response.exit_code == 0, response.output
    assert result["usage_restriction"] == "archival_research_only"
    assert result["point_in_time_status"] == "historical_archive_assumption"
    assert result["event_feature_metadata"]["mask_counts"] == {
        "masked_return_1": 1,
        "masked_return_3": 3,
        "masked_return_5": 5,
        "masked_volatility_5": 5,
    }
    assert result.get("test_predictions") is None
    masked = next(c for c in result["candidates"] if c["name"] == "masked_price")
    assert any(row["features"]["masked_return_1"] is None for row in masked["oof_predictions"])
    inference = runner.invoke(app, common + ["model-predict", str(model), str(nav)])
    assert inference.exit_code != 0
    assert "archival_research_only" in inference.output or "档案" in inference.output
