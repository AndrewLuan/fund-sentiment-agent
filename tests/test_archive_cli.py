"""以合成 Excel/净值验证档案因子的准备、研究和推理限制能在 CLI 间完整交接。

复用 pandas 生成临时文件、Typer runner 调用真实适配及 sklearn 实验入口；
检查实际下载时间不会被改成历史观察时间，数据哈希可复核，研究模型不能正式推理。
准备后的净值/因子改写、错配清单或缺少导出哈希必须在拟合前拒绝。
全部数据来自固定公式，不联网、不使用真实基金记录、不启用日程或 LLM。
显式的来源时间质疑须在 prepare-epu 导出前阻断，已有字节哈希不能覆盖这一判断。
"""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from fund_research.cli import app


def test_epu_temporal_issue_does_not_export(tmp_path):
    source = tmp_path / "index.xlsx"
    pd.DataFrame({"Date": ["2020.01.01"], "CNEPU_Daily": [100]}).to_excel(
        source, index=False, sheet_name="CNEPU_Daily"
    )
    manifest = tmp_path / "source.json"
    manifest.write_text(
        json.dumps(
            {
                "sha256": sha256(source.read_bytes()).hexdigest(),
                "bytes": source.stat().st_size,
                "retrieved_at": "2024-01-01T00:00:00Z",
                "temporal_integrity": {
                    "status": "challenged",
                    "reason": "synthetic time conflict",
                    "evidence_refs": ["local/issue.json"],
                },
            }
        )
    )
    nav = tmp_path / "nav.csv"
    pd.DataFrame({"fund_code": ["000001"], "nav_date": ["2020-01-02"], "unit_nav": [1]}).to_csv(
        nav, index=False
    )
    destination = tmp_path / "prepared"
    config = Path(__file__).resolve().parents[1] / "config/project.toml"
    result = CliRunner().invoke(
        app,
        [
            "--config",
            str(config),
            "--data-dir",
            str(tmp_path / "ledger"),
            "prepare-epu",
            str(source),
            str(nav),
            "--source-manifest",
            str(manifest),
            "--start-date",
            "2020-01-02",
            "--end-date",
            "2020-01-02",
            "--destination",
            str(destination),
        ],
    )
    assert result.exit_code != 0
    assert "temporal_integrity" in result.output
    assert not destination.exists()


@pytest.mark.parametrize("change", [None, "nav", "features", "wrong_manifest", "missing_hashes"])
def test_archive_prepare_experiment_and_inference_boundary(tmp_path, change):
    source_dates = pd.date_range("2019-12-31", periods=100)
    source = tmp_path / "index.xlsx"
    pd.DataFrame(
        {"Date": source_dates.strftime("%Y.%m.%d"), "CNEPU_Daily": 100 + np.arange(100) % 17}
    ).to_excel(source, index=False, sheet_name="CNEPU_Daily")
    manifest = tmp_path / "source.json"
    manifest.write_text(
        json.dumps(
            {
                "sha256": sha256(source.read_bytes()).hexdigest(),
                "bytes": source.stat().st_size,
                "retrieved_at": "2024-01-01T00:00:00Z",
                "source_url": "https://example.com/synthetic-index.xlsx",
            }
        )
    )
    nav = tmp_path / "nav.csv"
    dates = pd.date_range("2020-01-01", periods=90)
    pd.DataFrame(
        {
            "fund_code": "000001",
            "nav_date": dates.strftime("%Y-%m-%d"),
            "unit_nav": np.cumprod(1 + 0.01 * np.sin(np.arange(90))),
        }
    ).to_csv(nav, index=False)
    destination = tmp_path / "prepared"
    config = Path(__file__).resolve().parents[1] / "config" / "project.toml"
    runner = CliRunner()
    base = ["--config", str(config), "--data-dir", str(tmp_path / "ledger")]
    prepared = runner.invoke(
        app,
        base
        + [
            "prepare-epu",
            str(source),
            str(nav),
            "--source-manifest",
            str(manifest),
            "--start-date",
            "2020-01-01",
            "--end-date",
            "2020-03-30",
            "--destination",
            str(destination),
        ],
    )
    assert prepared.exit_code == 0, prepared.output
    provenance = json.loads((destination / "provenance.json").read_text())
    assert provenance["retrieved_at"].startswith("2024-01-01")
    assert provenance["availability_assumption"]["lag_calendar_days"] == 1
    features = pd.read_csv(destination / "features.csv", dtype={"fund_code": str})
    assert "observed_at" not in features
    assert features.iloc[0].source_date == "2019-12-31"
    assert features.iloc[0].assumed_available_at.startswith("2020-01-01 12:00")
    for name, digest in provenance["manifest"]["research_input"]["exports_sha256"].items():
        assert sha256((destination / name).read_bytes()).hexdigest() == digest
    provenance_path = destination / "provenance.json"
    if change == "nav":
        changed = pd.read_csv(destination / "nav.csv", dtype={"fund_code": str})
        changed["unit_nav"] += 0.1
        changed.to_csv(destination / "nav.csv", index=False)
    elif change == "features":
        features["log_epu"] += 100
        features.to_csv(destination / "features.csv", index=False)
    elif change in {"wrong_manifest", "missing_hashes"}:
        if change == "wrong_manifest":
            provenance["manifest"]["research_input"]["exports_sha256"]["features.csv"] = "0" * 64
        else:
            del provenance["manifest"]["research_input"]["exports_sha256"]
        provenance_path = tmp_path / "other-provenance.json"
        provenance_path.write_text(json.dumps(provenance))
    model = tmp_path / "candidate.joblib"
    arguments = base + [
        "experiment",
        str(destination / "nav.csv"),
        "--hypothesis",
        "synthetic archive boundary",
        "--sentiment",
        str(destination / "features.csv"),
        "--archive-provenance",
        str(provenance_path),
        "--sentiment-time-mode",
        "archive_assumption",
        "--evaluation-mode",
        "development_only",
        "--min-train-dates",
        "5",
        "--n-splits",
        "2",
        "--model-output",
        str(model),
    ]
    response = runner.invoke(app, arguments)
    if change is not None:
        assert response.exit_code != 0
        assert "SHA256" in response.output or "exports_sha256" in response.output
        assert not model.exists()
        return
    assert response.exit_code == 0, response.output
    result = json.loads(response.stdout)["result"]
    assert result["point_in_time_status"] == "historical_archive_assumption"
    assert result["usage_restriction"] == "archival_research_only"
    assert result["sentiment_provenance"] == provenance
    assert result.get("test_metrics") is None
    inference = runner.invoke(
        app, base + ["model-predict", str(model), str(destination / "nav.csv")]
    )
    assert inference.exit_code != 0
    assert "archival_research_only" in inference.output or "档案" in inference.output
    assert not (tmp_path / "ledger" / "predictions.jsonl").exists()
