"""验证本地标题清单经 Typer 准备后可交给现有档案实验入口。

固定合成 XLSX 使用相对路径，覆盖真实来源哈希、重复记录与无标题日的缺值语义；
通过同一 provenance 进入现有 sklearn 开发入口，确认不产生测试或正式预测。
坏清单、缺失文件和字节错配应在输出目录创建前失败。全部文件只写 pytest 临时目录，
不联网、不使用真实行情、不得把本测试的合成训练分数当作研究效果。
来源时间判断覆盖集合及后续文件；已登记问题方法不能使受质疑的已导出来源进入实验。
"""

import json
from hashlib import sha1, sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from fund_research.cli import app


@pytest.fixture
def title_cli(tmp_path):
    folder = tmp_path / "inputs"
    folder.mkdir()
    source = folder / "titles.xlsx"
    rows = [
        [pd.Timestamp("2020-01-01"), "合成标题下跌", "离线来源"],
        [pd.Timestamp("2020-01-01"), "合成标题下跌", "离线来源"],
        [pd.Timestamp("2020-01-03"), "无需恐慌", "--"],
    ]
    pd.DataFrame(rows).to_excel(source, index=False, header=False)
    raw = source.read_bytes()
    manifest = {
        "format": "fund-research-cmin-source-manifest",
        "status": "completed",
        "selection": "offline synthetic file only",
        "sources": [
            {
                "xlsx_path": "titles.xlsx",
                "repository_path": "CMIN-CN/news/raw/合成.xlsx",
                "commit_sha": "a" * 40,
                "git_blob_sha": sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest(),
                "sha256": sha256(raw).hexdigest(),
                "bytes": len(raw),
                "retrieved_at": "2024-01-01T00:00:00Z",
                "url": "https://example.com/synthetic-title.xlsx",
            }
        ],
    }
    manifest_path = folder / "sources.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False))
    nav = tmp_path / "nav.csv"
    dates = pd.date_range("2020-01-02", periods=90)
    pd.DataFrame(
        {
            "fund_code": "000001",
            "nav_date": dates.strftime("%Y-%m-%d"),
            "unit_nav": np.cumprod(1 + 0.01 * np.sin(np.arange(90))),
        }
    ).to_csv(nav, index=False)
    runner = CliRunner()
    config = Path(__file__).resolve().parents[1] / "config/project.toml"
    base = ["--config", str(config), "--data-dir", str(tmp_path / "ledger")]
    destination = tmp_path / "prepared"
    prepare = [
        "prepare-titles",
        str(manifest_path),
        str(nav),
        "--start-date",
        "2020-01-02",
        "--end-date",
        "2020-03-31",
        "--destination",
        str(destination),
    ]
    return runner, base, prepare, manifest_path, manifest, source, destination


def test_titles_prepare_and_existing_archive_experiment(title_cli, tmp_path):
    runner, base, prepare, manifest_path, manifest, _, destination = title_cli
    prepared = runner.invoke(app, base + prepare)
    assert prepared.exit_code == 0, prepared.output
    features = pd.read_csv(destination / "features.csv", dtype={"fund_code": str})
    assert len(features) == 90
    assert "observed_at" not in features
    assert features.iloc[0].title_log_count == pytest.approx(np.log1p(2))
    assert features.iloc[0]["literal_title_share_下跌"] == 1
    assert features.iloc[1].title_log_count == 0
    assert pd.isna(features.iloc[1]["literal_title_share_下跌"])
    assert features.iloc[2]["literal_title_share_恐慌"] == 1  # 字面包含，不反转否定。
    provenance_path = destination / "provenance.json"
    provenance = json.loads(provenance_path.read_text())
    assert provenance["manifest"]["collection_manifest"] == manifest
    inputs = provenance["manifest"]["research_input"]
    assert inputs["collection_manifest_sha256"] == sha256(manifest_path.read_bytes()).hexdigest()
    for name, digest in inputs["exports_sha256"].items():
        assert sha256((destination / name).read_bytes()).hexdigest() == digest
    saved_bytes = provenance_path.read_bytes()
    repeated = runner.invoke(app, base + prepare)
    assert repeated.exit_code != 0
    assert provenance_path.read_bytes() == saved_bytes
    result = runner.invoke(
        app,
        base
        + [
            "experiment",
            str(destination / "nav.csv"),
            "--hypothesis",
            "offline title handoff",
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
        ],
    )
    assert result.exit_code == 0, result.output
    record = json.loads(result.stdout)["result"]
    assert record["usage_restriction"] == "archival_research_only"
    assert record["sentiment_provenance"] == provenance
    assert not any(key in record for key in ("test_metrics", "test_predictions"))
    assert not (tmp_path / "ledger/predictions.jsonl").exists()


@pytest.mark.parametrize(
    "failure", ["partial", "missing_file", "changed_bytes", "bad_shape", "nonfinite_metadata"]
)
def test_titles_bad_collection_never_exports(title_cli, failure):
    runner, base, prepare, manifest_path, manifest, source, destination = title_cli
    if failure == "partial":
        manifest["status"] = "partial"
    elif failure == "missing_file":
        source.unlink()
    elif failure == "changed_bytes":
        source.write_bytes(source.read_bytes() + b"changed")
    elif failure == "bad_shape":
        manifest["sources"] = [None]
    else:
        manifest["selection"] = float("nan")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False))
    result = runner.invoke(app, base + prepare)
    assert result.exit_code != 0
    assert not destination.exists()


@pytest.mark.parametrize("scope", ["collection", "second_file"])
@pytest.mark.parametrize("status", ["challenged", "rejected"])
def test_titles_temporal_issue_never_exports(title_cli, scope, status):
    runner, base, prepare, manifest_path, manifest, _, destination = title_cli
    state = {
        "status": status,
        "reason": "synthetic timestamp conflict",
        "evidence_refs": ["local/issue.json"],
    }
    if scope == "collection":
        manifest["temporal_integrity"] = state
    else:
        manifest["sources"].append(
            {
                **manifest["sources"][0],
                "repository_path": "CMIN-CN/news/raw/second.xlsx",
                "temporal_integrity": state,
            }
        )
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False))
    result = runner.invoke(app, base + prepare)
    assert result.exit_code != 0
    assert "temporal_integrity" in result.output
    assert not destination.exists()


def test_unverified_source_metadata_passes_through_and_registered_method_cannot_clear_later_issue(
    title_cli, monkeypatch
):
    runner, base, prepare, manifest_path, manifest, _, destination = title_cli
    state = {
        "status": "unverified",
        "reason": " still unknown ",
        "evidence_refs": ["local/unread.json"],
    }
    manifest["temporal_integrity"] = state.copy()
    manifest["sources"][0]["temporal_integrity"] = state.copy()
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False))
    prepared = runner.invoke(app, base + prepare)
    assert prepared.exit_code == 0, prepared.output
    path = destination / "provenance.json"
    provenance = json.loads(path.read_text())
    assert provenance["manifest"]["collection_manifest"] == manifest
    assert (
        provenance["manifest"]["title_archive_audit"]["files"][0]["source"]["temporal_integrity"]
        == state
    )
    provenance["manifest"]["collection_manifest"]["sources"][0]["temporal_integrity"]["status"] = (
        "challenged"
    )
    path.write_text(json.dumps(provenance, ensure_ascii=False))
    registered = runner.invoke(
        app,
        base
        + [
            "method",
            "record-source-issue",
            "--file",
            str(path),
            "--hypothesis",
            "investigate synthetic mismatch",
        ],
    )
    assert registered.exit_code == 0, registered.output
    provenance["method_id"] = json.loads(registered.stdout)["method_id"]
    path.write_text(json.dumps(provenance, ensure_ascii=False))
    monkeypatch.setattr(
        "fund_research.experiment._pipeline",
        lambda *a, **k: pytest.fail("blocked source must not fit"),
    )
    result = runner.invoke(
        app,
        base
        + [
            "experiment",
            str(destination / "nav.csv"),
            "--hypothesis",
            "blocked source handoff",
            "--sentiment",
            str(destination / "features.csv"),
            "--archive-provenance",
            str(path),
            "--sentiment-time-mode",
            "archive_assumption",
            "--evaluation-mode",
            "development_only",
            "--min-train-dates",
            "5",
            "--n-splits",
            "2",
        ],
    )
    assert result.exit_code != 0
    record = json.loads(result.stdout)["result"]
    assert record["status"] == "failed" and record["candidates"] == []
    assert record["sentiment_provenance"] == provenance
    assert "temporal_integrity" in record["error"]["message"]
    assert record["usage_restriction"] == "archival_research_only"
