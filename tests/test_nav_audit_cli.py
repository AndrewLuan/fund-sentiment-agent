"""离线验证事件抓取、来源目录和净值审计的命令交接。

HTTP 入口用固定 HTML 字节替代；验证失败留证、禁止覆盖、路径边界与本地审计。
生命周期CLI复用同一来源目录，验证发放日发现、重复保留、失败不输出以及只读边界。
所有文件写 pytest 临时目录，不取实际行情，不拟合模型，不修改预测目标。
"""

import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from fund_research.cli import app

CONFIG = Path(__file__).resolve().parents[1] / "config/project.toml"
HTML = """<html><head><title>测试基金(000001)基金分红送配</title></head><body>
<table><thead><tr><th>年份</th><th>权益登记日</th><th>除息日</th><th>每10份分红</th><th>分红发放日</th></tr></thead>
<tbody><tr><td>2020年</td><td>2020-01-03</td><td>2020-01-03</td><td>每10份派现金1.0000元</td><td>2020-01-06</td></tr></tbody></table>
<table><thead><tr><th>年份</th><th>拆分折算日</th><th>拆分类型</th><th>拆分折算比例</th></tr></thead>
<tbody><tr><td colspan="5">暂无拆分信息!</td></tr></tbody></table></body></html>""".encode()


def manifest(payload=HTML, *, status="downloaded_unparsed"):
    return {
        "fund_code": "000001",
        "url": "https://fundf10.eastmoney.com/fhsp_000001.html",
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "http_status": 200,
        "content_type": "text/html; charset=utf-8",
        "declared_encoding": "utf-8",
        "bytes": len(payload),
        "sha256": sha256(payload).hexdigest(),
    }


def invoke(*args):
    return CliRunner().invoke(app, ["--config", str(CONFIG), *map(str, args)])


def test_fetch_events_and_audit_nav_keep_original_values(tmp_path, monkeypatch):
    source = tmp_path / "source"
    monkeypatch.setattr("fund_research.market.fetch_event_page", lambda code: (HTML, manifest()))
    fetched = invoke("fetch-events", "--fund-code", "000001", "--destination", source)
    assert fetched.exit_code == 0, fetched.output
    assert (source / "000001.html").read_bytes() == HTML
    nav = tmp_path / "nav.csv"
    pd.DataFrame(
        {
            "fund_code": ["000001"] * 3,
            "nav_date": ["2020-01-02", "2020-01-03", "2020-01-06"],
            "unit_nav": [1.0, 0.9, 0.91],
        }
    ).to_csv(nav, index=False)
    original = nav.read_bytes()

    def forbidden(*args, **kwargs):
        raise AssertionError("Audit must not fetch or fit")

    monkeypatch.setattr("fund_research.market.fetch_event_page", forbidden)
    monkeypatch.setattr("fund_research.market.fetch_nav_history", forbidden)
    monkeypatch.setattr("sklearn.pipeline.Pipeline.fit", forbidden)
    destination = tmp_path / "audit"
    audited = invoke(
        "audit-nav",
        nav,
        "--event-directory",
        source,
        "--start-date",
        "2020-01-01",
        "--end-date",
        "2020-01-10",
        "--destination",
        destination,
    )
    assert audited.exit_code == 0, audited.output
    report = json.loads((destination / "audit.json").read_text())
    assert report["input"]["nav_sha256"] == sha256(original).hexdigest()
    assert report["input"]["selected_rows"] == 3
    events = json.loads((destination / "events.json").read_text())
    assert len(events) == 1 and len(events[0]["events"]) == 1
    assert nav.read_bytes() == original


def test_failed_fetch_saves_partial_and_returns_nonzero(tmp_path, monkeypatch):
    payload = b"partial body"
    record = {
        **manifest(payload, status="failed"),
        "error": {"type": "Timeout", "message": "offline"},
    }
    monkeypatch.setattr("fund_research.market.fetch_event_page", lambda code: (payload, record))
    result = invoke("fetch-events", "--fund-code", "000001", "--destination", tmp_path / "failed")
    assert result.exit_code == 1
    assert (tmp_path / "failed/000001.partial").read_bytes() == payload
    saved = json.loads((tmp_path / "failed/source-manifest.json").read_text())
    assert saved["records"][0]["status"] == "failed"


def test_inspect_lifecycles_is_read_only_and_retains_repeated_sources(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "000001.html").write_bytes(HTML)
    (source / "source-manifest.json").write_text(
        json.dumps({"records": [{**manifest(), "path": "000001.html"}]})
    )
    before = {p.name: p.read_bytes() for p in source.iterdir()}

    def forbidden(*args, **kwargs):
        raise AssertionError("Inspection must not fetch or access ledger")

    monkeypatch.setattr("fund_research.market.fetch_event_page", forbidden)
    monkeypatch.setattr("fund_research.market.fetch_nav_history", forbidden)
    monkeypatch.setattr("fund_research.cli.ledger", forbidden)
    result = invoke(
        "inspect-event-lifecycles",
        "--event-directory",
        source,
        "--event-directory",
        source,
        "--start-date",
        "2020-01-06",
        "--end-date",
        "2020-01-06",
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert len(report["sources"]) == 2
    assert report["sources"][0] == report["sources"][1]
    assert report["sources"][0]["events"][0]["milestones_in_window"] == ["payment_date"]
    assert report["automatic_settlement"] is False
    assert {p.name: p.read_bytes() for p in source.iterdir()} == before


@pytest.mark.parametrize("relative", ["../outside.html", "/tmp/outside.html"])
def test_inspect_lifecycles_rejects_paths_and_prints_no_partial_result(tmp_path, relative):
    (tmp_path / "000001.html").write_bytes(HTML)
    records = [{**manifest(), "path": "000001.html"}, {"path": relative}]
    (tmp_path / "source-manifest.json").write_text(json.dumps({"records": records}))
    result = invoke(
        "inspect-event-lifecycles",
        "--event-directory",
        tmp_path,
        "--start-date",
        "2020-01-01",
        "--end-date",
        "2020-01-10",
    )
    assert result.exit_code != 0
    assert "路径必须位于" in result.output
    assert '"sources"' not in result.stdout


def test_fetch_rejects_existing_destination_before_network(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Existing source must not trigger request")

    monkeypatch.setattr("fund_research.market.fetch_event_page", forbidden)
    result = invoke("fetch-events", "--fund-code", "000001", "--destination", tmp_path)
    assert result.exit_code != 0
    assert "不能覆盖" in result.output


@pytest.mark.parametrize("relative", ["../outside.html", "/tmp/outside.html"])
def test_audit_rejects_source_path_outside_snapshot(tmp_path, relative):
    source = tmp_path / "source"
    source.mkdir()
    (source / "source-manifest.json").write_text(json.dumps({"records": [{"path": relative}]}))
    nav = tmp_path / "nav.csv"
    nav.write_text("fund_code,nav_date,unit_nav\n000001,2020-01-02,1.0\n")
    result = invoke(
        "audit-nav",
        nav,
        "--event-directory",
        source,
        "--start-date",
        "2020-01-01",
        "--end-date",
        "2020-01-10",
        "--destination",
        tmp_path / "audit",
    )
    assert result.exit_code != 0
    assert "路径必须位于" in result.output
    assert not (tmp_path / "audit").exists()
