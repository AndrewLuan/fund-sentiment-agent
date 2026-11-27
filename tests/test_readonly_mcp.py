# 功能概述：以合成保存报告、临时 SQLite 与官方 MCP 客户端验证只读接入。
# 主要职责：核对四个工具的发现、真实 stdio 请求、逐基金过滤、日期等权准确率，
# 以及现有 audit_ledger 的复用；覆盖路径、大小、分页、损坏与活动日志错误。
# 代码库关系：直接调用 readonly_mcp，并启动相同模块作为子进程；PaperStore
# 仅在 fixture 创建合成账户。测试前后比较输入文件与目录，确认查询保持原件。
# 输入输出与副作用：全部数据写入 pytest 临时目录；异步协议测试用 fail_after
# 约束完整启动、请求和关闭，真实完成以客户端返回及上下文退出为同步条件。

import hashlib
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import anyio
import pytest
from mcp import Client
from mcp.client.stdio import StdioServerParameters
from mcp.server.mcpserver.exceptions import ToolError

from fund_research import readonly_mcp as module
from fund_research.paper import PaperStore
from fund_research.readonly_mcp import ReadonlyQueries, create_server


@pytest.fixture
def saved(tmp_path):
    report = tmp_path / "report.json"
    forecast = tmp_path / "forecast-report.json"
    paper = tmp_path / "paper.sqlite3"
    report.write_text(
        json.dumps(
            dict(
                generated_at="2026-11-20T13:00:00+00:00",
                status="provisional",
                warnings=[],
                forecasts=[dict(fund_code="003096", rationale="原始依据", p_up=0.7)],
                accounts=[
                    dict(
                        account_id="sentiment",
                        orders=[
                            dict(fund_code="003096", order_id="one", status="pending"),
                            dict(fund_code="022653", order_id="two", status="paid"),
                        ],
                    )
                ],
            )
        )
    )
    cases = []
    for code, day, correct, status in [
        ("003096", "2026-11-20", True, "correct"),
        ("003096", "2026-11-20", False, "incorrect"),
        ("003096", "2026-11-23", True, "correct"),
        ("003096", "2026-11-24", None, "unknown"),
        ("003096", "2026-11-25", None, "pending"),
        ("022653", "2026-11-23", False, "incorrect"),
    ]:
        cases.append(
            dict(
                group="forward_on_time/method",
                feedback_status=status,
                correct=correct,
                forecast=dict(
                    fund_code=code, target_nav_date=day, rationale="原始依据", evidence_ids=["e1"]
                ),
            )
        )
    forecast.write_text(json.dumps(dict(generated_at="2026-11-20T13:00:00+00:00", cases=cases)))
    store = PaperStore(paper, clock=lambda: datetime(2026, 11, 3, 13, tzinfo=timezone.utc))
    store.create_account("sentiment", "合成测试", 500)
    store.submit_order(
        "sentiment",
        "buy",
        "003096",
        "buy",
        "2026-11-04",
        dict(
            calendar="XSHG",
            purchase_fee_rate="0",
            redemption_fee_bands=[dict(fee_rate="0")],
            confirmation_sessions=1,
            redemption_payment_sessions=2,
        ),
        amount=10,
    )
    return ReadonlyQueries(report, paper, forecast)


def fingerprints(root):
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file()
    }


def test_projection_and_existing_audit_are_readonly(saved, tmp_path):
    before = fingerprints(tmp_path)
    result = saved.predictions("FD003096", limit=2)
    assert result["total"] == 5 and result["next_offset"] == 2
    assert result["items"][0]["forecast"]["evidence_ids"] == ["e1"]
    assert result["data_time"] == "2026-11-20T13:00:00+00:00"
    assert saved.orders("003096")["items"] == [
        dict(fund_code="003096", order_id="one", status="pending")
    ]
    summary = saved.prediction_accuracy("003096")["groups"]["forward_on_time/method"]
    assert summary["direction_accuracy"] == 0.75
    assert summary["settled"] == 3 and summary["counts"]["unknown"] == 1
    audited = saved.ledger_audit("003096")
    assert audited["summary"]["holding"] == 1
    assert audited["trade_win_rate"] is None
    assert audited["corporate_action_coverage"] == "unknown"
    assert audited["data_time_basis"] == "account_snapshot_read_at"
    assert fingerprints(tmp_path) == before


def test_saved_forecast_fallback(saved):
    saved.forecast_report = None
    assert saved.predictions("003096")["items"][0]["rationale"] == "原始依据"
    with pytest.raises(ToolError, match="forecast_cases_unavailable"):
        saved.prediction_accuracy("003096")


@pytest.mark.parametrize(
    "code", ["../report.json", "00309", "0000000", "fd003096", "003096 OR 1=1"]
)
def test_invalid_funds(saved, code):
    with pytest.raises(ToolError, match="six_digit"):
        saved.predictions(code)


@pytest.mark.parametrize(
    "params",
    [dict(limit=0), dict(limit=51), dict(offset=-1), dict(limit=True), dict(offset=100001)],
)
def test_bounded_pages(saved, params):
    with pytest.raises(ToolError, match="out_of_range"):
        saved.predictions("003096", **params)


def test_missing_corrupt_symlink_and_oversized_reports(saved, tmp_path, monkeypatch):
    saved.report.unlink()
    with pytest.raises(ToolError, match="source_missing"):
        saved.orders("003096")
    saved.report.write_text('{"generated_at":NaN}')
    with pytest.raises(ToolError, match="invalid_json"):
        saved.orders("003096")
    saved.report.unlink()
    saved.report.symlink_to(saved.forecast_report)
    with pytest.raises(ToolError, match="symlink"):
        saved.orders("003096")
    saved.report.unlink()
    saved.report.write_text("{}" * 50)
    monkeypatch.setattr(module, "MAX_JSON_BYTES", 10)
    with pytest.raises(ToolError, match="input_size_limit"):
        saved.orders("003096")


def test_output_and_audit_bounds(saved, monkeypatch):
    monkeypatch.setattr(module, "MAX_OUTPUT_BYTES", 50)
    with pytest.raises(ToolError, match="output_size_limit"):
        saved.predictions("003096")
    monkeypatch.setattr(module, "MAX_AUDIT_ORDERS", 0)
    with pytest.raises(ToolError, match="audit_order_limit"):
        saved.ledger_audit("003096")


def test_sqlite_journal_corrupt_account_and_query_whitelist(saved):
    journal = Path(str(saved.paper_db) + "-wal")
    journal.write_bytes(b"active")
    with pytest.raises(ToolError, match="active_sqlite_journal"):
        saved.ledger_audit("003096")
    journal.unlink()
    with sqlite3.connect(saved.paper_db) as db:
        db.execute("UPDATE accounts SET state='{}' WHERE id='sentiment'")
    with pytest.raises(ToolError, match="object_list_required"):
        saved.ledger_audit("003096")
    with pytest.raises(ToolError, match="strategy_account_required"):
        saved.orders("003096", account_id="shadow")
    saved.paper_db.write_bytes(b"broken")
    with pytest.raises(ToolError, match="sqlite_snapshot_unreadable"):
        saved.ledger_audit("003096")


def test_protocol_client_stdio_and_memory(saved, tmp_path):
    """10秒覆盖本机启动、四次请求及关闭；真实请求返回驱动后续步骤。"""
    before = fingerprints(tmp_path)

    async def verify():
        with anyio.fail_after(10):
            targets = [
                create_server(saved),
                StdioServerParameters(
                    command=sys.executable,
                    args=[
                        "-B",
                        "-m",
                        "fund_research.readonly_mcp",
                        "--report",
                        str(saved.report),
                        "--paper-db",
                        str(saved.paper_db),
                        "--forecast-report",
                        str(saved.forecast_report),
                    ],
                    cwd=str(Path(__file__).resolve().parents[1]),
                    env={
                        "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
                        "PATH": os.environ.get("PATH", ""),
                    },
                ),
            ]
            for target in targets:
                async with Client(target, read_timeout_seconds=5) as client:
                    tools = (await client.list_tools()).tools
                    assert {t.name for t in tools} == {
                        "predictions",
                        "orders",
                        "prediction_accuracy",
                        "ledger_audit",
                    }
                    assert all(
                        t.annotations.read_only_hint and not t.annotations.destructive_hint
                        for t in tools
                    )
                    for name in ("predictions", "orders", "prediction_accuracy", "ledger_audit"):
                        result = await client.call_tool(name, {"fund_code": "FD003096"})
                        assert not result.is_error, result.content
                        assert result.structured_content["fund_code"] == "003096"
                        assert result.structured_content["data_time"]
                    error = await client.call_tool("orders", {"fund_code": "003096", "limit": 51})
                    assert error.is_error and "limit_out_of_range" in error.content[0].text

    anyio.run(verify)
    assert fingerprints(tmp_path) == before


def test_main_report_forecast_cases(saved):
    report = json.loads(saved.report.read_text())
    report["forecast_cases"] = json.loads(saved.forecast_report.read_text())["cases"]
    report["forecast_cases_status"] = "available"
    saved.report.write_text(json.dumps(report))
    saved.forecast_report = None
    assert saved.predictions("003096")["items"][0]["forecast"]["evidence_ids"] == ["e1"]
    result = saved.prediction_accuracy("003096")
    assert result["forecast_cases_status"] == "available"
    assert result["groups"]["forward_on_time/method"]["direction_accuracy"] == 0.75


def test_completed_profitable_trade_uses_existing_audit(saved):
    now = [datetime(2026, 11, 3, 13, tzinfo=timezone.utc)]
    saved.paper_db.unlink()
    store = PaperStore(saved.paper_db, clock=lambda: now[0])
    store.create_account("sentiment", "合成闭环", 1000)
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0",
        redemption_fee_bands=[dict(fee_rate="0")],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=2,
    )
    store.submit_order("sentiment", "b", "003096", "buy", "2026-11-04", rules, amount=100)
    now[0] = datetime(2026, 11, 5, 13, tzinfo=timezone.utc)
    history = [
        dict(fund_code="003096", nav_date="2026-11-04", nav="1", observed_at=now[0].isoformat())
    ]
    store.advance(history)
    store.submit_order("sentiment", "s", "003096", "sell", "2026-11-06", rules, units=100)
    now[0] = datetime(2026, 11, 10, 13, tzinfo=timezone.utc)
    history.append(
        dict(fund_code="003096", nav_date="2026-11-06", nav="1.1", observed_at=now[0].isoformat())
    )
    store.advance(history)
    audit = saved.ledger_audit("003096")
    assert audit["summary"]["completed"] == 1
    assert audit["trade_win_rate"] == 1
    assert Decimal(audit["items"][0]["ledger_profit_exact"]) == 10


@pytest.mark.parametrize(
    "payload,error",
    [
        ('{"generated_at":"2099-01-01T00:00:00+00:00"}', "future_report_time"),
        ('{"generated_at":"2026-11-20T00:00:00"}', "invalid_data_time"),
        ('{"generated_at":1,"generated_at":2}', "invalid_json"),
        ('{"generated_at":1e999}', "invalid_json"),
    ],
)
def test_data_time_and_json_integrity(saved, payload, error):
    saved.report.write_text(payload)
    with pytest.raises(ToolError, match=error):
        saved.orders("003096")
