# 功能概述：将已保存前向报告与模拟账本审计暴露为官方 MCP stdio 只读工具。
# 主要职责：ReadonlyQueries 校验固定路径和有界 JSON/SQLite 快照，按基金分页返回
# 预测依据、订单、预测准确率；ledger_audit 复用 ledger_net_audit.audit_ledger。
# create_server 注册四个带只读标记的工具；main 接受部署路径并运行官方 MCPServer。
# 代码库关系：消费 live.py 的 report.json、Ledger.forecast_report 保存的 JSON 和
# PaperStore 的 accounts 表；原有采集、预测登记和模拟执行由 Dot 工作流负责。
# 输入输出与副作用：每次返回读取时刻、报告生成时刻或账本快照哈希；文件读取有字节
# 上限，查询和输出有条数/大小上限。SQLite 字节快照在内存中查询；活动日志、路径链接、
# 损坏结构和超限输入返回固定 ToolError。服务启动和查询均只读取配置的三个文件。

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import stat
import time
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

MAX_JSON_BYTES = 8 * 1024 * 1024
MAX_DB_BYTES = 32 * 1024 * 1024
MAX_OUTPUT_BYTES = 256 * 1024
MAX_ACCOUNT_BYTES = 4 * 1024 * 1024
MAX_AUDIT_ORDERS = 500
MAX_PAGE = 50


def _instant(value):
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError
        return parsed
    except (ValueError, TypeError, AttributeError) as exc:
        raise ToolError("invalid_data_time") from exc


def _json(raw):
    def invalid_constant(_):
        raise ValueError("finite JSON required")

    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("finite JSON required")
        return number

    def unique_pairs(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError("duplicate JSON key")
            value[key] = item
        return value

    try:
        return json.loads(
            raw,
            parse_constant=invalid_constant,
            parse_float=finite_float,
            object_pairs_hook=unique_pairs,
        )
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ToolError("invalid_json") from exc


def _read(path, maximum):
    """读取普通文件，拒绝路径中的符号链接、变化中快照与超限内容。"""
    path = Path(path)
    try:
        if any(part.is_symlink() for part in (path, *path.parents)):
            raise ToolError("symlink_path_refused")
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise ToolError("regular_file_required")
            if before.st_size > maximum:
                raise ToolError("input_size_limit")
            raw = stream.read(maximum + 1)
            after = os.fstat(stream.fileno())

        def signature(s):
            return (s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)

        if len(raw) > maximum:
            raise ToolError("input_size_limit")
        if signature(before) != signature(after) or signature(after) != signature(path.stat()):
            raise ToolError("snapshot_changed_retry")
        return raw
    except FileNotFoundError as exc:
        raise ToolError("source_missing") from exc
    except OSError as exc:
        raise ToolError("source_unreadable") from exc


def _objects(value):
    if not isinstance(value, list) or any(not isinstance(x, dict) for x in value):
        raise ToolError("object_list_required")
    return value


def _fund(value):
    if not isinstance(value, str) or not re.fullmatch(r"(?:FD)?[0-9]{6}", value):
        raise ToolError("six_digit_fund_code_required")
    return value.removeprefix("FD")


def _page(items, offset, limit):
    if type(offset) is not int or not 0 <= offset <= 100000:
        raise ToolError("offset_out_of_range")
    if type(limit) is not int or not 1 <= limit <= MAX_PAGE:
        raise ToolError("limit_out_of_range")
    stop = offset + limit
    return dict(
        items=items[offset:stop], total=len(items), next_offset=stop if stop < len(items) else None
    )


def _bounded(value):
    try:
        raw = json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (ValueError, TypeError, RecursionError) as exc:
        raise ToolError("invalid_result") from exc
    if len(raw.encode()) > MAX_OUTPUT_BYTES:
        raise ToolError("output_size_limit_reduce_page")
    return value


class ReadonlyQueries:
    """固定输入文件的只读投影；构造器保持路径配置，查询时读取最新保存版本。"""

    def __init__(self, report, paper_db, forecast_report=None):
        self.report = Path(report).absolute()
        self.paper_db = Path(paper_db).absolute()
        self.forecast_report = Path(forecast_report).absolute() if forecast_report else None

    def _report(self, *, forecasts=False):
        path = self.forecast_report if forecasts else self.report
        if path is None:
            raise ToolError("forecast_report_not_configured")
        raw = _read(path, MAX_JSON_BYTES)
        value = _json(raw)
        if not isinstance(value, dict):
            raise ToolError("report_object_required")
        generated = _instant(value.get("generated_at"))
        now = datetime.now(timezone.utc)
        if generated > now:
            raise ToolError("future_report_time")
        common = dict(
            scope="saved_report",
            read_at=now.isoformat(),
            data_time=generated.isoformat(),
            source_sha256=hashlib.sha256(raw).hexdigest(),
            report_status=value.get("status", "saved"),
            warnings=value.get("warnings", []),
            report_error=value.get("error"),
        )
        return value, common

    def _cases_report(self):
        report, common = self._report(forecasts=bool(self.forecast_report))
        key = "cases" if self.forecast_report else "forecast_cases"
        if key not in report:
            raise ToolError("forecast_cases_unavailable_publish_report")
        common["forecast_cases_status"] = report.get("forecast_cases_status", "saved")
        rows = _objects(report[key])
        if any(not isinstance(x.get("forecast"), dict) for x in rows):
            raise ToolError("forecast_object_required")
        return rows, common

    def predictions(self, fund_code: str, offset: int = 0, limit: int = 20) -> dict[str, Any]:
        """按基金读取保存的原始依据、信息截止与结算状态。"""
        code = _fund(fund_code)
        report, common = self._report(forecasts=bool(self.forecast_report))
        if self.forecast_report or "forecast_cases" in report:
            rows, common = self._cases_report()
            items = [x for x in rows if x["forecast"].get("fund_code") == code]
        else:
            items = [x for x in _objects(report.get("forecasts")) if x.get("fund_code") == code]
        return _bounded(dict(**common, fund_code=code, **_page(items, offset, limit)))

    def orders(
        self, fund_code: str, account_id: str = "sentiment", offset: int = 0, limit: int = 20
    ) -> dict[str, Any]:
        """按基金和策略账户读取保存报告中的模拟订单状态与日期。"""
        code = _fund(fund_code)
        self._account_id(account_id)
        report, common = self._report()
        accounts = [
            x for x in _objects(report.get("accounts")) if x.get("account_id") == account_id
        ]
        if len(accounts) != 1:
            raise ToolError("account_missing_or_ambiguous")
        items = [x for x in _objects(accounts[0].get("orders")) if x.get("fund_code") == code]
        return _bounded(
            dict(**common, fund_code=code, account_id=account_id, **_page(items, offset, limit))
        )

    @staticmethod
    def _account_id(value):
        if value not in ("sentiment", "frequency", "buy_hold"):
            raise ToolError("strategy_account_required")

    def prediction_accuracy(self, fund_code: str) -> dict[str, Any]:
        """按基金及原始组别汇总已保存逐例反馈，沿用目标日期等权口径。"""
        code = _fund(fund_code)
        rows, common = self._cases_report()
        groups = defaultdict(list)
        for case in rows:
            forecast = case.get("forecast")
            if not isinstance(forecast, dict):
                raise ToolError("forecast_object_required")
            if forecast.get("fund_code") == code:
                if not isinstance(case.get("group"), str) or not isinstance(
                    forecast.get("target_nav_date"), str
                ):
                    raise ToolError("forecast_group_required")
                groups[case["group"]].append(case)
        results = {}
        for group, cases in groups.items():
            days = defaultdict(list)
            counts = Counter()
            for case in cases:
                status = case.get("feedback_status")
                if status not in ("correct", "incorrect", "pending", "unknown"):
                    raise ToolError("invalid_feedback_status")
                counts[status] += 1
                if status in ("correct", "incorrect"):
                    if case.get("correct") is not (status == "correct"):
                        raise ToolError("feedback_correctness_mismatch")
                    days[case["forecast"]["target_nav_date"]].append(int(case["correct"]))
            results[group] = dict(
                counts=dict(counts),
                settled=counts["correct"] + counts["incorrect"],
                target_dates=len(days),
                direction_accuracy=sum(sum(x) / len(x) for x in days.values()) / len(days)
                if days
                else None,
            )
        return _bounded(
            dict(**common, fund_code=code, weighting="equal_target_date", groups=results)
        )

    def ledger_audit(
        self, fund_code: str, account_id: str = "sentiment", offset: int = 0, limit: int = 20
    ) -> dict[str, Any]:
        """调用现有逐批审计，返回指定基金的模拟已结清交易胜率和未知状态。"""
        code = _fund(fund_code)
        self._account_id(account_id)
        _page([], offset, limit)
        path = self.paper_db
        journals = [Path(str(path) + suffix) for suffix in ("-wal", "-journal")]
        if any(x.exists() for x in journals):
            raise ToolError("active_sqlite_journal_retry_or_publish_snapshot")
        raw = _read(path, MAX_DB_BYTES)
        if any(x.exists() for x in journals):
            raise ToolError("active_sqlite_journal_retry_or_publish_snapshot")
        try:
            with closing(sqlite3.connect(":memory:")) as db:
                db.deserialize(raw)
                db.execute("PRAGMA query_only=ON")
                db.execute("PRAGMA trusted_schema=OFF")
                deadline = time.monotonic() + 2
                db.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
                kind = db.execute("SELECT type FROM sqlite_master WHERE name='accounts'").fetchall()
                if kind != [("table",)]:
                    raise ToolError("accounts_table_required")
                row = db.execute(
                    "SELECT CASE WHEN length(CAST(state AS BLOB))<=? THEN state END FROM accounts WHERE id=? LIMIT 2",
                    (MAX_ACCOUNT_BYTES, account_id),
                ).fetchall()
        except sqlite3.Error as exc:
            raise ToolError("sqlite_snapshot_unreadable") from exc
        if len(row) != 1 or row[0][0] is None:
            raise ToolError("account_missing_ambiguous_or_oversized")
        state = _json(row[0][0])
        if not isinstance(state, dict):
            raise ToolError("account_object_required")
        if len(_objects(state.get("orders"))) > MAX_AUDIT_ORDERS:
            raise ToolError("audit_order_limit_publish_saved_audit")
        now = datetime.now(timezone.utc)
        from .ledger_net_audit import audit_ledger

        try:
            audit = audit_ledger(account_id, state, now)
        except (ValueError, KeyError, TypeError, ArithmeticError, AttributeError) as exc:
            raise ToolError("ledger_audit_invalid_account") from exc
        items = [x for x in audit.pop("batches") if x["fund_code"] == code]
        counts = Counter(x["status"] for x in items)
        completed = [x for x in items if x["status"] == "completed"]
        wins = sum(Decimal(x["ledger_profit_exact"]) > 0 for x in completed)
        audit["summary"] = dict(counts, profitable=wins, completed=len(completed))
        audit["trade_win_rate"] = wins / len(completed) if completed else None
        return _bounded(
            dict(
                **audit,
                fund_code=code,
                read_at=now.isoformat(),
                data_time=now.isoformat(),
                data_time_basis="account_snapshot_read_at",
                source_sha256=hashlib.sha256(raw).hexdigest(),
                **_page(items, offset, limit),
            )
        )


def create_server(queries):
    """使用官方 SDK 注册固定四个工具，输出结构化 JSON。"""
    server = MCPServer(
        "fund-research-readonly",
        instructions="读取已保存基金研究及模拟账本。回答时引用 data_time、scope 与未知状态。",
    )
    annotations = ToolAnnotations(
        read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
    )
    for name in ("predictions", "orders", "prediction_accuracy", "ledger_audit"):
        server.tool(name=name, annotations=annotations, structured_output=True)(
            getattr(queries, name)
        )
    return server


def main():
    parser = argparse.ArgumentParser(description="基金研究只读 MCP stdio 服务")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--paper-db", type=Path, required=True)
    parser.add_argument("--forecast-report", type=Path)
    args = parser.parse_args()
    create_server(ReadonlyQueries(args.report, args.paper_db, args.forecast_report)).run(
        transport="stdio"
    )


if __name__ == "__main__":
    main()
