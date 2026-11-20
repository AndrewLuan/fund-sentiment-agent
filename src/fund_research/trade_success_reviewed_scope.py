# 功能概述：按指定基金公告目录和模拟账本核对单个已结清买入批次的本机净收益。
# 主要职责：inspect_reviewed_batch 复用逐页公告检查、审阅重放、分红对账和 FIFO 净利审计。
# 代码库关系：供主账户胜率的后续关联层使用；现有暂定 outbox 和历史审计保持原接口。
# 输入输出与副作用：读取调用方指定的捕获文件、账本和模拟账户；不联网、不改写记录。
# 结果依赖已审阅目录能够覆盖有关公告的显式本机假设；外部来源、时钟及目录权威性另列未知。

import sqlite3
from datetime import datetime, time, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

from . import corporate_action_manifest as manifests
from . import corporate_action_reconcile as reconciliation
from . import corporate_action_review as reviews
from .daily_supervision import read_account_snapshots
from .ledger_net_audit import audit_ledger
from .paper import _day, _instant


def inspect_reviewed_batch(session, *, buy_order_id, scope, capture_refs):
    """复核一笔主账户已结清交易及指定公告目录；材料不足返回可诊断的未知状态。"""
    result = {
        "status": "unknown",
        "account_id": "sentiment",
        "buy_order_id": buy_order_id,
        "profit_exact": None,
        "scope": "caller_selected_manager_directory_and_local_simulation",
        "directory_authority_authentication": "unknown",
        "independent_time_authentication": "unknown",
        "notice_classification": "caller_declared",
        "workflow_association": "not_checked",
    }
    try:
        if not isinstance(buy_order_id, str) or not buy_order_id.strip():
            raise ValueError("buy identity unavailable")
        if not isinstance(scope, dict) or scope.get("account_id") != "sentiment":
            raise ValueError("sentiment coverage scope required")
        with session.lock, session.ledger.lock:
            started = _instant(session.clock())
            state = read_account_snapshots(session.paper.path, "sentiment")["state"]
            ledger = audit_ledger("sentiment", state, started)
            matches = [row for row in ledger["batches"] if row["buy_order_id"] == buy_order_id]
            if len(matches) != 1 or matches[0]["fund_code"] != scope.get("fund_code"):
                raise ValueError("local batch identity unavailable")
            row = matches[0]
            if row["status"] != "completed":
                return {**result, "reason": "batch_not_settled", "batch_status": row["status"]}
            buy = next(order for order in state["orders"] if order["order_id"] == buy_order_id)
            if _day(scope["from_date"]) > _day(buy["execution_date"]):
                raise ValueError("directory scope starts after purchase")
            exits = [
                order
                for order in state["orders"]
                if order.get("side") == "sell"
                and any(
                    part.get("buy_order_id") == buy_order_id
                    for part in (order.get("allocations") or [])
                )
            ]
            if not exits or _day(scope["through_date"]) < max(
                _day(order["confirm_date"]) for order in exits
            ):
                raise ValueError("directory scope ends before sale confirmation")
            manifest = manifests.inspect_manifest(session.ledger, scope, capture_refs)
            if manifest["failures"] or not manifest["page_sequence_contiguous"]:
                raise ValueError("directory page sequence unavailable")
            pages = manifest["pages"]
            scope_end = datetime.combine(
                _day(scope["through_date"]) + timedelta(days=1),
                time.min,
                tzinfo=ZoneInfo("Asia/Shanghai"),
            )
            if any(_instant(page["observed_at"]) < scope_end for page in pages):
                raise ValueError("directory observed before scope end")
            if scope["site"] != "bosera":
                raise ValueError("directory termination or product identity unavailable")
            totals = {page["pagination"].get("total_pages") for page in pages}
            counts = {page["pagination"].get("total_records") for page in pages}
            if (
                totals != {len(pages)}
                or len(counts) != 1
                or next(iter(counts)) != len(manifest["candidates"])
            ):
                raise ValueError("directory pagination incomplete")
            if manifest["review_gap_count"]:
                raise ValueError("announcement review incomplete")
            if any(
                candidate.get("availability") != "date_not_future"
                for candidate in manifest["candidates"]
            ):
                raise ValueError("announcement availability uncertain")
            replay = reviews.replay_reviews(session.ledger)
            events = {event["event_id"]: event for event in replay["events"]}
            reconciled = reconciliation.reconcile_batch(session, "sentiment", buy_order_id)
            if reconciled["unreviewed_dividend_event_ids"]:
                raise ValueError("registered dividend lacks review")
            by_review = {item["review_id"]: item for item in reconciled["events"]}
            for candidate in manifest["candidates"]:
                event = events[candidate["review_event_id"]]
                content = event["content"]
                kind = content["event"].get("type")
                if kind == "not_relevant":
                    continue
                if kind != "cash_dividend":
                    raise ValueError("share conversion or unclassified notice requires review")
                checked = by_review.get(event["review_id"])
                if checked is None or checked["status"] not in {"paid", "pending"}:
                    raise ValueError("dividend reconciliation unavailable")
                if checked["status"] == "pending" and Decimal(checked["units_exact"]) != 0:
                    raise ValueError("dividend payment pending")
            after = read_account_snapshots(session.paper.path, "sentiment")["state"]
            finished = _instant(session.clock())
            if finished < started or reviews._digest(state) != reviews._digest(after):
                raise ValueError("account or clock changed during inspection")
            return {
                **result,
                "status": "locally_reviewed",
                "reason": None,
                "fund_code": row["fund_code"],
                "profit_exact": row["ledger_profit_exact"],
                "profitable": Decimal(row["ledger_profit_exact"]) > 0,
                "observed_at": finished.isoformat(),
                "directory_scope": dict(scope),
                "directory_pages": len(pages),
                "reviewed_notices": len(manifest["candidates"]),
                "coverage_assumption": "listed_manager_directory_contains_relevant_share_class_notices",
            }
    except (
        OSError,
        sqlite3.Error,
        ValueError,
        KeyError,
        TypeError,
        ArithmeticError,
        StopIteration,
        AttributeError,
        RuntimeError,
    ) as exc:
        return {
            **result,
            "reason": "local_evidence_unavailable",
            "detail": f"{type(exc).__name__}: {exc}",
        }
