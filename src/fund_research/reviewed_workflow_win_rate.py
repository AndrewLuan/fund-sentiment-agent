# 功能概述：汇总主账户已关联模拟买入批次的暂定胜率和本机公告复核情况。
# 主要职责：在同一周期锁中复用 workflow 审计、逐批公告复核与既有暂定提醒 outbox。
# 代码库关系：为调用方提供独立入口；每笔结果保留覆盖假设、未知原因和观察时间。
# 输入输出与副作用：读取模拟账户和捕获文件；仅显式要求时写入既有暂定提醒 outbox。

from decimal import Decimal

from .corporate_action_review import _digest
from .daily_supervision import read_account_snapshots
from .paper import _instant
from .provisional_alert_outbox import record_observation
from .provisional_workflow_win_rate import decide_provisional_win_rate
from .trade_success_reviewed_scope import inspect_reviewed_batch
from .workflow_proof_audit import audit_proven_workflow


def inspect_reviewed_workflow(session, evidence_by_buy, *, record_provisional=False):
    """复核可计入的主账户批次；调用方按买单 ID 提供 scope 和 capture_refs。"""
    if not isinstance(evidence_by_buy, dict) or type(record_provisional) is not bool:
        raise ValueError("invalid evidence mapping or record flag")
    with session.lock, session.ledger.lock:
        audit = audit_proven_workflow(session, "sentiment")
        decision = decide_provisional_win_rate(audit)
        before = read_account_snapshots(session.paper.path, "sentiment")["state"]
        rows = []
        for item in decision["included"]:
            buy_id = item["buy_order_id"]
            evidence = evidence_by_buy.get(buy_id)
            if not isinstance(evidence, dict) or set(evidence) != {"scope", "capture_refs"}:
                checked = {"status": "unknown", "reason": "evidence_not_supplied"}
            else:
                checked = inspect_reviewed_batch(session, buy_order_id=buy_id, **evidence)
            observed = _instant(session.clock())
            if observed < _instant(audit["observed_at"]):
                raise ValueError("clock moved backwards during workflow inspection")
            if checked.get("status") == "locally_reviewed":
                checked_at = _instant(checked["observed_at"])
                if checked_at < _instant(audit["observed_at"]) or checked_at > observed:
                    raise ValueError("batch observation outside workflow inspection")
                if (
                    checked.get("fund_code") != item["fund_code"]
                    or checked.get("buy_order_id") != buy_id
                    or Decimal(checked["profit_exact"]) != Decimal(item["ledger_profit_exact"])
                ):
                    checked = {"status": "unknown", "reason": "batch_audit_mismatch"}
            rows.append({**item, "review": checked, "checked_at": observed.isoformat()})
        after = read_account_snapshots(session.paper.path, "sentiment")["state"]
        finished = _instant(session.clock())
        if _digest(before) != _digest(after) or finished < _instant(audit["observed_at"]):
            raise ValueError("account or clock changed during workflow inspection")
        reviewed = [row for row in rows if row["review"].get("status") == "locally_reviewed"]
        profits = [Decimal(row["ledger_profit_exact"]) for row in reviewed]
        wins = sum(value > 0 for value in profits)
        output = {
            "schema": "reviewed_workflow_win_rate_v1",
            "account_id": "sentiment",
            "observed_at": finished.isoformat(),
            "provisional": decision,
            "reviewed_subset": {
                "completed": len(profits),
                "profitable": wins,
                "zero_profit": sum(value == 0 for value in profits),
                "negative_profit": sum(value < 0 for value in profits),
                "threshold_met": len(profits) >= 20 and 2 * wins > len(profits),
            },
            "unknown_count": len(rows) - len(reviewed),
            "batches": rows,
            "coverage": "locally_reviewed_subset_with_explicit_assumptions",
            "formal_complete_return": False,
            "provisional_outbox": None,
        }
        if record_provisional:
            output["provisional_outbox"] = record_observation(
                session.root / "provisional-alerts.sqlite3", audit
            )
        return output
