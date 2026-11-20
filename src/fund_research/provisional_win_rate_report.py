# 功能概述：为主模拟账户提供最近一次已保存胜率观察的只读摘要。
# 主要职责：read_saved_win_rate 读取提醒库中的状态、批次快照及待处理事件数，
# 校对已完成批次、净盈利和阈值，返回观测时间及各类待处理数量。
# 代码库关系：消费 provisional_alert_outbox.record_observation 的 SQLite 表；
# 结果供本地看板使用，胜率口径由 provisional_workflow_win_rate 定义。
# 输入输出与副作用：只打开已有 SQLite 库并执行只读事务，不创建库或事件；
# 当前账户状态、外部来源与公司行为覆盖不由此报告重新核验。

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

_SAMPLE_KEYS = (
    "completed_associated",
    "profitable",
    "zero_profit",
    "negative_profit",
    "holding",
    "pending_payment",
    "unresolved",
    "completed_identity_unknown",
    "completed_cycle_order_unknown",
)


def read_saved_win_rate(path, *, now=None):
    """读取已登记的主账户观察；错误、缺失和未来时间分别保留状态。"""
    common = {
        "schema": "saved_provisional_win_rate_report_v1",
        "account_id": "sentiment",
        "scope": "last_saved_local_observation",
        "current_account_reverified": False,
        "main_account_win_rate": True,
        "alert_delivery_authentication": "unknown",
    }
    try:
        checked = now if now is not None else datetime.now(timezone.utc)
        if (
            not isinstance(checked, datetime)
            or checked.tzinfo is None
            or checked.utcoffset() is None
        ):
            raise ValueError("aware observation time required")
        path = Path(path)
        if path.is_symlink():
            raise ValueError("alert store symlink unavailable")
        if not path.is_file():
            return {**common, "status": "waiting", "reason": "saved_observation_unavailable"}
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("BEGIN")
            try:
                row = db.execute(
                    "SELECT eligible,snapshot,decision FROM alert_state WHERE account=?",
                    ("sentiment",),
                ).fetchone()
                if row is None:
                    return {
                        **common,
                        "status": "waiting",
                        "reason": "saved_observation_unavailable",
                    }
                pending = db.execute(
                    "SELECT COUNT(*) FROM alert_events WHERE account=? AND acknowledged=0",
                    ("sentiment",),
                ).fetchone()[0]
            finally:
                db.rollback()
        eligible, raw_snapshot, raw_decision = row
        snapshot, decision = json.loads(raw_snapshot), json.loads(raw_decision)
        if (
            not isinstance(snapshot, dict)
            or not isinstance(decision, dict)
            or decision.get("schema") != "provisional_workflow_win_rate_v1"
            or decision.get("account_id") != "sentiment"
            or decision.get("scope") != "registered_simulated_ledger"
            or decision.get("alert_authorized") is not False
            or decision.get("threshold")
            != {"minimum_completed": 20, "strictly_more_than_half": True}
            or type(eligible) is not int
            or eligible not in (0, 1)
        ):
            raise ValueError("saved decision identity unavailable")
        sample = decision["sample"]
        if (
            not isinstance(sample, dict)
            or set(sample) != set(_SAMPLE_KEYS)
            or any(type(sample[key]) is not int or sample[key] < 0 for key in _SAMPLE_KEYS)
        ):
            raise ValueError("saved sample unavailable")
        included = decision["included"]
        if not isinstance(included, list) or any(not isinstance(item, dict) for item in included):
            raise ValueError("saved batch list unavailable")
        identities = [item["buy_order_id"] for item in included]
        if len(set(identities)) != len(identities) or set(identities) != set(snapshot):
            raise ValueError("saved batch identity mismatch")
        excluded = decision["excluded"]
        categories = (
            "holding",
            "pending_payment",
            "unresolved",
            "completed_identity_unknown",
            "completed_cycle_order_unknown",
        )
        if (
            not isinstance(excluded, list)
            or any(
                not isinstance(item, dict) or item.get("category") not in categories
                for item in excluded
            )
            or any(
                sum(item["category"] == key for item in excluded) != sample[key]
                for key in categories
            )
        ):
            raise ValueError("saved excluded counts mismatch")
        profits = []
        for item in included:
            saved = snapshot[item["buy_order_id"]]
            amount = Decimal(item["ledger_profit_exact"])
            if (
                not isinstance(saved, dict)
                or not amount.is_finite()
                or not Decimal(saved["profit"]).is_finite()
                or amount != Decimal(saved["profit"])
                or item["fund_code"] != saved["fund_code"]
            ):
                raise ValueError("saved batch amount mismatch")
            profits.append(amount)
        total, wins = len(profits), sum(value > 0 for value in profits)
        zero, loss = sum(value == 0 for value in profits), sum(value < 0 for value in profits)
        expected = total >= 20 and wins * 2 > total
        observed = datetime.fromisoformat(decision["observed_at"])
        if (
            observed.tzinfo is None
            or observed.utcoffset() is None
            or observed > checked
            or sample["completed_associated"] != total
            or sample["profitable"] != wins
            or sample["zero_profit"] != zero
            or sample["negative_profit"] != loss
            or type(decision["provisional_alert_eligible"]) is not bool
            or decision["provisional_alert_eligible"] != expected
            or bool(eligible) != expected
            or not isinstance(decision.get("limits"), dict)
        ):
            raise ValueError("saved observation inconsistent")
        return {
            **common,
            "status": "observed",
            "observed_at": observed.isoformat(),
            "checked_at": checked.isoformat(),
            "sample": sample,
            "minimum_completed": 20,
            "provisional_alert_eligible": expected,
            "pending_alert_events": pending,
            "limits": decision["limits"],
        }
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, InvalidOperation) as exc:
        return {
            **common,
            "status": "unknown",
            "reason": "saved_observation_invalid",
            "detail": str(exc),
        }
