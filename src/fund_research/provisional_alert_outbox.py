"""持久化模拟账本暂定胜率的跨阈值事件和必要修订。

record_observation 接收同一账本视图的 workflow 审计结果，复用暂定胜率判定并在
SQLite 写事务中保存批次身份、最新观察和提醒事件；达到门槛后持续达标只产生一次事件。
record_live_observation 在周期锁内读取真实本地模拟账本审计并登记结果，供日常入口使用。
已计入的批次发生金额或关联变化时生成修订；再次达标可生成新事件。结果使用本地
模拟账本和调用方提供的审计，独立来源及公司行为覆盖保持未知。
pending_events 读取待处理事件，acknowledge_event 记录调用方确认；确认仅表示调用方
处理该事件，用户是否收到消息由外部投递渠道确认。并发调用由 SQLite 序列化，状态与
事件共同提交；本模块不执行行情获取、实际交易或消息发送。
"""

import hashlib
import json
import sqlite3
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from fund_research.daily_run_decision import _canonical_decimal
from fund_research.provisional_workflow_win_rate import decide_provisional_win_rate


def _json(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _connect(path):
    db = sqlite3.connect(Path(path), timeout=10, isolation_level=None)
    db.execute("PRAGMA foreign_keys = ON")
    db.execute("PRAGMA synchronous = FULL")
    db.execute("BEGIN IMMEDIATE")
    db.execute(
        "CREATE TABLE IF NOT EXISTS alert_state ("
        "account TEXT PRIMARY KEY, eligible INTEGER NOT NULL CHECK (eligible IN (0, 1)), "
        "snapshot TEXT NOT NULL, decision TEXT NOT NULL)"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS alert_events ("
        "seq INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT NOT NULL UNIQUE, "
        "account TEXT NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL, "
        "acknowledged INTEGER NOT NULL DEFAULT 0 CHECK (acknowledged IN (0, 1)))"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS alert_cohorts ("
        "event_id TEXT PRIMARY KEY REFERENCES alert_events(event_id), "
        "original_snapshot TEXT NOT NULL, snapshot TEXT NOT NULL)"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS alert_reported_snapshots ("
        "snapshot_hash TEXT PRIMARY KEY, snapshot TEXT NOT NULL)"
    )
    return db


def _snapshot(audit, decision):
    included = {item["buy_order_id"] for item in decision["included"]}
    snapshot = {}
    for batch in audit["batches"]:
        if batch["buy_order_id"] in included:
            identity = batch["identity"]
            snapshot[batch["buy_order_id"]] = {
                "fund_code": batch["fund_code"],
                "profit": _canonical_decimal(Decimal(batch["ledger_profit_exact"])),
                "buy": identity["buy"],
                "sales": sorted(identity["sales"], key=lambda sale: sale["order_id"]),
            }
    return snapshot


def _cohort_counts(snapshot):
    known = [Decimal(value["profit"]) for value in snapshot.values() if value is not None]
    return {
        "original_size": len(snapshot),
        "known": len(known),
        "unavailable": len(snapshot) - len(known),
        "profitable": sum(value > 0 for value in known),
        "zero_profit": sum(value == 0 for value in known),
        "negative_profit": sum(value < 0 for value in known),
    }


def record_observation(path, audit):
    """原子记录一次有效审计，并返回本次产生的事件；无效输入保持已有状态。"""
    decision = decide_provisional_win_rate(audit)
    snapshot = _snapshot(audit, decision)
    # 允许审计对象使用 datetime，同时固定内容表示供后续对照。
    snapshot = json.loads(json.dumps(snapshot, default=lambda value: value.isoformat()))
    db = _connect(path)
    try:
        row = db.execute(
            "SELECT eligible, snapshot, decision FROM alert_state WHERE account = ?",
            (decision["account_id"],),
        ).fetchone()
        previous_eligible = bool(row[0]) if row else False
        previous_snapshot = json.loads(row[1]) if row else {}
        if row:
            previous_decision = json.loads(row[2])
            observed_at = datetime.fromisoformat(decision["observed_at"])
            previous_at = datetime.fromisoformat(previous_decision["observed_at"])
            if observed_at < previous_at:
                raise ValueError("observation precedes latest alert state")
            if observed_at == previous_at and (
                snapshot != previous_snapshot or decision != previous_decision
            ):
                raise ValueError("conflicting observations at the same time")
        eligible = decision["provisional_alert_eligible"]
        snapshot_json = _json(snapshot)
        snapshot_hash = hashlib.sha256(snapshot_json.encode()).hexdigest()
        seen = db.execute(
            "SELECT snapshot FROM alert_reported_snapshots WHERE snapshot_hash = ?",
            (snapshot_hash,),
        ).fetchone()
        if seen and seen[0] != snapshot_json:
            raise ValueError("alert snapshot identity conflict")
        cohorts = db.execute(
            "SELECT event_id, snapshot FROM alert_cohorts ORDER BY event_id"
        ).fetchall()
        revisions = []
        for old_event_id, old_snapshot in cohorts:
            old_snapshot = json.loads(old_snapshot)
            if any(snapshot.get(key) != value for key, value in old_snapshot.items()):
                updated = {key: snapshot.get(key) for key in old_snapshot}
                revisions.append(
                    {
                        "event_id": old_event_id,
                        "before": _cohort_counts(old_snapshot),
                        "after": _cohort_counts(updated),
                        "changes": [
                            {
                                "buy_order_id": key,
                                "before": old_snapshot[key],
                                "after": updated[key],
                            }
                            for key in sorted(old_snapshot)
                            if old_snapshot[key] != updated[key]
                        ],
                    }
                )
                db.execute(
                    "UPDATE alert_cohorts SET snapshot = ? WHERE event_id = ?",
                    (_json(updated), old_event_id),
                )

        events = []

        def append_event(kind, corrections):
            sample = decision["sample"]
            payload = {
                "schema": "provisional_workflow_alert_v1",
                "account_id": decision["account_id"],
                "kind": kind,
                "observed_at": decision["observed_at"],
                "provisional_alert_eligible": eligible,
                "sample": sample,
                "scope": decision["scope"],
                "limits": decision["limits"],
                "delivery_status": "unknown",
                "corrected_event_ids": [item["event_id"] for item in corrections],
                "corrections": corrections,
            }
            next_seq = db.execute("SELECT COALESCE(MAX(seq), 0) + 1 FROM alert_events").fetchone()[
                0
            ]
            event_id = hashlib.sha256(_json([next_seq, payload, snapshot]).encode()).hexdigest()
            db.execute(
                "INSERT INTO alert_events (event_id, account, kind, payload) VALUES (?, ?, ?, ?)",
                (event_id, decision["account_id"], kind, _json(payload)),
            )
            event = {"event_id": event_id, **payload}
            events.append(event)
            return event_id

        if revisions:
            correction_id = append_event("correction", revisions)
            db.execute(
                "INSERT INTO alert_cohorts (event_id, original_snapshot, snapshot) VALUES (?, ?, ?)",
                (correction_id, snapshot_json, snapshot_json),
            )
        if not previous_eligible and eligible and not seen:
            event_id = append_event("threshold_crossed", [])
            db.execute(
                "INSERT INTO alert_cohorts (event_id, original_snapshot, snapshot) VALUES (?, ?, ?)",
                (event_id, snapshot_json, snapshot_json),
            )
        if events and eligible:
            db.execute(
                "INSERT OR IGNORE INTO alert_reported_snapshots (snapshot_hash, snapshot) VALUES (?, ?)",
                (snapshot_hash, snapshot_json),
            )
        db.execute(
            "INSERT INTO alert_state (account, eligible, snapshot, decision) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(account) DO UPDATE SET eligible=excluded.eligible, "
            "snapshot=excluded.snapshot, decision=excluded.decision",
            (decision["account_id"], int(eligible), _json(snapshot), _json(decision)),
        )
        db.commit()
        return {"decision": decision, "event": events[0] if events else None, "events": events}
    except BaseException:
        db.rollback()
        raise
    finally:
        db.close()


def record_live_observation(session):
    """在项目周期锁内读取当前模拟账本并持久化本次暂定提醒决策。"""
    from fund_research.workflow_proof_audit import audit_proven_workflow

    with session.lock:
        audit = audit_proven_workflow(session, "sentiment")
        return record_observation(session.root / "provisional-alerts.sqlite3", audit)


def pending_events(path):
    """按提交顺序返回未由调用方确认处理的事件。"""
    db = _connect(path)
    try:
        rows = db.execute(
            "SELECT event_id, payload FROM alert_events WHERE acknowledged = 0 ORDER BY seq"
        ).fetchall()
        db.commit()
        return [{"event_id": event_id, **json.loads(payload)} for event_id, payload in rows]
    finally:
        db.close()


def acknowledge_event(path, event_id):
    """记录调用方已处理指定事件，重复确认安全；不存在的身份报错。"""
    db = _connect(path)
    try:
        changed = db.execute(
            "UPDATE alert_events SET acknowledged = 1 WHERE event_id = ?", (event_id,)
        ).rowcount
        if changed != 1:
            raise ValueError("unknown alert event")
        db.commit()
    except BaseException:
        db.rollback()
        raise
    finally:
        db.close()
