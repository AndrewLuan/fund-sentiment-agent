# 功能概述：记录原生运行子会话的日常阶段和恢复线索，不执行金融业务。
# 主要职责：start_run 固定运行身份；start_stage 和 finish_stage 以 SQLite 事务登记
# 真实本地时钟下的阶段尝试；inspect_run 重验已有周期、采集汇合并展示下一步。
# 代码库关系：复用 forward_cycle_registry、collection_dispatch 和会话周期锁，
# 用现有 SQLite 即时事务模式保存声明；业务证明由对应入口独立核验。
# 输入输出与副作用：只写会话目录的进度库；失败、未完成和逾期保留，重复调用不重做
# 订单；本地时钟、调用方声明及最终提交的独立持久时间均保持各自的认证边界。

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from . import collection_dispatch, forward_cycle_registry
from .paper import _instant

_DATABASE = "workflow-progress.sqlite3"
_SCOPES = {
    "collection": "global",
    "prediction": "fund",
    "application": "fund",
    "refresh": "global",
    "shadow": "either",
    "research": "either",
    "alert": "global",
}
_TIMED = {"collection", "prediction", "application"}
_OUTCOMES = {"success", "missing", "failed", "unknown"}


def _json(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _clock(session):
    return _instant(session.clock())


def _text(value, label):
    if not isinstance(value, str) or not value or value.strip() != value or len(value) > 256:
        raise ValueError(f"invalid {label}")
    return value


def _connect(session, *, create):
    path = Path(session.root) / _DATABASE
    if path.is_symlink():
        raise ValueError("workflow progress path is a symlink")
    if not create and not path.is_file():
        raise ValueError("workflow progress unavailable")
    db = sqlite3.connect(path, timeout=10, isolation_level=None)
    try:
        db.execute("PRAGMA synchronous = FULL")
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("BEGIN IMMEDIATE")
        if create:
            db.execute(
                "CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, kind TEXT NOT NULL, "
                "slot TEXT NOT NULL, payload TEXT NOT NULL, UNIQUE(kind, slot))"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS attempts (run_id TEXT NOT NULL, stage TEXT NOT NULL, "
                "scope TEXT NOT NULL, attempt_key TEXT NOT NULL, started_at TEXT NOT NULL, "
                "outcome TEXT, completed_at TEXT, refs TEXT, detail TEXT, recovery TEXT, "
                "PRIMARY KEY (run_id, stage, scope, attempt_key), "
                "FOREIGN KEY(run_id) REFERENCES runs(run_id))"
            )
        return db
    except BaseException:
        db.close()
        raise


def _run(db, run_id):
    row = db.execute("SELECT payload FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    if row is None:
        raise ValueError("workflow run unavailable")
    run = json.loads(row[0])
    identity = {k: v for k, v in run.items() if k not in ("run_id", "started_at")}
    if run.get("run_id") != run_id or _digest(identity) != run_id:
        raise ValueError("workflow run identity mismatch")
    return run


def _cycle(session, run):
    result = forward_cycle_registry.read_cycle(session.ledger, run["cycle_id"])
    context = result["context"]
    if (
        sorted(context["funds"]) != run["funds"]
        or context["target_nav_date"] != run["target_nav_date"]
        or _instant(context["deadline"]) != _instant(run["deadline"])
    ):
        raise ValueError("workflow cycle identity changed")
    return result


def start_run(session, *, kind, slot, cycle_id=None):
    """固定一次预测或刷新运行；slot 是调用方指定的稳定调度身份。"""
    if kind not in {"forecast", "refresh"}:
        raise ValueError("invalid workflow run kind")
    slot = _text(slot, "workflow slot")
    with session.lock, session.ledger.lock:
        now = _clock(session)
        codes = sorted(session.funds)
        if not codes or any(re.fullmatch(r"[0-9]{6}", code) is None for code in codes):
            raise ValueError("invalid workflow funds")
        if kind == "forecast":
            cycle = forward_cycle_registry.read_cycle(session.ledger, cycle_id)
            context = cycle["context"]
            if sorted(context["funds"]) != codes:
                raise ValueError("workflow cycle funds differ")
            target, deadline = context["target_nav_date"], _instant(context["deadline"])
            identity = dict(
                kind=kind,
                slot=slot,
                funds=codes,
                cycle_id=cycle_id,
                target_nav_date=target,
                deadline=deadline.isoformat(),
            )
        else:
            if cycle_id is not None:
                raise ValueError("refresh run cannot bind forecast cycle")
            identity = dict(
                kind=kind,
                slot=slot,
                funds=codes,
                cycle_id=None,
                target_nav_date=None,
                deadline=None,
            )
        run_id = _digest(identity)
        with closing(_connect(session, create=True)) as db:
            row = db.execute(
                "SELECT run_id, payload FROM runs WHERE kind = ? AND slot = ?", (kind, slot)
            ).fetchone()
            if row:
                if row[0] != run_id or _run(db, run_id) != json.loads(row[1]):
                    raise ValueError("workflow slot already bound")
                db.commit()
                return {**json.loads(row[1]), "created": False}
            finish = _clock(session)
            if finish < now:
                raise ValueError("workflow clock moved backwards")
            if kind == "forecast" and finish > deadline:
                raise ValueError("workflow forecast deadline passed")
            run = {**identity, "run_id": run_id, "started_at": now.isoformat()}
            db.execute("INSERT INTO runs VALUES (?, ?, ?, ?)", (run_id, kind, slot, _json(run)))
            db.commit()
            return {**run, "created": True}


def _stage_scope(run, stage, fund_code, subject):
    if stage not in _SCOPES:
        raise ValueError("invalid workflow stage")
    if (stage in _TIMED) != (run["kind"] == "forecast") and stage in _TIMED | {"refresh"}:
        raise ValueError("stage does not match workflow kind")
    scope_kind = _SCOPES[stage]
    if scope_kind == "global" and fund_code is not None:
        raise ValueError("global stage cannot specify fund")
    if scope_kind == "fund" and fund_code is None:
        raise ValueError("fund stage requires fund")
    if fund_code is not None and fund_code not in run["funds"]:
        raise ValueError("workflow fund unavailable")
    if (
        stage in {"collection", "prediction", "application", "refresh", "alert"}
        and subject is not None
    ):
        raise ValueError("stage cannot specify subject")
    if subject is not None:
        _text(subject, "stage subject")
    return _json([fund_code, subject])


def start_stage(
    session, run_id, *, stage, attempt_key, fund_code=None, subject=None, recovery=None
):
    """登记一次尝试；未完成尝试须先核实并结束，避免自动重放副作用。"""
    _text(attempt_key, "attempt key")
    with session.lock, session.ledger.lock, closing(_connect(session, create=False)) as db:
        now = _clock(session)
        run = _run(db, run_id)
        scope = _stage_scope(run, stage, fund_code, subject)
        rows = db.execute(
            "SELECT attempt_key, started_at, outcome, completed_at, refs, detail FROM attempts "
            "WHERE run_id=? AND stage=? AND scope=? ORDER BY rowid",
            (run_id, stage, scope),
        ).fetchall()
        existing = next((row for row in rows if row[0] == attempt_key), None)
        if existing:
            db.commit()
            return {
                "started_at": existing[1],
                "outcome": existing[2] or "unknown",
                "created": False,
            }
        if rows and rows[-1][2] is None:
            raise ValueError("unfinished stage requires recovery")
        if rows and rows[-1][2] == "success":
            raise ValueError("completed stage cannot be restarted")
        if rows:
            if (
                not isinstance(recovery, dict)
                or set(recovery) != {"assessment", "reference"}
                or recovery["assessment"] not in {"side_effect_absent", "same_idempotent_request"}
            ):
                raise ValueError("explicit recovery assessment required")
            _text(recovery["reference"], "recovery reference")
        elif recovery is not None:
            raise ValueError("recovery requires a previous attempt")
        if run["kind"] == "forecast":
            _cycle(session, run)
            if stage in _TIMED and now > _instant(run["deadline"]):
                raise ValueError("workflow stage deadline passed")
        if rows and now < _instant(rows[-1][3]):
            raise ValueError("workflow clock moved backwards")
        finish = _clock(session)
        if now < _instant(run["started_at"]) or finish < now:
            raise ValueError("workflow clock moved backwards")
        if run["kind"] == "forecast" and stage in _TIMED and finish > _instant(run["deadline"]):
            raise ValueError("workflow stage deadline passed")
        db.execute(
            "INSERT INTO attempts VALUES (?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, ?)",
            (
                run_id,
                stage,
                scope,
                attempt_key,
                now.isoformat(),
                _json(recovery) if recovery else None,
            ),
        )
        db.commit()
        return {"started_at": now.isoformat(), "outcome": "unknown", "created": True}


def finish_stage(
    session,
    run_id,
    *,
    stage,
    attempt_key,
    outcome,
    refs=None,
    detail=None,
    fund_code=None,
    subject=None,
):
    """记录子会话的实际声明；结果本身不认证业务成功。"""
    if outcome not in _OUTCOMES:
        raise ValueError("invalid workflow stage outcome")
    _text(attempt_key, "attempt key")
    if refs is None:
        refs = {}
    if not isinstance(refs, dict):
        raise ValueError("workflow refs must be a dictionary")
    refs_json = _json(refs)
    if detail is not None:
        _text(detail, "workflow detail")
    with session.lock, session.ledger.lock, closing(_connect(session, create=False)) as db:
        now = _clock(session)
        run = _run(db, run_id)
        scope = _stage_scope(run, stage, fund_code, subject)
        row = db.execute(
            "SELECT started_at, outcome, completed_at, refs, detail FROM attempts "
            "WHERE run_id=? AND stage=? AND scope=? AND attempt_key=?",
            (run_id, stage, scope, attempt_key),
        ).fetchone()
        if row is None:
            raise ValueError("workflow stage attempt unavailable")
        if row[1] is not None:
            if (row[1], row[3], row[4]) != (outcome, refs_json, detail):
                raise ValueError("workflow stage result conflicts")
            db.commit()
            return {"outcome": outcome, "completed_at": row[2], "created": False}
        if now < _instant(row[0]) or _clock(session) < now:
            raise ValueError("workflow clock moved backwards")
        db.execute(
            "UPDATE attempts SET outcome=?, completed_at=?, refs=?, detail=? "
            "WHERE run_id=? AND stage=? AND scope=? AND attempt_key=?",
            (outcome, now.isoformat(), refs_json, detail, run_id, stage, scope, attempt_key),
        )
        db.commit()
        return {"outcome": outcome, "completed_at": now.isoformat(), "created": True}


def inspect_run(session, run_id):
    """只读阶段声明与恢复状态，重新检查周期和可识别的采集引用。"""
    with session.lock, session.ledger.lock, closing(_connect(session, create=False)) as db:
        now = _clock(session)
        run = _run(db, run_id)
        cycle_status = "not_applicable"
        if run["kind"] == "forecast":
            try:
                _cycle(session, run)
                cycle_status = "verified"
            except (ValueError, OSError, KeyError, TypeError):
                cycle_status = "unknown"
        rows = db.execute(
            "SELECT stage, scope, attempt_key, started_at, outcome, completed_at, refs, detail, recovery "
            "FROM attempts WHERE run_id=? ORDER BY rowid",
            (run_id,),
        ).fetchall()
        stages = []
        for stage, scope, key, started, outcome, completed, refs, detail, recovery in rows:
            fund, subject = json.loads(scope)
            references = json.loads(refs) if refs else {}
            timing = (
                "unknown"
                if completed is None
                else (
                    "late"
                    if run["deadline"]
                    and stage in _TIMED
                    and _instant(completed) > _instant(run["deadline"])
                    else "on_time"
                    if stage in _TIMED
                    else "not_applicable"
                )
            )
            verification = "caller_declared"
            if stage == "collection" and isinstance(references.get("dispatch_id"), str):
                try:
                    summary = collection_dispatch.summarize_dispatch(
                        session.ledger, references["dispatch_id"]
                    )
                    verification = "dispatch_read" if summary else "unknown"
                except (ValueError, OSError, KeyError, TypeError):
                    verification = "unknown"
            stages.append(
                dict(
                    stage=stage,
                    fund_code=fund,
                    subject=subject,
                    attempt_key=key,
                    started_at=started,
                    completed_at=completed,
                    outcome=outcome or "unknown",
                    refs=references,
                    detail=detail,
                    recovery=json.loads(recovery) if recovery else None,
                    recovery_authentication="caller_declared" if recovery else "not_applicable",
                    timing=timing,
                    timing_authentication="local_clock_commit_time_unknown",
                    evidence_status=verification,
                    dispatch_cycle_binding="unknown" if stage == "collection" else "not_applicable",
                )
            )
        expected = (
            (
                [("collection", None)]
                + [
                    (stage, fund)
                    for fund in run["funds"]
                    for stage in ("prediction", "application")
                ]
            )
            if run["kind"] == "forecast"
            else [(stage, None) for stage in ("refresh", "shadow", "research", "alert")]
        )
        next_steps = []
        for stage, fund in expected:
            found = [
                item for item in stages if item["stage"] == stage and item["fund_code"] == fund
            ]
            if not found:
                expired = run["deadline"] and stage in _TIMED and now > _instant(run["deadline"])
                state = "expired_missing" if expired else "missing"
                recommendation = "retain_missing" if expired else "start"
            else:
                latest = found[-1]
                state = latest["outcome"] if latest["completed_at"] else "unknown"
                if latest["timing"] == "late":
                    state, recommendation = "late", "retain_late_result"
                else:
                    recommendation = (
                        "verify_business_result" if state == "success" else "inspect_before_retry"
                    )
            next_steps.append(
                {
                    "stage": stage,
                    "fund_code": fund,
                    "state": state,
                    "recommendation": recommendation,
                }
            )
        if cycle_status == "verified":
            try:
                _cycle(session, run)
            except (ValueError, OSError, KeyError, TypeError):
                cycle_status = "unknown"
        if _clock(session) < now:
            raise ValueError("workflow clock moved backwards")
        db.commit()
        return dict(
            run=run,
            observed_at=now.isoformat(),
            cycle_status=cycle_status,
            stages=stages,
            next_steps=next_steps,
            unfinished=[x for x in stages if x["completed_at"] is None],
            independent_time_authentication="unknown",
            result_authentication="caller_declared",
        )
