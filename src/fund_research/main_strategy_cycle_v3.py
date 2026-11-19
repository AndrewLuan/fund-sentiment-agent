# 功能概述：为已准备的 v2 周期登记独立 V3 策略 sidecar 和主库目标日唯一占位。
# 主要职责：register_waiting_sidecar 事前固定计划、账户、v2 上下文和本机写后观察；
# read_waiting_sidecar 只读复核证明、占位和 v2 关系，中断或未知状态不会补造时点。
# 代码库关系：复用 main_strategy_policy、forward_cycle_registry、Ledger 和 PaperStore；
# 唯一表只约束本模块登记，既有交易入口尚未接入，评价 adapter 也尚未授权策略。
# 输入输出与副作用：只写本地账本及主库占位表，不创建预测、建议、订单或策略切换。
# SQLite 与 Ledger 的提交不是同一事务；未完成阶段保留 unknown，独立时钟和最终层持久性未知。
# waiting 仅表示当前可见本机记录满足检查；账本及备用数据库同时写失败时，
# 后续读取不能证明先前失败已解决，跨重启恢复认证保持未知。

import hashlib
import sqlite3
import types
from contextlib import closing
from copy import deepcopy
from pathlib import Path

from pydantic import BaseModel

from . import forward_cycle_registry as cycles
from . import local_event_proofs as proofs
from . import main_strategy_policy as plans
from . import paired_portfolio_protocol as directories
from .paper import _instant

_EVENTS = "main_strategy_cycle_v3_events"
_OBSERVATIONS = "main_strategy_cycle_v3_observations"
_FINALS = "main_strategy_cycle_v3_final_observations"
_ACKS = "main_strategy_cycle_v3_claim_observations"
_COMPLETIONS = "main_strategy_cycle_v3_commit_observations"
_CONFIRMATIONS = "main_strategy_cycle_v3_commit_confirmations"
_CONFIRMATION_OBSERVATIONS = "main_strategy_cycle_v3_confirmation_observations"
_UNCERTAINTIES = "main_strategy_cycle_v3_uncertainties"
_TABLE = "main_strategy_cycle_v3_claims"
_SCHEMA = "main_strategy_cycle_sidecar_v3"
_SCOPE = "main_strategy_cycle_v3"
_LOADED_SOURCE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
_CYCLE_CLASS = cycles.CycleContextV2
_CYCLE_VALIDATOR = _CYCLE_CLASS.__pydantic_validator__
_CYCLE_SERIALIZER = _CYCLE_CLASS.__pydantic_serializer__
_BASE_VALIDATE = BaseModel.model_validate.__func__
_BASE_DUMP = BaseModel.model_dump
_DDL = (
    "CREATE TABLE main_strategy_cycle_v3_claims ("
    "account_id TEXT NOT NULL, target_nav_date TEXT NOT NULL, "
    "sidecar_id TEXT NOT NULL UNIQUE, base_cycle_id TEXT NOT NULL, "
    "event_sha256 TEXT NOT NULL, created_at TEXT NOT NULL, "
    "state TEXT NOT NULL, ack_sha256 TEXT, witnessed_at TEXT, "
    "PRIMARY KEY (account_id, target_nav_date))"
)


def _model_integrity():
    """检查 V2 模型及 Pydantic 校验、序列化绑定。"""
    if (
        cycles.CycleContextV2 is not _CYCLE_CLASS
        or _CYCLE_CLASS.__pydantic_validator__ is not _CYCLE_VALIDATOR
        or _CYCLE_CLASS.__pydantic_serializer__ is not _CYCLE_SERIALIZER
        or getattr(BaseModel.model_validate, "__func__", None) is not _BASE_VALIDATE
        or getattr(_CYCLE_CLASS.model_validate, "__func__", None) is not _BASE_VALIDATE
        or BaseModel.model_dump is not _BASE_DUMP
        or _CYCLE_CLASS.model_dump is not _BASE_DUMP
    ):
        raise ValueError("v2 cycle model identity changed")


def _context(value):
    """以捕获的 v2 验证器解析输入，复核模型与当前运行时绑定。"""
    _model_integrity()
    payload = (
        _CYCLE_SERIALIZER.to_python(value, mode="json")
        if isinstance(value, _CYCLE_CLASS)
        else deepcopy(value)
    )
    result = _CYCLE_VALIDATOR.validate_python(payload)
    _model_integrity()
    if type(result) is not _CYCLE_CLASS:
        raise ValueError("v2 cycle context unavailable")
    return result


def _sources():
    """校验载入函数与磁盘源码，记录本机实现身份。"""
    raw = Path(__file__).read_bytes()
    compiled = compile(raw, __file__, "exec")
    if hashlib.sha256(raw).hexdigest() != _LOADED_SOURCE:
        raise ValueError("v3 sidecar source changed after import")
    names = (
        "_model_integrity",
        "_context",
        "_sources",
        "_table",
        "_plan",
        "_records",
        "_claim",
        "_acknowledgements",
        "_pending_context",
        "_completions",
        "_confirmations",
        "_confirmation_observations",
        "_uncertainties",
        "_mark_uncertain",
        "_current_state",
        "_result",
        "register_waiting_sidecar",
        "read_waiting_sidecar",
    )
    for name in names:
        found = [
            item
            for item in compiled.co_consts
            if isinstance(item, types.CodeType) and item.co_name == name
        ]
        if len(found) != 1 or getattr(globals()[name], "__code__", None) != found[0]:
            raise ValueError("v3 sidecar loaded source differs")
    functions = {
        "cycle.context": cycles._cycle_context,
        "cycle.status": cycles.cycle_registration_status,
        "cycle.snapshot": cycles._snapshot,
        "cycle.method": cycles._method,
        "cycle.before_actions": cycles._before_actions,
        "cycle.accounts": cycles._verify_v2_accounts,
        "cycle.path": cycles._paper_path,
        "plan.records": plans._records,
        "plan.account": plans._account,
        "plan.connection": plans._connection_identity,
        "plan.source": plans._sources,
        "proofs.save": proofs._save,
        "proofs.records": proofs._records,
        "proofs.sync": proofs._sync,
        "directories.digest": directories._digest,
    }
    return {
        "module_sha256": _LOADED_SOURCE,
        "functions": {key: plans._function_identity(value) for key, value in functions.items()},
    }


_SOURCES_FUNCTION = _sources


def _table(db, *, create):
    found = db.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (_TABLE,)
    ).fetchone()
    if found is None:
        if not create:
            return False
        db.execute(_DDL)
        found = db.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (_TABLE,)
        ).fetchone()
    if (
        found is None
        or found[0] != _DDL
        or db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='trigger' AND tbl_name=? LIMIT 1", (_TABLE,)
        ).fetchone()
    ):
        raise ValueError("v3 sidecar claim table identity invalid")
    return True


def _plan(session, db, plan_id, context, now):
    events, observations, finals = plans._records(session.ledger, now)
    found = [row for row in events.values() if row["record_id"] == plan_id]
    if len(found) != 1:
        raise ValueError("main strategy plan unavailable")
    event = found[0]
    final = finals.get(event["event_id"])
    syncs = [
        row
        for row in session.ledger._read(plans._FINALS + "_sync_observations")
        if row["event_id"] == event["event_id"]
    ]
    if event["event_id"] not in observations or final is None or len(syncs) != 1:
        raise ValueError("main strategy plan observation unavailable")
    identity = event["identity"]
    spec = plans._parse_plan(identity["plan"])
    account = plans._account(session, db)
    context_payload = _CYCLE_SERIALIZER.to_python(context, mode="json")
    if (
        account != identity["account"]
        or context_payload["funds"] != account["policy"]["rules"]
        or context_payload["thresholds"]
        != {
            "buy_threshold": account["policy"]["buy_threshold"],
            "sell_threshold": account["policy"]["sell_threshold"],
        }
        or not _instant(spec.start_at)
        <= _instant(context.information_cutoff)
        < _instant(spec.end_at)
        or not _instant(syncs[0]["observed_at"]) < _instant(context.information_cutoff)
    ):
        raise ValueError("main strategy plan and v2 context do not match")
    return {
        "plan_id": plan_id,
        "strategy_id": identity["strategy_id"],
        "event_sha256": event["event_sha256"],
        "final_sha256": final["final_sha256"],
        "sync_sha256": syncs[0]["sync_observation_sha256"],
        "account": account,
    }


def _records(ledger, now):
    events, observations, finals = proofs._records(ledger, now, _EVENTS, _OBSERVATIONS, _FINALS)
    for event in events.values():
        identity = event["identity"]
        context = _context(identity["base_context"])
        payload = _CYCLE_SERIALIZER.to_python(context, mode="json")
        if (
            set(identity)
            != {
                "schema",
                "policy_id",
                "fund_code",
                "target_date",
                "decision",
                "base_cycle_id",
                "base_context",
                "plan",
                "source_identity",
                "activation_status",
            }
            or identity["activation_status"] != "waiting"
            or identity["schema"] != _SCHEMA
            or identity["policy_id"] != _SCOPE
            or identity["fund_code"] != "all"
            or identity["target_date"] != context.target_nav_date.isoformat()
            or identity["base_context"] != payload
            or identity["base_cycle_id"] != directories._digest(payload)
            or _instant(identity["decision"]["deadline"]) != _instant(context.deadline)
        ):
            raise ValueError("v3 sidecar identity invalid")
    return events, observations, finals


def _claim(db, account, target):
    return db.execute(
        "SELECT account_id,target_nav_date,sidecar_id,base_cycle_id,event_sha256,created_at,state,ack_sha256,witnessed_at "
        "FROM main_strategy_cycle_v3_claims WHERE account_id=? AND target_nav_date=?",
        (account, target),
    ).fetchone()


def _acknowledgements(ledger, events, now):
    rows = {}
    by_record = {event["record_id"]: event for event in events.values()}
    for row in ledger._read(_ACKS):
        event = by_record.get(row.get("sidecar_id"))
        sync = [
            item
            for item in ledger._read(_FINALS + "_sync_observations")
            if event is not None and item["event_id"] == event["event_id"]
        ]
        if (
            set(row) != {"sidecar_id", "event_sha256", "observed_at", "ack_sha256"}
            or event is None
            or row["sidecar_id"] in rows
            or row["event_sha256"] != event["event_sha256"]
            or len(sync) != 1
            or _instant(row["observed_at"]) < _instant(sync[0]["observed_at"])
            or row["ack_sha256"]
            != directories._digest(
                {key: value for key, value in row.items() if key != "ack_sha256"}
            )
            or _instant(row["observed_at"]) > now
            or _instant(row["observed_at"]) >= _instant(event["identity"]["decision"]["deadline"])
        ):
            raise ValueError("v3 sidecar claim observation invalid")
        rows[row["sidecar_id"]] = row
    return rows


def _completions(ledger, events, acks, now):
    """读取第二次主库提交后观察；中断记录保持未知。"""
    result = {}
    by_record = {item["record_id"]: item for item in events.values()}
    for row in ledger._read(_COMPLETIONS):
        event = by_record.get(row.get("sidecar_id"))
        ack = acks.get(row.get("sidecar_id"))
        if (
            set(row)
            != {
                "sidecar_id",
                "event_sha256",
                "ack_sha256",
                "witnessed_at",
                "observed_at",
                "completion_sha256",
            }
            or event is None
            or ack is None
            or row["sidecar_id"] in result
            or row["event_sha256"] != event["event_sha256"]
            or row["ack_sha256"] != ack["ack_sha256"]
            or row["completion_sha256"]
            != directories._digest({k: v for k, v in row.items() if k != "completion_sha256"})
            or not _instant(ack["observed_at"])
            <= _instant(row["witnessed_at"])
            <= _instant(row["observed_at"])
            <= now
            or _instant(row["observed_at"]) >= _instant(event["identity"]["decision"]["deadline"])
        ):
            raise ValueError("v3 sidecar completion observation invalid")
        result[row["sidecar_id"]] = row
    return result


def _confirmations(ledger, completions, events, now):
    """读取完成观察同步之后的独立本机时间，记录最终层持久性未知。"""
    result = {}
    by_record = {item["record_id"]: item for item in events.values()}
    for row in ledger._read(_CONFIRMATIONS):
        event = by_record.get(row.get("sidecar_id"))
        completed = completions.get(row.get("sidecar_id"))
        if (
            set(row) != {"sidecar_id", "completion_sha256", "observed_at", "confirmation_sha256"}
            or event is None
            or completed is None
            or row["sidecar_id"] in result
            or row["completion_sha256"] != completed["completion_sha256"]
            or row["confirmation_sha256"]
            != directories._digest({k: v for k, v in row.items() if k != "confirmation_sha256"})
            or not _instant(completed["observed_at"]) <= _instant(row["observed_at"]) <= now
            or _instant(row["observed_at"]) >= _instant(event["identity"]["decision"]["deadline"])
        ):
            raise ValueError("v3 sidecar completion confirmation invalid")
        result[row["sidecar_id"]] = row
    return result


def _confirmation_observations(ledger, confirmations, events, now):
    """验证确认记录同步返回后的实际本机观察时间。"""
    result = {}
    by_record = {item["record_id"]: item for item in events.values()}
    for row in ledger._read(_CONFIRMATION_OBSERVATIONS):
        event = by_record.get(row.get("sidecar_id"))
        confirmation = confirmations.get(row.get("sidecar_id"))
        if (
            set(row) != {"sidecar_id", "confirmation_sha256", "observed_at", "observation_sha256"}
            or event is None
            or confirmation is None
            or row["sidecar_id"] in result
            or row["confirmation_sha256"] != confirmation["confirmation_sha256"]
            or row["observation_sha256"]
            != directories._digest({k: v for k, v in row.items() if k != "observation_sha256"})
            or not _instant(confirmation["observed_at"]) <= _instant(row["observed_at"]) <= now
            or _instant(row["observed_at"]) >= _instant(event["identity"]["decision"]["deadline"])
        ):
            raise ValueError("v3 sidecar confirmation sync observation invalid")
        result[row["sidecar_id"]] = row
    return result


def _uncertainties(ledger, events, now):
    """读取写后失败或时间越界的不可恢复状态。"""
    result = {}
    by_record = {item["record_id"]: item for item in events.values()}
    for row in ledger._read(_UNCERTAINTIES):
        event = by_record.get(row.get("sidecar_id"))
        if (
            set(row) != {"sidecar_id", "event_sha256", "reason", "recorded_at", "marker_sha256"}
            or event is None
            or row["sidecar_id"] in result
            or row["event_sha256"] != event["event_sha256"]
            or row["reason"]
            not in {
                "confirmation_observation_timing_unknown",
                "confirmation_observation_write_unknown",
            }
            or row["marker_sha256"]
            != directories._digest({k: v for k, v in row.items() if k != "marker_sha256"})
            or _instant(row["recorded_at"]) > now
        ):
            raise ValueError("v3 sidecar uncertainty marker invalid")
        result[row["sidecar_id"]] = row
    return result


def _mark_uncertain(session, db, event, reason, check):
    """尽力持久保留最后一层写后不确定性，不回填为成功时间。"""
    row = {
        "sidecar_id": event["record_id"],
        "event_sha256": event["event_sha256"],
        "reason": reason,
        "recorded_at": _instant(session.clock()).isoformat(),
    }
    row["marker_sha256"] = directories._digest(row)
    try:
        session.ledger._append(_UNCERTAINTIES, row)
        proofs._sync(session.ledger, _UNCERTAINTIES, check)
    except OSError:
        try:
            db.execute("BEGIN IMMEDIATE")
            updated = db.execute(
                "UPDATE main_strategy_cycle_v3_claims SET state='uncertain' WHERE account_id=? AND target_nav_date=? AND sidecar_id=? AND event_sha256=?",
                (
                    "sentiment",
                    event["identity"]["target_date"],
                    event["record_id"],
                    event["event_sha256"],
                ),
            )
            if updated.rowcount != 1:
                raise ValueError("v3 uncertainty claim unavailable")
            check()
            db.commit()
            return "sqlite_fallback"
        except (OSError, sqlite3.Error, ValueError):
            if db.in_transaction:
                db.rollback()
            return "unknown"
    return "ledger"


def _current_state(session, db, event, observations, finals, now, check):
    """只读复核已存在的唯一占位、真实依赖及 V2 先后关系。"""
    identity = event["identity"]
    context = _context(identity["base_context"])
    if event["event_id"] not in observations or event["event_id"] not in finals:
        return "sidecar_observation_incomplete"
    if not _table(db, create=False):
        return "claim_missing_after_event"
    events, _, _ = _records(session.ledger, now)
    uncertainty = _uncertainties(session.ledger, events, now).get(event["record_id"])
    if uncertainty is not None:
        return uncertainty["reason"]
    acks = _acknowledgements(session.ledger, events, now)
    completions = _completions(session.ledger, events, acks, now)
    confirmations = _confirmations(session.ledger, completions, events, now)
    if event["record_id"] not in confirmations:
        return "claim_or_observation_incomplete"
    confirmation_observations = _confirmation_observations(
        session.ledger, confirmations, events, now
    )
    syncs = [
        item
        for item in session.ledger._read(_FINALS + "_sync_observations")
        if item["event_id"] == event["event_id"]
    ]
    ack, completion = acks.get(event["record_id"]), completions.get(event["record_id"])
    row = _claim(db, "sentiment", identity["target_date"])
    if (
        row is None
        or ack is None
        or completion is None
        or event["record_id"] not in confirmations
        or event["record_id"] not in confirmation_observations
        or row[:5]
        != (
            "sentiment",
            identity["target_date"],
            event["record_id"],
            identity["base_cycle_id"],
            event["event_sha256"],
        )
        or row[6] != "witnessed"
        or row[7] != ack["ack_sha256"]
        or row[8] != completion["witnessed_at"]
        or len(syncs) != 1
        or not _instant(syncs[0]["observed_at"]) <= _instant(row[5]) <= _instant(ack["observed_at"])
    ):
        return "claim_or_observation_incomplete"
    if (
        _sources() != identity["source_identity"]
        or _plan(session, db, identity["plan"]["plan_id"], context, now) != identity["plan"]
    ):
        raise ValueError("v3 sidecar dependencies changed")
    cycles._snapshot(context, now)
    cycles._method(session.ledger, context)
    cycles._verify_v2_accounts(
        session.ledger, session.paper, db, context, identity["plan"]["account"]["guard"]
    )
    status = cycles.cycle_registration_status(session.ledger, context.target_nav_date)
    if status["status"] == "absent" and now >= _instant(context.deadline):
        return "base_cycle_missing_after_deadline"
    if status["status"] != "absent":
        if status["status"] != "complete" or status["cycle_id"] != identity["base_cycle_id"]:
            return "base_cycle_identity_or_completion_unknown"
        base = [
            item
            for item in session.ledger._read(cycles._EVENTS)
            if item["cycle_id"] == identity["base_cycle_id"]
        ]
        if len(base) != 1 or _instant(base[0]["recorded_at"]) <= _instant(
            confirmation_observations[event["record_id"]]["observed_at"]
        ):
            return "base_cycle_order_unknown"
    check()
    return None


def _pending_context(session, db, context, account_guard, check, *, require_absent=True):
    now = _instant(session.clock())
    if not _instant(context.information_cutoff) <= now < _instant(context.deadline):
        raise ValueError("v3 sidecar deadline or clock unavailable")
    cycles._snapshot(context, now)
    cycles._method(session.ledger, context)
    cycles._verify_v2_accounts(session.ledger, session.paper, db, context, account_guard)
    cycles._before_actions(session.ledger, db, session.paper, context, verify_requests=True)
    if (
        require_absent
        and cycles.cycle_registration_status(session.ledger, context.target_nav_date)["status"]
        != "absent"
    ):
        raise ValueError("v2 cycle already registered or unavailable")
    check()


def _result(status, **values):
    return {
        "status": status,
        **values,
        "scope": "local_simulated_account_sidecar",
        "evaluation_status": "waiting",
        "execution_authorized": False,
        "legacy_path_guard": "not_integrated",
        "claim_scope": "v3_sidecar_registrations_only",
        "independent_time_authentication": "unknown",
        "final_observation_durability_authentication": "unknown",
        "prior_failure_resolution_authentication": "unknown",
        "waiting_evidence_scope": "currently_visible_local_records_only",
    }


def register_waiting_sidecar(session, *, context, plan_id):
    """事前固定一份 v2 准备上下文及 V3 唯一占位；无任何策略执行授权。"""
    if _sources is not _SOURCES_FUNCTION:
        raise ValueError("v3 sidecar loaded source differs")
    prepared = _context(context)
    base = _CYCLE_SERIALIZER.to_python(prepared, mode="json")
    if not isinstance(plan_id, str) or len(plan_id) != 64:
        raise ValueError("main strategy plan identity invalid")
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        events, observations, finals = _records(session.ledger, now)
        target = prepared.target_nav_date.isoformat()
        existing = [
            event for event in events.values() if event["identity"]["target_date"] == target
        ]
        if len(existing) > 1:
            raise ValueError("v3 sidecar target identity ambiguous")
        path, path_info = cycles._paper_path(session.paper)
        with closing(session.paper._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                plans._connection_identity(db, path, path_info)
                if existing:
                    event = existing[0]
                    if (
                        event["identity"]["base_context"] != base
                        or event["identity"]["plan"]["plan_id"] != plan_id
                    ):
                        raise ValueError("v3 sidecar target already claimed by another identity")
                    reason = _current_state(session, db, event, observations, finals, now, check)
                    plans._connection_identity(db, path, path_info)
                    if reason:
                        return _result("unknown", reason=reason, sidecar_id=event["record_id"])
                    if _instant(session.clock()) < now:
                        raise ValueError("v3 sidecar clock moved backwards")
                    return _result(
                        "waiting",
                        reason="verified_paired_evaluation_adapter_unavailable",
                        sidecar_id=event["record_id"],
                        created=False,
                    )
                if _table(db, create=False) and _claim(db, "sentiment", target) is not None:
                    return _result("unknown", reason="claim_without_event", target_nav_date=target)
                _pending_context(
                    session, db, prepared, cycles._paper_guard(session.paper, db), check
                )
                plan = _plan(session, db, plan_id, prepared, now)
                source = _sources()
                _table(db, create=True)
                identity = {
                    "schema": _SCHEMA,
                    "policy_id": _SCOPE,
                    "fund_code": "all",
                    "target_date": target,
                    "decision": {
                        "observed_at": now.isoformat(),
                        "deadline": _instant(prepared.deadline).isoformat(),
                    },
                    "base_cycle_id": directories._digest(base),
                    "base_context": base,
                    "plan": plan,
                    "source_identity": source,
                    "activation_status": "waiting",
                }

                def validate():
                    plans._connection_identity(db, path, path_info)
                    _pending_context(session, db, prepared, plan["account"]["guard"], check)
                    if (
                        _plan(session, db, plan_id, prepared, _instant(session.clock())) != plan
                        or _sources() != source
                    ):
                        raise ValueError("v3 sidecar dependencies changed")

                saved = proofs._save(
                    session,
                    _EVENTS,
                    _OBSERVATIONS,
                    _FINALS,
                    identity,
                    prepared.deadline,
                    check,
                    validate,
                )
                event = saved["event"]
                if saved["status"] != "observed":
                    return _result(
                        "unknown",
                        reason="sidecar_observation_incomplete",
                        sidecar_id=event["record_id"],
                    )
                claimed = _instant(session.clock())
                if claimed >= _instant(prepared.deadline):
                    return _result(
                        "unknown", reason="claim_deadline_passed", sidecar_id=event["record_id"]
                    )
                db.execute(
                    "INSERT INTO main_strategy_cycle_v3_claims VALUES (?,?,?,?,?,?,?,?,?)",
                    (
                        "sentiment",
                        target,
                        event["record_id"],
                        identity["base_cycle_id"],
                        event["event_sha256"],
                        claimed.isoformat(),
                        "pending",
                        None,
                        None,
                    ),
                )
                validate()
                db.commit()
                committed_at = _instant(session.clock())
                if not claimed <= committed_at < _instant(prepared.deadline):
                    return _result(
                        "unknown",
                        reason="claim_commit_timing_unknown",
                        sidecar_id=event["record_id"],
                    )
                ack = {
                    "sidecar_id": event["record_id"],
                    "event_sha256": event["event_sha256"],
                    "observed_at": committed_at.isoformat(),
                }
                ack["ack_sha256"] = directories._digest(ack)
                session.ledger._append(_ACKS, ack)
                proofs._sync(session.ledger, _ACKS, check)
                witnessed = _instant(session.clock())
                if not committed_at <= witnessed < _instant(prepared.deadline):
                    return _result(
                        "unknown",
                        reason="claim_witness_timing_unknown",
                        sidecar_id=event["record_id"],
                    )
                db.execute("BEGIN IMMEDIATE")
                plans._connection_identity(db, path, path_info)
                validate()
                current = _claim(db, "sentiment", target)
                if current is None or current[2] != event["record_id"] or current[6] != "pending":
                    raise ValueError("v3 sidecar claim changed")
                db.execute(
                    "UPDATE main_strategy_cycle_v3_claims SET state=?,ack_sha256=?,witnessed_at=? WHERE account_id=? AND target_nav_date=? AND state=?",
                    (
                        "witnessed",
                        ack["ack_sha256"],
                        witnessed.isoformat(),
                        "sentiment",
                        target,
                        "pending",
                    ),
                )
                validate()
                if _instant(session.clock()) >= _instant(prepared.deadline):
                    raise ValueError("v3 sidecar witness deadline passed")
                db.commit()
                completed_at = _instant(session.clock())
                if not witnessed <= completed_at < _instant(prepared.deadline):
                    return _result(
                        "unknown",
                        reason="claim_final_commit_timing_unknown",
                        sidecar_id=event["record_id"],
                    )
                completion = {
                    "sidecar_id": event["record_id"],
                    "event_sha256": event["event_sha256"],
                    "ack_sha256": ack["ack_sha256"],
                    "witnessed_at": witnessed.isoformat(),
                    "observed_at": completed_at.isoformat(),
                }
                completion["completion_sha256"] = directories._digest(completion)
                session.ledger._append(_COMPLETIONS, completion)
                proofs._sync(session.ledger, _COMPLETIONS, check)
                confirmed_at = _instant(session.clock())
                if not completed_at <= confirmed_at < _instant(prepared.deadline):
                    return _result(
                        "unknown",
                        reason="completion_sync_timing_unknown",
                        sidecar_id=event["record_id"],
                    )
                confirmation = {
                    "sidecar_id": event["record_id"],
                    "completion_sha256": completion["completion_sha256"],
                    "observed_at": confirmed_at.isoformat(),
                }
                confirmation["confirmation_sha256"] = directories._digest(confirmation)
                session.ledger._append(_CONFIRMATIONS, confirmation)
                proofs._sync(session.ledger, _CONFIRMATIONS, check)
                confirmation_observed_at = _instant(session.clock())
                if not confirmed_at <= confirmation_observed_at < _instant(prepared.deadline):
                    return _result(
                        "unknown",
                        reason="completion_confirmation_timing_unknown",
                        sidecar_id=event["record_id"],
                    )
                confirmation_observation = {
                    "sidecar_id": event["record_id"],
                    "confirmation_sha256": confirmation["confirmation_sha256"],
                    "observed_at": confirmation_observed_at.isoformat(),
                }
                confirmation_observation["observation_sha256"] = directories._digest(
                    confirmation_observation
                )
                try:
                    session.ledger._append(_CONFIRMATION_OBSERVATIONS, confirmation_observation)
                    proofs._sync(session.ledger, _CONFIRMATION_OBSERVATIONS, check)
                except OSError:
                    marked = _mark_uncertain(
                        session, db, event, "confirmation_observation_write_unknown", check
                    )
                    return _result(
                        "unknown",
                        reason="confirmation_observation_write_unknown",
                        sidecar_id=event["record_id"],
                        uncertainty_persistence=marked,
                    )
                final_at = _instant(session.clock())
                if not confirmation_observed_at <= final_at < _instant(prepared.deadline):
                    marked = _mark_uncertain(
                        session, db, event, "confirmation_observation_timing_unknown", check
                    )
                    return _result(
                        "unknown",
                        reason="confirmation_observation_timing_unknown",
                        sidecar_id=event["record_id"],
                        uncertainty_persistence=marked,
                    )
                return _result(
                    "waiting",
                    reason="verified_paired_evaluation_adapter_unavailable",
                    sidecar_id=event["record_id"],
                    created=True,
                )
            finally:
                if db.in_transaction:
                    db.rollback()


def read_waiting_sidecar(session, sidecar_id):
    """只读恢复侧录和占位；缺环节返回 unknown，始终等待独立评价。"""
    if _sources is not _SOURCES_FUNCTION:
        raise ValueError("v3 sidecar loaded source differs")
    if not isinstance(sidecar_id, str) or len(sidecar_id) != 64:
        raise ValueError("v3 sidecar identity invalid")
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        events, observations, finals = _records(session.ledger, now)
        found = [event for event in events.values() if event["record_id"] == sidecar_id]
        if len(found) != 1:
            raise ValueError("v3 sidecar unavailable")
        event = found[0]
        if event["event_id"] not in observations or event["event_id"] not in finals:
            return _result(
                "unknown", reason="sidecar_observation_incomplete", sidecar_id=sidecar_id
            )
        path, info = cycles._paper_path(session.paper)
        with closing(session.paper._connect()) as db:
            version = db.execute("PRAGMA data_version").fetchone()[0]
            db.execute("BEGIN")
            try:
                plans._connection_identity(db, path, info)
                reason = _current_state(session, db, event, observations, finals, now, check)
                if reason:
                    return _result("unknown", reason=reason, sidecar_id=sidecar_id)
                plans._connection_identity(db, path, info)
                if _instant(session.clock()) < now:
                    raise ValueError("v3 sidecar clock moved backwards")
                check()
            finally:
                db.rollback()
            if db.execute("PRAGMA data_version").fetchone()[0] != version:
                raise ValueError("v3 sidecar database changed during read")
            current, current_info = cycles._paper_path(session.paper)
            if current != path or (current_info.st_dev, current_info.st_ino) != (
                info.st_dev,
                info.st_ino,
            ):
                raise ValueError("v3 sidecar database identity changed")
        return _result(
            "waiting",
            reason="verified_paired_evaluation_adapter_unavailable",
            sidecar_id=sidecar_id,
            event=event,
        )
