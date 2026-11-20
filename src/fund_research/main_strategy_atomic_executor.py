# 功能概述：在共享周期锁下应用已冻结的未来主账户模拟动作。
# 主要职责：复验真实计划、资格和动作，使用唯一请求键在同一账户事务保存建议、订单及结果。
# 代码库关系：复用 V3 计划/资格、滚动动作、共享 guard、PaperStore 和本地事件证明。
# 输入输出与副作用：仅操作模拟账户和本机事件；资金、策略和期限由冻结计划提供。
# 互斥范围覆盖遵循 cycle.lock 的 LiveSession/CLI；直接修改数据库或绕过该锁保持未知。

import json
import os
import sqlite3
from contextlib import closing

from . import forward_cycle_registry as cycles
from . import local_event_proofs as proofs
from . import main_strategy_atomic_core as core
from . import main_strategy_atomic_guard as guard
from . import main_strategy_eligibility_v3 as eligibility
from . import main_strategy_lock_state as locks
from . import main_strategy_order_identity as order_identity
from . import main_strategy_policy as legacy_plans
from . import main_strategy_policy_v3 as plans
from . import main_strategy_rolling_action as rolling
from . import paired_portfolio_protocol as directories
from .paper import AdviceIntent, _instant

MAIN_STRATEGY_EXECUTOR_READY = False
_TABLE = "main_strategy_atomic_executions_v1"
_DDL = (
    "CREATE TABLE main_strategy_atomic_executions_v1 ("
    "action_id TEXT PRIMARY KEY, account_id TEXT NOT NULL, fund_code TEXT NOT NULL, "
    "target_date TEXT NOT NULL, request_id TEXT NOT NULL, intent TEXT NOT NULL, "
    "outcome TEXT NOT NULL, receipt_sha256 TEXT NOT NULL, "
    "UNIQUE (account_id, fund_code, target_date), UNIQUE (account_id, request_id))"
)
_EVENTS = "main_strategy_atomic_execution_events"
_OBSERVATIONS = "main_strategy_atomic_execution_observations"
_FINALS = "main_strategy_atomic_execution_final_observations"
# 仅记录本进程完成写后复验的事实；进程重启后必须重新观察账户。
_COMPLETED = {}


def _table(db, *, create):
    found = db.execute("SELECT type,sql FROM main.sqlite_master WHERE name=?", (_TABLE,)).fetchone()
    if found is None and create:
        db.execute(_DDL)
        found = db.execute(
            "SELECT type,sql FROM main.sqlite_master WHERE name=?", (_TABLE,)
        ).fetchone()
    if found is None:
        return False
    if (
        found != ("table", _DDL)
        or db.execute(
            "SELECT 1 FROM main.sqlite_master WHERE type='trigger' AND tbl_name IN (?,?,?) LIMIT 1",
            (_TABLE, "accounts", "requests"),
        ).fetchone()
    ):
        raise ValueError("atomic execution schema or triggers unavailable")
    return True


def _receipt(db, action_id):
    if not _table(db, create=False):
        return None
    row = db.execute(
        "SELECT action_id,account_id,fund_code,target_date,request_id,intent,outcome,receipt_sha256 "
        "FROM main.main_strategy_atomic_executions_v1 WHERE action_id=?",
        (action_id,),
    ).fetchone()
    if row is None:
        return None
    result = dict(
        zip(
            (
                "action_id",
                "account_id",
                "fund_code",
                "target_date",
                "request_id",
                "intent",
                "outcome",
                "receipt_sha256",
            ),
            row,
            strict=True,
        )
    )
    result["intent"] = json.loads(result["intent"])
    result["outcome"] = json.loads(result["outcome"])
    if result["receipt_sha256"] != directories._digest(
        {key: value for key, value in result.items() if key != "receipt_sha256"}
    ):
        raise ValueError("atomic execution receipt changed")
    return result


def _current_receipt(session, action_id, *, include_state=False):
    path, path_info = cycles._paper_path(session.paper)
    with closing(session.paper._connect()) as db:
        db.execute("BEGIN")
        try:
            legacy_plans._connection_identity(db, path, path_info)
            receipt = _receipt(db, action_id)
            if receipt is None:
                raise ValueError("atomic execution receipt unavailable")
            state = session.paper._load(db, "sentiment")
            advice = [
                row
                for row in state.get("advices", [])
                if row["intent"]["request_id"] == receipt["request_id"]
            ]
            if (
                len(advice) != 1
                or advice[0]["intent"] != receipt["intent"]
                or advice[0]["result"] != receipt["outcome"]
            ):
                raise ValueError("atomic execution advice changed")
            request = db.execute(
                "SELECT payload,order_id FROM main.requests WHERE account='sentiment' AND request=?",
                (receipt["request_id"],),
            ).fetchone()
            expected_order = receipt["outcome"]["order_id"]
            if (request[1] if request else None) != expected_order:
                raise ValueError("atomic execution order identity changed")
            orders = []
            if request:
                payload = json.loads(request[0])
                orders = [row for row in state["orders"] if row["order_id"] == expected_order]
                if (
                    len(orders) != 1
                    or not order_identity.request_matches_order(payload, orders[0])
                    or payload["fund_code"] != receipt["fund_code"]
                    or payload["execution_date"] != receipt["target_date"]
                    or payload["side"] != receipt["intent"]["action"]
                    or payload["prediction_id"] != receipt["intent"]["prediction_id"]
                ):
                    raise ValueError("atomic execution order payload changed")
            legacy_plans._connection_identity(db, path, path_info)
            if include_state:
                return {
                    "receipt": receipt,
                    "advice": advice[0],
                    "order": orders[0] if orders else None,
                }
            return receipt
        finally:
            db.rollback()


def _events(session, now):
    return proofs._records(session.ledger, now, _EVENTS, _OBSERVATIONS, _FINALS)


def _completion_key(session, action_id):
    return (os.getpid(), str(session.ledger.root.resolve()), action_id)


def _matching_completion(session, action_id, receipt, now):
    events, observations, finals = _events(session, now)
    matches = [event for event in events.values() if event["identity"]["action_id"] == action_id]
    if not matches:
        return None
    if len(matches) != 1 or matches[0]["identity"]["receipt_sha256"] != receipt["receipt_sha256"]:
        raise ValueError("execution observation identity changed")
    event = matches[0]
    sync = [
        row
        for row in session.ledger._read(_FINALS + "_sync_observations")
        if row["event_id"] == event["event_id"]
    ]
    proof = (
        event,
        observations.get(event["event_id"]),
        finals.get(event["event_id"]),
        sync[0] if len(sync) == 1 else None,
    )
    completed = _COMPLETED.get(_completion_key(session, action_id))
    if completed is not None and completed == directories._digest(proof):
        return event
    return False


def inspect_existing_execution(session, *, action_id):
    """按当前实际时刻只读检查已提交的本机建议和订单。"""
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            locks.require_session_locks(session)
            current = _current_receipt(session, action_id, include_state=True)
            observed_at = _instant(session.clock())
            try:
                completed = _matching_completion(
                    session, action_id, current["receipt"], observed_at
                )
            except (OSError, ValueError, KeyError, TypeError):
                completed = False
            check()
            return {
                "status": "observed",
                **current,
                "observed_at": observed_at.isoformat(),
                "original_completion_authentication": (
                    "same_process_observed" if completed else "unknown"
                ),
                "strategy_dependencies": "not_rechecked",
                "independent_time_authentication": "unknown",
                "completion_durability_authentication": "unknown",
                "direct_database_write_authentication": "unknown",
                "settlement_source_and_fifo_authentication": "unknown",
                "real_money_authorized": False,
            }
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RuntimeError,
        sqlite3.Error,
    ) as exc:
        return {
            "status": "unknown",
            "reason": "existing_execution_unavailable",
            "detail": f"{type(exc).__name__}: {exc}",
            "real_money_authorized": False,
        }


def apply_future_strategy(session, *, action_id, eligibility_id, paired_path):
    """应用一条已冻结动作；重复调用恢复同一模拟请求。"""
    existing = inspect_existing_execution(session, action_id=action_id)
    if existing["status"] == "observed":
        try:
            with session.lock, session.ledger.lock:
                locks.require_session_locks(session)
                if _current_receipt(session, action_id) != existing["receipt"]:
                    raise ValueError("execution receipt changed after observation")
                completed = _matching_completion(
                    session, action_id, existing["receipt"], _instant(session.clock())
                )
            if completed is not None:
                return {
                    **existing,
                    "status": "recorded" if completed else "unknown",
                    "reason": "execution_completion_unverified" if not completed else None,
                    "created": False,
                    **({"event": completed} if completed else {}),
                }
        except (OSError, ValueError, KeyError, TypeError, RuntimeError):
            return {**existing, "status": "unknown", "reason": "execution_completion_unverified"}
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            if session.settings.enabled is not True:
                raise ValueError("forward configuration is disabled")
            action_proof = rolling.revalidate_frozen_rolling_action(session, action_id)
            if action_proof.get("status") != "recorded":
                raise ValueError("frozen action dependencies unavailable")
            action_event = action_proof["event"]
            action = action_event["identity"]["action"]
            plan_id = action["plan_id"]
            prior_events, _, _ = _events(session, _instant(session.clock()))
            for prior in prior_events.values():
                prior_identity = prior["identity"]
                if (
                    prior_identity["fund_code"] == action["fund_code"]
                    and prior_identity["target_date"] == action["target_nav_date"]
                    and prior_identity["action_id"] != action_id
                ):
                    raise ValueError("different execution already recorded for fund and date")
            prior_action_event = next(
                (
                    item
                    for item in prior_events.values()
                    if item["identity"]["action_id"] == action_id
                ),
                None,
            )
            full = eligibility.read_main_strategy_eligibility(session, paired_path, eligibility_id)
            if full.get("status") != "eligible" or full["event"]["identity"]["plan_id"] != plan_id:
                raise ValueError("main strategy qualification unavailable")
            plan = full["event"]["identity"]["plan_proof"]
            spec = plans._parse(plan["event"]["identity"]["plan"])
            fund, target = action["fund_code"], action["target_nav_date"]
            policy = plan["event"]["identity"]["account"]["policy"]
            rules = policy["rules"][fund]
            request = f"sentiment:{fund}:{target}"
            intent = AdviceIntent.model_validate(
                {
                    "request_id": request,
                    "fund_code": fund,
                    "prediction_id": action["prediction_id"],
                    "execution_date": target,
                    "deadline": action["deadline"],
                    "probability": action["nav_probability"],
                    "action": action["action"],
                }
            ).model_dump(mode="json")
            now = _instant(session.clock())
            with closing(session.paper._connect()) as db:
                db.execute("BEGIN IMMEDIATE")
                try:
                    locked_plan = plans.verify_plan_locked(session, db, plan_id, now, check)
                    locked_eligibility = eligibility.inspect_eligibility_locked(
                        session, db, eligibility_id, now, check
                    )
                    if locked_plan != plan or locked_eligibility["event"] != full["event"]:
                        raise ValueError("plan or qualification changed under account lock")
                    events, _, _ = rolling._records(session, _instant(session.clock()))
                    if events.get(action_event["event_id"]) != action_event:
                        raise ValueError("frozen action changed under account lock")
                    receipt = _receipt(db, action_id)
                    if prior_action_event is not None and receipt is None:
                        raise ValueError("recorded execution has no account receipt")
                    guard.require_strategy_guard(
                        session, db, action=action, action_id=action_id, receipt=receipt
                    )
                    if receipt is None:
                        if now > _instant(action["deadline"]):
                            raise ValueError("new simulated order deadline passed")
                        _table(db, create=True)
                    result = core.apply_frozen_intent_tx(
                        session.paper,
                        db,
                        account_id="sentiment",
                        intent=intent,
                        rules=rules,
                        fund_count=len(policy["rules"]),
                        min_buy_amount=spec.minimum_buy_amount,
                        hold_reason=action["reason"],
                    )
                    if receipt is not None and result["existing_advice_reconciled"]:
                        raise ValueError("atomic receipt has incomplete advice")
                    basis = {
                        "action_id": action_id,
                        "account_id": "sentiment",
                        "fund_code": fund,
                        "target_date": target,
                        "request_id": request,
                        "intent": intent,
                        "outcome": result["advice"]["result"],
                    }
                    expected = {**basis, "receipt_sha256": directories._digest(basis)}
                    if receipt is None:
                        db.execute(
                            "INSERT INTO main_strategy_atomic_executions_v1 VALUES (?,?,?,?,?,?,?,?)",
                            (
                                action_id,
                                "sentiment",
                                fund,
                                target,
                                request,
                                json.dumps(intent, sort_keys=True),
                                json.dumps(basis["outcome"], sort_keys=True),
                                expected["receipt_sha256"],
                            ),
                        )
                    elif receipt != expected:
                        raise ValueError("atomic execution retry differs")
                    guard.require_strategy_guard(
                        session, db, action=action, action_id=action_id, receipt=expected
                    )
                    if (
                        plans.verify_plan_locked(
                            session, db, plan_id, _instant(session.clock()), check
                        )
                        != locked_plan
                        or eligibility.inspect_eligibility_locked(
                            session, db, eligibility_id, _instant(session.clock()), check
                        )
                        != locked_eligibility
                        or rolling._records(session, _instant(session.clock()))[0].get(
                            action_event["event_id"]
                        )
                        != action_event
                    ):
                        raise ValueError("execution dependencies changed before commit")
                    if receipt is None and _instant(session.clock()) > _instant(action["deadline"]):
                        raise ValueError("execution deadline passed before commit")
                    check()
                    db.commit()
                except BaseException:
                    db.rollback()
                    raise
            committed_observed = _instant(session.clock())
            current = _current_receipt(session, action_id)
            if current != expected:
                raise ValueError("committed execution changed")
            events, observations, finals = _events(session, committed_observed)
            matches = [
                item for item in events.values() if item["identity"]["action_id"] == action_id
            ]
            if matches:
                event = matches[0]
                if (
                    len(matches) != 1
                    or event["identity"]["receipt_sha256"] != expected["receipt_sha256"]
                ):
                    raise ValueError("execution observation identity changed")
                if event["event_id"] not in observations or event["event_id"] not in finals:
                    return {
                        "status": "unknown",
                        "reason": "execution_observation_incomplete",
                        "receipt": current,
                        "real_money_authorized": False,
                    }
                sync = [
                    row
                    for row in session.ledger._read(_FINALS + "_sync_observations")
                    if row["event_id"] == event["event_id"]
                ]
                if len(sync) != 1:
                    raise ValueError("execution final observation unavailable")
                return {
                    "status": "unknown",
                    "reason": "execution_completion_unverified",
                    "created": False,
                    "event": event,
                    "receipt": current,
                    "real_money_authorized": False,
                    "independent_time_authentication": "unknown",
                }
            if committed_observed > _instant(action["deadline"]):
                return {
                    "status": "unknown",
                    "reason": "execution_observation_after_deadline",
                    "receipt": current,
                    "real_money_authorized": False,
                }
            identity = {
                "schema": "main_strategy_atomic_execution_v1",
                "policy_id": plan_id,
                "fund_code": fund,
                "target_date": target,
                "decision": {
                    "observed_at": committed_observed.isoformat(),
                    "deadline": action["deadline"],
                },
                "action_id": action_id,
                "receipt_sha256": expected["receipt_sha256"],
            }

            def validate():
                check()
                if _current_receipt(session, action_id) != expected:
                    raise ValueError("atomic execution changed after commit")
                verified = rolling.revalidate_frozen_rolling_action(session, action_id)
                if verified.get("status") != "recorded" or verified["event"] != action_event:
                    raise ValueError("frozen rolling action changed after commit")

            saved = proofs._save(
                session,
                _EVENTS,
                _OBSERVATIONS,
                _FINALS,
                identity,
                action["deadline"],
                check,
                validate,
            )
            finished = _instant(session.clock())
            if saved["status"] == "observed" and saved["created"]:
                validate()
                if not committed_observed <= finished < _instant(action["deadline"]):
                    raise ValueError("execution completion deadline passed")
                proof = (
                    saved["event"],
                    saved["observation"],
                    saved["final_observation"],
                    saved["final_sync_observation"],
                )
                key = _completion_key(session, action_id)
                _COMPLETED[key] = directories._digest(proof)
                try:
                    if not _matching_completion(
                        session, action_id, current, _instant(session.clock())
                    ):
                        raise ValueError("execution completion changed after sync")
                    if _instant(session.clock()) >= _instant(action["deadline"]):
                        raise ValueError("execution completion deadline passed")
                except BaseException:
                    _COMPLETED.pop(key, None)
                    raise
            return {
                "status": "recorded"
                if saved["status"] == "observed" and saved["created"]
                else "unknown",
                **{key: value for key, value in saved.items() if key != "status"},
                "receipt": current,
                "real_money_authorized": False,
                "independent_time_authentication": "unknown",
                "direct_database_write_authentication": "unknown",
            }
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RuntimeError,
        sqlite3.Error,
    ) as exc:
        if existing["status"] != "observed":
            existing = inspect_existing_execution(session, action_id=action_id)
        if existing["status"] == "observed":
            return {
                **existing,
                "status": "unknown",
                "reason": "atomic_execution_unavailable",
                "detail": f"{type(exc).__name__}: {exc}",
            }
        return {
            "status": "unknown",
            "reason": "atomic_execution_unavailable",
            "detail": f"{type(exc).__name__}: {exc}",
            "real_money_authorized": False,
        }
