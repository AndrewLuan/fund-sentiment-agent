# 功能概述：发现已登记建议的影子场景，并在实际截止内建立固定期限绑定。
# 代码库关系：复用影子建议表、事前协议、已有绑定器和卖出持有对照入口。
# 输入输出与副作用：先按截止排序，再逐项持锁重新读取并处理；失败单列。
# 独立时钟和来源认证保持未知；研究结果与主账户胜率分开。

import json
import sqlite3
from contextlib import closing

from filelock import Timeout

from . import shadow_advice_horizon_binding as bindings
from . import shadow_advice_horizon_control as controls
from . import shadow_advice_horizon_priority as priority
from . import shadow_advice_horizon_protocol as plans
from .paper import AdviceIntent, _instant

_ORDER = "unbound_timely_first_deadline_ascending_scenario_id_ascending"
_TIMELY_ORDER = "deadline_ascending_scenario_id_ascending"


def _read_advice(session, scenario_id):
    """每项处理时重新读取；后续绑定器还会在账户事务内核验原件。"""
    path = session.root / "shadow.sqlite3"
    if not path.is_file() or path.is_symlink():
        raise ValueError("shadow store unavailable")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("SELECT value FROM shadow_meta WHERE key='kind'").fetchone() != (
            "shadow-v1",
        ):
            raise ValueError("shadow store identity unavailable")
        return db.execute(
            "SELECT id,payload,status,detail FROM shadow_advice WHERE id=?", (scenario_id,)
        ).fetchone()


def _process_one(session, scenario_id):
    try:
        with session.lock, session.ledger.lock:
            row = _read_advice(session, scenario_id)
            if row is None:
                return {
                    "scenario_id": scenario_id,
                    "status": "unknown",
                    "reason": "shadow_advice_disappeared",
                }
            _, raw, status, detail = row
            payload = json.loads(raw)
            intent = AdviceIntent.model_validate(payload["intent"])
            if intent.action not in {"buy", "sell"}:
                return None
            item = {
                "scenario_id": scenario_id,
                "fund_code": intent.fund_code,
                "action": intent.action,
                "advice_status": status,
                "advice_detail": detail,
            }
            if status != "submitted":
                return {**item, "status": "waiting", "reason": "shadow_advice_not_submitted"}
            now = _instant(session.clock())
            events, _, _ = plans._records(session, now)
            candidates = []
            for event in events.values():
                policy = plans._policy(event["identity"]["policy"])
                if (
                    _instant(policy.start_at) <= _instant(intent.deadline)
                    and _instant(intent.deadline).astimezone(plans._ZONE).date() <= policy.end_date
                    and intent.fund_code in policy.funds
                ):
                    candidates.append(event)
            if len(candidates) != 1:
                return {**item, "status": "unknown", "reason": "protocol_unavailable_or_ambiguous"}
            protocol_id = candidates[0]["record_id"]
            result = bindings.register_binding(
                session, protocol_id=protocol_id, scenario_id=scenario_id
            )
            if result.get("status") != "ready":
                return {
                    **item,
                    "status": result.get("status", "unknown"),
                    "reason": result.get("reason", "binding_unavailable"),
                    "protocol_id": protocol_id,
                }
            binding_id = result["binding_id"]
            verified = result["event"]["identity"]["binding"]
            item.update({"fund_code": verified["fund_code"], "action": verified["action"]})
            control = (
                controls.create_control(session, binding_id)
                if verified["action"] == "sell"
                else None
            )
            if control is not None and control.get("status") != "created":
                return {
                    **item,
                    "status": control.get("status", "unknown"),
                    "reason": control.get("reason", "holding_control_unavailable"),
                    "protocol_id": protocol_id,
                    "binding_id": binding_id,
                }
            return {
                **item,
                "status": "ready",
                "reason": None,
                "protocol_id": protocol_id,
                "binding_id": binding_id,
                "control_id": control.get("control_id") if control else None,
            }
    except Timeout:
        return {
            "scenario_id": scenario_id,
            "status": "waiting",
            "reason": "shadow_discovery_locked",
        }
    except (OSError, ValueError, KeyError, TypeError, AttributeError, sqlite3.Error) as exc:
        return {
            "scenario_id": scenario_id,
            "status": "unknown",
            "reason": "shadow_discovery_unavailable",
            "detail": str(exc),
        }


def discover_registered_advice(session, *, timely_only=False):
    """读取场景快照，逐项核验；可只处理截止前的已提交买卖建议。"""
    if type(timely_only) is not bool:
        raise ValueError("timely_only must be boolean")
    common = {
        "scope": "local_shadow_simulation",
        "main_account_win_rate": "excluded",
        "independent_time_authentication": "unknown",
        "source_authentication": "unknown",
        "discovery_order": _TIMELY_ORDER if timely_only else _ORDER,
        "discovery_scope": "timely_submitted" if timely_only else "all_scenarios",
    }
    try:
        with session.lock, session.ledger.lock:
            now = _instant(session.clock())
            events, _, _ = bindings._records(session, now)
            bound = {event["identity"]["binding"]["scenario_id"] for event in events.values()}
            path = session.root / "shadow.sqlite3"
            if not path.is_file() or path.is_symlink():
                return {
                    **common,
                    "status": "waiting",
                    "reason": "shadow_store_unavailable",
                    "items": [],
                }
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                if db.execute("SELECT value FROM shadow_meta WHERE key='kind'").fetchone() != (
                    "shadow-v1",
                ):
                    raise ValueError("shadow store identity unavailable")
                tables = {
                    row[0]
                    for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
                }
                if "shadow_advice" not in tables:
                    return {
                        **common,
                        "status": "waiting",
                        "reason": "no_shadow_advice",
                        "items": [],
                    }
                rows = db.execute(
                    "SELECT id,payload,status,detail FROM shadow_advice ORDER BY id"
                ).fetchall()
            rows = (
                priority.order_timely(rows, now=now)
                if timely_only
                else priority.order_rows(rows, now=now, bound_scenarios=bound)
            )
        items = []
        for row in rows:
            result = _process_one(session, row[0])
            if result is not None:
                items.append(result)
        return {
            **common,
            "status": "observed",
            "snapshot_observed_at": now.isoformat(),
            "items": items,
        }
    except Timeout:
        return {**common, "status": "waiting", "reason": "shadow_discovery_locked", "items": []}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, sqlite3.Error) as exc:
        return {
            **common,
            "status": "unknown",
            "reason": "discovery_unavailable",
            "detail": str(exc),
            "items": [],
        }
