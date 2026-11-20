# 功能概述：发现已登记建议的影子场景，并在实际截止内建立固定期限绑定。
# 代码库关系：复用影子建议表、事前协议、已有绑定器和卖出持有对照入口。
# 输入输出与副作用：先按截止排序，再逐项持锁重新读取并处理；失败单列。
# 独立时钟和来源认证保持未知；研究结果与主账户胜率分开。

import hashlib
import json
import sqlite3
from contextlib import closing

from filelock import Timeout

from . import shadow_advice_horizon_binding as bindings
from . import shadow_advice_horizon_control as controls
from . import shadow_advice_horizon_priority as priority
from . import shadow_advice_horizon_protocol as plans
from .models import Forecast
from .paper import AdviceIntent, _instant

_ORDER = "unbound_timely_first_deadline_ascending_scenario_id_ascending"
_TIMELY_ORDER = "deadline_ascending_scenario_id_ascending"


def _read_advice(session, scenario_id):
    """每项处理时重新读取；后续绑定器还会在账户事务内核验原件。"""
    path = session.root / "shadow.sqlite3"
    if not path.is_file() or path.is_symlink():
        raise ValueError("shadow store unavailable")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        if db.execute("SELECT value FROM shadow_meta WHERE key='kind'").fetchone() != (
            "shadow-v1",
        ):
            raise ValueError("shadow store identity unavailable")
        row = db.execute(
            "SELECT id,payload,status,detail FROM shadow_advice WHERE id=?", (scenario_id,)
        ).fetchone()
        verified = (
            db.execute(
                "SELECT payload_sha256,proof FROM shadow_advice_verified WHERE id=?", (scenario_id,)
            ).fetchone()
            if row is not None and row[2] == "submitted"
            else None
        )
        db.rollback()
        return row, verified


def _frozen_prediction(verified, raw, intent):
    """读取场景冻结的预测及 V3 协议提示；绑定器随后核验完整来源。"""
    if verified is None or verified[0] != hashlib.sha256(raw.encode()).hexdigest():
        raise ValueError("shadow prediction proof unavailable")
    proof = json.loads(verified[1])
    prediction = Forecast.model_validate(proof["prediction"])
    if (
        prediction.prediction_id != intent.prediction_id
        or prediction.fund_code != intent.fund_code
        or prediction.target_nav_date != intent.execution_date
        or _instant(prediction.deadline) != _instant(intent.deadline)
        or _instant(prediction.information_cutoff) >= _instant(intent.deadline)
    ):
        raise ValueError("shadow prediction scope or timing mismatch")
    protocol_id = (
        proof.get("horizon_protocol_id") if proof.get("origin") == "main_strategy_v3" else None
    )
    if proof.get("origin") == "main_strategy_v3" and (
        not isinstance(protocol_id, str)
        or len(protocol_id) != 64
        or any(char not in "0123456789abcdef" for char in protocol_id)
    ):
        raise ValueError("v3 horizon identity unavailable")
    return prediction, protocol_id


def _process_one(session, scenario_id):
    try:
        with session.lock, session.ledger.lock:
            row, verified = _read_advice(session, scenario_id)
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
            prediction, fixed_protocol = _frozen_prediction(verified, raw, intent)
            now = _instant(session.clock())
            events, _, _ = plans._records(session, now)
            existing, _, _ = bindings._records(session, now)
            previous = [
                event
                for event in existing.values()
                if event["identity"]["binding"]["scenario_id"] == scenario_id
            ]
            if len(previous) > 1:
                raise ValueError("existing binding ambiguous")
            if previous:
                protocol_id = previous[0]["identity"]["binding"]["protocol_id"]
                if fixed_protocol is not None and protocol_id != fixed_protocol:
                    raise ValueError("existing binding conflicts with v3 protocol")
            else:
                candidates = []
                for event in events.values():
                    policy = plans._policy(event["identity"]["policy"])
                    if (
                        _instant(policy.start_at) <= _instant(prediction.information_cutoff)
                        and _instant(prediction.information_cutoff).astimezone(plans._ZONE).date()
                        <= policy.end_date
                        and intent.fund_code in policy.funds
                        and (fixed_protocol is None or event["record_id"] == fixed_protocol)
                    ):
                        candidates.append(event)
                if len(candidates) != 1:
                    return {
                        **item,
                        "status": "unknown",
                        "reason": "protocol_unavailable_or_ambiguous",
                    }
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
