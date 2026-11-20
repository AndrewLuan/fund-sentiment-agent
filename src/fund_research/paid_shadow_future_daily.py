# 功能概述：发现已登记未来评价，并为截止前的实际建议登记影子信号。
# 代码库关系：复用未来计划、覆盖检查及信号入口；评分和账户胜率分别处理。
# 输入输出与副作用：在本机项目锁内逐计划处理；保留未知、等待和过期原因。

import sqlite3
from collections import defaultdict

from . import local_event_proofs as proofs
from . import paid_shadow_future as future
from . import paid_shadow_future_evaluation as evaluation
from . import shadow_advice_horizon_binding as bindings
from .paper import _instant


class _UrgentPriorityUnavailable(Exception):
    """快速提示不可用时要求立即执行完整扫描。"""


def _priority_order(session, events, now, *, urgent_only=False):
    """用现有绑定的实际截止时间排序；原核验负责判定资格。"""
    try:
        binding_events, _, binding_finals = bindings._records(session, now)
        candidates = []
        for row in binding_events.values():
            try:
                if row["event_id"] in binding_finals:
                    item = row["identity"]["binding"]
                    for field in (
                        "protocol_id",
                        "action",
                        "fund_code",
                        "information_cutoff",
                        "deadline",
                    ):
                        item[field]
                    if not all(
                        isinstance(item[field], str)
                        for field in ("protocol_id", "action", "fund_code")
                    ):
                        raise ValueError("binding scope invalid")
                    _instant(item["information_cutoff"])
                    _instant(item["deadline"])
                    candidates.append((row["record_id"], item))
            except (ValueError, KeyError, TypeError, AttributeError):
                if urgent_only:
                    raise _UrgentPriorityUnavailable("binding hint malformed")
                continue
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, sqlite3.Error):
        if urgent_only:
            raise _UrgentPriorityUnavailable("binding hints unavailable")
        candidates = []
    try:
        signal_events, _, signal_finals = proofs._records(session.ledger, now, *future._SIGNAL)
        completed = {
            (row["identity"]["plan_id"], row["identity"]["binding_id"])
            for row in signal_events.values()
            if row["event_id"] in signal_finals
        }
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, sqlite3.Error):
        completed = set()
    by_scope = defaultdict(list)
    for binding_id, item in candidates:
        by_scope[(item["protocol_id"], item["action"], item["fund_code"])].append(
            (binding_id, item)
        )
    ordered = []
    for event in events.values():
        plan_id = event["record_id"]
        try:
            spec = future.FuturePlan.model_validate(event["identity"]["plan"])
            deadlines = []
            scoped = (
                pair
                for fund in spec.fund_codes
                for pair in by_scope.get((spec.horizon_protocol_id, spec.action, fund), ())
            )
            for binding_id, item in scoped:
                try:
                    cutoff = _instant(item["information_cutoff"])
                    deadline = _instant(item["deadline"])
                    if (
                        _instant(spec.start_at) <= cutoff < _instant(spec.end_at)
                        and now < deadline
                        and (plan_id, binding_id) not in completed
                    ):
                        deadlines.append(deadline)
                except (ValueError, KeyError, TypeError, AttributeError):
                    continue
            ordered.append(
                ((0, min(deadlines), plan_id) if deadlines else (1, now, plan_id), plan_id)
            )
        except (ValueError, KeyError, TypeError, AttributeError):
            if urgent_only:
                raise _UrgentPriorityUnavailable("plan hint malformed")
            ordered.append(((2, now, plan_id), plan_id))
    return [plan_id for key, plan_id in sorted(ordered) if not urgent_only or key[0] == 0]


def advance_signals(session, *, urgent_only=False):
    """扫描实际计划和建议，独立推进每条可登记的未来信号。"""
    with session.lock, session.ledger.lock:
        try:
            now = _instant(session.clock())
            events, _, _ = proofs._records(session.ledger, now, *future._PLAN)
            plan_ids = [event["record_id"] for event in events.values()]
            if len(plan_ids) != len(set(plan_ids)):
                raise ValueError("duplicate future plan identity")
            if type(urgent_only) is not bool:
                raise ValueError("urgent_only must be boolean")
            fallback = False
            fallback_reason = None
            try:
                plan_ids = _priority_order(session, events, now, urgent_only=urgent_only)
            except _UrgentPriorityUnavailable as exc:
                fallback = True
                fallback_reason = str(exc)
                plan_ids = _priority_order(session, events, now)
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
                "reason": "future_plan_discovery_unavailable",
                "detail": str(exc),
                "plans": [],
            }
        plans = []
        for plan_id in plan_ids:
            try:
                coverage = evaluation.coverage(session, plan_id)
                signals = []
                if coverage.get("status") == "observed":
                    for row in coverage["rows"]:
                        if row.get("status") == "waiting_signal":
                            binding_id = row.get("binding_id")
                            if not isinstance(binding_id, str) or not binding_id:
                                signals.append(
                                    {
                                        "binding_id": binding_id,
                                        "result": {
                                            "status": "unknown",
                                            "reason": "binding_id_unavailable",
                                        },
                                    }
                                )
                                continue
                            try:
                                result = future.record_signal(
                                    session, plan_id=plan_id, binding_id=binding_id
                                )
                            except (
                                OSError,
                                ValueError,
                                KeyError,
                                TypeError,
                                AttributeError,
                                RuntimeError,
                                sqlite3.Error,
                            ) as exc:
                                result = {
                                    "status": "unknown",
                                    "reason": "signal_record_unavailable",
                                    "detail": str(exc),
                                }
                            signals.append({"binding_id": binding_id, "result": result})
                plans.append({"plan_id": plan_id, "coverage": coverage, "signals": signals})
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
                RuntimeError,
                sqlite3.Error,
            ) as exc:
                plans.append(
                    {
                        "plan_id": plan_id,
                        "coverage": {
                            "status": "unknown",
                            "reason": "coverage_unavailable",
                            "detail": str(exc),
                        },
                        "signals": [],
                    }
                )
        incomplete = any(
            plan["coverage"].get("status") != "observed"
            or any(
                row.get("status") in {"unknown", "expired", "waiting_binding"}
                for row in plan["coverage"].get("rows", [])
            )
            or any(item["result"].get("status") != "locally_recorded" for item in plan["signals"])
            for plan in plans
        )
        return {
            "status": "partial" if incomplete else "observed",
            "plans": plans,
            "scan_scope": "all_plans_fallback"
            if fallback
            else "urgent_candidates"
            if urgent_only
            else "all_plans",
            "priority_fallback_reason": fallback_reason,
            "main_account_win_rate": "excluded",
            "formal_model_authorization": False,
        }


def score_registered(session):
    """逐计划复核到账案例；单个计划失败时保留原因并继续。"""
    with session.lock, session.ledger.lock:
        try:
            events, _, _ = proofs._records(session.ledger, _instant(session.clock()), *future._PLAN)
            plan_ids = sorted(event["record_id"] for event in events.values())
            if len(plan_ids) != len(set(plan_ids)):
                raise ValueError("duplicate future plan identity")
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
                "reason": "future_plan_discovery_unavailable",
                "detail": str(exc),
                "plans": [],
            }
        plans = []
        for plan_id in plan_ids:
            try:
                result = evaluation.evaluate(session, plan_id)
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
                RuntimeError,
                ArithmeticError,
                sqlite3.Error,
            ) as exc:
                result = {
                    "status": "unknown",
                    "reason": "evaluation_unavailable",
                    "detail": str(exc),
                }
            plans.append({"plan_id": plan_id, "evaluation": result})
        return {
            "status": "partial"
            if any(row["evaluation"].get("status") not in {"observed", "waiting"} for row in plans)
            else "observed",
            "plans": plans,
            "main_account_win_rate": "excluded",
            "formal_model_authorization": False,
        }
