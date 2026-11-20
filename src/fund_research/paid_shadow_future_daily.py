# 功能概述：发现已登记未来评价，并为截止前的实际建议登记影子信号。
# 代码库关系：复用未来计划、覆盖检查及信号入口；评分和账户胜率分别处理。
# 输入输出与副作用：在本机项目锁内逐计划处理；保留未知、等待和过期原因。

import sqlite3

from . import local_event_proofs as proofs
from . import paid_shadow_future as future
from . import paid_shadow_future_evaluation as evaluation
from .paper import _instant


def advance_signals(session):
    """扫描实际计划和建议，独立推进每条可登记的未来信号。"""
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
