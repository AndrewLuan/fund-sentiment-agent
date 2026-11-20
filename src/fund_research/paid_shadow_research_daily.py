# 功能概述：按已登记的截止时间推进到账影子研究、候选选择和模型登记。
# 代码库关系：复用既有冻结、选择与模型入口；主账户和未来验证独立。
# 输入输出与副作用：逐计划保存本机研究事件；过期、等待和异常均保留。

import sqlite3

from . import local_event_proofs as proofs
from . import paid_shadow_freeze as freeze
from . import paid_shadow_model as models
from . import paid_shadow_selection as selection
from .paper import _instant


def advance_research(session):
    """依照实际时间逐计划恢复冻结、选择和候选模型。"""
    with session.lock, session.ledger.lock:
        try:
            now = _instant(session.clock())
            plans, _, _ = proofs._records(session.ledger, now, *freeze._PLAN)
            evaluations, _, _ = proofs._records(session.ledger, now, *freeze._EVAL)
            ids = [event["record_id"] for event in plans.values()]
            if len(ids) != len(set(ids)):
                raise ValueError("duplicate research plan")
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
                "reason": "research_discovery_unavailable",
                "detail": str(exc),
                "plans": [],
            }
        results = []
        for plan_id in sorted(ids):
            try:
                plan = freeze.read_plan(session, plan_id)
                if plan.get("status") != "locally_recorded":
                    results.append(
                        {
                            "plan_id": plan_id,
                            "status": "unknown",
                            "reason": "plan_unavailable",
                            "plan": plan,
                        }
                    )
                    continue
                spec = plan["event"]["identity"]["plan"]
                matches = [
                    event
                    for event in evaluations.values()
                    if event["identity"].get("plan_id") == plan_id
                ]
                if len(matches) > 1:
                    raise ValueError("multiple frozen evaluations")
                if _instant(session.clock()) < _instant(spec["training_cutoff"]):
                    outcome = freeze.freeze_evaluation(session, plan_id)
                    results.append({"plan_id": plan_id, "stage": "freeze", **outcome})
                    continue
                if not matches:
                    results.append(
                        {
                            "plan_id": plan_id,
                            "status": "expired",
                            "reason": "evaluation_not_frozen_before_cutoff",
                        }
                    )
                    continue
                choice = selection.select_candidate(
                    session, plan_id=plan_id, evaluation_id=matches[0]["record_id"]
                )
                row = {
                    "plan_id": plan_id,
                    "stage": "selection",
                    "selection": choice,
                    "status": choice.get("status", "unknown"),
                }
                if choice.get("status") == "locally_recorded":
                    candidate = choice["event"]["identity"]["choice"]["selected"]
                    if candidate == "baseline":
                        row["reason"] = "baseline_selected"
                    else:
                        outcome = models.publish_model(
                            session,
                            selection_id=choice["selection_id"],
                            candidate=candidate,
                            target=spec["target"],
                        )
                        row.update(
                            stage="model", model=outcome, status=outcome.get("status", "unknown")
                        )
                results.append(row)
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
                results.append(
                    {
                        "plan_id": plan_id,
                        "status": "unknown",
                        "reason": "research_step_unavailable",
                        "detail": str(exc),
                    }
                )
        return {
            "status": "observed"
            if all(row["status"] == "locally_recorded" for row in results)
            else "partial",
            "plans": results,
            "main_account_win_rate": "excluded",
            "formal_model_authorization": False,
        }
