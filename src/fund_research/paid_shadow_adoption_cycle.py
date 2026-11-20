# 功能概述：为指定的独立配对账户推进当前预测的模拟动作。
# 主要职责：发现同一载体窗口内的预测与匹配信号，逐基金冻结并执行。
# 代码库关系：组合既有载体、动作、基线回退、研究意图和原子执行入口。
# 输入输出与副作用：仅处理截止前的前向预测，写入对应独立模拟账户并返回逐项状态。

from collections import Counter

from . import local_event_proofs as proofs
from . import paid_shadow_adoption_action as actions
from . import paid_shadow_adoption_carrier as carriers
from . import paid_shadow_adoption_executor as executor
from . import paid_shadow_adoption_fallback as fallback
from . import paid_shadow_adoption_intent as intents
from . import paid_shadow_adoption_scope as scope
from . import paid_shadow_future as future
from .models import Forecast
from .paper import _instant


def _call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        return {
            "status": "unknown",
            "reason": "stage_unavailable",
            "detail": f"{type(exc).__name__}: {exc}",
        }


def advance(session, binding_id):
    """扫描当前有效预测；每个基金目标日仅接受一个匹配预测。"""
    with session.lock, session.ledger.lock:
        carrier = carriers.read_carrier(session, binding_id)
        if carrier.get("status") != "locally_recorded":
            return {"status": "unknown", "reason": "carrier_unavailable", "items": []}
        plan = carriers.plans.read_plan(session, carrier["event"]["identity"]["plan_id"])
        if plan.get("status") != "locally_recorded":
            return {"status": "unknown", "reason": "plan_unavailable", "items": []}
        policy = plan["event"]["identity"]["dependencies"]["carrier"]["protocol"]
        now = _instant(session.clock())
        try:
            signals, _, finals = proofs._records(session.ledger, now, *future._SIGNAL)
            active = []
            for row in session.ledger.records("predictions"):
                prediction = Forecast.model_validate(row)
                if (
                    prediction.method_id != policy["nav_method_id"]
                    or prediction.fund_code not in policy["funds"]
                    or not _instant(prediction.issued_at) <= now < _instant(prediction.deadline)
                ):
                    continue
                try:
                    direction = scope.validate_forecast(
                        policy, prediction, decision_at=now, deadline=prediction.deadline
                    )
                except ValueError:
                    direction = None
                active.append((prediction, direction))
        except Exception as exc:
            return {
                "status": "unknown",
                "reason": "discovery_unavailable",
                "detail": f"{type(exc).__name__}: {exc}",
                "items": [],
            }
        counts = Counter((p.fund_code, p.target_nav_date) for p, _ in active)
        items = []
        for prediction, direction in sorted(
            active,
            key=lambda pair: (pair[0].target_nav_date, pair[0].fund_code, pair[0].prediction_id),
        ):
            item = {
                "fund_code": prediction.fund_code,
                "target_date": prediction.target_nav_date.isoformat(),
                "prediction_id": prediction.prediction_id,
                "baseline_action": direction,
            }
            if counts[(prediction.fund_code, prediction.target_nav_date)] != 1:
                items.append({**item, "status": "unknown", "reason": "prediction_ambiguous"})
                continue
            if direction is None:
                items.append({**item, "status": "unknown", "reason": "prediction_scope_invalid"})
                continue
            archive = carrier["archives_by_action"].get(direction)
            if direction == "hold" or archive is None:
                frozen = _call(
                    fallback.freeze_action, session, binding_id, prediction.prediction_id
                )
            else:
                matching = [
                    event
                    for event in signals.values()
                    if event["event_id"] in finals
                    and event["identity"].get("signal", {}).get("prediction_id")
                    == prediction.prediction_id
                ]
                eligible = []
                unavailable = []
                for event in matching:
                    proposal = _call(
                        intents.propose_intent,
                        session,
                        assessment_id=archive,
                        signal_id=event["record_id"],
                    )
                    if (
                        proposal.get("status") == "proposed"
                        and proposal.get("prediction_id") == prediction.prediction_id
                        and proposal.get("original_action") == direction
                    ):
                        eligible.append(event["record_id"])
                    else:
                        unavailable.append({"signal_id": event["record_id"], "result": proposal})
                if len(eligible) != 1 or unavailable:
                    items.append(
                        {
                            **item,
                            "status": "waiting" if not matching else "unknown",
                            "reason": "matching_signal_unavailable"
                            if not eligible
                            else "matching_signal_ambiguous",
                            "signal_checks": unavailable,
                        }
                    )
                    continue
                frozen = _call(actions.freeze_action, session, archive, eligible[0])
            if frozen.get("status") != "locally_recorded":
                items.append(
                    {
                        **item,
                        "status": frozen.get("status", "unknown"),
                        "phase": "freeze",
                        "result": frozen,
                    }
                )
                continue
            result = _call(executor.apply_action, session, binding_id, frozen["action_id"])
            items.append(
                {
                    **item,
                    "status": result.get("status", "unknown"),
                    "phase": "execute",
                    "action_id": frozen["action_id"],
                    "result": result,
                }
            )
        statuses = [row["status"] for row in items]
        return {
            "status": "partial"
            if any(x not in {"observed", "waiting"} for x in statuses)
            else "waiting"
            if not items or "waiting" in statuses
            else "observed",
            "binding_id": binding_id,
            "items": items,
            "main_strategy_authorized": False,
        }
