# 功能概述：为未来通用载体准备独立采用研究账户。
# 主要职责：匹配已完成评价与未来窗口，唯一时冻结评价并初始化账户。
# 代码库关系：复用已有评价、归档、载体计划与账户绑定入口。
# 输入输出与副作用：只在未来窗口前追加本地证明并初始化独立模拟库，不提交订单。

from . import generic_paired_carrier_registry as generic
from . import local_event_proofs as proofs
from . import paid_shadow_adoption_archive as archives
from . import paid_shadow_adoption_carrier as carriers
from . import paid_shadow_adoption_carrier_plan as plans
from . import paid_shadow_adoption_intent as intents
from . import paid_shadow_adoption_policy as policies
from . import paid_shadow_future as future
from .paper import _instant


def _compatible_future_plan(session, previous_id, previous, start, end_date, events, finals):
    """查找采用研究对应的后续信号窗口；保留未知和多个匹配。"""
    from datetime import date
    from zoneinfo import ZoneInfo

    prior = future.read_plan(session, previous_id)
    if prior.get("status") != "locally_recorded":
        return {"status": "unknown", "reason": "evaluated_future_plan_unavailable"}
    horizon = intents._horizon_terms(prior)
    candidates, unavailable = [], []
    for event in events.values():
        spec = future.FuturePlan.model_validate(event["identity"]["plan"])
        if (
            spec.model_id != previous.model_id
            or spec.action != previous.action
            or spec.target != previous.target
            or set(spec.fund_codes) != set(previous.fund_codes)
            or _instant(spec.start_at) < start
            or _instant(spec.start_at).astimezone(ZoneInfo("Asia/Shanghai")).date()
            > date.fromisoformat(end_date)
        ):
            continue
        if event["event_id"] not in finals:
            unavailable.append(event["record_id"])
            continue
        checked = future.read_plan(session, event["record_id"])
        if checked.get("status") != "locally_recorded":
            unavailable.append(event["record_id"])
        elif intents._horizon_terms(checked) == horizon:
            candidates.append(event["record_id"])
    if unavailable:
        return {
            "status": "unknown",
            "reason": "future_signal_plan_unavailable",
            "plan_ids": unavailable,
        }
    if len(candidates) != 1:
        return {
            "status": "waiting",
            "reason": "future_signal_plan_unavailable_or_ambiguous",
            "plan_ids": candidates,
        }
    return {"status": "ready", "plan_id": candidates[0]}


def prepare(session, assessed):
    """只选择方向内唯一且已达门槛的研究评价，逐载体保留等待和异常。"""
    with session.lock, session.ledger.lock:
        try:
            now = _instant(session.clock())
            events, _, _ = generic._records(session.ledger, now)
            plan_events, _, _ = proofs._records(session.ledger, now, *plans._EVENTS)
            assessment_items = assessed["items"]
            if not isinstance(assessment_items, list):
                raise ValueError("assessment_items_unavailable")
            policy_events, _, policy_finals = proofs._records(session.ledger, now, *policies._NAMES)
            future_events, _, future_finals = proofs._records(session.ledger, now, *future._PLAN)
            by_policy = {row["policy_id"]: row["result"] for row in assessment_items}
            if len(by_policy) != len(assessment_items):
                raise ValueError("assessment_policy_ambiguous")
            policy_specs = []
            for event in policy_events.values():
                if event["event_id"] not in policy_finals:
                    continue
                spec = future.FuturePlan.model_validate(event["identity"]["plan"])
                policy_specs.append((event["record_id"], spec, event["identity"]["policy_id"]))
        except Exception as exc:
            return {
                "status": "unknown",
                "reason": "preparation_discovery_unavailable",
                "detail": f"{type(exc).__name__}: {exc}",
                "items": [],
            }
        items = []
        for event in sorted(events.values(), key=lambda e: e["protocol_id"]):
            carrier_id = event["protocol_id"]
            try:
                policy = event["identity"]["policy"]
                start = _instant(policy["start_at"])
                if now >= start:
                    continue
                existing = [
                    x for x in plan_events.values() if x["identity"]["carrier_id"] == carrier_id
                ]
                if len(existing) > 1:
                    raise ValueError("carrier_plan_ambiguous")
                if existing:
                    plan = plans.read_plan(session, existing[0]["record_id"])
                    if plan.get("status") != "locally_recorded":
                        items.append(
                            {
                                "carrier_id": carrier_id,
                                "status": "unknown",
                                "reason": "existing_plan_unavailable",
                                "result": plan,
                            }
                        )
                        continue
                else:
                    carrier = generic.read_carrier(session, carrier_id)
                    if carrier.get("status") != "ready":
                        items.append(
                            {
                                "carrier_id": carrier_id,
                                "status": "waiting",
                                "reason": "carrier_not_ready",
                                "result": carrier,
                            }
                        )
                        continue
                    candidates = {"buy": [], "sell": []}
                    eligible_windows = {"buy": [], "sell": []}
                    unresolved = []
                    for policy_id, spec, previous_id in policy_specs:
                        if (
                            set(spec.fund_codes) != set(policy["funds"])
                            or _instant(spec.end_at) >= start
                        ):
                            continue
                        eligible_windows[spec.action].append(
                            (policy_id, _instant(spec.end_at), previous_id, spec)
                        )
                    for action, windows in eligible_windows.items():
                        if not windows:
                            continue
                        latest_end = max(entry[1] for entry in windows)
                        latest = [entry for entry in windows if entry[1] == latest_end]
                        if len(latest) != 1:
                            unresolved.extend(entry[0] for entry in latest)
                            continue
                        policy_id, _, previous_id, spec = latest[0]
                        result = by_policy.get(policy_id)
                        if (
                            not isinstance(result, dict)
                            or result.get("status") != "observed"
                            or result.get("outcome")
                            not in {
                                "research_threshold_reached",
                                "research_threshold_not_reached",
                                "insufficient_samples",
                            }
                        ):
                            unresolved.append(policy_id)
                        elif result["outcome"] == "research_threshold_reached":
                            compatible = _compatible_future_plan(
                                session,
                                previous_id,
                                spec,
                                start,
                                policy["end_date"],
                                future_events,
                                future_finals,
                            )
                            if compatible["status"] == "ready":
                                candidates[action].append(policy_id)
                            else:
                                unresolved.append(
                                    {"policy_id": policy_id, "future_plan": compatible}
                                )
                    if unresolved:
                        items.append(
                            {
                                "carrier_id": carrier_id,
                                "status": "waiting",
                                "reason": "assessment_ambiguous_or_unavailable",
                                "candidates": candidates,
                                "unresolved": unresolved,
                            }
                        )
                        continue
                    if not any(candidates.values()):
                        items.append(
                            {
                                "carrier_id": carrier_id,
                                "status": "waiting",
                                "reason": "no_eligible_assessment",
                            }
                        )
                        continue
                    selected = {"buy": None, "sell": None}
                    failures = []
                    for action, ids in candidates.items():
                        if ids:
                            archived = archives.freeze_assessment(
                                session, ids[0], future_start=start.isoformat()
                            )
                            if archived.get("status") == "locally_recorded":
                                selected[action] = archived["assessment_id"]
                            else:
                                failures.append({"action": action, "result": archived})
                    if failures:
                        items.append(
                            {
                                "carrier_id": carrier_id,
                                "status": "unknown",
                                "reason": "assessment_archive_unavailable",
                                "failures": failures,
                            }
                        )
                        continue
                    plan = plans.register_plan(session, carrier_id, selected)
                if plan.get("status") != "locally_recorded":
                    items.append(
                        {
                            "carrier_id": carrier_id,
                            "status": plan.get("status", "unknown"),
                            "reason": "plan_unavailable",
                            "result": plan,
                        }
                    )
                    continue
                binding = carriers.initialize(session, plan["plan_id"])
                items.append(
                    {
                        "carrier_id": carrier_id,
                        "status": binding.get("status", "unknown"),
                        "result": binding,
                    }
                )
            except Exception as exc:
                items.append(
                    {
                        "carrier_id": carrier_id,
                        "status": "unknown",
                        "reason": "carrier_preparation_unavailable",
                        "detail": f"{type(exc).__name__}: {exc}",
                    }
                )
        states = [item["status"] for item in items]
        return {
            "status": "partial"
            if any(x not in {"locally_recorded", "waiting"} for x in states)
            else "waiting"
            if "waiting" in states
            else "observed",
            "items": items,
            "main_strategy_authorized": False,
        }
