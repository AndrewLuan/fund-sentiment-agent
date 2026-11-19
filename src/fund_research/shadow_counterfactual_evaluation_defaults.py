"""自动准备与只读发现固定期限影子模型的未来评价协议。

按模型完成观察时间和模型 ID 确定性选择已验证模型，沿用其原影子计划与基金规则，
调用现有评价协议登记器固定未来窗口、基线和覆盖口径。已有同基金范围的活动窗口
继续使用原身份；中断恢复受原开始时间限制。发现接口只读展示历史及未知状态。
本模块不创建预测、信号、交易、案例或模型，不调用外部语言模型。
"""

import hashlib
import json
from datetime import date, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from exchange_calendars.errors import CalendarError
from pydantic import BaseModel, ConfigDict, Field

from . import shadow_counterfactual_evaluation_plan as evaluations
from . import shadow_counterfactual_model_load as loader
from . import shadow_counterfactual_model_registry as models
from . import shadow_counterfactual_protocol as shadow_plans
from .paper import _instant
from .provisional_comparison_defaults import _start

_ZONE = ZoneInfo("Asia/Shanghai")


class EvaluationDefaults(BaseModel):
    """未来窗口上限和最短准备时间均可由配置调整。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    window_days: int = Field(ge=1, le=3650, strict=True)
    minimum_lead_minutes: int = Field(ge=1, le=1440, strict=True)


def _source_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


_LOADED_SOURCE = _source_hash()


def load_defaults(project_root):
    """读取默认配置；调用者也可传入同结构字典。"""
    path = Path(project_root) / "config/shadow-counterfactual-evaluation-defaults.json"
    return EvaluationDefaults.model_validate(json.loads(path.read_bytes()))


def _window(protocol, now, shadow_policy=None):
    if now < _instant(protocol["start_at"]):
        return "scheduled"
    if now.astimezone(_ZONE).date() > date.fromisoformat(protocol["end_target_date"]):
        return "ended"
    if shadow_policy:
        try:
            if not evaluations._target_keys(protocol, shadow_policy, after=now):
                return "ended"
        except (KeyError, TypeError, ValueError, CalendarError):
            pass
    return "active"


def _model_candidates(session, shadow_events, shadow_receipts, shadow_confirmations, now):
    """在已完成模型中按完成时刻、模型 ID 倒序检查当前可用性。"""
    events, receipts, confirmations, completions, uncertain = models._records(session.ledger, now)
    candidates = []
    for event in events.values():
        event_id = event["event_id"]
        if (
            event_id in uncertain
            or event_id not in receipts
            or event_id not in confirmations
            or event_id not in completions
        ):
            continue
        plan_id = event["identity"]["plan_id"]
        shadow = shadow_events.get(plan_id)
        if (
            shadow is None
            or shadow["event_id"] not in shadow_receipts
            or shadow["event_id"] not in shadow_confirmations
        ):
            continue
        policy = shadow["identity"]["policy"]
        if set(policy["funds"]) != set(session.funds) or now.astimezone(
            _ZONE
        ).date() > date.fromisoformat(policy["end_date"]):
            continue
        candidates.append(
            (completions[event_id]["observed_at"], event["model_id"], event, completions[event_id])
        )
    for _, model_id, event, completion in sorted(
        candidates, key=lambda item: (_instant(item[0]), item[1]), reverse=True
    ):
        shadow = shadow_plans.read_plan(session, event["identity"]["plan_id"])
        if (
            shadow["timing_status"] != "before_start"
            or shadow["current_configuration_status"] != "matching"
            or shadow["current_source_status"] != "matching"
        ):
            continue
        status = loader.inspect_counterfactual_model(session, model_id)
        if (
            status.get("status") == "available"
            and status.get("event_id") == event["event_id"]
            and status.get("plan_id") == event["identity"]["plan_id"]
            and status.get("model_sha256") == event["model_sha256"]
            and _instant(status["model_completed_at"]) == _instant(completion["observed_at"])
        ):
            return event, completion, shadow
    return None


def discover_future_evaluation_plans(session):
    """只读列出计划身份、窗口和当前核验状态；残缺记录显式为 unknown。"""
    with session.lock, session.ledger.lock:
        now = _instant(session.clock())
        try:
            events, receipts, completions, uncertain = evaluations._records(session.ledger, now)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            try:
                raw = session.ledger._read(evaluations._EVENTS)
                identities = [
                    {
                        "evaluation_plan_id": row.get("plan_id"),
                        "status": "unknown",
                        "reason": "evaluation_ledger_invalid",
                    }
                    for row in raw
                    if isinstance(row, dict)
                ]
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                identities = []
            return {
                "status": "unknown",
                "reason": "evaluation_ledger_invalid",
                "detail": str(exc),
                "plans": identities,
            }
        entries = []
        for event in sorted(events.values(), key=lambda row: (row["recorded_at"], row["plan_id"])):
            protocol = event["identity"]["protocol"]
            result = evaluations.read_future_evaluation(session, event["plan_id"])
            completed = (
                event["event_id"] in receipts
                and event["event_id"] in completions
                and event["event_id"] not in uncertain
            )
            entries.append(
                {
                    "evaluation_plan_id": event["plan_id"],
                    "shadow_plan_id": protocol["plan_id"],
                    "model_id": protocol["model_id"],
                    "start_at": protocol["start_at"],
                    "end_target_date": protocol["end_target_date"],
                    "window_status": _window(
                        protocol, now, event["identity"]["dependencies"].get("plan_protocol")
                    ),
                    "status": "registered"
                    if completed and result.get("status") == "registered"
                    else "unknown",
                    "reason": None
                    if completed and result.get("status") == "registered"
                    else result.get("reason", "evaluation_completion_unknown"),
                    "current_dependency_status": result.get("status"),
                    "recorded_at": event["recorded_at"],
                    "receipt": receipts.get(event["event_id"]),
                    "completion": completions.get(event["event_id"]),
                    "finalization_sync_observation": result.get("finalization_sync_observation"),
                }
            )
        return {
            "status": "observed",
            "observed_at": now.isoformat(),
            "plans": entries,
            "independent_time_authentication": "unknown",
            "completion_durability_authentication": "unknown",
        }


def prepare_default_future_evaluation(session, *, defaults):
    """复用活动评价或冻结一个可执行的未来评价；无合格依赖时等待。"""
    defaults = EvaluationDefaults.model_validate(defaults)
    try:
        with session.lock, session.ledger.lock:
            now = _instant(session.clock())
            if _source_hash() != _LOADED_SOURCE:
                return {"status": "waiting", "reason": "automatic_source_changed"}
            shadow_events, shadow_receipts, shadow_confirmations = shadow_plans._records(
                session.ledger, now
            )
            events, _, _, _ = evaluations._records(session.ledger, now)
            active = []
            for event in events.values():
                protocol = event["identity"]["protocol"]
                if _window(protocol, now) == "ended":
                    continue
                shadow = shadow_events.get(protocol["plan_id"])
                if (
                    shadow is None
                    or event["identity"]["dependencies"].get("plan_protocol")
                    != shadow["identity"]["policy"]
                ):
                    return {
                        "status": "unknown",
                        "reason": "active_shadow_identity_unavailable",
                        "evaluation_plan_id": event["plan_id"],
                    }
                if _window(protocol, now, shadow["identity"]["policy"]) == "ended":
                    continue
                if set(shadow["identity"]["policy"]["funds"]) & set(session.funds):
                    active.append((event, shadow))
            if len(active) > 1:
                return {
                    "status": "unknown",
                    "reason": "multiple_active_evaluations",
                    "evaluation_plan_ids": sorted(item[0]["plan_id"] for item in active),
                }
            if not session.settings.enabled or not session.settings.shadow_enabled:
                return {
                    "status": "waiting",
                    "reason": "shadow_configuration_disabled",
                    **({"evaluation_plan_id": active[0][0]["plan_id"]} if active else {}),
                }
            if active:
                event, shadow = active[0]
                if set(shadow["identity"]["policy"]["funds"]) != set(session.funds):
                    return {
                        "status": "waiting",
                        "reason": "active_fund_scope_changed",
                        "evaluation_plan_id": event["plan_id"],
                    }
                current = evaluations.read_future_evaluation(session, event["plan_id"])
                if current.get("status") == "registered":
                    if _instant(session.clock()) < now:
                        return {
                            "status": "unknown",
                            "reason": "automatic_clock_moved_backwards",
                            "evaluation_plan_id": event["plan_id"],
                        }
                    return {
                        "status": "ready",
                        "reused": True,
                        "evaluation_plan_id": event["plan_id"],
                        "evaluation": current,
                    }
                if now < _instant(event["identity"]["protocol"]["start_at"]):
                    recovered = evaluations.register_future_evaluation(
                        session, event["identity"]["protocol"]
                    )
                    if recovered.get("status") == "registered":
                        if _instant(session.clock()) < now:
                            return {
                                "status": "unknown",
                                "reason": "automatic_clock_moved_backwards",
                                "evaluation_plan_id": event["plan_id"],
                            }
                        return {
                            "status": "ready",
                            "reused": True,
                            "evaluation_plan_id": event["plan_id"],
                            "evaluation": recovered,
                        }
                    return {
                        "status": recovered.get("status", "unknown"),
                        "reason": recovered.get("reason", "evaluation_incomplete"),
                        "evaluation_plan_id": event["plan_id"],
                    }
                return {
                    "status": "unknown",
                    "reason": "active_evaluation_unavailable",
                    "evaluation_plan_id": event["plan_id"],
                    "detail": current.get("reason"),
                }
            chosen = _model_candidates(
                session, shadow_events, shadow_receipts, shadow_confirmations, now
            )
            if chosen is None:
                return {"status": "waiting", "reason": "eligible_model_or_shadow_plan_unavailable"}
            model, completion, shadow = chosen
            policy = shadow_plans.parse_protocol(shadow["protocol"])
            floor = max(
                now, _instant(policy.start_at) - timedelta(minutes=defaults.minimum_lead_minutes)
            )
            try:
                start, target = _start(session, floor, defaults)
            except ValueError as exc:
                return {
                    "status": "waiting",
                    "reason": "future_open_window_unavailable",
                    "detail": str(exc),
                }
            requested_end = start.date() + timedelta(days=defaults.window_days - 1)
            end = min(requested_end, policy.end_date)
            if target > end or _instant(completion["observed_at"]) >= _instant(start):
                return {"status": "waiting", "reason": "shadow_window_too_short"}
            request = evaluations.FutureEvaluationProtocol(
                plan_id=shadow["plan_id"],
                model_id=model["model_id"],
                start_at=start,
                end_target_date=end,
            )
            checked = _instant(session.clock())
            if checked < now:
                return {"status": "unknown", "reason": "automatic_clock_moved_backwards"}
            if _source_hash() != _LOADED_SOURCE or checked >= _instant(start):
                return {"status": "waiting", "reason": "automatic_dependencies_or_time_changed"}
            registered = evaluations.register_future_evaluation(
                session, request.model_dump(mode="json")
            )
            if registered.get("status") != "registered":
                return {
                    "status": registered.get("status", "unknown"),
                    "reason": registered.get("reason", "evaluation_registration_incomplete"),
                }
            return {
                "status": "ready",
                "reused": False,
                "evaluation_plan_id": registered["event"]["plan_id"],
                "evaluation": registered,
                "selection": "latest_completed_available_then_model_id_desc",
                "window_truncated_by_shadow_end": end < requested_end,
                "requested_end_target_date": requested_end.isoformat(),
            }
    except (OSError, ValueError, KeyError, TypeError, AttributeError, CalendarError) as exc:
        return {
            "status": "unknown",
            "reason": "automatic_evaluation_verification_failed",
            "detail": str(exc),
        }
