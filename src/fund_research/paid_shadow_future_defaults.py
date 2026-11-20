# 功能概述：为已登记到账影子模型准备未来对照窗口。
# 代码库关系：复用期限协议默认入口、模型登记和未来计划；主策略保持独立。
# 输入输出与副作用：只登记实际未来窗口；现有窗口按原身份恢复。

from datetime import datetime, time
from zoneinfo import ZoneInfo

from . import local_event_proofs as proofs
from . import paid_shadow_adoption_assessment as assessment
from . import paid_shadow_adoption_policy as policies
from . import paid_shadow_future as future
from . import paid_shadow_model as models
from . import shadow_advice_horizon_defaults as horizon_defaults
from .paper import _instant

_ZONE = ZoneInfo("Asia/Shanghai")


def prepare_future_plans(session):
    """按已配置基金和下次预测准备买卖模型的未来观察窗口。"""
    with session.lock, session.ledger.lock:
        try:
            horizon = horizon_defaults.prepare_default_protocol(session)
            if horizon.get("status") != "ready":
                return {
                    "status": "waiting",
                    "reason": "horizon_unavailable",
                    "horizon": horizon,
                    "plans": [],
                }
            now = _instant(session.clock())
            start = _instant(horizon["next_forecast_at"])
            if start <= now:
                return {"status": "waiting", "reason": "forecast_window_started", "plans": []}
            policy = horizon["event"]["identity"]["policy"]
            end_date = future.horizons._policy(policy).end_date
            end = _instant(datetime.combine(end_date, time.max, _ZONE))
            events, _, _ = proofs._records(session.ledger, now, *future._PLAN)
            model_events, _, _ = proofs._records(session.ledger, now, *models._EVENTS)
            policy_events, _, policy_finals = proofs._records(session.ledger, now, *policies._NAMES)
            funds = sorted(session.funds)
            output = []
            for action, target in future._TARGETS.items():
                active = []
                for event in events.values():
                    spec = future.FuturePlan.model_validate(event["identity"]["plan"])
                    if (
                        spec.action == action
                        and set(funds) & set(spec.fund_codes)
                        and _instant(spec.start_at) <= start < _instant(spec.end_at)
                    ):
                        active.append(event)
                if len(active) > 1:
                    output.append(
                        {"action": action, "status": "unknown", "reason": "multiple_future_windows"}
                    )
                    continue
                if active:
                    active_spec = future.FuturePlan.model_validate(active[0]["identity"]["plan"])
                    if set(active_spec.fund_codes) != set(funds):
                        output.append(
                            {
                                "action": action,
                                "status": "unknown",
                                "reason": "existing_window_fund_scope_differs",
                            }
                        )
                        continue
                    result = future.read_plan(session, active[0]["record_id"])
                    output.append(
                        {
                            "action": action,
                            **result,
                            "plan_id": active[0]["record_id"],
                            "created": False,
                            "configuration_changed": (
                                active_spec.horizon_protocol_id != horizon["protocol_id"]
                                or active_spec.forecast_start_time
                                != time.fromisoformat(session.settings.forecast_time)
                            ),
                        }
                    )
                    continue
                completed = []
                for event in policy_events.values():
                    spec = future.FuturePlan.model_validate(event["identity"]["plan"])
                    ended = _instant(spec.end_at)
                    if (
                        spec.action == action
                        and spec.target == target
                        and set(spec.fund_codes) == set(funds)
                        and ended < start
                    ):
                        completed.append((ended, event, spec))
                preferred_model = None
                selection = None
                if completed:
                    latest_end = max(item[0] for item in completed)
                    latest = [item for item in completed if item[0] == latest_end]
                    if len(latest) != 1:
                        output.append(
                            {
                                "action": action,
                                "status": "unknown",
                                "reason": "assessment_window_ambiguous",
                            }
                        )
                        continue
                    _, policy_event, previous = latest[0]
                    if policy_event["event_id"] not in policy_finals:
                        output.append(
                            {
                                "action": action,
                                "status": "unknown",
                                "reason": "assessment_policy_unavailable",
                            }
                        )
                        continue
                    if latest_end > now:
                        checked = {"status": "waiting", "reason": "assessment_window_open"}
                    else:
                        checked = assessment.assess_policy(session, policy_event["record_id"])
                    if checked.get("status") == "waiting":
                        preferred_model = previous.model_id
                        selection = {
                            "policy_id": policy_event["record_id"],
                            "status": "waiting",
                            "reason": checked.get("reason"),
                        }
                    elif checked.get("status") != "observed" or checked.get("outcome") not in {
                        "research_threshold_reached",
                        "research_threshold_not_reached",
                        "insufficient_samples",
                    }:
                        output.append(
                            {
                                "action": action,
                                "status": "unknown",
                                "reason": "assessment_unavailable",
                                "assessment": checked,
                            }
                        )
                        continue
                    else:
                        assessed_at = _instant(checked["observed_at"])
                        current = _instant(session.clock())
                        if assessed_at > current or current >= start:
                            output.append(
                                {
                                    "action": action,
                                    "status": "waiting",
                                    "reason": "assessment_outside_future_window",
                                }
                            )
                            continue
                        selection = {
                            "policy_id": policy_event["record_id"],
                            "outcome": checked["outcome"],
                            "observed_at": checked["observed_at"],
                        }
                        if checked["outcome"] == "research_threshold_reached":
                            preferred_model = previous.model_id
                candidates = []
                unavailable = []
                for event in model_events.values():
                    identity = event["identity"]
                    if identity.get("fund_code") != action or identity.get("target") != target:
                        continue
                    checked = models.read_model(session, event["record_id"])
                    if checked.get("status") == "locally_recorded":
                        candidates.append(
                            (_instant(checked["sync_observation"]["observed_at"]), event)
                        )
                    else:
                        unavailable.append(event["record_id"])
                if unavailable:
                    output.append(
                        {
                            "action": action,
                            "status": "unknown",
                            "reason": "model_history_unavailable",
                            "model_ids": unavailable,
                        }
                    )
                    continue
                if not candidates:
                    output.append(
                        {"action": action, "status": "waiting", "reason": "model_unavailable"}
                    )
                    continue
                newest = max(item[0] for item in candidates)
                selected = (
                    [
                        event
                        for observed, event in candidates
                        if event["record_id"] == preferred_model
                    ]
                    if preferred_model
                    else [event for observed, event in candidates if observed == newest]
                )
                if len(selected) != 1:
                    output.append(
                        {
                            "action": action,
                            "status": "unknown",
                            "reason": "assessed_model_unavailable"
                            if preferred_model
                            else "model_identity_ambiguous",
                        }
                    )
                    continue
                request = {
                    "model_id": selected[0]["record_id"],
                    "horizon_protocol_id": horizon["protocol_id"],
                    "action": action,
                    "target": target,
                    "fund_codes": funds,
                    "forecast_start_time": session.settings.forecast_time,
                    "forecast_window_minutes": 15,
                    "start_at": start.isoformat(),
                    "end_at": end.isoformat(),
                }
                result = future.register_plan(session, request)
                output.append({"action": action, **result, "selection": selection})
            return {
                "status": "observed"
                if all(row["status"] == "locally_recorded" for row in output)
                else "partial",
                "plans": output,
                "main_account_win_rate": "excluded",
                "formal_model_authorization": False,
            }
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
            return {
                "status": "unknown",
                "reason": "future_preparation_unavailable",
                "detail": str(exc),
                "plans": [],
            }
