# 功能概述：按真实未来开放日准备逐建议影子监督协议。
# 代码库关系：复用缺证政策的基金日历、固定期限协议及本地账本锁。
# 输入输出与副作用：只登记未来协议；已有窗口复用原身份，缺配置或证明时保留原因。
# 独立时间、数据来源与最终持久化认证保持未知。

from datetime import time, timedelta

from filelock import Timeout
from pydantic import BaseModel, ConfigDict, Field

from . import sentiment_missing_defaults as windows
from . import shadow_advice_horizon_protocol as plans
from .paper import _instant


class HorizonDefaults(BaseModel):
    """为尚未开始的窗口提供可配置工程默认值。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    window_days: int = Field(default=30, ge=1, le=3650, strict=True)
    minimum_lead_minutes: int = Field(default=10, ge=1, le=1440, strict=True)
    holding_sessions: int = Field(default=10, ge=1, le=1000, strict=True)
    exit_submission_cutoff: time = time(23, 30)


def prepare_default_protocol(session, defaults=None):
    """复用覆盖下次预测的现有窗口，或登记未来窗口。"""
    common = {
        "scope": "local_shadow_simulation",
        "main_account_win_rate": "excluded",
        "independent_time_authentication": "unknown",
        "final_observation_durability_authentication": "unknown",
    }
    try:
        settings = HorizonDefaults.model_validate(defaults or {})
        if settings.exit_submission_cutoff.tzinfo is not None:
            raise ValueError("exit submission cutoff must use local time")
        if not session.settings.enabled or not session.settings.shadow_enabled:
            return {**common, "status": "waiting", "reason": "shadow_disabled"}
        with session.lock, session.ledger.lock:
            now = _instant(session.clock())
            window_settings = windows.MissingPolicyDefaults(
                window_days=settings.window_days,
                minimum_lead_minutes=settings.minimum_lead_minutes,
            )
            start, _, forecast = windows._next_window(session, now, window_settings)
            events, observations, finals = plans._records(session, now)
            candidates = []
            for event in events.values():
                policy = plans._policy(event["identity"]["policy"])
                if policy.end_date >= forecast.astimezone(plans._ZONE).date():
                    candidates.append((policy, event))
            candidates.sort(key=lambda pair: _instant(pair[0].start_at))
            if candidates:
                policy, event = candidates[0]
                if _instant(policy.start_at) > _instant(forecast):
                    return {
                        **common,
                        "status": "waiting",
                        "reason": "future_protocol_gap",
                        "protocol_id": event["record_id"],
                    }
                if event["event_id"] not in observations or event["event_id"] not in finals:
                    return {
                        **common,
                        "status": "unknown",
                        "reason": "protocol_observation_incomplete",
                        "protocol_id": event["record_id"],
                    }
                existing = plans.read_protocol(session, event["record_id"])
                if existing.get("status") != "ready":
                    return {
                        **common,
                        "status": "unknown",
                        "reason": "protocol_dependencies_unavailable",
                        "protocol_id": event["record_id"],
                    }
                return {
                    **common,
                    "status": "ready",
                    "protocol_id": event["record_id"],
                    "event": event,
                    "created": False,
                    "first_forecast_at": forecast.isoformat(),
                    "next_forecast_at": forecast.isoformat(),
                    "effective_start_at": policy.start_at.isoformat(),
                    "next_forecast_is_today": forecast.astimezone(plans._ZONE).date()
                    == now.astimezone(plans._ZONE).date(),
                    "configuration_changed": policy.holding_sessions != settings.holding_sessions
                    or policy.exit_submission_cutoff != settings.exit_submission_cutoff
                    or (policy.end_date - policy.start_at.astimezone(plans._ZONE).date()).days + 1
                    != settings.window_days,
                }
            funds = {
                code: {
                    "rules": fund.rules.model_dump(mode="json"),
                    "rule_sources": fund.rule_sources,
                    "buy_amount": str(session.settings.shadow_buy_amounts[code]),
                    "buy_amount_source": session.settings.shadow_buy_sources[code],
                    "sell_holding": session.settings.shadow_sell_policies[code],
                }
                for code, fund in session.funds.items()
            }
            policy = {
                "start_at": start,
                "end_date": start.astimezone(plans._ZONE).date()
                + timedelta(days=settings.window_days - 1),
                "holding_sessions": settings.holding_sessions,
                "exit_submission_cutoff": settings.exit_submission_cutoff,
                "funds": funds,
            }
            result = plans.register_protocol(session, policy)
            if result.get("status") != "ready":
                return {
                    **common,
                    "status": result.get("status", "unknown"),
                    "reason": result.get("reason", "protocol_registration_incomplete"),
                    "protocol_id": result.get("protocol_id"),
                }
            return {
                **common,
                "status": "ready",
                "protocol_id": result["protocol_id"],
                "event": result["event"],
                "created": result["created"],
                "first_forecast_at": forecast.isoformat(),
                "next_forecast_at": forecast.isoformat(),
                "effective_start_at": result["event"]["identity"]["policy"]["start_at"],
                "next_forecast_is_today": forecast.astimezone(plans._ZONE).date()
                == now.astimezone(plans._ZONE).date(),
                "configuration_changed": False,
            }
    except Timeout:
        return {**common, "status": "waiting", "reason": "protocol_locked"}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return {
            **common,
            "status": "unknown",
            "reason": "protocol_preparation_unavailable",
            "detail": str(exc),
        }
