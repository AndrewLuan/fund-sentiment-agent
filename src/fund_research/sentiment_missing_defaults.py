# 功能概述：依据实际时间和基金开放日准备未来缺证回退政策。
# 主要职责：复用活动或未来政策，并在账本锁内按默认配置登记新窗口。
# 代码库关系：沿用现有政策注册器、基金日历和账户锁；事前政策独立于胜率提醒。
# 输入输出与副作用：只追加模拟政策证明；失效和中断保持等待，调用方决定运行时机。

from datetime import datetime, time, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field

from . import sentiment_missing_policy as policies
from .live import valuation_dates
from .paper import _instant, _session

_ZONE = ZoneInfo("Asia/Shanghai")


class MissingPolicyDefaults(BaseModel):
    """透明的工程默认值，适用于尚未冻结的未来窗口。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    action: Literal["baseline", "hold"] = "baseline"
    window_days: int = Field(default=30, ge=1, le=3650, strict=True)
    minimum_lead_minutes: int = Field(default=10, ge=1, le=1440, strict=True)


def _next_window(session, now, defaults):
    local = now.astimezone(_ZONE)
    forecast_time = time.fromisoformat(session.settings.forecast_time)
    if forecast_time.tzinfo is not None:
        raise ValueError("forecast time must use Asia/Shanghai local time")
    for offset in range(371):
        day = local.date() + timedelta(days=offset)
        forecast = datetime.combine(day, forecast_time, _ZONE)
        start = forecast - timedelta(minutes=defaults.minimum_lead_minutes)
        if _instant(start) <= now or not all(
            _session(day, item.rules) for item in session.funds.values()
        ):
            continue
        try:
            base, _ = valuation_dates(session.settings, forecast)
        except ValueError:
            continue
        if base == day:
            return start, start + timedelta(days=defaults.window_days), forecast
    raise ValueError("no common future fund session available")


def prepare_missing_policy(session, defaults):
    """以真实当前时间准备政策；重复调用复验原身份与实际回执。"""
    defaults = MissingPolicyDefaults.model_validate(
        defaults.model_dump(mode="json")
        if isinstance(defaults, MissingPolicyDefaults)
        else defaults
    )
    if session.settings.enabled is not True:
        raise ValueError("forward configuration is disabled")
    with session.lock, session.ledger.lock:
        now = _instant(session.clock())
        events, _, _ = policies._all(session.ledger, now)
        ongoing = sorted(
            (
                item
                for item in events.values()
                if _instant(item["identity"]["spec"]["end_at"]) > now
            ),
            key=lambda item: _instant(item["identity"]["spec"]["start_at"]),
        )
        start, end, forecast = _next_window(session, now, defaults)
        active_id = None
        for event in ongoing:
            try:
                proof = policies.read_missing_policy(session, event["record_id"])
            except (ValueError, OSError) as exc:
                return {
                    "status": "waiting",
                    "reason": "existing_policy_unavailable",
                    "detail": str(exc),
                    "policy_id": event["record_id"],
                }
            if proof.get("status") != "registered":
                return {
                    "status": "waiting",
                    "reason": "existing_policy_incomplete",
                    "policy_id": event["record_id"],
                }
            spec = policies.MissingPolicyRequest.model_validate(event["identity"]["spec"])
            if _instant(spec.start_at) <= now < _instant(spec.end_at):
                active_id = event["record_id"]
            if _instant(spec.end_at) <= _instant(forecast):
                start = max(start, spec.end_at.astimezone(_ZONE))
                continue
            return {
                "status": "ready",
                "policy_id": event["record_id"],
                "created": False,
                "window": spec.model_dump(mode="json"),
                "configuration_changed": spec.action != defaults.action
                or _instant(spec.end_at) - _instant(spec.start_at)
                != timedelta(days=defaults.window_days),
                "effective": "active" if _instant(spec.start_at) <= now else "future",
                "next_forecast_covered": _instant(spec.start_at) <= _instant(forecast),
                "active_policy_id": active_id,
                "execution_authorized": False,
            }
        if _instant(start) >= _instant(forecast):
            start, end, forecast = _next_window(session, _instant(start), defaults)
        else:
            end = start + timedelta(days=defaults.window_days)
        result = policies.register_missing_policy(
            session, {"start_at": start, "end_at": end, "action": defaults.action}
        )
        if result.get("status") != "observed":
            return {
                "status": "waiting",
                "reason": "new_policy_incomplete",
                "policy_id": result["event"]["record_id"],
            }
        return {
            "status": "ready",
            "policy_id": result["event"]["record_id"],
            "created": result["created"],
            "window": result["event"]["identity"]["spec"],
            "first_forecast_at": forecast.isoformat(),
            "configuration_changed": False,
            "effective": "future",
            "next_forecast_covered": True,
            "active_policy_id": active_id,
            "execution_authorized": False,
        }
