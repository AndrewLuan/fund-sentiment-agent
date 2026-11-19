"""按配置事前准备无模型共同影子计划。

复用配对模拟的开放日与方法快照检查，以及共同影子协议的登记、回执和确认。
固定基金规则、预算、持有开放日和预测截止；同一基金的有效自动窗口只保留一份。
仅把显式 v3 自动协议计入自动窗口；v1/v2 手工协议保留自身身份和历史。
入口只登记协议，账户初始化、预测、行情采集和模拟交易由各自入口负责。
"""

import json
from datetime import datetime, time, timedelta
from pathlib import Path, PurePosixPath
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import shadow_counterfactual_protocol as plans
from .paired_portfolio_protocol import _digest
from .paper import PaperStore, _instant
from .provisional_comparison_defaults import _method, _start

_ZONE = ZoneInfo("Asia/Shanghai")
_PREFIX = "auto-cold-shadow-"


class ShadowCounterfactualDefaults(BaseModel):
    """可配置的未来窗口、固定持有期和净值预测方法。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    window_days: int = Field(ge=1, le=3650, strict=True)
    minimum_lead_minutes: int = Field(ge=1, le=1440, strict=True)
    holding_sessions: int = Field(ge=1, le=1000, strict=True)
    nav_method_name: str = Field(pattern=r"^\S+$")
    nav_method_files: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_files(self):
        paths = [PurePosixPath(path) for path in self.nav_method_files]
        if (
            any(
                path.is_absolute() or ".." in path.parts or str(path) in ("", ".") for path in paths
            )
            or len(set(paths)) != len(paths)
            or len({path.name for path in paths}) != len(paths)
        ):
            raise ValueError("invalid NAV method file paths")
        return self


def load_defaults(project_root):
    """读取默认配置；调用方也可以提供同结构的自定义配置。"""
    path = Path(project_root) / "config/shadow-counterfactual-defaults.json"
    return ShadowCounterfactualDefaults.model_validate(json.loads(path.read_bytes()))


def _waiting(reason, *, plan=None, **details):
    result = {"status": "waiting", "reason": reason, **details}
    if plan is not None:
        result.update(plan_id=plan["plan_id"], plan=plan, reused=True)
    return result


def prepare_default_shadow_counterfactual(session, *, project_root, defaults):
    """返回 ready 或 waiting；重试时沿用已登记的冻结身份。"""
    defaults = ShadowCounterfactualDefaults.model_validate(defaults)
    with session.lock, session.ledger.lock:
        now = _instant(session.clock())
        events, receipts, confirmations = plans._records(session.ledger, now)
        active = [
            event
            for event in events.values()
            if plans._automatic(event["identity"]["policy"])
            and set(event["identity"]["policy"]["funds"]) & set(session.funds)
            and now.astimezone(_ZONE).date()
            <= datetime.fromisoformat(event["identity"]["policy"]["end_date"]).date()
        ]
        if len(active) > 1:
            raise ValueError("multiple overlapping automatic shadow plans")
        event = active[0] if active else None
        current = plans.read_plan(session, event["plan_id"]) if event else None
        if not session.settings.enabled or not session.settings.shadow_enabled:
            return _waiting("shadow_configuration_disabled", plan=current)
        try:
            PaperStore.require_existing_accounts(session.paper.path, ["sentiment"])
        except ValueError as exc:
            return _waiting("initial_account_unavailable", plan=current, detail=str(exc))
        try:
            method = _method(session, project_root, defaults, now)
        except FileNotFoundError:
            return _waiting("nav_method_files_unavailable", plan=current)
        if method is None:
            return _waiting("nav_method_unavailable_or_ambiguous", plan=current)
        if set(session.settings.shadow_buy_amounts) != set(session.funds):
            return _waiting("shadow_buy_amounts_unavailable", plan=current)
        funds = {
            code: {
                "amount": session.settings.shadow_buy_amounts[code],
                "rules": fund.rules.model_dump(mode="json"),
                "rule_sources": fund.rule_sources,
            }
            for code, fund in sorted(session.funds.items())
        }
        spec = {
            "defaults": defaults.model_dump(mode="json"),
            "nav_method_id": method.method_id,
            "funds": funds,
            "forecast_time": session.settings.forecast_time,
            "buy_threshold": session.settings.buy_threshold,
        }
        name = _PREFIX + _digest(spec)

        def guard(reserved):
            try:
                PaperStore.require_existing_accounts(reserved, ["sentiment"])
            except ValueError as exc:
                raise plans.AutomaticDependencyUnavailable("initial account unavailable") from exc
            try:
                checked_method = _method(session, project_root, defaults, _instant(session.clock()))
            except FileNotFoundError as exc:
                raise plans.AutomaticDependencyUnavailable("NAV method files unavailable") from exc
            checked_funds = {
                code: {
                    "amount": session.settings.shadow_buy_amounts.get(code),
                    "rules": fund.rules.model_dump(mode="json"),
                    "rule_sources": fund.rule_sources,
                }
                for code, fund in sorted(session.funds.items())
            }
            if (
                not session.settings.enabled
                or not session.settings.shadow_enabled
                or checked_method != method
                or checked_funds != funds
                or session.settings.forecast_time != spec["forecast_time"]
                or session.settings.buy_threshold != spec["buy_threshold"]
            ):
                raise plans.AutomaticDependencyUnavailable("automatic dependencies changed")

        def register(policy):
            try:
                return plans.register_plan(session, policy, _automatic_guard=guard)
            except plans.AutomaticDependencyUnavailable:
                return None

        if current:
            if current["protocol"]["name"] != name:
                return _waiting("active_plan_spec_changed", plan=current)
            for key in ("current_configuration_status", "current_source_status"):
                if current[key] != "matching":
                    return _waiting(key, plan=current, detail=current[key])
            receipt = receipts.get(event["event_id"])
            confirmation = confirmations.get(event["event_id"])
            if not confirmation:
                _, _, raw_confirmations = plans._records(session.ledger, now, include_unsealed=True)
                if (receipt and event["event_id"] not in raw_confirmations) or now >= _instant(
                    current["protocol"]["start_at"]
                ):
                    return _waiting("plan_confirmation_unavailable", plan=current)
                current = register(current["protocol"])
                if current is None:
                    return _waiting("automatic_dependencies_changed")
            return {
                "status": "ready",
                "reused": True,
                "plan_id": current["plan_id"],
                "plan": current,
            }
        if any(
            defaults.holding_sessions <= fund.rules.redemption_available_sessions
            for fund in session.funds.values()
        ):
            return _waiting("holding_period_unavailable")
        start, target = _start(session, now, defaults)
        end_date = start.date() + timedelta(days=defaults.window_days - 1)
        if target > end_date:
            return _waiting("window_has_no_eligible_target")
        # LiveSession 的日常预测截止为 forecast_time 后 15 分钟。
        cutoff = datetime.combine(
            start.date(), time.fromisoformat(session.settings.forecast_time)
        ) + timedelta(minutes=15)
        if cutoff.date() != start.date():
            return _waiting("forecast_deadline_crosses_midnight")
        policy = plans.CounterfactualAutomaticProtocol(
            name=name,
            frozen_at=now,
            start_at=start,
            end_date=end_date,
            observation_cutoff=cutoff.time(),
            exit_submission_cutoff=cutoff.time(),
            nav_method_id=method.method_id,
            model_binding="none_at_freeze",
            buy_threshold=session.settings.buy_threshold,
            holding_sessions=defaults.holding_sessions,
            funds=funds,
        )
        registered = register(policy.model_dump(mode="json"))
        if registered is None:
            return _waiting("automatic_dependencies_changed")
        return {
            "status": "ready",
            "reused": not registered["created"],
            "plan_id": registered["plan_id"],
            "plan": registered,
        }
