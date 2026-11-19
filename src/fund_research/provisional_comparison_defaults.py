"""按当前配置准备本机暂定配对模拟协议。

ComparisonDefaults 定义可调整的窗口、方法文件及风险参数；
prepare_default_comparison 读取已登记的方法和开发候选模型，复用现有协议登记、
账户初始化和写后凭证。基金规则、资金及买卖阈值来自 LiveSession；样本阈值来自
开发选择策略，预算按分和基金代码确定性分配。方法文件与登记快照须逐字一致。
新协议在账户初始化前登记独立清算交接计划及观察，再固定清算条款；旧协议仅
读取已有条款。缺少计划且尚未绑定账户时等待，避免将中断的新协议当作旧协议。
新计划默认 v2 逐批清算；已有 v1 或 v2 计划按冻结版本恢复。
中断恢复使用真实时钟，计划或条款未及时固定时保留失败状态。
周期锁和账本锁覆盖查找与初始化，同基金范围已有自动窗口时保留其协议；
配置变化须等待该窗口结束后再建立新的协议。
没有合格模型或唯一方法时返回 waiting；持久化或账本损坏等异常继续向调用者报告。
同基金范围已有尚未结束的固定期限前置计划时，旧自动比较等待该窗口结束。
该入口只创建本机模拟账户和登记记录，不采集行情、不创建预测或订单、不调用 LLM。
"""

import json
from datetime import datetime, time, timedelta
from decimal import Decimal
from pathlib import Path, PurePosixPath
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, model_validator

from . import provisional_auto_liquidation_plan as auto_liquidation
from . import provisional_comparison_registry as registry
from . import provisional_liquidation_terms as liquidation
from . import provisional_model_registry as models
from . import provisional_paired_control as control
from . import provisional_paired_lot_liquidation as lot_liquidation
from . import trade_candidate_selection as selection
from .live import valuation_dates
from .models import Method, method_content_id
from .paired_portfolio_protocol import _digest
from .paper import _instant, _session
from .provisional_comparison_policy import ProvisionalComparisonPolicy

_ZONE = ZoneInfo("Asia/Shanghai")
_PREFIX = "auto-comparison-"


class ComparisonDefaults(BaseModel):
    """可变工程参数；样本门槛直接复用模型的开发选择配置。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    window_days: int = Field(ge=1, le=3650, strict=True)
    minimum_lead_minutes: int = Field(ge=1, le=1440, strict=True)
    nav_method_name: str = Field(pattern=r"^\S+$")
    nav_method_files: list[str] = Field(min_length=1)
    min_net_profit_probability: StrictFloat = Field(ge=0, le=1, allow_inf_nan=False)
    min_excess_return: Decimal = Field(allow_inf_nan=False)
    max_drawdown: Decimal = Field(ge=0, le=1, allow_inf_nan=False)
    max_unknown_fraction: Decimal = Field(ge=0, le=1, allow_inf_nan=False)
    max_single_loss: Decimal = Field(ge=0, le=1, allow_inf_nan=False)
    liquidation_version: Literal["v1", "v2"] = "v2"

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


def _budget(total, funds):
    """按分平分预算，余数按基金代码顺序分配。"""
    amount = Decimal(str(total))
    cents = amount * 100
    if not amount.is_finite() or cents != cents.to_integral_value() or cents < len(funds):
        raise ValueError("initial cash must provide at least one cent per fund")
    quotient, remainder = divmod(int(cents), len(funds))
    return {
        code: str(Decimal(quotient + (index < remainder)) / 100)
        for index, code in enumerate(sorted(funds))
    }


def _method(session, project_root, defaults, now):
    root = Path(project_root).resolve(strict=True)
    snapshots = {}
    for name in defaults.nav_method_files:
        path = (root / name).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError("NAV method file escapes project root")
        snapshots[PurePosixPath(name).name] = path.read_text(encoding="utf-8")
    matched = []
    for row in session.ledger.records("methods"):
        method = Method.model_validate(row)
        if method.name != defaults.nav_method_name or _instant(method.recorded_at) > now:
            continue
        if (
            method_content_id(
                name=method.name,
                hypothesis=method.hypothesis,
                files=method.files,
                parent_method_id=method.parent_method_id,
            )
            != method.method_id
        ):
            raise ValueError("NAV method identity invalid")
        names = [PurePosixPath(key).name for key in method.files]
        if len(names) != len(set(names)):
            continue
        actual = {PurePosixPath(key).name: value for key, value in method.files.items()}
        if actual == snapshots:
            matched.append(method)
    return matched[0] if len(matched) == 1 else None


def _model(session, policy, now):
    """按实际回执时间选择符合当前开发策略的最新可用模型。"""
    events, receipts = models._records(session.ledger, now)
    eligible = []
    for event in events:
        receipt = receipts.get(event["event_id"])
        if (
            receipt is None
            or event["identity"]["selection_policy"] != policy
            or _instant(event["identity"]["training_cutoff"]) >= now
        ):
            continue
        eligible.append((receipt["observed_at"], event["model_id"], event))
    for _, _, event in sorted(
        eligible, key=lambda item: (_instant(item[0]), item[1]), reverse=True
    ):
        try:
            status = models.inspect_provisional_candidate(session, event["model_id"])
        except (OSError, ValueError, RuntimeError):
            continue
        if status["status"] == "available" and status["model_event_id"] == event["event_id"]:
            return event
    return None


def _start(session, now, defaults):
    """选择留足准备时间且所有基金开放的下一个预测时刻。"""
    local = now.astimezone(_ZONE)
    at = time.fromisoformat(session.settings.forecast_time)
    if at.tzinfo is not None:
        raise ValueError("forecast time must use Asia/Shanghai local time")
    earliest = local + timedelta(minutes=defaults.minimum_lead_minutes)
    for offset in range(371):
        day = local.date() + timedelta(days=offset)
        start = datetime.combine(day, at, _ZONE)
        if start < earliest or not all(
            _session(day, fund.rules) for fund in session.funds.values()
        ):
            continue
        try:
            _, target = valuation_dates(session.settings, start)
        except ValueError:
            continue
        return start, target
    raise ValueError("no common future fund session available")


def _complete(session, event, *, reused, handoff):
    """只按已保存的事前计划完成账户与条款交接。"""
    protocol_id = event["protocol_id"]
    policy = event["identity"]["policy"]
    now = _instant(session.clock())
    if handoff is not None and handoff["receipt"] is None:
        if now >= _instant(policy["start_at"]):
            return {
                "status": "waiting",
                "reason": "liquidation_plan_observation_expired",
                "protocol_id": protocol_id,
            }
        handoff = auto_liquidation.observe_plan(session, protocol_id)
    control_plans, _, bindings = control._records(session.ledger, _instant(session.clock()))
    related = [p for p in control_plans.values() if p["identity"]["protocol_id"] == protocol_id]
    bound = any(p["plan_id"] in bindings for p in related)
    if handoff is None and not bound:
        return {
            "status": "waiting",
            "reason": "liquidation_plan_unavailable",
            "protocol_id": protocol_id,
        }
    if not bound and _instant(session.clock()) >= _instant(policy["start_at"]):
        return {
            "status": "waiting",
            "reason": "comparison_initialization_expired",
            "protocol_id": protocol_id,
        }
    result = control.initialize_comparison(session, policy)
    if handoff is not None:
        if _instant(handoff["receipt"]["observed_at"]) >= _instant(result["plan"]["recorded_at"]):
            raise ValueError(
                "automatic liquidation plan observation must precede account control plan"
            )
        version = auto_liquidation.plan_version(handoff["plan"])
        current = (
            liquidation.read_liquidation_terms(session, protocol_id)
            if version == "v1"
            else lot_liquidation.read_lot_terms(session, protocol_id)
        )
        current = {**current, "version": version}
        if current["status"] != "ready" and _instant(session.clock()) >= _instant(
            policy["start_at"]
        ):
            return {
                "status": "waiting",
                "reason": "liquidation_terms_expired",
                "protocol_id": protocol_id,
                "comparison": result,
                "liquidation": current,
            }
        frozen_terms = handoff["plan"]["identity"]["terms"]
        if version == "v1":
            current = liquidation.register_liquidation_terms(session, protocol_id, frozen_terms)
        else:
            current = lot_liquidation.register_lot_terms(session, protocol_id, frozen_terms)
            current = {
                **current,
                "terms_id": current["event"]["terms_id"],
                "terms": current["event"]["identity"]["terms"],
                "durability_receipt": current["receipt"],
            }
        current = {**current, "version": version}
    else:
        current = liquidation.read_liquidation_terms(session, protocol_id)
    return {
        "status": result["status"],
        "reused": reused,
        "comparison": result,
        "liquidation": current,
    }


def prepare_default_comparison(session, *, project_root, defaults, selection_policy):
    """准备或重用本机暂定配对账户；返回 ready、waiting 及其依据。"""
    defaults = ComparisonDefaults.model_validate(defaults)
    selection.plan_candidate({}, selection_policy, {}, [])
    with session.lock, session.ledger.lock:
        now = _instant(session.clock())
        from . import fixed_horizon_paired_auto_plan as fixed_plans

        for item in fixed_plans.read_plans(session, now=now):
            template = item["event"]["identity"]["fixed_policy_template"]
            if (
                set(template["funds"]) & set(session.funds)
                and now.astimezone(_ZONE).date()
                <= datetime.fromisoformat(template["end_date"]).date()
            ):
                return {
                    "status": "waiting",
                    "reason": "overlapping_fixed_comparison",
                    "plan_id": item["plan_id"],
                }
        try:
            method = _method(session, project_root, defaults, now)
        except FileNotFoundError:
            return {"status": "waiting", "reason": "nav_method_files_unavailable"}
        if method is None:
            return {"status": "waiting", "reason": "nav_method_unavailable_or_ambiguous"}
        budgets = _budget(session.settings.initial_cash, session.funds)
        funds = {
            code: {"initial_budget": budgets[code], "rules": fund.rules.model_dump(mode="json")}
            for code, fund in sorted(session.funds.items())
        }
        spec = {
            # 延续旧协议命名，版本切换只影响下一个窗口的事前计划。
            "defaults": defaults.model_dump(mode="json", exclude={"liquidation_version"}),
            "selection_policy": selection_policy,
            "nav_method_id": method.method_id,
            "funds": funds,
            "forecast_time": session.settings.forecast_time,
            "buy_threshold": session.settings.buy_threshold,
            "sell_threshold": session.settings.sell_threshold,
        }
        name = _PREFIX + _digest(spec)
        events, _ = registry._records(session.ledger, now)
        auto_liquidation._records(session, now)
        control._records(session.ledger, now)
        active, conflicts = [], []
        for event in events.values():
            policy = event["identity"]["policy"]
            if (
                not policy["policy_name"].startswith(_PREFIX)
                or set(policy["funds"]) != set(funds)
                or now.astimezone(_ZONE).date() > datetime.fromisoformat(policy["end_date"]).date()
            ):
                continue
            (active if policy["policy_name"] == name else conflicts).append(event)
        if conflicts:
            return {
                "status": "waiting",
                "reason": "overlapping_automatic_comparison",
                "protocol_ids": sorted(event["protocol_id"] for event in conflicts),
            }
        if len(active) > 1:
            raise ValueError("multiple active automatic comparison protocols")
        if active:
            current = registry.read_protocol(session, active[0]["protocol_id"])
            for key in (
                "current_configuration_status",
                "current_source_status",
                "current_model_status",
            ):
                expected = "available" if key == "current_model_status" else "matching"
                if current[key] != expected:
                    return {
                        "status": "waiting",
                        "reason": key,
                        "detail": current[key],
                        "protocol_id": active[0]["protocol_id"],
                    }
            handoff = auto_liquidation.read_plan(session, active[0]["protocol_id"])
            return _complete(session, active[0], reused=True, handoff=handoff)
        model = _model(session, selection_policy, now)
        if model is None:
            return {"status": "waiting", "reason": "eligible_provisional_model_unavailable"}
        start, target = _start(session, now, defaults)
        end_date = start.date() + timedelta(days=defaults.window_days - 1)
        if target > end_date:
            return {"status": "waiting", "reason": "window_has_no_eligible_target"}
        protocol = ProvisionalComparisonPolicy(
            policy_name=name,
            nav_method_id=method.method_id,
            candidate_model_id=model["model_id"],
            candidate_model_sha256=model["model_sha256"],
            frozen_at=now,
            start_at=start,
            end_date=end_date,
            funds=funds,
            buy_threshold=session.settings.buy_threshold,
            sell_threshold=session.settings.sell_threshold,
            min_net_profit_probability=defaults.min_net_profit_probability,
            evaluation={
                "min_completed": selection_policy["min_cases"],
                "min_dates": selection_policy["min_dates"],
                "min_excess_return": defaults.min_excess_return,
                "max_drawdown": defaults.max_drawdown,
                "max_unknown_fraction": defaults.max_unknown_fraction,
            },
            min_groups=selection_policy["min_dates"],
            min_per_class=selection_policy["min_per_class"],
            min_brier_improvement=float(selection_policy["min_brier_improvement"]),
            max_single_loss=defaults.max_single_loss,
        )
        registered = registry.register(session, protocol.model_dump(mode="json"))
        handoff = (
            auto_liquidation.create_plan(session, registered, version=defaults.liquidation_version)
            if registered["created"]
            else None
        )
        events, _ = registry._records(session.ledger, _instant(session.clock()))
        return _complete(session, events[registered["protocol_id"]], reused=False, handoff=handoff)


def load_defaults(project_root):
    """读取仓库默认配置和开发选择配置；调用方可直接提供自定义字典。"""
    root = Path(project_root)
    defaults = json.loads((root / "config/provisional-comparison-defaults.json").read_bytes())
    policy = json.loads((root / "config/trade-candidate-development-policy.json").read_bytes())
    return ComparisonDefaults.model_validate(defaults), policy
