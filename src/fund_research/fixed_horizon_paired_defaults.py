"""准备独立固定期限配对策略的未来载体与事前交接。

prepare_default_fixed_paired 先复用已登记的唯一未来评价及现有 NAV 方法、基金规则、
模拟预算，再登记固定策略前置占用。它依次调用现有协议登记、受控
双账户初始化、v2 逐批条款、自动计划 finalize 及固定策略登记器；中断时只按已保存
模板恢复，配置、源码、身份或截止不符时等待。旧配对窗口及不同固定窗口不得重叠。
本入口只创建本机研究载体和事前记录；不产生预测、信号或订单，不调用语言模型。
"""

import hashlib
import json
from datetime import date, timedelta
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, StrictFloat

from . import fixed_horizon_paired_auto_plan as plans
from . import fixed_horizon_paired_evidence as evidence
from . import fixed_horizon_paired_guard as guard
from . import fixed_horizon_paired_policy as fixed_policy
from . import generic_paired_carrier_policy as generic_policy
from . import generic_paired_carrier_registry as generic_registry
from . import main_strategy_sizing_v2 as sizing
from . import paired_portfolio_protocol as directories
from . import provisional_comparison_defaults as comparison_defaults
from . import provisional_comparison_registry as registry
from . import provisional_paired_control as control
from . import provisional_paired_lot_liquidation as liquidation
from . import shadow_counterfactual_evaluation_defaults as evaluation_defaults
from . import shadow_counterfactual_evaluation_plan as evaluation_plans
from . import shadow_counterfactual_protocol as shadow_plans
from .paper import ALLOCATION_CONTEXT, _instant

_ZONE = ZoneInfo("Asia/Shanghai")
_PREFIX = "fixed-auto-"


def _live_budget(total, funds):
    """冻结主账户每只基金满额买入的分位金额与未分配现金。"""
    initial = Decimal(str(total))
    if not initial.is_finite() or initial <= 0 or not funds:
        raise ValueError("main initial cash unavailable")
    with localcontext(ALLOCATION_CONTEXT):
        if initial != initial.quantize(Decimal("0.01")):
            raise ValueError("main initial cash requires whole cents")
        cap = sizing.equal_sleeve_cap(initial, len(funds))
        reserve = initial
        budgets = {}
        for code in sorted(funds):
            allocated = sizing.exact_order_amount(cap, reserve)
            if allocated <= 0 or allocated > reserve:
                raise ValueError("main equal sleeve amount unavailable")
            budgets[code] = str(allocated)
            reserve -= allocated
    return budgets, str(reserve), str(cap)


class FixedPairedDefaults(BaseModel):
    """固定期限模型门控与缺信号回退的未来默认值。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    min_fixed_horizon_probability: StrictFloat = Field(ge=0, le=1, allow_inf_nan=False)
    unavailable_buy_fallback: Literal["nav_baseline", "hold"]


def _source():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


_LOADED_SOURCE = _source()


def load_defaults(project_root):
    """读取固定策略门控默认值与现有载体/开发选择配置。"""
    root = Path(project_root)
    fixed = FixedPairedDefaults.model_validate(
        json.loads((root / "config/fixed-horizon-paired-defaults.json").read_bytes())
    )
    carrier, selection = comparison_defaults.load_defaults(root)
    return fixed, carrier, selection


def _not_ended(policy, now):
    return now.astimezone(_ZONE).date() <= date.fromisoformat(policy["end_date"])


def _compatible_existing(session, plans_seen, now):
    """同基金范围已有计划时只沿原身份恢复。"""
    current = [
        item
        for item in plans_seen
        if set(item["event"]["identity"]["fixed_policy_template"]["funds"]) & set(session.funds)
        and _not_ended(item["event"]["identity"]["fixed_policy_template"], now)
    ]
    if len(current) > 1:
        raise ValueError("multiple active fixed paired plans")
    return current[0] if current else None


def _evaluation(session, now):
    found = evaluation_defaults.discover_future_evaluation_plans(session)
    if found.get("status") != "observed":
        return None, "evaluation_discovery_unavailable"
    shadow_events, _, _ = shadow_plans._records(session.ledger, now)
    evaluation_events, _, _, _ = evaluation_plans._records(session.ledger, now)
    eligible = []
    for item in found["plans"]:
        if item["status"] != "registered" or item["window_status"] == "ended":
            continue
        event = shadow_events.get(item["shadow_plan_id"])
        if event is None:
            return None, "shadow_plan_unavailable"
        shadow = event["identity"]["policy"]
        if set(shadow["funds"]) == set(session.funds):
            evaluation_event = evaluation_events.get(item["evaluation_plan_id"])
            if evaluation_event is None:
                return None, "evaluation_event_unavailable"
            eligible.append(
                (
                    {
                        **item,
                        "model_sha256": evaluation_event["identity"]["dependencies"][
                            "model_sha256"
                        ],
                    },
                    shadow,
                )
            )
        elif set(shadow["funds"]) & set(session.funds):
            return None, "evaluation_fund_scope_changed"
    if len(eligible) != 1:
        return None, "eligible_evaluation_unavailable_or_ambiguous"
    return eligible[0], None


def _continue(session, plan, now):
    """依据已写计划恢复同一载体与策略，不回填真实时刻。"""
    identity = plan["event"]["identity"]
    carrier = identity["carrier_policy"]
    template = identity["fixed_policy_template"]
    if _instant(session.clock()) >= _instant(template["start_at"]):
        final = plan.get("finalization")
        if final is not None and plan.get("finalization_observation") is not None:
            from . import fixed_horizon_paired_discovery as discovery

            report = discovery.discover_fixed_paired(session)
            carrier_id = final["identity"]["carrier_protocol_id"]
            matches = [
                item for item in report["carriers"] if item["carrier_protocol_id"] == carrier_id
            ]
            if (
                report["registry_status"] == "verified"
                and len(matches) == 1
                and matches[0]["state"] == "active"
                and matches[0]["binding_status"] == "ready"
                and matches[0]["executor_identity_status"] == "matching"
            ):
                return {
                    "status": "ready",
                    "reused": True,
                    "plan_id": plan["plan_id"],
                    "protocol_id": carrier_id,
                    "policy_id": matches[0]["policy_id"],
                    "discovery": matches[0],
                    "independent_time_authentication": "unknown",
                }
        return {
            "status": "waiting",
            "reason": "fixed_preparation_window_expired",
            "plan_id": plan["plan_id"],
        }
    if identity["executor_identity"] != guard.executor_identity():
        return {
            "status": "waiting",
            "reason": "fixed_executor_identity_changed",
            "plan_id": plan["plan_id"],
        }
    if not template["policy_name"].startswith(_PREFIX + _LOADED_SOURCE + "-"):
        return {
            "status": "waiting",
            "reason": "fixed_preparation_source_changed",
            "plan_id": plan["plan_id"],
        }
    prepared = plans.reserve_plan(
        session,
        carrier_policy=carrier,
        fixed_policy_template=template,
        executor_identity=identity["executor_identity"],
    )
    if prepared["status"] != "ready":
        return {"status": "waiting", "reason": prepared.get("reason"), "plan_id": plan["plan_id"]}
    if carrier.get("schema_version") in {"generic_paired_carrier_v2", "generic_paired_carrier_v3"}:
        initialized = control.initialize_comparison(session, carrier, preplan_id=plan["plan_id"])
        registered = initialized["protocol"]
    else:
        registered = registry.register(session, carrier)
        initialized = control.initialize_comparison(session, carrier)
    if initialized["protocol"]["protocol_id"] != registered["protocol_id"]:
        raise ValueError("fixed automatic carrier identity changed")
    terms = liquidation.register_lot_terms(session, registered["protocol_id"])
    final = plans.finalize_plan(
        session, plan_id=plan["plan_id"], paired_path=initialized["paired_path"]
    )
    if final["status"] != "ready":
        return {
            "status": "waiting",
            "reason": final.get("reason"),
            "plan_id": plan["plan_id"],
            "protocol_id": registered["protocol_id"],
        }
    # 重试结果同时包含前置计划 event 和最终策略 finalization。
    event = final.get("finalization") or final.get("event")
    if event is None:
        raise ValueError("fixed automatic finalization unavailable")
    result = evidence.register_policy(
        session,
        initialized["paired_path"],
        carrier_protocol_id=registered["protocol_id"],
        policy=event["identity"]["fixed_policy"],
    )
    return {
        "status": "ready" if result.get("status") == "observed" else "waiting",
        "reason": None
        if result.get("status") == "observed"
        else result.get("reason", "fixed_registration_unavailable"),
        "plan_id": plan["plan_id"],
        "protocol_id": registered["protocol_id"],
        "policy_id": result.get("event", {}).get("record_id"),
        "registration": result,
        "liquidation": {"version": "v2", "terms_id": terms["event"]["terms_id"]},
        "independent_time_authentication": "unknown",
        **liquidation.local_lot_terms_boundary(),
    }


def prepare_default_fixed_paired(
    session, *, project_root, fixed_defaults, carrier_defaults, selection_policy
):
    """事前准备固定期限配对载体；只恢复已存在的同身份计划。"""
    fixed = FixedPairedDefaults.model_validate(fixed_defaults)
    carrier_defaults = comparison_defaults.ComparisonDefaults.model_validate(carrier_defaults)
    comparison_defaults.selection.plan_candidate({}, selection_policy, {}, [])
    with session.lock, session.ledger.lock:
        now = _instant(session.clock())
        if _source() != _LOADED_SOURCE:
            return {"status": "waiting", "reason": "fixed_preparation_source_changed"}
        if session.settings.enabled is not True or session.settings.shadow_enabled is not True:
            return {"status": "waiting", "reason": "fixed_configuration_disabled"}
        try:
            executor_identity = guard.executor_identity()
        except ValueError:
            return {"status": "waiting", "reason": "fixed_executor_identity_unavailable"}
        previous = _compatible_existing(session, plans.read_plans(session, now=now), now)
        if previous is not None:
            return _continue(session, previous, now)
        selected, reason = _evaluation(session, now)
        if selected is None:
            return {"status": "waiting", "reason": reason}
        evaluation, shadow = selected
        try:
            method = comparison_defaults._method(session, project_root, carrier_defaults, now)
        except FileNotFoundError:
            return {"status": "waiting", "reason": "nav_method_files_unavailable"}
        if method is None or method.method_id != shadow["nav_method_id"]:
            return {"status": "waiting", "reason": "fixed_nav_method_unavailable_or_changed"}
        floor = max(now, _instant(evaluation["start_at"]))
        start, target = comparison_defaults._start(session, floor, carrier_defaults)
        end_date = min(
            start.date() + timedelta(days=carrier_defaults.window_days - 1),
            date.fromisoformat(evaluation["end_target_date"]),
        )
        if target > end_date:
            return {"status": "waiting", "reason": "fixed_window_has_no_eligible_target"}
        events, _ = registry._records(session.ledger, now)
        generic_events, _, _ = generic_registry._records(session.ledger, now)
        for event in (*events.values(), *generic_events.values()):
            policy = event["identity"]["policy"]
            if (
                set(policy["funds"]) & set(session.funds)
                and _not_ended(policy, now)
                and _instant(policy["start_at"]).date() <= end_date
            ):
                return {
                    "status": "waiting",
                    "reason": "overlapping_comparison",
                    "protocol_id": event["protocol_id"],
                }
        try:
            budgets, cash_reserve, sleeve_cap = _live_budget(
                session.settings.initial_cash, session.funds
            )
        except ValueError:
            return {"status": "waiting", "reason": "fixed_equal_sleeve_budget_unavailable"}
        funds = {
            code: {"initial_budget": budgets[code], "rules": fund.rules.model_dump(mode="json")}
            for code, fund in sorted(session.funds.items())
        }
        if any(shadow["funds"][code]["rules"] != funds[code]["rules"] for code in funds):
            return {"status": "waiting", "reason": "fixed_fund_rules_changed"}
        spec = {
            "evaluation_plan_id": evaluation["evaluation_plan_id"],
            "model_id": evaluation["model_id"],
            "start_at": start.isoformat(),
            "end_date": end_date.isoformat(),
            "funds": funds,
            "fixed": fixed.model_dump(mode="json"),
            "carrier_defaults": carrier_defaults.model_dump(mode="json"),
            "selection_policy": selection_policy,
        }
        name = _PREFIX + _LOADED_SOURCE + "-" + directories._digest(spec)[:32]
        template = {
            "policy_name": name,
            "shadow_plan_id": evaluation["shadow_plan_id"],
            "evaluation_plan_id": evaluation["evaluation_plan_id"],
            "model_id": evaluation["model_id"],
            "model_sha256": evaluation["model_sha256"],
            "nav_method_id": method.method_id,
            "start_at": start.isoformat(),
            "end_date": end_date.isoformat(),
            "observation_cutoff": shadow["observation_cutoff"],
            "funds": funds,
            "holding_sessions": shadow["holding_sessions"],
            "buy_threshold": session.settings.buy_threshold,
            "sell_threshold": session.settings.sell_threshold,
            **fixed.model_dump(mode="json"),
        }
        template = fixed_policy.FixedHorizonPairedPolicy.model_validate(
            {**template, "frozen_at": now}
        ).model_dump(mode="json", exclude={"frozen_at"})
        carrier = generic_policy.GenericPairedCarrierPolicyV3(
            fixed_template_sha256=directories._digest(template),
            initial_cash=str(session.settings.initial_cash),
            cash_reserve=cash_reserve,
            equal_sleeve_cap=sleeve_cap,
            nav_method_id=method.method_id,
            frozen_at=now,
            start_at=start,
            end_date=end_date,
            funds=funds,
            buy_threshold=session.settings.buy_threshold,
            sell_threshold=session.settings.sell_threshold,
            evaluation={
                "min_completed": selection_policy["min_cases"],
                "min_dates": selection_policy["min_dates"],
                "min_excess_return": carrier_defaults.min_excess_return,
                "max_drawdown": carrier_defaults.max_drawdown,
                "max_unknown_fraction": carrier_defaults.max_unknown_fraction,
            },
        ).model_dump(mode="json")
        plan = plans.reserve_plan(
            session,
            carrier_policy=carrier,
            fixed_policy_template=template,
            executor_identity=executor_identity,
        )
        if plan["status"] != "ready":
            return {
                "status": "waiting",
                "reason": plan.get("reason"),
                "plan_id": plan.get("plan_id"),
            }
        stored = next(
            item
            for item in plans.read_plans(session, now=_instant(session.clock()))
            if item["plan_id"] == plan["plan_id"]
        )
        return _continue(session, stored, now)
