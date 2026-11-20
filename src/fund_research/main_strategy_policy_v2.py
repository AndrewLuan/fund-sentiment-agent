# 功能概述：事前登记绑定精确等权金额规则的未来主模拟账户计划。
# 主要职责：冻结原有主计划、版本化金额规则及实现身份，并校验跨版本窗口互斥。
# 代码库关系：复用 main_strategy_policy 的账户保护与 local_event_proofs 的写后观察。
# 输入输出与副作用：只登记本地研究计划，不创建订单或授权主账户策略执行。

import hashlib
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from typing import Literal

from pydantic import Field

from . import forward_cycle_registry as cycles
from . import local_event_proofs as proofs
from . import main_strategy_policy as legacy
from . import main_strategy_sizing_v2 as sizing
from . import paired_portfolio_protocol as directories
from .paper import ALLOCATION_CONTEXT, _instant

_EVENTS = "main_strategy_plan_v2_events"
_OBSERVATIONS = "main_strategy_plan_v2_observations"
_FINALS = "main_strategy_plan_v2_final_observations"
_SCHEMA = "main_strategy_plan_v2"
_SCOPE = "sentiment_main_account_strategy_v2"
_LOADED_SOURCE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class MainStrategyPlanV2(legacy.MainStrategyPlan):
    """原主策略声明加事前金额规则和固定评价器记录身份。"""

    schema_version: Literal["main_strategy_plan_v2"] = _SCHEMA
    sizing_rule: Literal["exact_equal_sleeve_cash_floor_v1"] = sizing.RULE
    evaluation_binding_id: str = Field(pattern=legacy._SHA)


_VALIDATOR = MainStrategyPlanV2.__pydantic_validator__
_SERIALIZER = MainStrategyPlanV2.__pydantic_serializer__
_MODEL = MainStrategyPlanV2


def _parse(value):
    legacy._model_integrity()
    if (
        MainStrategyPlanV2 is not _MODEL
        or MainStrategyPlanV2.__pydantic_validator__ is not _VALIDATOR
        or MainStrategyPlanV2.__pydantic_serializer__ is not _SERIALIZER
    ):
        raise ValueError("main strategy v2 model changed")
    result = _VALIDATOR.validate_python(value)
    if type(result) is not _MODEL:
        raise ValueError("main strategy v2 plan invalid")
    return result


def _dump(plan):
    _parse(plan)
    result = _SERIALIZER.to_python(plan, mode="json")
    if not isinstance(result, dict):
        raise ValueError("main strategy v2 serialization unavailable")
    return result


def sizing_identity():
    """固定本机规则源码、函数和 Decimal 上下文。"""
    if (
        sizing.RULE != "exact_equal_sleeve_cash_floor_v1"
        or sizing.ALLOCATION_CONTEXT is not ALLOCATION_CONTEXT
    ):
        raise ValueError("main sizing rule changed")
    return {
        "rule": sizing.RULE,
        "module_sha256": hashlib.sha256(Path(sizing.__file__).read_bytes()).hexdigest(),
        "functions": {
            name: legacy._function_identity(getattr(sizing, name))
            for name in ("_decimal", "equal_sleeve_cap", "exact_order_amount")
        },
        "decimal_precision": ALLOCATION_CONTEXT.prec,
        "decimal_rounding": ALLOCATION_CONTEXT.rounding,
        "decimal_emin": ALLOCATION_CONTEXT.Emin,
        "decimal_emax": ALLOCATION_CONTEXT.Emax,
        "decimal_clamp": ALLOCATION_CONTEXT.clamp,
        "decimal_traps": {
            signal.__name__: active for signal, active in ALLOCATION_CONTEXT.traps.items()
        },
    }


def adapter_identity():
    """固定实际加载的只读 adapter 与其源码函数。"""
    from . import main_strategy_promotion_adapter as adapter

    module = hashlib.sha256(Path(adapter.__file__).read_bytes()).hexdigest()
    if module != adapter._LOADED_SOURCE:
        raise ValueError("main strategy adapter source changed")
    return {
        "module_sha256": module,
        "functions": {
            name: legacy._function_identity(getattr(adapter, name))
            for name in (
                "_number",
                "_strict_limits",
                "_check_identity",
                "_stable_terminal",
                "_stable_valuation",
                "_equal_sleeve_budget",
                "_check_initial_cash",
                "_baseline_loss",
                "_evaluate_main_strategy",
                "evaluate_main_strategy",
                "_verify_existing_evaluation",
            )
        },
    }


def _precommit(session, spec, now):
    """读取事前政策/评价器账本证明，不在主账户事务内重复申请账户锁。"""
    from . import fixed_horizon_promotion_evaluator_binding as bindings
    from . import fixed_horizon_promotion_v2 as promotion

    events, observations, finals = promotion._records(session, now)
    rows = [row for row in events.values() if row["record_id"] == spec.promotion_id]
    if len(rows) != 1:
        raise ValueError("precommitted paired promotion unavailable")
    event = rows[0]
    event_id = event["event_id"]
    if event_id not in observations or event_id not in finals:
        raise ValueError("precommitted paired promotion incomplete")
    sync = [
        row
        for row in session.ledger._read(promotion._FINALS + "_sync_observations")
        if row["event_id"] == event_id
    ]
    if len(sync) != 1 or promotion._source() != promotion._LOADED_SOURCE:
        raise ValueError("precommitted paired promotion source or sync unavailable")
    proof = {
        "event": event,
        "observation": observations[event_id],
        "final": finals[event_id],
        "final_sync_observation": sync[0],
    }
    bindings._policy_records(session, proof, now)
    bind_events, bind_observations, bind_finals = bindings._records(session, now)
    bind_rows = [
        row for row in bind_events.values() if row["record_id"] == spec.evaluation_binding_id
    ]
    if len(bind_rows) != 1:
        raise ValueError("precommitted evaluator unavailable")
    bind_event = bind_rows[0]
    bind_id = bind_event["event_id"]
    if bind_id not in bind_observations or bind_id not in bind_finals:
        raise ValueError("precommitted evaluator incomplete")
    bind_sync = [
        row
        for row in session.ledger._read(bindings._FINALS + "_sync_observations")
        if row["event_id"] == bind_id
    ]
    if len(bind_sync) != 1:
        raise ValueError("precommitted evaluator sync unavailable")
    content = event["identity"]["promotion"]
    binding = bind_event["identity"]["binding"]
    if (
        content["fixed_policy_id"] != spec.fixed_policy_id
        or content["carrier_protocol_id"] != spec.carrier_protocol_id
        or binding["promotion_id"] != spec.promotion_id
        or binding["promotion_event_id"] != event_id
        or binding["promotion_event_sha256"] != event["event_sha256"]
        or binding["promotion_final_sha256"] != finals[event_id]["final_sha256"]
        or binding["promotion_final_sync_sha256"] != sync[0]["sync_observation_sha256"]
        or binding["promotion_final_sync_observed_at"] != sync[0]["observed_at"]
        or bindings.evaluator_identity() != binding["implementation"]
        or _instant(bind_sync[0]["observed_at"]) >= _instant(content["fixed_policy"]["start_at"])
        or _instant(bind_sync[0]["observed_at"]) >= now
    ):
        raise ValueError("precommitted evaluator identity or timing changed")
    bindings._automatic_lead(session, content, now, binding["implementation"])
    return {
        "promotion_event_sha256": event["event_sha256"],
        "promotion_final_sync_sha256": sync[0]["sync_observation_sha256"],
        "binding_event_sha256": bind_event["event_sha256"],
        "binding_final_sync_sha256": bind_sync[0]["sync_observation_sha256"],
        "binding_observed_at": bind_sync[0]["observed_at"],
        "comparison_start_at": content["fixed_policy"]["start_at"],
        "evaluator_implementation": binding["implementation"],
    }


def _source():
    if _source is not _SOURCE_FUNCTION:
        raise ValueError("main strategy v2 loaded source changed")
    current = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if current != _LOADED_SOURCE:
        raise ValueError("main strategy v2 source changed")
    for name in (
        "_parse",
        "_dump",
        "sizing_identity",
        "adapter_identity",
        "_precommit",
        "_source",
        "_overlap",
        "_records",
        "assert_no_overlap",
        "_legacy_no_overlap",
        "_boundary",
        "register_main_strategy_plan",
        "read_main_strategy_plan",
    ):
        legacy._function_identity(globals()[name])
    return current


_SOURCE_FUNCTION = _source


def _overlap(left, right):
    return _instant(left.start_at) < _instant(right.end_at) and _instant(right.start_at) < _instant(
        left.end_at
    )


def _records(ledger, now):
    events, observations, finals = proofs._records(ledger, now, _EVENTS, _OBSERVATIONS, _FINALS)
    seen = []
    for event in events.values():
        identity = event["identity"]
        spec = _parse(identity["plan"])
        if (
            identity["schema"] != _SCHEMA
            or identity["policy_id"] != _SCOPE
            or identity["fund_code"] != "all"
            or identity["target_date"] != spec.start_at.astimezone(legacy._ZONE).date().isoformat()
            or _instant(identity["decision"]["deadline"])
            != _instant(identity["paired_identity"]["comparison_start_at"])
            or _instant(identity["decision"]["deadline"]) >= _instant(spec.start_at)
            or identity["strategy_id"]
            != directories._digest(
                {
                    "schema": "main_strategy_identity_v2",
                    "plan": identity["plan"],
                    "account": identity["account"],
                    "sizing_identity": identity["sizing_identity"],
                    "paired_identity": identity["paired_identity"],
                    "adapter_identity": identity["adapter_identity"],
                }
            )
            or any(_overlap(spec, item) for item in seen)
        ):
            raise ValueError("main strategy v2 plan identity invalid")
        seen.append(spec)
    return events, observations, finals


def assert_no_overlap(ledger, spec, now):
    """v1 在同一 ledger 锁内调用，包含未完成的 v2 记录。"""
    events, _, _ = _records(ledger, now)
    if any(_overlap(spec, _parse(row["identity"]["plan"])) for row in events.values()):
        raise ValueError("overlapping main strategy plans across versions")


def _legacy_no_overlap(ledger, spec, now):
    events, _, _ = legacy._records(ledger, now)
    if any(_overlap(spec, legacy._parse_plan(row["identity"]["plan"])) for row in events.values()):
        raise ValueError("overlapping main strategy plans across versions")


def _boundary(status, **values):
    return {
        "status": status,
        **values,
        "scope": "local_simulated_account_plan",
        "execution_authorized": False,
        "formal_model_authorization": False,
        "independent_time_authentication": "unknown",
        "final_observation_durability_authentication": "unknown",
        "prior_failure_resolution_authentication": "unknown",
    }


def register_main_strategy_plan(session, request):
    """登记未来金额规则；主账户执行入口接线前始终等待。"""
    if _source is not _SOURCE_FUNCTION:
        raise ValueError("main strategy v2 loaded source changed")
    value = _dump(request) if isinstance(request, MainStrategyPlanV2) else deepcopy(request)
    spec = _parse(value)
    if session.settings.enabled is not True:
        raise ValueError("forward configuration is disabled")
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        source = _source()
        frozen_sizing = sizing_identity()
        paired_identity = _precommit(session, spec, now)
        frozen_adapter = adapter_identity()
        comparison_start = _instant(paired_identity["comparison_start_at"])
        if comparison_start >= _instant(spec.start_at):
            raise ValueError("main strategy must follow the comparison start")
        legacy._window(session, spec)
        path, info = cycles._paper_path(session.paper)
        with closing(session.paper._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                legacy._connection_identity(db, path, info)
                account = legacy._account(session, db)
                _legacy_no_overlap(session.ledger, spec, now)
                from . import main_strategy_policy_v3 as plans_v3

                plans_v3.assert_no_overlap(session.ledger, spec, now)
                events, _, _ = _records(session.ledger, now)
                payload = _dump(spec)
                matches = [
                    event for event in events.values() if event["identity"]["plan"] == payload
                ]
                if matches:
                    identity = matches[0]["identity"]
                    if (
                        identity["account"] != account
                        or identity["sizing_identity"] != frozen_sizing
                        or identity["paired_identity"] != paired_identity
                        or identity["adapter_identity"] != frozen_adapter
                        or identity["source_sha256"] != source
                    ):
                        raise ValueError("main strategy v2 dependencies changed")
                else:
                    if now >= comparison_start:
                        raise ValueError("main strategy v2 plan must precede comparison")
                    if any(
                        _overlap(spec, _parse(event["identity"]["plan"]))
                        for event in events.values()
                    ):
                        raise ValueError("overlapping main strategy plans")
                    identity = {
                        "schema": _SCHEMA,
                        "policy_id": _SCOPE,
                        "fund_code": "all",
                        "target_date": spec.start_at.astimezone(legacy._ZONE).date().isoformat(),
                        "decision": {
                            "observed_at": now.isoformat(),
                            "deadline": comparison_start.isoformat(),
                        },
                        "plan": payload,
                        "account": account,
                        "sizing_identity": frozen_sizing,
                        "paired_identity": paired_identity,
                        "adapter_identity": frozen_adapter,
                        "source_sha256": source,
                    }
                    identity["strategy_id"] = directories._digest(
                        {
                            "schema": "main_strategy_identity_v2",
                            "plan": payload,
                            "account": account,
                            "sizing_identity": frozen_sizing,
                            "paired_identity": paired_identity,
                            "adapter_identity": frozen_adapter,
                        }
                    )

                def validate():
                    legacy._connection_identity(db, path, info)
                    if (
                        legacy._account(session, db) != account
                        or sizing_identity() != frozen_sizing
                        or _precommit(session, spec, _instant(session.clock())) != paired_identity
                        or adapter_identity() != frozen_adapter
                        or _source() != source
                    ):
                        raise ValueError("main strategy v2 dependencies changed")
                    _legacy_no_overlap(session.ledger, spec, _instant(session.clock()))
                    plans_v3.assert_no_overlap(session.ledger, spec, _instant(session.clock()))
                    current, stat = cycles._paper_path(session.paper)
                    if current != path or (stat.st_dev, stat.st_ino) != (info.st_dev, info.st_ino):
                        raise ValueError("main strategy account path changed")
                    legacy._window(session, spec)
                    check()

                result = proofs._save(
                    session,
                    _EVENTS,
                    _OBSERVATIONS,
                    _FINALS,
                    identity,
                    comparison_start,
                    check,
                    validate,
                )
                return _boundary(
                    "waiting" if result["status"] == "observed" else "unknown",
                    **{
                        **{key: value for key, value in result.items() if key != "status"},
                        "reason": "main_exact_sizing_execution_not_integrated",
                        "registration_status": result["status"],
                    },
                )
            finally:
                db.rollback()


def read_main_strategy_plan(session, record_id):
    """复验本机账户、规则和真实完成观察，缺证时不授权。"""
    if _source is not _SOURCE_FUNCTION:
        raise ValueError("main strategy v2 loaded source changed")
    if not isinstance(record_id, str) or len(record_id) != 64:
        raise ValueError("main strategy v2 plan identity invalid")
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        events, observations, finals = _records(session.ledger, now)
        rows = [item for item in events.values() if item["record_id"] == record_id]
        if len(rows) != 1:
            raise ValueError("main strategy v2 plan unavailable")
        event = rows[0]
        spec = _parse(event["identity"]["plan"])
        _legacy_no_overlap(session.ledger, spec, now)
        if event["event_id"] not in observations or event["event_id"] not in finals:
            return _boundary("unknown", reason="plan_completion_unavailable")
        sync = [
            item
            for item in session.ledger._read(_FINALS + "_sync_observations")
            if item["event_id"] == event["event_id"]
        ]
        if len(sync) != 1:
            raise ValueError("main strategy v2 final observation unavailable")
        path, info = cycles._paper_path(session.paper)
        with closing(session.paper._connect()) as db:
            version = db.execute("PRAGMA data_version").fetchone()[0]
            db.execute("BEGIN")
            try:
                legacy._connection_identity(db, path, info)
                if (
                    legacy._account(session, db) != event["identity"]["account"]
                    or sizing_identity() != event["identity"]["sizing_identity"]
                    or _precommit(session, spec, _instant(session.clock()))
                    != event["identity"]["paired_identity"]
                    or adapter_identity() != event["identity"]["adapter_identity"]
                    or _source() != event["identity"]["source_sha256"]
                ):
                    raise ValueError("main strategy v2 dependencies changed")
                if _instant(session.clock()) < now:
                    raise ValueError("main strategy v2 clock moved backwards")
                check()
            finally:
                db.rollback()
            if db.execute("PRAGMA data_version").fetchone()[0] != version:
                raise ValueError("main strategy account changed during read")
            current, stat = cycles._paper_path(session.paper)
            if current != path or (stat.st_dev, stat.st_ino) != (info.st_dev, info.st_ino):
                raise ValueError("main strategy account path changed")
        return _boundary(
            "waiting",
            reason="main_exact_sizing_execution_not_integrated",
            event=event,
            observation=observations[event["event_id"]],
            final_observation=finals[event["event_id"]],
            final_sync_observation=sync[0],
        )
