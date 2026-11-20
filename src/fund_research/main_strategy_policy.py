# 功能概述：为主模拟账户登记未来候选策略和事前风险回退规则。
# 主要职责：MainStrategyPlan 校验窗口、模型、目标和评价门槛；register_main_strategy_plan
# 在账户写锁及账本锁内冻结唯一计划；read_main_strategy_plan 复验原身份和写后观察。
# 代码库关系：复用 local_event_proofs、forward_cycle_registry、PaperStore 和基金日历；
# 固定期限配对评价 adapter 尚未接入，已登记计划始终等待证据，不能授权切换。
# 输入输出与副作用：只追加本地计划及观察；保留旧周期、持仓、待确认订单和现金，
# 截止、竞争或中断不会补写证明。外部时钟、来源与最后一层持久性保持未知。

import ast
import builtins
import hashlib
import inspect
import json
import types
from contextlib import closing
from copy import deepcopy
from datetime import time
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictFloat, model_validator

from . import forward_cycle_registry as cycles
from . import live, paper
from . import local_event_proofs as proofs
from . import paired_portfolio_protocol as directories
from .paper import _instant

_EVENTS = "main_strategy_plan_events"
_OBSERVATIONS = "main_strategy_plan_observations"
_FINALS = "main_strategy_plan_final_observations"
_SCHEMA = "main_strategy_plan_v1"
_SCOPE = "sentiment_main_account_strategy"
_ZONE = ZoneInfo("Asia/Shanghai")
_FIXED_TARGET = "positive_final_net_profit_fixed_holding_sessions_among_completed_nonzero_cases"
_SHA = r"^[a-f0-9]{64}$"
_LOADED_SOURCE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class CandidatePolicy(BaseModel):
    """声明可审计的固定期限买入门控身份。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    nav_method_id: str = Field(pattern=_SHA)
    model_id: str = Field(pattern=_SHA)
    model_sha256: str = Field(pattern=_SHA)
    model_completion_sha256: str = Field(pattern=_SHA)
    holding_sessions: int = Field(ge=1, le=252, strict=True)
    minimum_probability: StrictFloat = Field(ge=0, le=1, allow_inf_nan=False)
    unavailable_signal: Literal["nav_baseline", "hold"]
    probability_target: Literal[_FIXED_TARGET] = _FIXED_TARGET
    mapping: Literal["fixed_horizon_probability_buy_gate_v1"] = (
        "fixed_horizon_probability_buy_gate_v1"
    )
    other_actions: Literal["nav_thresholds_unchanged"] = "nav_thresholds_unchanged"


class EvaluationLimits(BaseModel):
    """窗口覆盖、独立目标日和扣费风险门槛，由调用方事前指定。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    min_opportunities: int = Field(ge=1, strict=True)
    min_opportunity_dates: int = Field(ge=1, strict=True)
    min_completed_per_arm: int = Field(ge=1, strict=True)
    min_completed_dates_per_arm: int = Field(ge=1, strict=True)
    min_excess_net_return: Decimal = Field(ge=0, allow_inf_nan=False)
    max_drawdown: Decimal = Field(ge=0, le=1, allow_inf_nan=False)
    max_single_loss: Decimal = Field(ge=0, le=1, allow_inf_nan=False)
    max_unknown_fraction: Decimal = Field(ge=0, le=1, allow_inf_nan=False)
    require_complete_drawdown: Literal[True] = True
    excess_rule: Literal["strictly_positive_and_at_least_minimum"] = (
        "strictly_positive_and_at_least_minimum"
    )


class RiskPolicy(BaseModel):
    """声明未来周期回退条件；现阶段只冻结规则。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    max_drawdown: Decimal = Field(ge=0, le=1, allow_inf_nan=False)
    max_single_loss: Decimal = Field(ge=0, le=1, allow_inf_nan=False)
    max_unknown_fraction: Decimal = Field(ge=0, le=1, allow_inf_nan=False)
    unavailable_evidence: Literal["future_baseline", "future_pause"]
    breach_action: Literal["future_baseline", "future_pause"]
    effective_scope: Literal["future_cycles_only"] = "future_cycles_only"
    existing_orders: Literal["preserve"] = "preserve"
    existing_lots: Literal["preserve_and_settle_under_frozen_rules"] = (
        "preserve_and_settle_under_frozen_rules"
    )


class MainStrategyPlan(BaseModel):
    """计划是本机候选声明，配对评价和激活证明由后续适配器提供。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    start_at: AwareDatetime
    end_at: AwareDatetime
    candidate: CandidatePolicy
    promotion_id: str = Field(pattern=_SHA)
    carrier_protocol_id: str = Field(pattern=_SHA)
    fixed_policy_id: str = Field(pattern=_SHA)
    evaluation: EvaluationLimits
    risk: RiskPolicy
    baseline_mapping: Literal["nav_threshold_v1"] = "nav_threshold_v1"

    @model_validator(mode="after")
    def validate_plan(self):
        if _instant(self.start_at) >= _instant(self.end_at):
            raise ValueError("strategy plan window invalid")
        if (
            self.risk.max_drawdown > self.evaluation.max_drawdown
            or self.risk.max_single_loss > self.evaluation.max_single_loss
            or self.risk.max_unknown_fraction > self.evaluation.max_unknown_fraction
        ):
            raise ValueError("runtime risk limits cannot be weaker than evaluation limits")
        return self


_PLAN_CLASS = MainStrategyPlan
_PLAN_VALIDATOR = MainStrategyPlan.__pydantic_validator__
_PLAN_SERIALIZER = MainStrategyPlan.__pydantic_serializer__
_MODEL_BINDINGS = (CandidatePolicy, EvaluationLimits, RiskPolicy, MainStrategyPlan)
_MODEL_VALIDATORS = tuple(model.__pydantic_validator__ for model in _MODEL_BINDINGS)
_MODEL_SERIALIZERS = tuple(model.__pydantic_serializer__ for model in _MODEL_BINDINGS)
_BASE_MODEL = BaseModel
_BASE_VALIDATE = BaseModel.model_validate.__func__
_BASE_DUMP = BaseModel.model_dump
_BASE_SCHEMA = BaseModel.model_json_schema.__func__


def _model_integrity():
    """核对已加载模型、Pydantic 方法及其验证和序列化实现。"""
    models = (CandidatePolicy, EvaluationLimits, RiskPolicy, MainStrategyPlan)
    if (
        BaseModel is not _BASE_MODEL
        or MainStrategyPlan is not _PLAN_CLASS
        or MainStrategyPlan.__pydantic_validator__ is not _PLAN_VALIDATOR
        or MainStrategyPlan.__pydantic_serializer__ is not _PLAN_SERIALIZER
        or _instant is not paper._instant
        or any(current is not saved for current, saved in zip(models, _MODEL_BINDINGS))
        or any(
            current.__pydantic_validator__ is not saved
            for current, saved in zip(models, _MODEL_VALIDATORS)
        )
        or any(
            current.__pydantic_serializer__ is not saved
            for current, saved in zip(models, _MODEL_SERIALIZERS)
        )
        or getattr(BaseModel.model_validate, "__func__", None) is not _BASE_VALIDATE
        or BaseModel.model_dump is not _BASE_DUMP
        or getattr(BaseModel.model_json_schema, "__func__", None) is not _BASE_SCHEMA
        or any(
            getattr(model.model_validate, "__func__", None) is not _BASE_VALIDATE
            for model in models
        )
        or any(model.model_dump is not _BASE_DUMP for model in models)
        or any(
            getattr(model.model_json_schema, "__func__", None) is not _BASE_SCHEMA
            for model in models
        )
    ):
        raise ValueError("main strategy plan model changed")


def _parse_plan(value):
    """使用导入时捕获的 core 验证器，防止运行期替换类方法。"""
    _model_integrity()
    result = _PLAN_VALIDATOR.validate_python(value)
    _model_integrity()
    if type(result) is not _PLAN_CLASS:
        raise ValueError("main strategy plan validation returned unexpected type")
    return result


def _dump_plan(value):
    """使用捕获的 core 序列化器生成冻结载荷。"""
    _model_integrity()
    result = _PLAN_SERIALIZER.to_python(value, mode="json")
    _model_integrity()
    if not isinstance(result, dict):
        raise ValueError("main strategy plan serialization unavailable")
    return result


@lru_cache(maxsize=32)
def _compiled_source_details(filename, raw, dependencies):
    """按完整源码内容缓存不可变的源码摘要与编译结果。"""
    parse, segment, compiler, digest, code_type, freeze = (item[0] for item in dependencies[:6])
    tree, root = parse(raw, filename=filename), compiler(raw, filename, "exec")
    result = {}

    def visit(node, code, prefix):
        body = getattr(node, "body", ())
        named = {getattr(item, "name", None) for item in body} - {None}
        for name in named:
            nodes = [item for item in body if getattr(item, "name", None) == name]
            codes = [
                item
                for item in code.co_consts
                if isinstance(item, code_type) and item.co_name == name
            ]
            if len(nodes) != 1 or len(codes) != 1:
                continue
            child, child_code = nodes[0], codes[0]
            qualified = (*prefix, name)
            source = segment(raw, child)
            if source:
                result[".".join(qualified)] = (
                    child_code,
                    digest(source.encode()).hexdigest(),
                )
            if isinstance(getattr(child, "body", None), list):
                visit(child, child_code, qualified)

    visit(tree, root, ())
    return freeze(result)


_LOADED_SOURCE_CACHE = _compiled_source_details
_LOADED_SOURCE_CACHE_CODE = _compiled_source_details.__wrapped__.__code__


def _function_identity(function):
    """读取当前源码并核对实时加载的函数身份。"""
    if (
        _compiled_source_details is not _LOADED_SOURCE_CACHE
        or _compiled_source_details.__wrapped__.__code__ != _LOADED_SOURCE_CACHE_CODE
    ):
        raise ValueError("strategy source cache changed")
    path = Path(inspect.getsourcefile(function))
    raw = path.read_text(encoding="utf-8")
    tools = (
        ast.parse,
        ast.get_source_segment,
        compile,
        hashlib.sha256,
        types.CodeType,
        MappingProxyType,
        getattr(ast, "_splitlines_no_ff", None),
        getattr(ast, "_pad_whitespace", None),
        getattr(ast, "compile", builtins.compile),
        getattr(ast, "PyCF_ONLY_AST", None),
        getattr(ast, "PyCF_TYPE_COMMENTS", None),
        getattr(ast, "PyCF_OPTIMIZED_AST", None),
    )
    dependencies = tuple((item, getattr(item, "__code__", None)) for item in tools)
    entry = _compiled_source_details(str(path), raw, dependencies).get(function.__qualname__)
    if entry is None:
        raise ValueError("strategy plan source unavailable")
    code, digest = entry
    if function.__code__ != code:
        raise ValueError("strategy plan loaded function differs from source")
    return digest


def _sources():
    raw = Path(__file__).read_bytes()
    compiled = compile(raw, __file__, "exec")
    if hashlib.sha256(raw).hexdigest() != _LOADED_SOURCE:
        raise ValueError("main strategy plan source changed after import")
    for name in (
        "_model_integrity",
        "_parse_plan",
        "_dump_plan",
        "_function_identity",
        "_sources",
        "_account",
        "_connection_identity",
        "_strategy_identity",
        "_records",
        "_window",
        "register_main_strategy_plan",
        "read_main_strategy_plan",
    ):
        found = [
            item
            for item in compiled.co_consts
            if isinstance(item, types.CodeType) and item.co_name == name
        ]
        if len(found) != 1 or getattr(globals()[name], "__code__", None) != found[0]:
            raise ValueError("main strategy plan loaded source differs")
    _model_integrity()
    functions = {
        "proofs.records": proofs._records,
        "proofs.save": proofs._save,
        "proofs.sync": proofs._sync,
        "directories.digest": directories._digest,
        "directories.sync": directories._sync_ledger_directory,
        "cycles.paper_guard": cycles._paper_guard,
        "cycles.paper_path": cycles._paper_path,
        "paper.load": paper.PaperStore._load,
        "paper.policy_sha256": paper.policy_sha256,
        "paper.instant": paper._instant,
        "live.initial_policy": live.LiveSession._initial_policy,
        "live.valuation_dates": live.valuation_dates,
        "strategy.function_identity": _function_identity,
        "strategy.compiled_source_details": _compiled_source_details.__wrapped__,
        "strategy.model_integrity": _model_integrity,
        "strategy.parse_plan": _parse_plan,
        "strategy.dump_plan": _dump_plan,
        "strategy.sources": _sources,
        "strategy.account": _account,
        "strategy.connection_identity": _connection_identity,
        "strategy.strategy_identity": _strategy_identity,
        "strategy.records": _records,
        "strategy.window": _window,
        "strategy.plan_validator": MainStrategyPlan.validate_plan,
        "strategy.register": register_main_strategy_plan,
        "strategy.read": read_main_strategy_plan,
        "pydantic.validate": _BASE_VALIDATE,
        "pydantic.dump": _BASE_DUMP,
        "pydantic.schema": _BASE_SCHEMA,
    }
    result = {name: _function_identity(function) for name, function in functions.items()}
    for model in (CandidatePolicy, EvaluationLimits, RiskPolicy, MainStrategyPlan):
        schema = json.dumps(
            _BASE_SCHEMA(model), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
        result["schema." + model.__name__] = hashlib.sha256(schema).hexdigest()
    return result


def _account(session, db):
    if (
        getattr(session._initial_policy, "__func__", None) is not live.LiveSession._initial_policy
        or session.paper._load is not paper.PaperStore._load
    ):
        raise ValueError("main strategy account implementation changed")
    expected = session._initial_policy()
    state = session.paper._load(db, "sentiment")
    if (
        state["account_id"] != "sentiment"
        or state["name"] != live.ACCOUNT_NAMES["sentiment"]
        or state["policy"] != expected
        or Decimal(str(state["initial_cash"])) != Decimal(str(session.settings.initial_cash))
    ):
        raise ValueError("main strategy account or policy differs from configuration")
    return {
        "account_id": state["account_id"],
        "name": state["name"],
        "initial_cash": state["initial_cash"],
        "policy": expected,
        "policy_sha256": paper.policy_sha256(expected),
        "guard": cycles._paper_guard(session.paper, db),
        "forecast_time": session.settings.forecast_time,
        "source_identity": _sources(),
    }


def _connection_identity(db, path, path_info):
    """核对连接的 SQLite 主库与登记时固定路径的文件身份。"""
    rows = [row for row in db.execute("PRAGMA database_list") if row[1] == "main"]
    if len(rows) != 1 or not isinstance(rows[0][2], str) or not rows[0][2]:
        raise ValueError("main strategy database connection unavailable")
    actual = Path(rows[0][2]).absolute()
    try:
        info = actual.stat()
        if actual.resolve(strict=True) != path or (info.st_dev, info.st_ino) != (
            path_info.st_dev,
            path_info.st_ino,
        ):
            raise ValueError("main strategy database connection differs from fixed path")
    except OSError as exc:
        raise ValueError("main strategy database connection unavailable") from exc


def _strategy_identity(plan, account):
    """包含候选、窗口、评价引用与风险规则的完整策略身份。"""
    return directories._digest(
        {"schema": "main_strategy_identity_v1", "plan": plan, "account": account}
    )


def _records(ledger, now):
    _model_integrity()
    events, observations, finals = proofs._records(ledger, now, _EVENTS, _OBSERVATIONS, _FINALS)
    rows = list(events.values())
    for index, event in enumerate(rows):
        identity = event["identity"]
        spec = _parse_plan(identity["plan"])
        target = _instant(spec.start_at).astimezone(_ZONE).date().isoformat()
        if (
            identity["schema"] != _SCHEMA
            or identity["policy_id"] != _SCOPE
            or identity["fund_code"] != "all"
            or identity["target_date"] != target
            or _instant(identity["decision"]["deadline"]) != _instant(spec.start_at)
            or identity["strategy_id"] != _strategy_identity(identity["plan"], identity["account"])
        ):
            raise ValueError("main strategy plan identity invalid")
        for prior in rows[:index]:
            other = _parse_plan(prior["identity"]["plan"])
            if _instant(spec.start_at) < _instant(other.end_at) and _instant(
                other.start_at
            ) < _instant(spec.end_at):
                raise ValueError("overlapping main strategy plans")
    return events, observations, finals


def _window(session, spec):
    local = spec.start_at.astimezone(_ZONE)
    configured = time.fromisoformat(session.settings.forecast_time)
    if configured.tzinfo is not None or local.timetz().replace(tzinfo=None) != configured:
        raise ValueError("strategy plan start must match configured forecast time")
    base, _ = live.valuation_dates(session.settings, spec.start_at)
    if base != local.date():
        raise ValueError("strategy plan start must be a common fund open day")


def register_main_strategy_plan(session, request):
    """事前登记策略声明；评价 adapter 就绪前不授权主账户切换。"""
    _model_integrity()
    payload = _dump_plan(request) if isinstance(request, _PLAN_CLASS) else deepcopy(request)
    spec = _parse_plan(payload)
    if session.settings.enabled is not True:
        raise ValueError("forward configuration is disabled")
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        _window(session, spec)
        path, path_info = cycles._paper_path(session.paper)
        with closing(session.paper._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                _connection_identity(db, path, path_info)
                account = _account(session, db)
                if account["guard"]["paper_path"] != str(path) or (
                    account["guard"]["paper_dev"],
                    account["guard"]["paper_ino"],
                ) != (path_info.st_dev, path_info.st_ino):
                    raise ValueError("main strategy account path changed")
                events, _, _ = _records(session.ledger, now)
                from . import main_strategy_policy_v2 as plans_v2
                from . import main_strategy_policy_v3 as plans_v3

                plans_v2.assert_no_overlap(session.ledger, spec, now)
                plans_v3.assert_no_overlap(session.ledger, spec, now)
                payload = _dump_plan(spec)
                matching = [item for item in events.values() if item["identity"]["plan"] == payload]
                if matching:
                    identity = matching[0]["identity"]
                    if identity["account"] != account:
                        raise ValueError("main strategy account or implementation changed")
                else:
                    if now >= _instant(spec.start_at):
                        raise ValueError("main strategy plan must precede start")
                    for item in events.values():
                        prior = _parse_plan(item["identity"]["plan"])
                        if _instant(spec.start_at) < _instant(prior.end_at) and _instant(
                            prior.start_at
                        ) < _instant(spec.end_at):
                            raise ValueError("overlapping main strategy plans")
                    identity = {
                        "schema": _SCHEMA,
                        "policy_id": _SCOPE,
                        "fund_code": "all",
                        "target_date": spec.start_at.astimezone(_ZONE).date().isoformat(),
                        "decision": {
                            "observed_at": now.isoformat(),
                            "deadline": _instant(spec.start_at).isoformat(),
                        },
                        "plan": payload,
                        "account": account,
                        "strategy_id": _strategy_identity(payload, account),
                    }

                def validate():
                    _model_integrity()
                    _connection_identity(db, path, path_info)
                    if _account(session, db) != account:
                        raise ValueError("main strategy account or implementation changed")
                    current_path, current_info = cycles._paper_path(session.paper)
                    if current_path != path or (current_info.st_dev, current_info.st_ino) != (
                        path_info.st_dev,
                        path_info.st_ino,
                    ):
                        raise ValueError("main strategy account path changed")
                    _window(session, spec)
                    plans_v2.assert_no_overlap(session.ledger, spec, _instant(session.clock()))
                    plans_v3.assert_no_overlap(session.ledger, spec, _instant(session.clock()))
                    check()

                result = proofs._save(
                    session,
                    _EVENTS,
                    _OBSERVATIONS,
                    _FINALS,
                    identity,
                    spec.start_at,
                    check,
                    validate,
                )
                return {
                    **result,
                    "status": "waiting" if result["status"] == "observed" else "unknown",
                    "reason": "verified_paired_evaluation_adapter_unavailable",
                    "registration_status": result["status"],
                    "scope": "local_simulated_account_plan",
                    "execution_authorized": False,
                    "independent_time_authentication": "unknown",
                    "final_observation_durability_authentication": "unknown",
                }
            finally:
                db.rollback()


def read_main_strategy_plan(session, record_id):
    """读取已有计划；观察与实际评价分别报告，当前始终等待适配器。"""
    if not isinstance(record_id, str) or len(record_id) != 64:
        raise ValueError("main strategy plan identity invalid")
    _model_integrity()
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        events, observations, finals = _records(session.ledger, now)
        rows = [item for item in events.values() if item["record_id"] == record_id]
        if len(rows) != 1:
            raise ValueError("main strategy plan unavailable")
        event = rows[0]
        if event["event_id"] not in observations or event["event_id"] not in finals:
            return {
                "status": "unknown",
                "reason": "plan_completion_unavailable",
                "execution_authorized": False,
            }
        sync_rows = [
            item
            for item in session.ledger._read(_FINALS + "_sync_observations")
            if item["event_id"] == event["event_id"]
        ]
        if len(sync_rows) != 1:
            raise ValueError("main strategy plan final observation unavailable")
        path, path_info = cycles._paper_path(session.paper)
        with closing(session.paper._connect()) as db:
            version = db.execute("PRAGMA data_version").fetchone()[0]
            db.execute("BEGIN")
            try:
                _connection_identity(db, path, path_info)
                if _account(session, db) != event["identity"]["account"]:
                    raise ValueError("main strategy plan account or implementation changed")
                guard = event["identity"]["account"]["guard"]
                if guard["paper_path"] != str(path) or (guard["paper_dev"], guard["paper_ino"]) != (
                    path_info.st_dev,
                    path_info.st_ino,
                ):
                    raise ValueError("main strategy account path changed")
                if _instant(session.clock()) < now:
                    raise ValueError("main strategy plan clock moved backwards")
                _model_integrity()
                check()
            finally:
                db.rollback()
            if db.execute("PRAGMA data_version").fetchone()[0] != version:
                raise ValueError("main strategy account changed during plan read")
            current_path, current_info = cycles._paper_path(session.paper)
            if current_path != path or (current_info.st_dev, current_info.st_ino) != (
                path_info.st_dev,
                path_info.st_ino,
            ):
                raise ValueError("main strategy account path changed")
        return {
            "status": "waiting",
            "reason": "verified_paired_evaluation_adapter_unavailable",
            "event": event,
            "observation": observations[event["event_id"]],
            "final_observation": finals[event["event_id"]],
            "final_sync_observation": sync_rows[0],
            "execution_authorized": False,
            "scope": "local_simulated_account_plan",
            "independent_time_authentication": "unknown",
            "final_observation_durability_authentication": "unknown",
        }
