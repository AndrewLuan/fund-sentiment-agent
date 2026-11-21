# 功能概述：为未来主模拟账户定义绑定实际执行实现的事前计划。
# 主要职责：登记、读回及事务内复核候选策略、账户、规则和最低申购额；
# implementation_identity 固定评价、动作选择、冻结动作恢复和订单执行的源码及函数身份。
# 代码库关系：复用主计划 v1/v2、PaperStore 锁序和本地事件证明；旧记录保持原样。
# 输入输出与副作用：计划登记保留资格等待状态。会话入口使用共享周期锁；
# 动作与订单执行还需核对同一计划的独立配对资格及冻结截止。

import ast
import hashlib
import importlib
import platform
import sqlite3
from contextlib import closing
from copy import deepcopy
from decimal import Decimal
from importlib import metadata
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import forward_cycle_registry as cycles
from . import local_event_proofs as proofs
from . import main_strategy_lock_state as locks
from . import main_strategy_policy as legacy
from . import main_strategy_policy_v2 as v2
from . import paired_portfolio_protocol as directories
from .paper import _instant

_EVENTS = "main_strategy_plan_v3_events"
_OBSERVATIONS = "main_strategy_plan_v3_observations"
_FINALS = "main_strategy_plan_v3_final_observations"
_SCHEMA = "main_strategy_plan_v3"
_SCOPE = "sentiment_main_account_strategy_v3"
_LOADED_SOURCE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

# 主账户协作入口使用同一周期锁，并按基金及目标日核对既有动作。
_LEGACY_INTERLOCK_READY = True
_LOADED_LEGACY_INTERLOCK_READY = _LEGACY_INTERLOCK_READY


class RollingSignalRule(BaseModel):
    """事前固定滚动选择与基线回退；具体凭证由运行时另行核验。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    mode: Literal["disabled_baseline", "rolling_exact_model_v1"]
    shadow_plan_id: str | None = Field(default=None, pattern=legacy._SHA)
    eligible: Literal["completed_before_cutoff_cover_fund_target_and_exact_frozen_model"] = (
        "completed_before_cutoff_cover_fund_target_and_exact_frozen_model"
    )
    selection: Literal["earliest_sync_then_evaluation_plan_id"] = (
        "earliest_sync_then_evaluation_plan_id"
    )
    unavailable: Literal["nav_baseline"] = "nav_baseline"
    evidence_conflict: Literal["unknown"] = "unknown"
    existing_decision: Literal["preserve_identity"] = "preserve_identity"
    model_migration: Literal["new_precommitted_plan_required"] = "new_precommitted_plan_required"

    @model_validator(mode="after")
    def validate_shadow_binding(self):
        if (self.mode == "rolling_exact_model_v1") != (self.shadow_plan_id is not None):
            raise ValueError("rolling signal mode requires its frozen shadow plan")
        return self


class MainStrategyPlanV3(v2.MainStrategyPlanV2):
    """新计划显式固定最低申购额及 v2 已定义的预测和风控规则。"""

    schema_version: Literal["main_strategy_plan_v3"] = _SCHEMA
    minimum_buy_amount: Decimal = Field(gt=0, allow_inf_nan=False)
    signal_rule: RollingSignalRule

    @model_validator(mode="after")
    def validate_signal_fallback(self):
        if (
            self.signal_rule.mode == "rolling_exact_model_v1"
            and self.candidate.unavailable_signal != "nav_baseline"
        ):
            raise ValueError("rolling signal fallback must match paired NAV baseline")
        return self


_MODEL = MainStrategyPlanV3
_VALIDATOR = MainStrategyPlanV3.__pydantic_validator__
_SERIALIZER = MainStrategyPlanV3.__pydantic_serializer__
_SIGNAL_MODEL = RollingSignalRule
_SIGNAL_VALIDATOR = RollingSignalRule.__pydantic_validator__
_SIGNAL_SERIALIZER = RollingSignalRule.__pydantic_serializer__


def _parse(value):
    legacy._model_integrity()
    if (
        MainStrategyPlanV3 is not _MODEL
        or MainStrategyPlanV3.__pydantic_validator__ is not _VALIDATOR
        or MainStrategyPlanV3.__pydantic_serializer__ is not _SERIALIZER
        or RollingSignalRule is not _SIGNAL_MODEL
        or RollingSignalRule.__pydantic_validator__ is not _SIGNAL_VALIDATOR
        or RollingSignalRule.__pydantic_serializer__ is not _SIGNAL_SERIALIZER
    ):
        raise ValueError("main strategy v3 model changed")
    result = _VALIDATOR.validate_python(value)
    if type(result) is not _MODEL:
        raise ValueError("main strategy v3 model invalid")
    return result


def _dump(value):
    result = _SERIALIZER.to_python(_parse(value), mode="json")
    if not isinstance(result, dict):
        raise ValueError("main strategy v3 serialization unavailable")
    return result


def _ready_source(path, marker, entry):
    """先检查静态文件与明确的实现完成标志，再允许读取实际载入函数。"""
    if path.is_symlink() or not path.is_file():
        raise ValueError("main strategy implementation unavailable")
    raw = path.read_bytes()
    tree = ast.parse(raw, filename=str(path))
    ready = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == marker for target in node.targets)
        and isinstance(node.value, ast.Constant)
        and node.value.value is True
    ]
    functions = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == entry
    ]
    if len(ready) != 1 or len(functions) != 1:
        raise ValueError("main strategy implementation unavailable")
    return hashlib.sha256(raw).hexdigest()


def implementation_identity():
    """只接受当前真实完成的主执行器和共享 guard，不合成缺失身份。"""
    root = Path(__file__).resolve().parent
    required = {
        "main_strategy_atomic_executor": ("MAIN_STRATEGY_EXECUTOR_READY", "apply_future_strategy"),
        "main_strategy_atomic_guard": ("MAIN_STRATEGY_GUARD_READY", "require_strategy_guard"),
        "main_strategy_rolling_action": ("MAIN_STRATEGY_ROLLING_READY", "inspect_rolling_action"),
    }
    modules, functions = {}, {}
    for name, (marker, entry) in required.items():
        path = root / f"{name}.py"
        modules[name] = _ready_source(path, marker, entry)
        module = importlib.import_module(f".{name}", package=__package__)
        if getattr(module, marker, None) is not True or Path(module.__file__).resolve() != path:
            raise ValueError("main strategy loaded implementation unavailable")
        functions[f"{name}.{entry}"] = legacy._function_identity(getattr(module, entry))
    rolling = importlib.import_module(".main_strategy_rolling_action", package=__package__)
    for name in (
        "_eligible_plan",
        "_signal",
        "_inspection_signal",
        "_records",
        "freeze_rolling_action",
        "read_frozen_rolling_action",
        "revalidate_frozen_rolling_action",
    ):
        functions[f"main_strategy_rolling_action.{name}"] = legacy._function_identity(
            getattr(rolling, name)
        )
    from . import main_strategy_atomic_core as core

    dependencies = {
        "main_strategy_atomic_core": core,
        "paper": importlib.import_module(".paper", package=__package__),
        "main_strategy_sizing_v2": importlib.import_module(
            ".main_strategy_sizing_v2", package=__package__
        ),
        "paired_action_rules": importlib.import_module(".paired_action_rules", package=__package__),
        "shadow_counterfactual_evaluation_signal": importlib.import_module(
            ".shadow_counterfactual_evaluation_signal", package=__package__
        ),
        **{
            name: importlib.import_module(f".{name}", package=__package__)
            for name in (
                "main_strategy_auto_route",
                "main_strategy_cli_interlock",
                "main_strategy_order_identity",
                "shadow_counterfactual_evaluation_plan",
                "shadow_counterfactual_protocol",
                "sentiment_forecast_intent",
                "sentiment_advice_freeze",
                "sentiment_missing_decision",
                "local_event_proofs",
            )
        },
    }
    for name, module in dependencies.items():
        path = root / f"{name}.py"
        if path.is_symlink() or not path.is_file() or Path(module.__file__).resolve() != path:
            raise ValueError("main strategy dependency unavailable")
        modules[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    functions["main_strategy_atomic_core.apply_frozen_intent_tx"] = legacy._function_identity(
        core.apply_frozen_intent_tx
    )
    for module_name, function_names in {
        "main_strategy_auto_route": (
            "select_route",
            "_select_frozen",
            "_select_new",
            "_qualification",
            "_qualified_selection",
            "freeze_qualified_action",
            "apply_selected",
            "refresh_local_report",
        ),
        "main_strategy_cli_interlock": (
            "require_legacy_cli_clear",
            "freeze_missing_under_interlock",
            "apply_missing_under_interlock",
        ),
        "main_strategy_order_identity": ("request_matches_order", "_valid_sale", "_valid_pending"),
        "shadow_counterfactual_evaluation_plan": ("_records", "_target_keys"),
        "shadow_counterfactual_evaluation_signal": ("_binding", "read_evaluation_signals"),
        "shadow_counterfactual_protocol": ("parse_protocol",),
        "sentiment_forecast_intent": ("verify_forecast_prediction",),
        "sentiment_advice_freeze": ("_records",),
        "sentiment_missing_decision": ("assert_no_competing_decision",),
        "local_event_proofs": ("_records", "_save"),
    }.items():
        for function_name in function_names:
            function = getattr(dependencies[module_name], function_name)
            functions[f"{module_name}.{function_name}"] = legacy._function_identity(
                getattr(function, "__wrapped__", function)
            )
    cli = importlib.import_module(".cli", package=__package__)
    for name in (
        "forward_apply",
        "forward_missing_decision",
        "forward_missing_apply",
        "forward_main_strategy_v3_freeze",
    ):
        functions[f"cli.{name}"] = legacy._function_identity(getattr(cli, name).__wrapped__)
    live = importlib.import_module(".live", package=__package__)
    for name in ("apply_sentiment", "_apply_sentiment_one"):
        functions[f"LiveSession.{name}"] = legacy._function_identity(
            getattr(live.LiveSession, name)
        )
    for name in ("_live_session", "_existing_research_session", "friendly_errors", "read_json"):
        function = getattr(cli, name)
        functions[f"cli.{name}"] = legacy._function_identity(
            getattr(function, "__wrapped__", function)
        )
    signal = dependencies["shadow_counterfactual_evaluation_signal"]
    signal_identity = signal._source_identity()
    if signal_identity != signal._LOADED_SOURCE:
        raise ValueError("main strategy signal dependency changed")
    from . import main_strategy_v3_history_contract as history_contract

    return {
        "schema": "main_strategy_execution_identity_v1",
        "modules": modules,
        "functions": functions,
        "signal_dependency_identity": signal_identity,
        "history_contract": history_contract.freeze_contract(_source()),
        "runtime": {
            "python_implementation": platform.python_implementation(),
            "python_version": platform.python_version(),
            "sqlite_version": sqlite3.sqlite_version,
            "distributions": {
                name: metadata.version(name)
                for name in ("pydantic", "exchange-calendars", "pandas", "numpy")
            },
        },
        "runtime_memory_authentication": "unknown",
    }


def adapter_identity():
    """冻结实际 V3 评价适配器及其共用计算依赖。"""
    from . import main_strategy_promotion_adapter_v3 as adapter

    return adapter.implementation_identity()


def _source():
    if (
        hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != _LOADED_SOURCE
        or _LEGACY_INTERLOCK_READY is not _LOADED_LEGACY_INTERLOCK_READY
    ):
        raise ValueError("main strategy v3 source changed")
    for name in (
        "_parse",
        "_dump",
        "_ready_source",
        "implementation_identity",
        "adapter_identity",
        "_source",
        "_records",
        "assert_no_overlap",
        "_waiting",
        "verify_plan_locked",
        "register_main_strategy_plan",
        "read_main_strategy_plan",
    ):
        legacy._function_identity(globals()[name])
    legacy._function_identity(RollingSignalRule.validate_shadow_binding)
    legacy._function_identity(MainStrategyPlanV3.validate_signal_fallback)
    return directories._digest(
        {
            "module_sha256": _LOADED_SOURCE,
            "lock_module_sha256": hashlib.sha256(Path(locks.__file__).read_bytes()).hexdigest(),
            "lock_function_sha256": legacy._function_identity(locks.require_session_locks),
        }
    )


def _records(ledger, now):
    events, observations, finals = proofs._records(ledger, now, _EVENTS, _OBSERVATIONS, _FINALS)
    prior = []
    for event in events.values():
        identity = event["identity"]
        spec = _parse(identity["plan"])
        if (
            set(identity)
            != {
                "schema",
                "policy_id",
                "fund_code",
                "target_date",
                "decision",
                "plan",
                "account",
                "sizing_identity",
                "paired_identity",
                "adapter_identity",
                "implementation_identity",
                "strategy_id",
                "source_sha256",
            }
            or identity["schema"] != _SCHEMA
            or identity["policy_id"] != _SCOPE
            or identity["fund_code"] != "all"
            or identity["target_date"] != spec.start_at.astimezone(legacy._ZONE).date().isoformat()
            or set(identity["decision"]) != {"observed_at", "deadline"}
            or not _instant(identity["decision"]["observed_at"])
            <= _instant(event["recorded_at"])
            < _instant(identity["decision"]["deadline"])
            or not isinstance(identity["source_sha256"], str)
            or len(identity["source_sha256"]) != 64
            or any(char not in "0123456789abcdef" for char in identity["source_sha256"])
            or _instant(identity["decision"]["deadline"])
            != _instant(identity["paired_identity"]["comparison_start_at"])
            or _instant(identity["decision"]["deadline"]) >= _instant(spec.start_at)
            or identity["strategy_id"]
            != directories._digest(
                {
                    "schema": "main_strategy_identity_v3",
                    "plan": identity["plan"],
                    "account": identity["account"],
                    "sizing_identity": identity["sizing_identity"],
                    "paired_identity": identity["paired_identity"],
                    "adapter_identity": identity["adapter_identity"],
                    "implementation_identity": identity["implementation_identity"],
                }
            )
            or any(v2._overlap(spec, item) for item in prior)
        ):
            raise ValueError("main strategy v3 plan identity invalid")
        prior.append(spec)
    return events, observations, finals


def assert_no_overlap(ledger, spec, now):
    """供旧计划持锁登记及写后复验时检查所有 v3 事件。"""
    events, _, _ = _records(ledger, now)
    if any(v2._overlap(spec, _parse(row["identity"]["plan"])) for row in events.values()):
        raise ValueError("overlapping main strategy plans across versions")


def _waiting(reason):
    return {
        "status": "waiting",
        "reason": reason,
        "execution_authorized": False,
        "formal_model_authorization": False,
        "independent_time_authentication": "unknown",
        "final_observation_durability_authentication": "unknown",
    }


def register_main_strategy_plan(session, request):
    """在比较窗口开始前登记模拟计划，资格由独立配对评价给出。"""
    payload = _dump(request) if isinstance(request, MainStrategyPlanV3) else deepcopy(request)
    spec = _parse(payload)
    _source()
    if session.settings.enabled is not True:
        raise ValueError("forward configuration is disabled")
    try:
        implementation = implementation_identity()
    except (
        OSError,
        ValueError,
        AttributeError,
        ImportError,
        SyntaxError,
        metadata.PackageNotFoundError,
    ):
        return _waiting("main_execution_implementation_unavailable")
    if not _LEGACY_INTERLOCK_READY:
        return _waiting("legacy_interlock_not_integrated")
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        paired = v2._precommit(session, spec, now)
        adapter = adapter_identity()
        frozen_sizing = v2.sizing_identity()
        deadline = _instant(paired["comparison_start_at"])
        if deadline >= _instant(spec.start_at):
            raise ValueError("main strategy must follow comparison start")
        legacy._window(session, spec)
        path, info = cycles._paper_path(session.paper)
        with closing(session.paper._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                legacy._connection_identity(db, path, info)
                account = legacy._account(session, db)
                v2._legacy_no_overlap(session.ledger, spec, now)
                v2.assert_no_overlap(session.ledger, spec, now)
                events, _, _ = _records(session.ledger, now)
                matches = [row for row in events.values() if row["identity"]["plan"] == _dump(spec)]
                if len(matches) > 1:
                    raise ValueError("duplicate main strategy v3 plan")
                if matches:
                    identity = matches[0]["identity"]
                    if any(
                        identity[key] != value
                        for key, value in {
                            "account": account,
                            "sizing_identity": frozen_sizing,
                            "paired_identity": paired,
                            "adapter_identity": adapter,
                            "implementation_identity": implementation,
                            "source_sha256": _source(),
                        }.items()
                    ):
                        raise ValueError("main strategy v3 dependencies changed")
                else:
                    if now >= deadline:
                        raise ValueError("main strategy v3 plan must precede comparison")
                    assert_no_overlap(session.ledger, spec, now)
                    basis = {
                        "schema": "main_strategy_identity_v3",
                        "plan": _dump(spec),
                        "account": account,
                        "sizing_identity": frozen_sizing,
                        "paired_identity": paired,
                        "adapter_identity": adapter,
                        "implementation_identity": implementation,
                    }
                    identity = {
                        "schema": _SCHEMA,
                        "policy_id": _SCOPE,
                        "fund_code": "all",
                        "target_date": spec.start_at.astimezone(legacy._ZONE).date().isoformat(),
                        "decision": {
                            "observed_at": now.isoformat(),
                            "deadline": deadline.isoformat(),
                        },
                        **{k: value for k, value in basis.items() if k != "schema"},
                        "strategy_id": directories._digest(basis),
                        "source_sha256": _source(),
                    }

                def validate():
                    legacy._connection_identity(db, path, info)
                    if (
                        legacy._account(session, db) != account
                        or v2.sizing_identity() != frozen_sizing
                        or v2._precommit(session, spec, _instant(session.clock())) != paired
                        or adapter_identity() != adapter
                        or implementation_identity() != implementation
                        or _source() != identity["source_sha256"]
                        or not _LEGACY_INTERLOCK_READY
                    ):
                        raise ValueError("main strategy v3 dependencies changed")
                    v2._legacy_no_overlap(session.ledger, spec, _instant(session.clock()))
                    v2.assert_no_overlap(session.ledger, spec, _instant(session.clock()))
                    current, stat = cycles._paper_path(session.paper)
                    if current != path or (stat.st_dev, stat.st_ino) != (info.st_dev, info.st_ino):
                        raise ValueError("main strategy account path changed")
                    legacy._window(session, spec)
                    check()

                result = proofs._save(
                    session, _EVENTS, _OBSERVATIONS, _FINALS, identity, deadline, check, validate
                )
                return {
                    **_waiting("qualification_unavailable"),
                    "status": "waiting" if result["status"] == "observed" else "unknown",
                    **{key: value for key, value in result.items() if key != "status"},
                    "registration_status": result["status"],
                }
            finally:
                db.rollback()


def read_main_strategy_plan(session, record_id):
    """按本机实际时钟重读计划证明；执行授权由后续独立入口判定。"""
    if (
        not isinstance(record_id, str)
        or len(record_id) != 64
        or any(char not in "0123456789abcdef" for char in record_id)
    ):
        raise ValueError("main strategy v3 plan identity invalid")
    try:
        _source()
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            path, info = cycles._paper_path(session.paper)
            with closing(session.paper._connect()) as db:
                version = db.execute("PRAGMA data_version").fetchone()[0]
                db.execute("BEGIN")
                try:
                    result = verify_plan_locked(session, db, record_id, now, check)
                finally:
                    db.rollback()
                current, stat = cycles._paper_path(session.paper)
                if (
                    db.execute("PRAGMA data_version").fetchone()[0] != version
                    or current != path
                    or (stat.st_dev, stat.st_ino) != (info.st_dev, info.st_ino)
                ):
                    raise ValueError("main strategy v3 account changed during read")
            return result
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RuntimeError,
        ImportError,
    ) as exc:
        return {
            **_waiting("main_strategy_v3_evidence_unavailable"),
            "status": "unknown",
            "detail": f"{type(exc).__name__}: {exc}",
        }


def verify_plan_locked(session, db, record_id, now, check):
    """在调用者持有的会话、账本和主库事务内重验，不开启嵌套连接。"""
    locks.require_session_locks(session)
    if not db.in_transaction:
        raise ValueError("main strategy v3 held locks unavailable")
    _source()
    now = _instant(now)
    events, observations, finals = _records(session.ledger, now)
    matches = [item for item in events.values() if item["record_id"] == record_id]
    if len(matches) != 1:
        raise ValueError("main strategy v3 plan unavailable")
    event = matches[0]
    identity = event["identity"]
    spec = _parse(identity["plan"])
    event_id = event["event_id"]
    if event_id not in observations or event_id not in finals:
        raise ValueError("main strategy v3 plan completion unavailable")
    sync = [
        row
        for row in session.ledger._read(_FINALS + "_sync_observations")
        if row["event_id"] == event_id
    ]
    if len(sync) != 1:
        raise ValueError("main strategy v3 final observation unavailable")
    v2._legacy_no_overlap(session.ledger, spec, now)
    v2.assert_no_overlap(session.ledger, spec, now)
    path, info = cycles._paper_path(session.paper)
    legacy._connection_identity(db, path, info)
    if (
        legacy._account(session, db) != identity["account"]
        or v2.sizing_identity() != identity["sizing_identity"]
        or v2._precommit(session, spec, _instant(session.clock())) != identity["paired_identity"]
        or adapter_identity() != identity["adapter_identity"]
        or implementation_identity() != identity["implementation_identity"]
        or _source() != identity["source_sha256"]
    ):
        raise ValueError("main strategy v3 dependencies changed")
    if _instant(session.clock()) < now:
        raise ValueError("main strategy v3 clock moved backwards")
    legacy._connection_identity(db, path, info)
    check()
    return {
        **_waiting("qualification_unavailable"),
        "event": event,
        "observation": observations[event_id],
        "final_observation": finals[event_id],
        "final_sync_observation": sync[0],
    }
