# 功能概述：核验逐建议影子场景与 V3 主账户动作之间的关联。
# 代码库关系：复用 V3 历史核验及调用方持有的主账户事务。
# 输入输出与副作用：只读核对冻结动作、账户回执、预测、建议和事前协议身份。

import ast
import hashlib
import importlib
import platform
import sqlite3
from importlib import metadata
from pathlib import Path

from pydantic import BaseModel

from . import main_strategy_policy as identities
from . import main_strategy_v3_history as history
from . import main_strategy_v3_history_v1 as history_v1
from . import paper, terra_handoff
from . import shadow_horizon_semantic_compile as semantic_compile
from . import shadow_v3_writer_identity as writer_identity
from . import trusted_model_bytes as trusted
from .models import Forecast, ForecastInput
from .paper import _instant

_HISTORY_VERIFY = history_v1.verify_v3_trade_locked
_IDENTITY = identities._function_identity
_SOURCE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
_PINNED_ROOT = history_v1.directories._pinned_root
_PINNED_ROOT_CODE = _PINNED_ROOT.__code__
_PINNED_ROOT_WRAPPED = _PINNED_ROOT.__wrapped__
_SEMANTIC_INSPECT = semantic_compile.inspect_functions
_SEMANTIC_MODULE = semantic_compile.module_semantic
_ARCHIVED_FUNCTIONS = semantic_compile.archived_functions
_MODEL_CLASSES = (paper.FundRules, Forecast, ForecastInput)
_MODEL_VALIDATORS = tuple(model.__pydantic_validator__ for model in _MODEL_CLASSES)
_BASE_VALIDATE = BaseModel.model_validate.__func__
_DEPENDENCIES = {
    "main_strategy_v3_history_v1": ("verify_v3_trade_locked",),
    "main_strategy_v3_history_contract": (
        "_semantic",
        "_runtime",
        "freeze_contract",
        "verify_contract",
    ),
    "main_strategy_atomic_executor": ("_table", "_receipt", "_events"),
    "main_strategy_rolling_action": ("_records", "_eligible_plan"),
    "main_strategy_policy_v3": (
        "_records",
        "_source",
        "implementation_identity",
        "_parse",
        "_ready_source",
    ),
    "main_strategy_lock_state": ("require_session_locks",),
    "main_strategy_order_identity": ("request_matches_order", "_valid_sale", "_valid_pending"),
    "sentiment_forecast_intent": (
        "verify_forecast_prediction",
        "read_forecast_intent",
        "_prediction_rows",
        "_persistence_observations",
        "_rows",
        "_request",
        "_sync",
        "_validated",
        "_matches_bundle",
        "_completion_observations",
        "_observation_acks",
        "_finalizations",
        "_checked_uncertainties",
        "_uncertainty_records",
        "_expiry_records",
    ),
    "sentiment_input_registry": (
        "_records",
        "_guard",
        "read_sentiment_inputs",
        "_sync",
        "_registry",
        "_read_artifact",
        "_artifact_root",
    ),
    "partial_nav_capture": (
        "_MonotoneLedger.__init__",
        "_MonotoneLedger.__getattr__",
        "_MonotoneLedger.clock",
    ),
    "sentiment_advice_freeze": ("_records",),
    "sentiment_missing_decision": ("assert_no_competing_decision",),
    "paired_action_rules": ("_probability", "nav_intent", "paired_candidate_intent"),
    "paired_portfolio_protocol": ("_digest", "_sync_ledger_directory"),
    "local_event_proofs": ("_records", "_sync"),
    "trusted_model_bytes": ("read_bytes", "put_bytes"),
    "terra_handoff": (
        "_read_plan",
        "_stored_cycle",
        "_registered_cycle",
        "_sync_v2_plan",
        "historical_sources_match",
    ),
    "shadow_v3_writer_identity": ("_guard", "_current", "capture_writer", "verify_writer"),
    "shadow_horizon_semantic_compile": (
        "inspect_functions",
        "archived_functions",
        "module_semantic",
    ),
    "shadow_counterfactual_protocol": ("parse_protocol",),
    "shadow_counterfactual_evaluation_plan": ("_records", "_target_keys"),
    "shadow_counterfactual_evaluation_signal": (
        "_source_identity",
        "_records",
        "_binding",
        "_result",
        "_completion_observations",
        "_context",
        "read_evaluation_signals",
    ),
}
_DEPENDENCIES_FROZEN = tuple((name, tuple(values)) for name, values in _DEPENDENCIES.items())


def source_identity():
    """固定 V3 专属核验器及直接依赖，其他影子来源使用独立身份。"""
    raw = Path(__file__).read_bytes()
    definitions = [
        node.value
        for node in ast.parse(raw).body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "_DEPENDENCIES" for target in node.targets
        )
    ]
    if (
        hashlib.sha256(raw).hexdigest() != _SOURCE
        or len(definitions) != 1
        or ast.literal_eval(definitions[0]) != _DEPENDENCIES
        or identities._function_identity is not _IDENTITY
        or history_v1.verify_v3_trade_locked is not _HISTORY_VERIFY
        or history_v1.directories._pinned_root is not _PINNED_ROOT
        or _PINNED_ROOT.__code__ is not _PINNED_ROOT_CODE
        or _PINNED_ROOT.__wrapped__ is not _PINNED_ROOT_WRAPPED
        or semantic_compile.inspect_functions is not _SEMANTIC_INSPECT
        or semantic_compile.module_semantic is not _SEMANTIC_MODULE
        or semantic_compile.archived_functions is not _ARCHIVED_FUNCTIONS
        or writer_identity is not importlib.import_module("fund_research.shadow_v3_writer_identity")
        or tuple((name, tuple(values)) for name, values in _DEPENDENCIES.items())
        != _DEPENDENCIES_FROZEN
        or history._instant is not paper._instant
        or history_v1._instant is not paper._instant
        or history_v1.FundRules is not paper.FundRules
        or history.v1 is not history_v1
        or (paper.FundRules, Forecast, ForecastInput) != _MODEL_CLASSES
        or any(
            model.__pydantic_validator__ is not saved
            for model, saved in zip(_MODEL_CLASSES, _MODEL_VALIDATORS, strict=True)
        )
        or getattr(BaseModel.model_validate, "__func__", None) is not _BASE_VALIDATE
        or any(
            getattr(model.model_validate, "__func__", None) is not _BASE_VALIDATE
            for model in _MODEL_CLASSES
        )
    ):
        raise ValueError("V3 shadow source checker changed")
    _IDENTITY(source_identity)
    _IDENTITY(verify_v3_link_locked)
    _IDENTITY(_SEMANTIC_INSPECT)
    _IDENTITY(_SEMANTIC_MODULE)
    _IDENTITY(_ARCHIVED_FUNCTIONS)
    _IDENTITY(_PINNED_ROOT_WRAPPED)
    for alias, name in {
        "executor": "main_strategy_atomic_executor",
        "history_contract": "main_strategy_v3_history_contract",
        "locks": "main_strategy_lock_state",
        "order_identity": "main_strategy_order_identity",
        "plans": "main_strategy_policy_v3",
        "rolling": "main_strategy_rolling_action",
        "action_rules": "paired_action_rules",
        "directories": "paired_portfolio_protocol",
        "old_advice": "sentiment_advice_freeze",
        "forecasts": "sentiment_forecast_intent",
        "missing": "sentiment_missing_decision",
    }.items():
        if getattr(history_v1, alias) is not importlib.import_module(f"fund_research.{name}"):
            raise ValueError("V3 history dependency binding changed")
    if (
        history.plans is not history_v1.plans
        or history.rolling is not history_v1.rolling
        or history.history_contract is not history_v1.history_contract
        or history_v1.forecasts.inputs
        is not importlib.import_module("fund_research.sentiment_input_registry")
        or history_v1.forecasts.directories is not history_v1.directories
        or history_v1.forecasts._MonotoneLedger
        is not importlib.import_module("fund_research.partial_nav_capture")._MonotoneLedger
        or history_v1.forecasts._instant is not paper._instant
        or history_v1.forecasts.Forecast is not Forecast
        or history_v1.forecasts.ForecastInput is not ForecastInput
    ):
        raise ValueError("V3 forecast dependency binding changed")
    for alias, name in {
        "evaluations": "shadow_counterfactual_evaluation_plan",
        "signals": "shadow_counterfactual_evaluation_signal",
    }.items():
        if getattr(history_v1.rolling, alias) is not importlib.import_module(
            f"fund_research.{name}"
        ):
            raise ValueError("V3 evaluation dependency binding changed")
    result = {}
    for name, names in _DEPENDENCIES.items():
        module = importlib.import_module(f"fund_research.{name}")
        if name == "main_strategy_v3_history_v1" and module is not history_v1:
            raise ValueError("V3 history implementation binding changed")
        if Path(module.__file__).resolve() != Path(__file__).with_name(f"{name}.py").resolve():
            raise ValueError("V3 dependency source path changed")
        raw = Path(module.__file__).read_bytes()
        functions = _SEMANTIC_INSPECT(raw, module.__file__, module, names)
        result[name] = {
            "source_sha256": hashlib.sha256(raw).hexdigest(),
            "semantic_sha256": _SEMANTIC_MODULE(raw, names),
            "functions": functions,
        }
    return {
        "schema": "shadow_v3_source_v2",
        "module_sha256": _SOURCE,
        "module_semantic_sha256": _SEMANTIC_MODULE(
            raw=Path(__file__).read_bytes(),
            seeds=(
                "source_identity",
                "capture_source",
                "verify_historical_source",
                "verify_v3_link_locked",
            ),
        ),
        "module_functions": _SEMANTIC_INSPECT(
            Path(__file__).read_bytes(),
            __file__,
            importlib.import_module(__name__),
            (
                "source_identity",
                "capture_source",
                "verify_historical_source",
                "verify_v3_link_locked",
            ),
        ),
        "runtime": {
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
            "libraries": {
                name: metadata.version(name)
                for name in ("pydantic", "exchange-calendars", "pandas", "numpy")
            },
        },
        "dependencies": result,
    }


def capture_source(session):
    """事前归档本次绑定实际加载的 V3 来源源码。"""
    before = source_identity()
    root = session.root / "shadow-horizon-v3-sources"
    root.mkdir(parents=True, exist_ok=True)
    raw = Path(__file__).read_bytes()
    if trusted.put_bytes(root, raw) != before["module_sha256"]:
        raise ValueError("V3 shadow source changed during archive")
    for name, item in before["dependencies"].items():
        raw = Path(__file__).with_name(f"{name}.py").read_bytes()
        if trusted.put_bytes(root, raw) != item["source_sha256"]:
            raise ValueError("V3 dependency changed during archive")
    if source_identity() != before:
        raise ValueError("V3 source changed after archive")
    return before


def verify_historical_source(session, saved, current):
    """静态复核旧原件与关键语义；不执行归档代码。"""
    if (
        not isinstance(saved, dict)
        or set(saved)
        != {
            "schema",
            "module_sha256",
            "module_semantic_sha256",
            "module_functions",
            "runtime",
            "dependencies",
        }
        or saved.get("schema") != "shadow_v3_source_v2"
    ):
        raise ValueError("V3 historical source schema unavailable")
    root = session.root / "shadow-horizon-v3-sources"
    raw = trusted.read_bytes(root, saved["module_sha256"])
    own = ("source_identity", "capture_source", "verify_historical_source", "verify_v3_link_locked")
    if (
        _SEMANTIC_MODULE(raw, own) != saved["module_semantic_sha256"]
        or _ARCHIVED_FUNCTIONS(raw, own) != saved["module_functions"]
        or set(saved["dependencies"]) != set(_DEPENDENCIES)
    ):
        raise ValueError("V3 historical source archive differs")
    for name, item in saved["dependencies"].items():
        if set(item) != {"source_sha256", "semantic_sha256", "functions"}:
            raise ValueError("V3 historical dependency schema unavailable")
        raw = trusted.read_bytes(root, item["source_sha256"])
        if (
            _SEMANTIC_MODULE(raw, _DEPENDENCIES[name]) != item["semantic_sha256"]
            or _ARCHIVED_FUNCTIONS(raw, _DEPENDENCIES[name]) != item["functions"]
        ):
            raise ValueError("V3 historical dependency archive differs")
    if (
        not isinstance(current, dict)
        or current.get("schema") != saved["schema"]
        or current.get("runtime") != saved["runtime"]
        or current.get("module_semantic_sha256") != saved["module_semantic_sha256"]
        or current.get("module_functions") != saved["module_functions"]
        or set(current.get("dependencies", {})) != set(saved["dependencies"])
        or any(
            current["dependencies"][name][key] != item[key]
            for name, item in saved["dependencies"].items()
            for key in ("semantic_sha256", "functions")
        )
    ):
        raise ValueError("V3 historical semantic version unavailable")
    return {"status": "compatible", "source_authentication": "unknown"}


def verify_v3_link_locked(session, main, *, prediction, intent, order, advice, proof, protocol):
    """在主账户事务内重验 V3 原始身份；影子订单由调用方另行验证。"""
    if history_v1.verify_v3_trade_locked is not _HISTORY_VERIFY or _instant is not paper._instant:
        raise ValueError("V3 shadow history verifier binding changed")
    writer_identity.verify_writer(session, proof.get("writer_source"))
    if (
        proof.get("origin") != "main_strategy_v3"
        or proof.get("horizon_protocol_id") != protocol["event"]["record_id"]
        or proof.get("prediction") != prediction.model_dump(mode="json")
        or proof.get("original_advice") != advice
        or advice.get("intent") != intent.model_dump(mode="json")
    ):
        raise ValueError("V3 shadow frozen identity differs")
    handoff_id = proof.get("cycle_handoff_plan_id")
    if handoff_id is not None:
        handoff = terra_handoff._read_plan(session.ledger, handoff_id)
        if (
            not terra_handoff.historical_sources_match(
                session.ledger, handoff, expected_cycle_id=proof["cycle"]["registry"]["cycle_id"]
            )
            or terra_handoff._stored_cycle(handoff) != proof["cycle"]
        ):
            raise ValueError("V3 shadow historical cycle archive unavailable")
    verified = history_v1.verify_v3_trade_locked(
        session, main, prediction=prediction, intent=intent, order=order
    )
    if (
        verified.get("status") != "local_records_verified"
        or verified.get("action_id") != proof.get("v3_action_id")
        or verified.get("action_event") != proof.get("v3_action_event")
        or verified.get("receipt") != proof.get("v3_receipt")
        or verified.get("prediction_id") != prediction.prediction_id
        or verified.get("cycle_id") != proof["cycle"]["registry"]["cycle_id"]
        or _instant(advice["recorded_at"]) >= _instant(intent.deadline)
    ):
        raise ValueError("V3 shadow source proof differs")
    return {
        "origin": "main_strategy_v3",
        "action_id": verified["action_id"],
        "source_authentication": "unknown",
        "original_completion_authentication": verified["original_completion_authentication"],
        "independent_time_authentication": "unknown",
    }
