# 功能概述：固定影子期限订单、费用和日历的版本化本机语义。
# 代码库关系：复用现有源码身份函数、Pydantic 模型和内容寻址字节存储。
# 输入输出与副作用：登记时保存源码原件；读取时静态验证原件并比较当前已加载语义。
# 静态源码匹配不认证独立时钟、外部来源或所有运行时依赖。

import ast
import hashlib
import importlib
import importlib.metadata
import json
import sqlite3
import sys
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel

from . import main_strategy_policy as identities
from . import paper
from . import shadow_horizon_semantic_compile as semantic_compile
from . import trusted_model_bytes as trusted

_SCHEMA = "shadow_horizon_semantic_contract_v2"
_FUNCTIONS = {
    "paper": (
        "_close",
        "_instant",
        "_day",
        "_session",
        "_offset",
        "policy_sha256",
        "FundRules.validate_bands",
        "PaperStore._connect",
        "PaperStore._load",
        "PaperStore._save",
        "PaperStore._record_advice_batch_tx",
        "PaperStore._resolve_advice_tx",
        "PaperStore._reconcile_advice_state",
        "PaperStore._submit_order_tx",
        "PaperStore._prepare_advance",
        "PaperStore.advance",
        "PaperStore._advance_prepared_tx",
        "PaperStore._dividend_lot_entitlement",
        "PaperStore._confirmed_units",
    ),
    "shadow": (
        "scenario_identity",
        "holding_control_identity",
        "ShadowStore._initial_holding_state",
        "ShadowStore._create_hold_control_tx",
        "ShadowStore.advance",
    ),
    "forward_cycle_registry": ("_paper_guard", "_paper_path", "read_cycle"),
    "main_strategy_policy": ("_function_identity", "_connection_identity", "_account", "_sources"),
    "paired_action_rules": ("nav_intent",),
    "local_event_proofs": ("_records", "_save", "_sync"),
    "paired_portfolio_protocol": ("_digest", "_sync_ledger_directory"),
    "shadow_advice": ("find_verified_order",),
    "sentiment_missing_history": ("read_historical_missing_decision",),
    "sentiment_missing_apply": ("_advice",),
    "sentiment_advice_freeze": ("_records", "_verified"),
    "ledger": ("_forecast_snapshot_history", "validate_history"),
    "ledger_net_audit": (
        "_number",
        "_audit_shadow_ledger",
        "_audit_ledger",
        "_order_rules",
        "_order_times",
        "_check_open_buy",
        "_check_fund",
        "_dividends",
    ),
    "shadow_counterfactual_audit": ("precheck_entry_state", "_accounting"),
    "provisional_paired_refresh": ("_read_batch",),
    "versioned_nav_store": ("_validate_chain", "_hash"),
    "trusted_model_bytes": ("read_bytes", "put_bytes"),
    "shadow_horizon_semantic_compile": ("inspect_functions", "archived_functions"),
    "shadow_horizon_function_hashes": ("archived_function_hash", "verify_function_records"),
    "shadow_horizon_implementation_proof": (
        "_match_hash",
        "_source",
        "verify_implementation_sources",
        "freeze_implementation",
        "historical_implementation_matches",
    ),
    "shadow_advice_horizon_contract": (
        "_semantic",
        "_model_identity",
        "capture_contract",
        "verify_archived_contract",
        "compatible",
        "verify_compatible",
    ),
    "shadow_advice_horizon_schedule": ("schedule",),
    "shadow_advice_horizon_exit_check": ("inspect_exit", "verify_order_nav"),
    "shadow_advice_horizon_control_check": ("_holding", "inspect_control_exit"),
    "shadow_advice_horizon_execution": (
        "_implementation",
        "_stable",
        "_no_triggers",
        "_records",
        "_saved_order",
        "_submit_exit",
        "submit_exit",
    ),
    "shadow_advice_horizon_control": (
        "_implementation",
        "_records",
        "_validate_fresh_control",
        "_read_existing",
        "create_control",
    ),
    "shadow_advice_horizon_control_execution": (
        "_implementation",
        "_records",
        "_control_proof_snapshot",
        "_saved_order",
        "_submit_control_exit",
        "submit_control_exit",
    ),
    "lot_feedback": ("lot_feedback",),
    "trade_success": ("_pending_payment",),
    "provisional_paired_store": ("_read_json",),
    "live": ("LiveSession._paper_history",),
    "shadow_advice_horizon_protocol": (
        "_policy",
        "_source",
        "_configuration",
        "_frozen_configuration",
        "_records",
        "_read_protocol",
        "historical_implementation_matches",
    ),
    "shadow_advice_horizon_binding": (
        "_source",
        "_v3_source",
        "_linked",
        "_validate_current_plan",
        "_records",
        "read_binding",
    ),
}
_MODELS = (paper.FeeBand, paper.FundRules, paper.AdviceIntent)
_MODEL_VALIDATORS = tuple(model.__pydantic_validator__ for model in _MODELS)
_MODEL_SERIALIZERS = tuple(model.__pydantic_serializer__ for model in _MODELS)
_BASE_VALIDATE = BaseModel.model_validate.__func__
_IDENTITY = identities._function_identity
_FUNCTIONS_FROZEN = tuple((name, tuple(functions)) for name, functions in _FUNCTIONS.items())
_INSPECT_FUNCTIONS = semantic_compile.inspect_functions
_ARCHIVED_FUNCTIONS = semantic_compile.archived_functions


def _semantic(raw, qualified):
    """从静态源码提取指定函数，不执行历史源码。"""
    text = raw.decode("utf-8")
    node = ast.parse(text)
    for part in qualified.split("."):
        found = [item for item in node.body if getattr(item, "name", None) == part]
        if len(found) != 1:
            raise ValueError("historical semantic function unavailable")
        node = found[0]
    encoded = ast.dump(node, annotate_fields=True, include_attributes=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _model_identity():
    if (
        identities._function_identity is not _IDENTITY
        or tuple((name, tuple(functions)) for name, functions in _FUNCTIONS.items())
        != _FUNCTIONS_FROZEN
        or semantic_compile.inspect_functions is not _INSPECT_FUNCTIONS
        or semantic_compile.archived_functions is not _ARCHIVED_FUNCTIONS
        or paper.D is not Decimal
        or getattr(BaseModel.model_validate, "__func__", None) is not _BASE_VALIDATE
        or any(
            model.__pydantic_validator__ is not validator
            for model, validator in zip(_MODELS, _MODEL_VALIDATORS, strict=True)
        )
        or any(
            model.__pydantic_serializer__ is not serializer
            for model, serializer in zip(_MODELS, _MODEL_SERIALIZERS, strict=True)
        )
        or any(
            getattr(model.model_validate, "__func__", None) is not _BASE_VALIDATE
            for model in _MODELS
        )
    ):
        raise ValueError("shadow semantic runtime binding unavailable")
    return {
        model.__name__: hashlib.sha256(
            json.dumps(model.model_json_schema(), sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        for model in _MODELS
    }


def capture_contract(directory, *, store=True):
    """保存当前源码字节并固定受审函数、模型及运行环境。"""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    models = _model_identity()
    files, semantics = {}, {}
    for name, functions in _FUNCTIONS.items():
        module = importlib.import_module(f"fund_research.{name}")
        path = Path(module.__file__)
        raw = path.read_bytes()
        digest = trusted.put_bytes(root, raw) if store else hashlib.sha256(raw).hexdigest()
        files[name] = digest
        verified = _INSPECT_FUNCTIONS(raw, path, module, functions)
        semantics.update({f"{name}.{qualified}": digest for qualified, digest in verified.items()})
    context = paper.ALLOCATION_CONTEXT
    runtime = {
        "python": sys.version,
        "sqlite": sqlite3.sqlite_version,
        "distributions": {
            name: importlib.metadata.version(name)
            for name in ("pydantic", "exchange-calendars", "pandas", "numpy")
        },
        "allocation_context": {
            "prec": context.prec,
            "rounding": context.rounding,
            "Emin": context.Emin,
            "Emax": context.Emax,
            "capitals": context.capitals,
            "clamp": context.clamp,
            "traps": {key.__name__: value for key, value in context.traps.items()},
        },
    }
    return {
        "schema": _SCHEMA,
        "source_files": files,
        "semantics": semantics,
        "models": models,
        "runtime": runtime,
        "runtime_dependency_authentication": "unknown",
    }


def verify_archived_contract(saved, directory):
    """重算源码原件的静态语义；历史代码不被导入或执行。"""
    if (
        not isinstance(saved, dict)
        or saved.get("schema") != _SCHEMA
        or set(saved.get("source_files", {})) != set(_FUNCTIONS)
    ):
        raise ValueError("unknown shadow semantic contract")
    expected = {}
    for name, functions in _FUNCTIONS.items():
        raw = trusted.read_bytes(Path(directory), saved["source_files"][name])
        verified = _ARCHIVED_FUNCTIONS(raw, functions)
        expected.update({f"{name}.{qualified}": digest for qualified, digest in verified.items()})
    if expected != saved.get("semantics"):
        raise ValueError("archived shadow semantic identity differs")
    return {
        "status": "verified",
        "scope": "static_source_bytes",
        "runtime_dependency_authentication": "unknown",
    }


def compatible(saved, current):
    """仅比较冻结语义与环境，完整源码哈希作为版本溯源保留。"""
    keys = ("schema", "semantics", "models", "runtime")
    return (
        all(saved.get(key) == current.get(key) for key in keys) and saved.get("schema") == _SCHEMA
    )


def verify_compatible(saved, directory):
    """同时核验归档字节和当前语义；结果仍须结合业务记录审计。"""
    verify_archived_contract(saved, directory)
    current = capture_contract(directory, store=False)
    return {
        "status": "compatible" if compatible(saved, current) else "unknown",
        "scope": "static_source_and_loaded_functions",
        "runtime_dependency_authentication": "unknown",
        "business_record_authentication": "not_checked",
        "current_source_files": current["source_files"],
    }
