# 功能概述：冻结并静态复核 V3 历史读取的版本化本机语义。
# 主要职责：保存源材料及摘要，比较已声明函数和相关模块的规范化语法树。
# 代码库关系：供 V3 计划登记及历史 verifier 使用；不执行归档 Python 源码。
# 输入输出与副作用：只读当前源码；本机证据不认证独立时钟或非协作进程。

import ast
import base64
import hashlib
import importlib
import inspect
import json
import platform
import sqlite3
import types
import zlib
from importlib import metadata
from pathlib import Path

_SCHEMA = "main_strategy_v3_history_contract_v1"
_MAX_BYTES = 4 * 1024 * 1024
_SEEDS = {
    "main_strategy_policy_v3": ("_parse", "_dump", "_records"),
    "main_strategy_rolling_action": ("_records", "_eligible_plan", "_signal"),
    "main_strategy_atomic_executor": ("_table", "_receipt", "_events"),
    "main_strategy_order_identity": ("request_matches_order",),
    "main_strategy_v3_history_v1": ("verify_v3_trade_locked",),
}
_FULL_MODULES = (
    "main_strategy_policy",
    "main_strategy_policy_v2",
    "local_event_proofs",
    "paper",
    "paired_action_rules",
    "paired_portfolio_protocol",
    "sentiment_forecast_intent",
    "sentiment_input_registry",
    "sentiment_advice_freeze",
    "sentiment_missing_decision",
    "shadow_counterfactual_evaluation_plan",
    "shadow_counterfactual_evaluation_signal",
    "shadow_counterfactual_protocol",
    "main_strategy_lock_state",
    "forward_cycle_registry",
    "ledger",
    "models",
    "partial_nav_capture",
    "settlement_input_registry",
    "context_adjustment",
    "shadow_counterfactual_future_signal",
    "shadow_counterfactual_model_load",
    "shadow_counterfactual_model_registry",
    "shadow_counterfactual_scenario",
    "shadow_counterfactual_training",
    "shadow_counterfactual_archive",
    "trusted_model_bytes",
    "provisional_comparison_registry",
    "provisional_future_signal",
    "trade_learning",
    "experiment",
    "attitude",
    "provisional_trade_cases",
)
_LOADED_FUNCTIONS = {
    "local_event_proofs": ("_records",),
    "paper": ("_instant",),
    "paired_action_rules": ("nav_intent", "paired_candidate_intent"),
    "paired_portfolio_protocol": ("_digest", "_pinned_root"),
    "sentiment_forecast_intent": ("verify_forecast_prediction",),
    "sentiment_advice_freeze": ("_records",),
    "sentiment_missing_decision": ("assert_no_competing_decision",),
    "shadow_counterfactual_evaluation_signal": ("_binding", "read_evaluation_signals"),
    "main_strategy_lock_state": ("require_session_locks",),
}


def _semantic(source, seeds):
    tree = ast.parse(source)
    if seeds is None:
        return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()
    functions = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    if any(name not in functions for name in seeds):
        raise ValueError("historical semantic function unavailable")
    non_functions = [
        node for node in tree.body if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    global_names = {
        item.id for node in non_functions for item in ast.walk(node) if isinstance(item, ast.Name)
    }
    keep = set(seeds) | (global_names & functions.keys())
    while True:
        names = {
            item.id
            for name in keep
            for item in ast.walk(functions[name])
            if isinstance(item, ast.Name)
        }
        expanded = keep | (names & functions.keys())
        if expanded == keep:
            break
        keep = expanded
    if any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id
        in {"getattr", "globals", "locals", "vars", "eval", "exec", "compile", "__import__"}
        for name in keep
        for node in ast.walk(functions[name])
    ):
        return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()
    # 保留所有 imports、类和常量；仅排除与选中函数无引用关系的顶层函数。
    tree.body = [
        node
        for node in tree.body
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.name in keep
    ]
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


def _runtime():
    return {
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "libraries": {
            name: metadata.version(name)
            for name in ("pydantic", "exchange-calendars", "numpy", "pandas", "filelock")
        },
    }


def _check_loaded(name, function_name):
    module = importlib.import_module(f".{name}", package=__package__)
    function = getattr(module, function_name)
    function = getattr(function, "__wrapped__", function)
    path = Path(inspect.getsourcefile(function))
    expected_path = Path(__file__).resolve().parent / f"{name}.py"
    if path.resolve() != expected_path or path.is_symlink():
        raise ValueError("historical loaded function source unavailable")
    source = path.read_text(encoding="utf-8")
    code = compile(source, str(path), "exec")
    for part in function.__qualname__.split("."):
        matches = [
            item
            for item in code.co_consts
            if isinstance(item, types.CodeType) and item.co_name == part
        ]
        if len(matches) != 1:
            raise ValueError("historical loaded function unavailable")
        code = matches[0]
    if function.__code__ != code:
        raise ValueError("historical loaded function differs from source")


def freeze_contract(policy_source_identity):
    """按当前源文件创建先验材料；调用方负责写入真实计划及时间证明。"""
    root = Path(__file__).resolve().parent
    sources = {}
    for name in (*_SEEDS, *_FULL_MODULES, "main_strategy_v3_history_contract"):
        path = root / f"{name}.py"
        if path.is_symlink() or not path.is_file():
            raise ValueError("historical source unavailable")
        raw = path.read_bytes()
        if len(raw) > _MAX_BYTES:
            raise ValueError("historical source too large")
        source = raw.decode("utf-8")
        sources[name] = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "semantic_sha256": _semantic(source, _SEEDS.get(name)),
            "zlib_base64": base64.b64encode(zlib.compress(raw)).decode("ascii"),
        }
    body = {
        "schema": _SCHEMA,
        "policy_source_identity": policy_source_identity,
        "runtime": _runtime(),
        "sources": sources,
    }
    return {
        **body,
        "contract_sha256": hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest(),
    }


def verify_contract(contract, policy_source_identity, implementation_modules):
    """验证归档字节和支持的语义版本，独立源码更新时间保持可读。"""
    if (
        not isinstance(contract, dict)
        or set(contract)
        != {"schema", "policy_source_identity", "runtime", "sources", "contract_sha256"}
        or contract["schema"] != _SCHEMA
        or contract["policy_source_identity"] != policy_source_identity
        or contract["runtime"] != _runtime()
    ):
        raise ValueError("historical contract version unavailable")
    body = {
        key: contract[key] for key in ("schema", "policy_source_identity", "runtime", "sources")
    }
    if (
        contract["contract_sha256"]
        != hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest()
    ):
        raise ValueError("historical contract changed")
    root = Path(__file__).resolve().parent
    expected = set(_SEEDS) | set(_FULL_MODULES) | {"main_strategy_v3_history_contract"}
    if not isinstance(contract["sources"], dict) or set(contract["sources"]) != expected:
        raise ValueError("historical source set unavailable")
    archived = {}
    for name, record in contract["sources"].items():
        if set(record) != {"sha256", "semantic_sha256", "zlib_base64"}:
            raise ValueError("historical source record invalid")
        if (
            not isinstance(record["zlib_base64"], str)
            or len(record["zlib_base64"]) > _MAX_BYTES * 2
        ):
            raise ValueError("historical compressed source invalid")
        compressed = base64.b64decode(record["zlib_base64"], validate=True)
        decompressor = zlib.decompressobj()
        raw = decompressor.decompress(compressed, _MAX_BYTES + 1)
        if len(raw) > _MAX_BYTES or not decompressor.eof or decompressor.unused_data:
            raise ValueError("historical source archive invalid")
        if (
            hashlib.sha256(raw).hexdigest() != record["sha256"]
            or _semantic(raw.decode("utf-8"), _SEEDS.get(name)) != record["semantic_sha256"]
        ):
            raise ValueError("historical source archive changed")
        if name in implementation_modules and implementation_modules[name] != record["sha256"]:
            raise ValueError("historical writer source differs from plan")
        archived[name] = raw
        current = (root / f"{name}.py").read_text(encoding="utf-8")
        if _semantic(current, _SEEDS.get(name)) != record["semantic_sha256"]:
            raise ValueError("historical semantic version unavailable")
    lock_source = archived["main_strategy_lock_state"].decode("utf-8")
    lock_tree = ast.parse(lock_source)
    lock_nodes = [
        node
        for node in lock_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "require_session_locks"
    ]
    if len(lock_nodes) != 1:
        raise ValueError("historical lock semantics unavailable")
    lock_segment = ast.get_source_segment(lock_source, lock_nodes[0])
    source_basis = {
        "module_sha256": hashlib.sha256(archived["main_strategy_policy_v3"]).hexdigest(),
        "lock_module_sha256": hashlib.sha256(archived["main_strategy_lock_state"]).hexdigest(),
        "lock_function_sha256": hashlib.sha256(lock_segment.encode()).hexdigest(),
    }
    source_digest = hashlib.sha256(
        json.dumps(
            source_basis, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    if source_digest != policy_source_identity:
        raise ValueError("historical plan source identity differs")
    for name, functions in {**_SEEDS, **_LOADED_FUNCTIONS}.items():
        for function_name in functions:
            _check_loaded(name, function_name)
    return {
        "status": "supported",
        "source_authentication": "unknown",
        "runtime_memory_authentication": "unknown",
    }
