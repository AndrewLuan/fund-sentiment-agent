# 功能概述：记录 V3 影子场景创建时实际加载的写入器与调度器源码。
# 代码库关系：复用内容寻址存储和影子语义解析；历史读取不运行归档源码。
# 输入输出与副作用：只写入本地源码原件；时钟与实际调度路径的独立认证保持未知。

import ast
import hashlib
import importlib
from pathlib import Path

from . import paper
from . import shadow_horizon_semantic_compile as semantic
from . import trusted_model_bytes as trusted
from .paper import _instant

_MODULES = {
    "shadow_v3_advice": (
        "_cycle_for_action",
        "_expired_observation",
        "_source",
        "_horizon",
        "_recover_existing",
        "prepare_v3",
    ),
    "shadow_v3_orchestration": ("prepare_action", "scan_actions"),
}
_FROZEN_MODULES = tuple((name, tuple(functions)) for name, functions in _MODULES.items())


def _guard():
    tree = ast.parse(Path(__file__).read_bytes())
    definitions = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "_MODULES" for target in node.targets)
    ]
    if (
        len(definitions) != 1
        or ast.literal_eval(definitions[0]) != _MODULES
        or tuple((name, tuple(functions)) for name, functions in _MODULES.items())
        != _FROZEN_MODULES
        or semantic is not importlib.import_module("fund_research.shadow_horizon_semantic_compile")
        or trusted is not importlib.import_module("fund_research.trusted_model_bytes")
        or _instant is not paper._instant
    ):
        raise ValueError("V3 writer verifier bindings changed")


def _current(names=None):
    _guard()
    result = {}
    for name, functions in _MODULES.items():
        if names is not None and name not in names:
            continue
        module = importlib.import_module(f"fund_research.{name}")
        path = Path(__file__).with_name(f"{name}.py")
        if Path(module.__file__).resolve() != path.resolve():
            raise ValueError("V3 writer module path changed")
        raw = path.read_bytes()
        result[name] = {
            "source_sha256": hashlib.sha256(raw).hexdigest(),
            "semantic_sha256": semantic.module_semantic(raw, functions),
            "functions": semantic.inspect_functions(raw, path, module, functions),
        }
    return result


def capture_writer(session):
    """保存创建时观察；调度器源码出现不证明本次经由该调度器运行。"""
    before = _current()
    root = session.root / "shadow-v3-writer-sources"
    root.mkdir(parents=True, exist_ok=True)
    for name, item in before.items():
        raw = Path(__file__).with_name(f"{name}.py").read_bytes()
        if trusted.put_bytes(root, raw) != item["source_sha256"]:
            raise ValueError("V3 writer source changed during archive")
    if _current() != before:
        raise ValueError("V3 writer source changed after archive")
    return {
        "schema": "shadow_v3_writer_observation_v1",
        "captured_at": _instant(session.clock()).isoformat(),
        "modules": before,
        "orchestration_execution_authentication": "unknown",
        "independent_time_authentication": "unknown",
    }


def verify_writer(session, saved, *, require_current_writer=False):
    """验证原件和静态语义；已创建场景无需匹配当前调度器。"""
    _guard()
    if (
        not isinstance(saved, dict)
        or set(saved)
        != {
            "schema",
            "captured_at",
            "modules",
            "orchestration_execution_authentication",
            "independent_time_authentication",
        }
        or saved["schema"] != "shadow_v3_writer_observation_v1"
        or saved["orchestration_execution_authentication"] != "unknown"
        or saved["independent_time_authentication"] != "unknown"
        or not isinstance(saved["modules"], dict)
        or set(saved["modules"]) != set(_MODULES)
    ):
        raise ValueError("V3 writer observation unavailable")
    _instant(saved["captured_at"])
    root = session.root / "shadow-v3-writer-sources"
    for name, functions in _MODULES.items():
        item = saved["modules"][name]
        if not isinstance(item, dict) or set(item) != {
            "source_sha256",
            "semantic_sha256",
            "functions",
        }:
            raise ValueError("V3 writer identity unavailable")
        raw = trusted.read_bytes(root, item["source_sha256"])
        if (
            semantic.module_semantic(raw, functions) != item["semantic_sha256"]
            or semantic.archived_functions(raw, functions) != item["functions"]
        ):
            raise ValueError("V3 writer archive differs")
    if require_current_writer:
        current = _current({"shadow_v3_advice"})["shadow_v3_advice"]
        previous = saved["modules"]["shadow_v3_advice"]
        if any(current[key] != previous[key] for key in ("semantic_sha256", "functions")):
            raise ValueError("V3 writer semantic version changed")
    return {
        "status": "observed",
        "independent_time_authentication": "unknown",
        "orchestration_execution_authentication": "unknown",
    }
