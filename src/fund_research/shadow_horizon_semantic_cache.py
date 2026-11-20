# 功能概述：按源码内容复用逐建议影子审计的静态 AST 和编译结果。
# 代码库关系：输出与 shadow_horizon_semantic_compile 相同，调用方仍核查账本和资金。
# 输入输出与副作用：只使用有界进程内缓存；每次核对加载函数和模块全局绑定。

import ast
import builtins
import hashlib
import types
from functools import lru_cache
from pathlib import Path

from . import shadow_horizon_semantic_compile as original

_PATH = Path(original.__file__)
_SOURCE = hashlib.sha256(_PATH.read_bytes()).hexdigest()
_SELF_PATH = Path(__file__)
_SELF_SOURCE = hashlib.sha256(_SELF_PATH.read_bytes()).hexdigest()
_FUNCTIONS = (original.inspect_functions, original.archived_functions, original.module_semantic)
_CODES = tuple(value.__code__ for value in _FUNCTIONS)
_AST_PARSE = ast.parse
_COMPILE = builtins.compile
_SHA256 = hashlib.sha256
_CODE_TYPE = types.CodeType
_AST_BINDINGS = tuple(
    (name, getattr(ast, name), getattr(getattr(ast, name), "__code__", None))
    for name in (
        "parse",
        "dump",
        "walk",
        "iter_child_nodes",
        "iter_fields",
        "AST",
        "FunctionDef",
        "AsyncFunctionDef",
        "ClassDef",
        "Assign",
        "Name",
        "Call",
    )
)


def _guard():
    """每次读取受审实现原件并核查当前绑定；缓存不代替运行时检查。"""
    raw = _PATH.read_bytes()
    if (
        hashlib.sha256(raw).hexdigest() != _SOURCE
        or hashlib.sha256(_SELF_PATH.read_bytes()).hexdigest() != _SELF_SOURCE
        or (original.inspect_functions, original.archived_functions, original.module_semantic)
        != _FUNCTIONS
        or any(
            function.__code__ is not code for function, code in zip(_FUNCTIONS, _CODES, strict=True)
        )
        or original.ast is not ast
        or ast.parse is not _AST_PARSE
        or builtins.compile is not _COMPILE
        or hashlib.sha256 is not _SHA256
        or types.CodeType is not _CODE_TYPE
        or any(
            getattr(ast, name, None) is not value or getattr(value, "__code__", None) is not code
            for name, value, code in _AST_BINDINGS
        )
    ):
        raise ValueError("shadow semantic cache dependency changed")
    if any(
        globals().get(name) is not function
        or getattr(function, "__wrapped__", function).__code__ is not code
        for name, function, code in _SELF_FUNCTIONS
    ):
        raise ValueError("shadow semantic cache loaded binding changed")
    for qualified, code, _ in _compiled(
        raw, str(_PATH), ("inspect_functions", "archived_functions", "module_semantic")
    ):
        function = getattr(original, qualified)
        if function.__code__ != code or function.__globals__ is not vars(original):
            raise ValueError("shadow semantic cache loaded dependency changed")


@lru_cache(maxsize=128)
def _compiled(raw, filename, names):
    source = raw.decode("utf-8")
    tree = ast.parse(source, filename=filename)
    compiled = compile(source, filename, "exec")
    rows = []
    for qualified in names:
        node, code = tree, compiled
        for part in qualified.split("."):
            nodes = [item for item in node.body if getattr(item, "name", None) == part]
            codes = [
                item
                for item in code.co_consts
                if isinstance(item, types.CodeType) and item.co_name == part
            ]
            if len(nodes) != 1 or len(codes) != 1:
                raise ValueError("shadow semantic function unavailable")
            node, code = nodes[0], codes[0]
        encoded = ast.dump(node, annotate_fields=True, include_attributes=False).encode()
        rows.append((qualified, code, hashlib.sha256(encoded).hexdigest()))
    return tuple(rows)


def inspect_functions(raw, filename, module, names):
    """复用静态编译结果，逐次检查当前函数代码与模块全局绑定。"""
    _guard()
    output = {}
    for qualified, code, digest in _compiled(raw, str(filename), tuple(names)):
        function = module
        for part in qualified.split("."):
            function = getattr(function, part)
        if getattr(function, "__code__", None) != code or getattr(
            function, "__globals__", None
        ) is not vars(module):
            raise ValueError("shadow loaded semantic function differs from source")
        output[qualified] = digest
    return output


@lru_cache(maxsize=128)
def _archived(raw, names):
    tree = ast.parse(raw.decode("utf-8"))
    result = []
    for qualified in names:
        node = tree
        for part in qualified.split("."):
            nodes = [item for item in node.body if getattr(item, "name", None) == part]
            if len(nodes) != 1:
                raise ValueError("historical semantic function unavailable")
            node = nodes[0]
        encoded = ast.dump(node, annotate_fields=True, include_attributes=False).encode()
        result.append((qualified, hashlib.sha256(encoded).hexdigest()))
    return tuple(result)


def archived_functions(raw, names):
    """缓存原件静态结果；调用方依然独立读取并核验原件。"""
    _guard()
    return dict(_archived(raw, tuple(names)))


@lru_cache(maxsize=128)
def _module(raw, seeds):
    tree = ast.parse(raw.decode("utf-8"))
    if seeds is not None:
        functions = {
            node.name: node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        top_level = {name.split(".", 1)[0] for name in seeds}
        top_functions = top_level & functions.keys()
        classes = {node.name for node in tree.body if isinstance(node, ast.ClassDef)}
        if top_level - (functions.keys() | classes):
            raise ValueError("shadow semantic seed unavailable")
        keep = set(top_functions)
        retained = [
            node
            for node in tree.body
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        while True:
            names = {
                item.id
                for root in (*retained, *(functions[name] for name in keep))
                for item in ast.walk(root)
                if isinstance(item, ast.Name)
            }
            expanded = keep | (names & functions.keys())
            if expanded == keep:
                break
            keep = expanded
        dynamic = any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id
            in {"getattr", "globals", "locals", "vars", "eval", "exec", "compile", "__import__"}
            for root in (*retained, *(functions[name] for name in keep))
            for node in ast.walk(root)
        )
        if not dynamic:
            tree.body = [
                node
                for node in tree.body
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                or node.name in keep
            ]
    return hashlib.sha256(
        ast.dump(tree, annotate_fields=True, include_attributes=False).encode()
    ).hexdigest()


def module_semantic(raw, seeds):
    """按完整源码字节与目标函数集合缓存语义摘要。"""
    _guard()
    return _module(raw, None if seeds is None else tuple(seeds))


_SELF_FUNCTIONS = tuple(
    (name, globals()[name], getattr(globals()[name], "__wrapped__", globals()[name]).__code__)
    for name in (
        "_guard",
        "_compiled",
        "inspect_functions",
        "_archived",
        "archived_functions",
        "_module",
        "module_semantic",
    )
)
