"""验证源码解析缓存与逐次解析的身份及失效语义一致。"""

import ast
import builtins
import hashlib
import importlib.util
import inspect
import types
from pathlib import Path

import pytest

from fund_research import main_strategy_policy as policy


def uncached(function):
    path = Path(inspect.getsourcefile(function))
    raw = path.read_text(encoding="utf-8")
    node, code = ast.parse(raw, filename=str(path)), compile(raw, str(path), "exec")
    for part in function.__qualname__.split("."):
        nodes = [item for item in node.body if getattr(item, "name", None) == part]
        codes = [
            item
            for item in code.co_consts
            if isinstance(item, types.CodeType) and item.co_name == part
        ]
        if len(nodes) != 1 or len(codes) != 1:
            raise ValueError("strategy plan source unavailable")
        node, code = nodes[0], codes[0]
    source = ast.get_source_segment(raw, node)
    if not source or function.__code__ != code:
        raise ValueError("strategy plan loaded function differs from source")
    return hashlib.sha256(source.encode()).hexdigest()


def loaded_module(tmp_path):
    path = tmp_path / "synthetic_source.py"
    raw = """# 中文注释\ndef decorator(fn):\n    return fn\n\n@decorator\ndef plain(value):\n    return value + 1\n\nclass Outer:\n    class Inner:\n        def method(self):\n            return "测试"\n\ndef duplicate():\n    return 1\n\ndef duplicate():\n    return 2\n\ndef factory():\n    def inner():\n        return 1\n    return inner\n"""
    path.write_text(raw, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("synthetic_source", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return path, raw, module


def test_cold_and_warm_results_match_uncached_and_are_immutable(tmp_path):
    path, raw, module = loaded_module(tmp_path)
    policy._compiled_source_details.cache_clear()
    for function in (module.plain, module.Outer.Inner.method):
        assert policy._function_identity(function) == uncached(function)
        assert policy._function_identity(function) == uncached(function)
    info = policy._compiled_source_details.cache_info()
    assert info.misses == 1 and info.hits == 3
    tools = (
        ast.parse,
        ast.get_source_segment,
        builtins.compile,
        hashlib.sha256,
        types.CodeType,
        types.MappingProxyType,
        getattr(ast, "_splitlines_no_ff", None),
        getattr(ast, "_pad_whitespace", None),
        getattr(ast, "compile", builtins.compile),
        getattr(ast, "PyCF_ONLY_AST", None),
        getattr(ast, "PyCF_TYPE_COMMENTS", None),
        getattr(ast, "PyCF_OPTIMIZED_AST", None),
    )
    deps = tuple((item, getattr(item, "__code__", None)) for item in tools)
    details = policy._compiled_source_details(str(path), raw, deps)
    with pytest.raises(TypeError):
        details["plain"] = None
    for function in (module.duplicate, module.factory()):
        with pytest.raises(ValueError, match="source unavailable"):
            uncached(function)
        with pytest.raises(ValueError, match="source unavailable"):
            policy._function_identity(function)


def test_source_change_missing_file_and_loaded_code_change_are_rechecked(tmp_path):
    path, raw, module = loaded_module(tmp_path)
    expected = policy._function_identity(module.plain)
    path.write_text(raw.replace("return value + 1", "return value + 2"), encoding="utf-8")
    with pytest.raises(ValueError, match="loaded function differs"):
        policy._function_identity(module.plain)
    path.write_text(raw, encoding="utf-8")
    assert policy._function_identity(module.plain) == expected
    module.plain.__code__ = module.factory.__code__
    with pytest.raises(ValueError, match="loaded function differs"):
        policy._function_identity(module.plain)
    path.unlink()
    with pytest.raises((FileNotFoundError, TypeError)):
        policy._function_identity(module.factory)


def test_replaced_cache_entrypoint_is_rejected(monkeypatch):
    monkeypatch.setattr(policy, "_compiled_source_details", lambda *_: {})
    with pytest.raises(ValueError, match="source cache changed"):
        policy._function_identity(policy._sources)


def test_changed_parser_identity_invalidates_cached_parse(tmp_path, monkeypatch):
    _, _, module = loaded_module(tmp_path)
    before = policy._function_identity(module.plain)
    original = ast.parse
    calls = []

    def wrapped(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(ast, "parse", wrapped)
    assert policy._function_identity(module.plain) == before
    assert len(calls) == 1
    assert policy._function_identity(module.plain) == before
    assert len(calls) == 1


def test_changed_source_segment_helper_invalidates_cached_parse(tmp_path, monkeypatch):
    _, _, module = loaded_module(tmp_path)
    before = policy._function_identity(module.plain)
    original = ast._splitlines_no_ff
    calls = []

    def wrapped(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(ast, "_splitlines_no_ff", wrapped)
    assert policy._function_identity(module.plain) == before
    assert calls
    count = len(calls)
    assert policy._function_identity(module.plain) == before
    assert len(calls) == count
