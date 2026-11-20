# 功能概述：比较影子源码语义缓存与现有解析器的行为及失效条件。
# 代码库关系：复用实际 V3 来源模块与原静态核验器；缓存实现尚未接入生产流程。
# 输入输出与副作用：仅对本机源码做静态计算和进程内替换，不访问真实账户或网络。

import ast
from pathlib import Path
from time import perf_counter

import pytest

from fund_research import shadow_horizon_semantic_cache as cache
from fund_research import shadow_horizon_semantic_compile as original
from fund_research import shadow_v3_link as target


def test_cache_matches_original_and_checks_loaded_functions(monkeypatch):
    path = Path(target.__file__)
    raw = path.read_bytes()
    names = ("source_identity", "verify_v3_link_locked")
    expected = original.inspect_functions(raw, path, target, names)
    assert cache.inspect_functions(raw, path, target, names) == expected
    assert cache.archived_functions(raw, names) == original.archived_functions(raw, names)
    assert cache.module_semantic(raw, names) == original.module_semantic(raw, names)
    changed = raw + b"\n# unrelated synthetic comment\n"
    assert cache.inspect_functions(changed, path, target, names) == expected
    assert cache.module_semantic(changed, names) == cache.module_semantic(raw, names)
    behavior_change = raw.replace(
        b"def verify_v3_link_locked(session, main, *, prediction, intent, order, advice, proof, protocol):",
        b"def verify_v3_link_locked(session, main, *, prediction, intent, order, advice, proof, protocol):\n    assert False",
    )
    assert behavior_change != raw
    assert cache.module_semantic(behavior_change, names) != cache.module_semantic(raw, names)
    with pytest.raises(ValueError, match="loaded semantic function"):
        cache.inspect_functions(behavior_change, path, target, names)
    monkeypatch.setattr(target, "source_identity", lambda: {})
    with pytest.raises(ValueError, match="loaded semantic function"):
        cache.inspect_functions(raw, path, target, names)


def test_cache_rejects_replaced_original_dependency(monkeypatch):
    monkeypatch.setattr(original, "archived_functions", lambda *_: {})
    with pytest.raises(ValueError, match="dependency changed"):
        cache.module_semantic(b"def x(): pass\n", ("x",))


def test_cached_results_do_not_expose_mutable_state():
    raw = Path(target.__file__).read_bytes()
    names = ("source_identity",)
    first = cache.archived_functions(raw, names)
    first["source_identity"] = "changed"
    assert cache.archived_functions(raw, names)["source_identity"] != "changed"


@pytest.mark.parametrize("binding", ["dump", "walk", "FunctionDef", "iter_child_nodes"])
@pytest.mark.parametrize("warmed", [False, True])
def test_cache_rejects_ast_binding_changes_before_and_after_cache_fill(
    monkeypatch, binding, warmed
):
    raw = Path(target.__file__).read_bytes()
    names = ("source_identity",)
    cache._module.cache_clear()
    if warmed:
        assert cache.module_semantic(raw, names) == original.module_semantic(raw, names)
    with monkeypatch.context() as mutation:
        mutation.setattr(ast, binding, lambda *_args, **_kwargs: None)
        with pytest.raises(ValueError, match="dependency changed"):
            cache.module_semantic(raw, names)


def test_repeated_semantics_measurement():
    raw = Path(target.__file__).read_bytes()
    names = ("source_identity", "verify_v3_link_locked")
    start = perf_counter()
    old = [original.module_semantic(raw, names) for _ in range(10)]
    old_seconds = perf_counter() - start
    start = perf_counter()
    new = [cache.module_semantic(raw, names) for _ in range(10)]
    new_seconds = perf_counter() - start
    assert old == new
    print(f"SEMANTIC_REPEATS original={old_seconds:.6f}s cached={new_seconds:.6f}s")
