# 功能概述：验证影子期限语义的单模块编译和静态归档检查。
# 代码库关系：隔离测试标准库 AST 实现，不依赖基金或网络数据。
# 输入输出与副作用：使用临时合成模块，检查注释、逻辑及内存函数替换。

import types

import pytest

from fund_research.shadow_horizon_semantic_compile import (
    archived_functions,
    inspect_functions,
    module_semantic,
)


def test_semantics_match_archived_source_and_detect_runtime_replacement():
    source = b"def f(x):\n    return x + 1\n"
    module = types.ModuleType("synthetic")
    exec(compile(source, "synthetic.py", "exec"), vars(module))
    result = inspect_functions(source, "synthetic.py", module, ("f",))
    assert result == archived_functions(source, ("f",))
    assert result == archived_functions(b"def f(x):\n    # comment\n    return x + 1\n", ("f",))
    assert result != archived_functions(b"def f(x):\n    return x + 2\n", ("f",))
    module.f = lambda value: value + 1
    with pytest.raises(ValueError, match="differs from source"):
        inspect_functions(source, "synthetic.py", module, ("f",))


def test_module_semantics_cover_closure_and_globals_but_ignore_unrelated_function():
    source = (
        b"FLAG=1\ndef helper(): return FLAG\ndef used(): return helper()\ndef unused(): return 1\n"
    )
    baseline = module_semantic(source, ("used",))
    assert module_semantic(source.replace(b"return 1", b"return 2"), ("used",)) == baseline
    assert module_semantic(source.replace(b"FLAG=1", b"FLAG=2"), ("used",)) != baseline
    assert module_semantic(source.replace(b"return FLAG", b"return 0"), ("used",)) != baseline
    dynamic = b"def used(x): return getattr(x, 'value')\ndef unused(): return 1\n"
    assert module_semantic(dynamic, ("used",)) != module_semantic(
        dynamic.replace(b"return 1", b"return 2"), ("used",)
    )
    class_source = b"def helper(): return 1\nclass A:\n def f(self): return helper()\n"
    assert module_semantic(class_source, ("A.f",)) != module_semantic(
        class_source.replace(b"return 1", b"return 2"), ("A.f",)
    )
