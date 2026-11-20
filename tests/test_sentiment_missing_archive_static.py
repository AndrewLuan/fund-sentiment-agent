# 功能概述：验证缺证 v4 源码归档的独立静态核验边界。
# 主要职责：覆盖旧运行绑定不可用、清单或材料损坏、投影变化以及摘要绑定变化。
# 代码库关系：复用现有源码归档 fixture 和内容寻址材料存储。
# 输入输出与副作用：仅操作 pytest 临时目录，不访问账户或金融服务。

from copy import deepcopy
from types import CodeType, FunctionType

import pytest

from fund_research import sentiment_missing_archive_static as static
from fund_research import sentiment_missing_source_contract as original
from fund_research import trusted_model_bytes as artifacts

pytest_plugins = ("test_sentiment_missing_source_contract",)


def test_static_archive_remains_checkable_without_old_runtime(roots, monkeypatch):
    source, archive = roots
    saved = original.archive_sources(source, archive)
    assert saved["static_source_scope"] == "matched"
    monkeypatch.setattr(
        original.history,
        "_compatible_runtime",
        lambda *args: (_ for _ in ()).throw(ValueError("old runtime unavailable")),
    )
    result = static.verify_v4_archive(archive, saved["manifest"])
    assert result["static_source_scope"] == "matched"
    assert result["status"] == "unknown"
    assert result["historical_event_authentication"] == "unknown"
    assert result["execution_authorized"] is False


@pytest.mark.parametrize("damage", ["manifest", "material", "live_projection", "binding"])
def test_static_archive_rejects_changed_evidence(roots, monkeypatch, damage):
    source, archive = roots
    saved = original.archive_sources(source, archive)
    manifest = deepcopy(saved["manifest"])
    if damage == "manifest":
        del manifest["files"]["paper.py"]
    elif damage == "material":
        (archive / (manifest["files"]["paper.py"] + ".bin")).write_bytes(b"changed")
    elif damage == "live_projection":
        changed = (source / "live.py").read_bytes() + b"\nUnreviewedGlobalBinding = object()\n"
        manifest["files"]["live.py"] = artifacts.put_bytes(archive, changed)
    else:
        monkeypatch.setattr(
            original.history, "_semantic_digest", lambda _node: original._LIVE_PROJECTION
        )
    assert static.verify_v4_archive(archive, manifest)["static_source_scope"] == "unknown"


def test_static_verifier_rejects_matching_replacement_source_and_function(
    roots, tmp_path, monkeypatch
):
    source, archive = roots
    manifest = original.archive_sources(source, archive)["manifest"]
    replacement = tmp_path / "replacement.py"
    text = "def _semantic_digest(node):\n    return 'synthetic replacement'\n"
    replacement.write_text(text)
    module_code = compile(text, str(replacement), "exec")
    code = next(item for item in module_code.co_consts if isinstance(item, CodeType))
    function = FunctionType(code, vars(original.history))
    monkeypatch.setattr(original.history, "__file__", str(replacement))
    monkeypatch.setattr(original.history, "_semantic_digest", function)
    monkeypatch.setattr(original, "_SEMANTIC", function)
    result = static.verify_v4_archive(archive, manifest)
    assert result["static_source_scope"] == "unknown"
    assert "identity changed" in result["detail"]


def test_static_verifier_rejects_replaced_self_check_and_contract(roots, monkeypatch):
    source, archive = roots
    manifest = deepcopy(original.archive_sources(source, archive)["manifest"])
    changed = (source / "paper.py").read_bytes() + b"\n# modified\n"
    digest = artifacts.put_bytes(archive, changed)
    manifest["files"]["paper.py"] = digest
    monkeypatch.setitem(original._EXACT, "paper.py", digest)
    monkeypatch.setattr(original, "_self_check", lambda: None)
    result = static.verify_v4_archive(archive, manifest)
    assert result["static_source_scope"] == "unknown"
