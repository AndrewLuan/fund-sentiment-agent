"""离线检验缺证源码归档原型的语义边界及未知状态。"""

import copy
import hashlib
import shutil
from pathlib import Path

import pytest
import test_live

from fund_research import sentiment_missing_source_contract as source


@pytest.fixture
def roots(tmp_path):
    code = tmp_path / "source"
    archive = tmp_path / "archive"
    code.mkdir()
    archive.mkdir()
    actual = Path(source.__file__).parent
    for name in set(source._EXACT) | {source._LIVE}:
        shutil.copyfile(actual / name, code / name)
    return code, archive


def test_archive_and_verify_static_source_keeps_runtime_unknown(roots):
    code, archive = roots
    saved = source.archive_sources(code, archive)
    assert saved["static_source_scope"] == "matched" and saved["status"] == "unknown", saved
    assert saved["execution_authorized"] is False
    loaded = source.verify_sources(archive, saved["manifest"])
    assert loaded["static_source_scope"] == "matched" and loaded["status"] == "unknown"
    assert loaded["global_binding_authentication"] == "unknown"
    assert loaded["historical_event_authentication"] == "unknown"
    assert loaded["runtime_dependency_authentication"] == "unknown"


def test_unrelated_live_method_change_preserves_static_projection(roots):
    code, archive = roots
    first = source.archive_sources(code, archive)
    path = code / source._LIVE
    path.write_bytes(
        path.read_bytes() + b"\n    def _prototype_unrelated(self):\n        return 42\n"
    )
    second = source.archive_sources(code, archive)
    assert first["static_source_scope"] == second["static_source_scope"] == "matched"
    assert first["manifest"]["files"][source._LIVE] != second["manifest"]["files"][source._LIVE]
    assert source.verify_sources(archive, first["manifest"])["static_source_scope"] == "matched"
    assert source.verify_sources(archive, second["manifest"])["static_source_scope"] == "matched"


@pytest.mark.parametrize("damage", ["critical_method", "global_binding", "exact_dependency"])
def test_changed_reviewed_semantics_are_unknown(roots, damage):
    code, archive = roots
    path = code / ("paper.py" if damage == "exact_dependency" else source._LIVE)
    raw = path.read_bytes()
    if damage == "critical_method":
        old = b"    def _run_shadow("
        assert old in raw
        raw = raw.replace(old, b"    def _unreviewed_shadow(", 1)
    elif damage == "global_binding":
        raw += b"\nUnreviewedGlobalBinding = object()\n"
    else:
        raw += b"\n# changed dependency\n"
    path.write_bytes(raw)
    result = source.archive_sources(code, archive)
    assert result["status"] == "unknown" and result["static_source_scope"] == "unknown"
    assert result["execution_authorized"] is False and "manifest" not in result


def test_forged_manifest_and_changed_artifact_are_unknown(roots):
    code, archive = roots
    saved = source.archive_sources(code, archive)
    manifest = saved["manifest"]
    fake = copy.deepcopy(manifest)
    malicious = b"def fraudulent_evidence():\n    return True\n"
    digest = hashlib.sha256(malicious).hexdigest()
    (archive / f"{digest}.bin").write_bytes(malicious)
    fake["files"]["paper.py"] = digest
    assert source.verify_sources(archive, fake)["static_source_scope"] == "unknown"
    real = archive / f"{manifest['files']['paper.py']}.bin"
    real.write_bytes(b"corrupted")
    assert source.verify_sources(archive, manifest)["static_source_scope"] == "unknown"


def test_changed_semantic_verifier_binding_is_unknown(roots, monkeypatch):
    code, archive = roots
    monkeypatch.setattr(source.history, "_semantic_digest", lambda _node: source._LIVE_PROJECTION)
    result = source.archive_sources(code, archive)
    assert result["static_source_scope"] == "unknown" and result["status"] == "unknown"
    assert "manifest" not in result


def test_forged_allowlist_is_unknown(roots, monkeypatch):
    code, archive = roots
    changed = (code / "paper.py").read_bytes() + b"\n# unreviewed\n"
    (code / "paper.py").write_bytes(changed)
    monkeypatch.setitem(source._EXACT, "paper.py", hashlib.sha256(changed).hexdigest())
    result = source.archive_sources(code, archive)
    assert result["status"] == "unknown" and result["static_source_scope"] == "unknown"
    assert "contract changed" in result["detail"]


def test_source_changes_while_archiving_cannot_produce_manifest(roots, monkeypatch):
    code, archive = roots
    original = source.artifacts.put_bytes
    path = code / source._LIVE
    unchanged = path.read_bytes()
    calls = 0

    def changed(root, payload):
        nonlocal calls
        result = original(root, payload)
        calls += 1
        if calls == 1:
            path.write_bytes(
                unchanged + b"\n    def _unrelated_during_write(self):\n        pass\n"
            )
        return result

    monkeypatch.setattr(source.artifacts, "put_bytes", changed)
    result = source.archive_sources(code, archive)
    assert result["status"] == "unknown" and result["static_source_scope"] == "unknown"
    assert "manifest" not in result


def test_partial_artifact_write_never_exposes_manifest(roots, monkeypatch):
    code, archive = roots
    original = source.artifacts.put_bytes
    calls = 0

    def fail(root, payload):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise OSError("synthetic artifact interruption")
        return original(root, payload)

    monkeypatch.setattr(source.artifacts, "put_bytes", fail)
    first = source.archive_sources(code, archive)
    assert first["status"] == "unknown" and "manifest" not in first
    monkeypatch.setattr(source.artifacts, "put_bytes", original)
    retry = source.archive_sources(code, archive)
    assert retry["static_source_scope"] == "matched" and retry["status"] == "unknown"


def test_source_file_symlink_cannot_enter_archive(roots, tmp_path):
    code, archive = roots
    original = code / "paper.py"
    backup = tmp_path / "paper-copy.py"
    backup.write_bytes(original.read_bytes())
    original.unlink()
    original.symlink_to(backup)
    result = source.archive_sources(code, archive)
    assert result["status"] == "unknown" and result["static_source_scope"] == "unknown"


def test_unreviewed_live_special_method_is_not_an_unrelated_change(roots):
    code, archive = roots
    path = code / source._LIVE
    path.write_bytes(
        path.read_bytes()
        + b"\n    def __getattribute__(self, key):\n        return object.__getattribute__(self, key)\n"
    )
    result = source.archive_sources(code, archive)
    assert result["status"] == "unknown" and result["static_source_scope"] == "unknown"


def test_loaded_account_and_global_bindings_are_checked(tmp_path, monkeypatch):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    checked = source.verify_loaded_bindings(live)
    assert checked["runtime_binding_scope"] == "matched_for_listed_functions_and_globals", checked
    assert checked["status"] == "unknown" and checked["execution_authorized"] is False
    monkeypatch.setattr(live, "_orders", lambda *_args, **_kwargs: None)
    assert source.verify_loaded_bindings(live)["runtime_binding_scope"] == "unknown"


def test_forecast_global_replacement_is_unknown(tmp_path, monkeypatch):
    from fund_research import sentiment_missing_apply as apply

    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    monkeypatch.setattr(apply, "Forecast", object)
    checked = source.verify_loaded_bindings(live)
    assert checked["runtime_binding_scope"] == "unknown" and checked["status"] == "unknown"


def test_paper_order_method_and_decimal_context_replacement_are_unknown(tmp_path, monkeypatch):
    from fund_research import paper

    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    with monkeypatch.context() as local:
        local.setattr(live.paper, "_submit_order_tx", lambda *_args, **_kwargs: {})
        assert source.verify_loaded_bindings(live)["runtime_binding_scope"] == "unknown"
    changed = paper.ALLOCATION_CONTEXT.copy()
    changed.prec += 1
    monkeypatch.setattr(paper, "ALLOCATION_CONTEXT", changed)
    assert source.verify_loaded_bindings(live)["runtime_binding_scope"] == "unknown"
