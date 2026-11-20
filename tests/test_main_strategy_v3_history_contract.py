"""V3 历史语义版本与归档的离线校验。"""

import base64
import hashlib
import json
import subprocess
import sys
import zlib
from copy import deepcopy
from pathlib import Path

import pytest

from fund_research import main_strategy_policy_v3 as plans
from fund_research import main_strategy_v3_history_contract as contract


def test_archived_contract_survives_unrelated_source_in_new_process(tmp_path):
    source = plans._source()
    frozen = contract.freeze_contract(source)
    assert contract.verify_contract(frozen, source, {})["status"] == "supported"
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(frozen), encoding="utf-8")
    script = """
import json, sys
from pathlib import Path
from fund_research import main_strategy_v3_history_contract as contract
old = Path.read_text
def changed(path, *args, **kwargs):
    text = old(path, *args, **kwargs)
    if path.name == sys.argv[2]:
        text += "\\ndef unrelated_new_helper():\\n    return 42\\n"
    return text
Path.read_text = changed
record = json.loads(old(Path(sys.argv[1]), encoding="utf-8"))
assert contract.verify_contract(record, record["policy_source_identity"], {})["status"] == "supported"
"""
    for module in ("main_strategy_policy_v3.py", "main_strategy_v3_history.py"):
        completed = subprocess.run(
            [sys.executable, "-c", script, str(path), module],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert completed.returncode == 0, completed.stderr


def test_archived_contract_rejects_unknown_version_and_changed_critical_semantics(monkeypatch):
    source = plans._source()
    frozen = contract.freeze_contract(source)
    changed = dict(frozen, schema="unreviewed")
    with pytest.raises(ValueError, match="version unavailable"):
        contract.verify_contract(changed, source, {})
    old = Path.read_text

    def modified(path, *args, **kwargs):
        text = old(path, *args, **kwargs)
        return (
            text.replace(
                'raise ValueError("main strategy v3 model changed")', 'raise ValueError("changed")'
            )
            if path.name == "main_strategy_policy_v3.py"
            else text
        )

    monkeypatch.setattr(Path, "read_text", modified)
    with pytest.raises(ValueError, match="semantic version unavailable"):
        contract.verify_contract(frozen, source, {})


def test_contract_binds_all_recorded_writer_module_hashes(monkeypatch):
    from fund_research import main_strategy_atomic_executor as executor
    from fund_research import main_strategy_atomic_guard as guard
    from fund_research import main_strategy_rolling_action as rolling

    source = plans._source()
    monkeypatch.setattr(plans, "_source", lambda: source)
    monkeypatch.setattr(
        plans, "_ready_source", lambda path, *_: hashlib.sha256(path.read_bytes()).hexdigest()
    )
    monkeypatch.setattr(executor, "MAIN_STRATEGY_EXECUTOR_READY", True)
    monkeypatch.setattr(guard, "MAIN_STRATEGY_GUARD_READY", True)
    monkeypatch.setattr(rolling, "MAIN_STRATEGY_ROLLING_READY", True)
    frozen = plans.implementation_identity()
    assert (
        contract.verify_contract(frozen["history_contract"], source, frozen["modules"])["status"]
        == "supported"
    )
    damaged = dict(frozen["modules"], main_strategy_rolling_action="0" * 64)
    with pytest.raises(ValueError, match="writer source differs"):
        contract.verify_contract(frozen["history_contract"], source, damaged)


def test_rehashed_archive_cannot_replace_frozen_plan_source():
    source = plans._source()
    frozen = deepcopy(contract.freeze_contract(source))
    record = frozen["sources"]["main_strategy_policy_v3"]
    raw = zlib.decompress(base64.b64decode(record["zlib_base64"])) + b"\n# altered archive\n"
    record["sha256"] = hashlib.sha256(raw).hexdigest()
    record["semantic_sha256"] = contract._semantic(
        raw.decode(), contract._SEEDS["main_strategy_policy_v3"]
    )
    record["zlib_base64"] = base64.b64encode(zlib.compress(raw)).decode()
    body = {key: frozen[key] for key in ("schema", "policy_source_identity", "runtime", "sources")}
    frozen["contract_sha256"] = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()
    with pytest.raises(ValueError, match="plan source identity differs"):
        contract.verify_contract(frozen, source, {})


def test_loaded_critical_function_replacement_is_rejected(monkeypatch):
    from fund_research import main_strategy_rolling_action as rolling

    source = plans._source()
    frozen = contract.freeze_contract(source)
    monkeypatch.setattr(rolling, "_records", lambda *_: ({}, {}, {}))
    with pytest.raises(ValueError, match="loaded function"):
        contract.verify_contract(frozen, source, {})


def test_semantics_follow_module_level_function_aliases():
    original = "def helper():\n    return 1\nalias = helper\ndef verify():\n    return alias()\n"
    unrelated = original + "def other():\n    return 9\n"
    changed = original.replace("return 1", "return 2")
    assert contract._semantic(original, ("verify",)) == contract._semantic(unrelated, ("verify",))
    assert contract._semantic(original, ("verify",)) != contract._semantic(changed, ("verify",))
