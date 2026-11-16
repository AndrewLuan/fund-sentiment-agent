"""以临时 Ledger 和合成候选验证模型发布、孤儿恢复及重新认证。"""

from copy import deepcopy

import pytest
import test_live
from test_trade_candidate_live import setup_run
from test_trade_candidate_selection import POLICY

from fund_research import trade_model_publish as module

rig = test_live.rig


def test_publish_idempotent_and_source_revalidation(rig, monkeypatch):
    live, clock, _ = rig
    run, payload, _ = setup_run(live, clock, monkeypatch)
    first = module.publish_live_candidate(live, run["run_id"], POLICY)
    assert first["status"] == "committed" and first["created"]
    assert first["identity"]["model_sha256"] == first["model_sha256"]
    assert (live.root / "trade-models" / (first["model_sha256"] + ".bin")).is_file()
    assert not module.publish_live_candidate(live, run["run_id"], POLICY)["created"]
    assert len(live.ledger._read("trade_model_registry")) == 1
    before = deepcopy(payload)
    original = module.trade_candidate_fit_live.fit_live_candidate

    def mutate(*args, **kwargs):
        fitted = original(*args, **kwargs)
        before["cases"][0]["label"] = "zero"
        monkeypatch.setattr(
            module.trade_candidate_live, "build_live_trade_cases", lambda *args: before
        )
        return fitted

    monkeypatch.setattr(module.trade_candidate_fit_live, "fit_live_candidate", mutate)
    with pytest.raises(ValueError):
        module.publish_live_candidate(live, run["run_id"], POLICY)
    assert len(live.ledger._read("trade_model_registry")) == 1


def test_orphan_after_append_failure_recovers(rig, monkeypatch):
    live, clock, _ = rig
    run, _, _ = setup_run(live, clock, monkeypatch)
    original = live.ledger._append

    def fail(name, item):
        if name == "trade_model_registry":
            monkeypatch.setattr(live.ledger, "_append", original)
            raise OSError("synthetic append failure")
        return original(name, item)

    monkeypatch.setattr(live.ledger, "_append", fail)
    with pytest.raises(OSError, match="append failure"):
        module.publish_live_candidate(live, run["run_id"], POLICY)
    assert len(list((live.root / "trade-models").glob("*.bin"))) == 1
    assert live.ledger._read("trade_model_registry") == []
    result = module.publish_live_candidate(live, run["run_id"], POLICY)
    assert result["created"] and len(live.ledger._read("trade_model_registry")) == 1


def test_interruption_after_registry_append_is_idempotent(rig, monkeypatch):
    live, clock, _ = rig
    run, _, _ = setup_run(live, clock, monkeypatch)
    original = live.ledger._append

    def fail_after(name, item):
        result = original(name, item)
        if name == "trade_model_registry":
            monkeypatch.setattr(live.ledger, "_append", original)
            raise OSError("after registry fsync")
        return result

    monkeypatch.setattr(live.ledger, "_append", fail_after)
    with pytest.raises(OSError, match="after registry"):
        module.publish_live_candidate(live, run["run_id"], POLICY)
    again = module.publish_live_candidate(live, run["run_id"], POLICY)
    assert not again["created"] and len(live.ledger._read("trade_model_registry")) == 1


def test_case_change_during_serialization_never_commits(rig, monkeypatch):
    live, clock, _ = rig
    run, payload, _ = setup_run(live, clock, monkeypatch)
    dump = module.joblib.dump

    def change(model, stream, **kwargs):
        value = dump(model, stream, **kwargs)
        payload["cases"][0]["label"] = "zero"
        return value

    monkeypatch.setattr(module.joblib, "dump", change)
    with pytest.raises(ValueError, match="changed"):
        module.publish_live_candidate(live, run["run_id"], POLICY)
    assert live.ledger._read("trade_model_registry") == []
    assert not (live.root / "trade-models").exists()


@pytest.mark.parametrize(
    "damage", ["candidate", "future_record", "model_sha", "cutoff", "duplicate_event"]
)
def test_reused_registry_rejects_metadata_tampering(rig, monkeypatch, damage):
    import json

    from fund_research import trade_research

    live, clock, _ = rig
    run, _, _ = setup_run(live, clock, monkeypatch)
    module.publish_live_candidate(live, run["run_id"], POLICY)
    path = live.ledger.root / "trade_model_registry.jsonl"
    item = json.loads(path.read_text().strip())
    if damage == "candidate":
        item["manifest"]["candidate"] = "fabricated"
        item["manifest_sha256"] = trade_research._digest(item["manifest"])
    elif damage == "future_record":
        item["recorded_at"] = "2099-01-01T00:00:00+00:00"
    elif damage == "model_sha":
        item["model_sha256"] = "not-a-sha"
    elif damage == "cutoff":
        item["manifest"]["cutoff"] = "2000-01-01T00:00:00+00:00"
        item["manifest_sha256"] = trade_research._digest(item["manifest"])
    else:
        item["event_id"] = "not-a-uuid"
    path.write_text(json.dumps(item) + "\n")
    with pytest.raises(ValueError):
        module.publish_live_candidate(live, run["run_id"], POLICY)


def test_environment_change_during_serialization_rejected(rig, monkeypatch):
    live, clock, _ = rig
    run, _, _ = setup_run(live, clock, monkeypatch)
    original_env, dump = module._environment, module.joblib.dump
    changed = [False]

    def environment():
        result = original_env()
        if changed[0]:
            result["pandas"] = "changed"
        return result

    def serialize(*args, **kwargs):
        result = dump(*args, **kwargs)
        changed[0] = True
        return result

    monkeypatch.setattr(module, "_environment", environment)
    monkeypatch.setattr(module.joblib, "dump", serialize)
    with pytest.raises(ValueError, match="source changed"):
        module.publish_live_candidate(live, run["run_id"], POLICY)
    assert live.ledger._read("trade_model_registry") == []
    assert not (live.root / "trade-models").exists()


def test_registry_persisted_without_receipt_never_backfilled(rig, monkeypatch):
    live, clock, _ = rig
    run, _, _ = setup_run(live, clock, monkeypatch)
    original = live.ledger._append

    def stop(name, item):
        if name == module._RECEIPTS:
            raise OSError("receipt unavailable")
        return original(name, item)

    monkeypatch.setattr(live.ledger, "_append", stop)
    with pytest.raises(OSError, match="receipt unavailable"):
        module.publish_live_candidate(live, run["run_id"], POLICY)
    monkeypatch.setattr(live.ledger, "_append", original)
    result = module.publish_live_candidate(live, run["run_id"], POLICY)
    assert not result["created"] and result["durability_receipt"] is None
    assert not (live.ledger.root / "trade_model_registry_receipts.jsonl").exists()


def test_receipt_persisted_then_interrupted_is_reused(rig, monkeypatch):
    live, clock, _ = rig
    run, _, _ = setup_run(live, clock, monkeypatch)
    original = live.ledger._append

    def stop(name, item):
        result = original(name, item)
        if name == module._RECEIPTS:
            raise OSError("after receipt")
        return result

    monkeypatch.setattr(live.ledger, "_append", stop)
    with pytest.raises(OSError, match="after receipt"):
        module.publish_live_candidate(live, run["run_id"], POLICY)
    path = live.ledger.root / "trade_model_registry_receipts.jsonl"
    before = path.read_bytes()
    monkeypatch.setattr(live.ledger, "_append", original)
    result = module.publish_live_candidate(live, run["run_id"], POLICY)
    assert not result["created"] and result["durability_receipt"] is not None
    assert path.read_bytes() == before


def test_directory_sync_failure_preserves_no_authenticated_model(rig, monkeypatch):
    live, clock, _ = rig
    run, _, _ = setup_run(live, clock, monkeypatch)

    def fail(_):
        raise OSError("directory sync failure")

    monkeypatch.setattr(module.paired_portfolio_protocol, "_sync_ledger_directory", fail)
    with pytest.raises(OSError, match="directory sync failure"):
        module.publish_live_candidate(live, run["run_id"], POLICY)
    assert live.ledger._read("trade_model_registry") == []
    assert live.ledger._read(module._RECEIPTS) == []
