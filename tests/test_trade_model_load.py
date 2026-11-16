"""用隔离合成账本验证模型加载前的认证边界。"""

import pytest
import test_live
from test_trade_candidate_live import setup_run
from test_trade_candidate_selection import POLICY

from fund_research import trade_model_load as loader
from fund_research import trade_model_publish as publisher

rig = test_live.rig


def test_load_registered_model(rig, monkeypatch):
    live, clock, _ = rig
    run, _, _ = setup_run(live, clock, monkeypatch)
    event = publisher.publish_live_candidate(live, run["run_id"], POLICY)
    result = loader.load_live_candidate(live, POLICY)
    assert result["registry"]["event_id"] == event["event_id"]
    assert result["status"] == "provisional"
    assert list(result["model"].classes_) == [0, 1]


def test_replaced_registry_model_hash_rejected_before_load(rig, monkeypatch):
    import json

    live, clock, _ = rig
    run, _, _ = setup_run(live, clock, monkeypatch)
    publisher.publish_live_candidate(live, run["run_id"], POLICY)
    alternate = loader.trusted_model_bytes.put_bytes(live.root / "trade-models", b"other bytes")
    path = live.ledger.root / "trade_model_registry.jsonl"
    item = json.loads(path.read_text())
    item["model_sha256"] = alternate
    path.write_text(json.dumps(item) + "\n")

    def forbidden(*args, **kwargs):
        pytest.fail("unverified bytes reached joblib.load")

    monkeypatch.setattr(loader.joblib, "load", forbidden)
    with pytest.raises(ValueError, match="registry"):
        loader.load_live_candidate(live, POLICY)


@pytest.mark.parametrize("damage", ["source", "stale", "file", "symlink", "environment"])
def test_reject_before_deserialization(rig, monkeypatch, damage, tmp_path):
    live, clock, _ = rig
    run, payload, _ = setup_run(live, clock, monkeypatch)
    event = publisher.publish_live_candidate(live, run["run_id"], POLICY)
    artifact = live.root / "trade-models" / (event["model_sha256"] + ".bin")
    if damage == "source":
        payload["cases"][0]["label"] = "zero"
    elif damage == "stale":
        monkeypatch.setattr(
            loader.trade_candidate_live,
            "_freeze",
            lambda *a: (_ for _ in ()).throw(ValueError("stale")),
        )
    elif damage == "file":
        artifact.write_bytes(b"tampered")
    elif damage == "symlink":
        target = tmp_path / "target"
        target.write_bytes(artifact.read_bytes())
        artifact.unlink()
        artifact.symlink_to(target)
    else:
        monkeypatch.setattr(publisher, "_environment", lambda: {})

    def forbidden(*args, **kwargs):
        pytest.fail("unverified bytes reached joblib.load")

    monkeypatch.setattr(loader.joblib, "load", forbidden)
    with pytest.raises((ValueError, OSError)):
        loader.load_live_candidate(live, POLICY)


def test_missing_model_receipt_rejects_before_deserialization(rig, monkeypatch):
    live, clock, _ = rig
    run, _, _ = setup_run(live, clock, monkeypatch)
    event = publisher.publish_live_candidate(live, run["run_id"], POLICY)
    (live.ledger.root / "trade_model_registry_receipts.jsonl").unlink()
    monkeypatch.setattr(loader.joblib, "load", lambda *a: pytest.fail("unverified model loaded"))
    with pytest.raises(ValueError, match="timing unverified"):
        loader.load_live_candidate(live, POLICY)
    again = publisher.publish_live_candidate(live, run["run_id"], POLICY)
    assert not again["created"] and again["event_id"] == event["event_id"]
    assert again["durability_receipt"] is None


@pytest.mark.parametrize("damage", ["case", "duplicate"])
def test_dependencies_change_before_deserialization_rejected(rig, monkeypatch, damage):
    live, clock, _ = rig
    run, payload, _ = setup_run(live, clock, monkeypatch)
    publisher.publish_live_candidate(live, run["run_id"], POLICY)
    original = loader.trusted_model_bytes.read_bytes

    def change(*args):
        data = original(*args)
        if damage == "case":
            payload["cases"][0]["label"] = "zero"
        else:
            item = live.ledger._read("trade_model_registry")[-1]
            live.ledger._append("trade_model_registry", item)
        return data

    monkeypatch.setattr(loader.trusted_model_bytes, "read_bytes", change)
    monkeypatch.setattr(loader.joblib, "load", lambda *a: pytest.fail("unverified bytes loaded"))
    with pytest.raises(ValueError):
        loader.load_live_candidate(live, POLICY)


def test_dependencies_changed_during_deserialization_reject_delivery(rig, monkeypatch):
    live, clock, _ = rig
    run, payload, _ = setup_run(live, clock, monkeypatch)
    publisher.publish_live_candidate(live, run["run_id"], POLICY)
    original = loader.joblib.load

    def change(*args):
        model = original(*args)
        payload["cases"][0]["label"] = "zero"
        return model

    monkeypatch.setattr(loader.joblib, "load", change)
    with pytest.raises(ValueError):
        loader.load_live_candidate(live, POLICY)
