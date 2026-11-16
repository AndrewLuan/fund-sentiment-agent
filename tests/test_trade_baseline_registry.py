"""在临时账本验证可信基线登记与失败边界。"""

import json

import pytest
import test_live
from test_trade_candidate_live import setup_run
from test_trade_candidate_selection import POLICY

from fund_research import trade_baseline_registry as module
from fund_research import trade_model_publish, trade_research

rig = test_live.rig


def setup_model(rig, monkeypatch):
    from datetime import timedelta

    live, clock, _ = rig
    run, _, _ = setup_run(live, clock, monkeypatch)
    model = trade_model_publish.publish_live_candidate(live, run["run_id"], POLICY)
    clock[0] += timedelta(microseconds=1)
    return live, model


def test_register_and_retry(rig, monkeypatch):
    live, model = setup_model(rig, monkeypatch)
    first = module.register_live_baseline(live, POLICY)
    second = module.register_live_baseline(live, POLICY)
    assert first["created"] and not second["created"]
    assert first["event_id"] == second["event_id"]
    assert first["identity"]["model_id"] == model["model_id"]
    assert len(live.ledger._read("trade_baseline_registry")) == 1


def test_rehashed_probability_tamper_and_partial_log_rejected(rig, monkeypatch):
    live, _ = setup_model(rig, monkeypatch)
    module.register_live_baseline(live, POLICY)
    path = live.ledger.root / "trade_baseline_registry.jsonl"
    item = json.loads(path.read_text())
    item["identity"]["probability"] = 0.999
    item["baseline_id"] = trade_research._digest(item["identity"])
    item["event_sha256"] = trade_research._digest(
        {k: v for k, v in item.items() if k != "event_sha256"}
    )
    path.write_text(json.dumps(item) + "\n")
    with pytest.raises(ValueError, match="probability"):
        module.register_live_baseline(live, POLICY)
    path.write_text('{"partial":')
    with pytest.raises(ValueError):
        module.register_live_baseline(live, POLICY)
    assert path.read_text() == '{"partial":'


def test_model_changed_between_checks_rejected(rig, monkeypatch):
    live, model = setup_model(rig, monkeypatch)
    original = module.trade_paired_baseline.derive_live_baseline
    calls = [0]

    def mutate(*args):
        result = original(*args)
        calls[0] += 1
        if calls[0] == 1:
            (live.root / "trade-models" / (model["model_sha256"] + ".bin")).write_bytes(b"changed")
        return result

    monkeypatch.setattr(module.trade_paired_baseline, "derive_live_baseline", mutate)
    with pytest.raises(ValueError, match="sha256"):
        module.register_live_baseline(live, POLICY)
    assert live.ledger._read("trade_baseline_registry") == []


def test_future_record_and_source_drift_rejected(rig, monkeypatch):
    live, _ = setup_model(rig, monkeypatch)
    module.register_live_baseline(live, POLICY)
    path = live.ledger.root / "trade_baseline_registry.jsonl"
    item = json.loads(path.read_text())
    item["recorded_at"] = "2099-01-01T00:00:00+00:00"
    item["event_sha256"] = trade_research._digest(
        {k: v for k, v in item.items() if k != "event_sha256"}
    )
    path.write_text(json.dumps(item) + "\n")
    with pytest.raises(ValueError, match="registry"):
        module.register_live_baseline(live, POLICY)
    monkeypatch.setattr(module, "_source_hash", lambda: "a" * 64)
    with pytest.raises(ValueError, match="source changed"):
        module.register_live_baseline(live, POLICY)


def test_old_method_history_readable_but_unverified(rig, monkeypatch):
    from fund_research.paper import _instant

    live, _ = setup_model(rig, monkeypatch)
    first = module.register_live_baseline(live, POLICY)
    path = live.ledger.root / "trade_baseline_registry.jsonl"
    before = path.read_bytes()
    monkeypatch.setattr(module.trade_paired_baseline, "_method_hash", lambda: "a" * 64)

    def forbidden(*args):
        raise AssertionError("old method cannot be recomputed")

    monkeypatch.setattr(
        module.trade_paired_baseline.trade_forward_evaluation, "_baseline", forbidden
    )
    with live.ledger.lock:
        result = module._read_validated(live.ledger, _instant(live.clock()))
    assert result[0]["event_id"] == first["event_id"]
    assert result[0]["baseline_verification"] == "baseline_method_unavailable"
    assert result[0]["registry_source_verification"] == "unverified_historical_fingerprint"
    assert path.read_bytes() == before
    with pytest.raises(ValueError):
        module.register_live_baseline(live, POLICY)


def test_model_receipt_must_precede_calculation(rig, monkeypatch):

    live, model = setup_model(rig, monkeypatch)
    live.clock = lambda: __import__("datetime").datetime.fromisoformat(
        model["durability_receipt"]["observed_at"]
    )
    with pytest.raises(ValueError, match="must precede"):
        module.register_live_baseline(live, POLICY)
    assert not live.ledger._read(module._NAME)


def test_missing_baseline_receipt_remains_unverified(rig, monkeypatch):
    live, _ = setup_model(rig, monkeypatch)
    first = module.register_live_baseline(live, POLICY)
    path = live.ledger.root / "trade_baseline_registry_receipts.jsonl"
    path.unlink()
    rows = module._read_validated(live.ledger, live.clock())
    assert rows[0]["event_id"] == first["event_id"] and rows[0]["durability_receipt"] is None
    second = module.register_live_baseline(live, POLICY)
    assert not second["created"] and second["durability_receipt"] is None and not path.exists()


def test_receipt_write_failure_and_completed_receipt_retry(rig, monkeypatch):
    live, _ = setup_model(rig, monkeypatch)
    original = live.ledger._append

    def fail(name, item):
        if name == module._RECEIPTS:
            raise OSError("receipt failed")
        return original(name, item)

    monkeypatch.setattr(live.ledger, "_append", fail)
    with pytest.raises(OSError, match="receipt failed"):
        module.register_live_baseline(live, POLICY)
    monkeypatch.setattr(live.ledger, "_append", original)
    recovered = module.register_live_baseline(live, POLICY)
    assert not recovered["created"] and recovered["durability_receipt"] is None


def test_persisted_receipt_reused_after_interruption(rig, monkeypatch):
    live, _ = setup_model(rig, monkeypatch)
    original = live.ledger._append

    def interrupt(name, item):
        result = original(name, item)
        if name == module._RECEIPTS:
            raise OSError("after receipt")
        return result

    monkeypatch.setattr(live.ledger, "_append", interrupt)
    with pytest.raises(OSError, match="after receipt"):
        module.register_live_baseline(live, POLICY)
    path = live.ledger.root / "trade_baseline_registry_receipts.jsonl"
    before = path.read_bytes()
    monkeypatch.setattr(live.ledger, "_append", original)
    result = module.register_live_baseline(live, POLICY)
    assert not result["created"] and result["durability_receipt"] is not None
    assert path.read_bytes() == before


def test_advancing_clock_accepts_ordered_calculation(rig, monkeypatch):
    from datetime import timedelta

    live, model = setup_model(rig, monkeypatch)
    now = [live.clock()]

    def ticking():
        now[0] += timedelta(microseconds=1)
        return now[0]

    live.clock = ticking
    event = module.register_live_baseline(live, POLICY)
    receipt = event["durability_receipt"]
    assert model["durability_receipt"]["observed_at"] < receipt["calculation_started_at"]
    assert (
        receipt["calculation_started_at"]
        <= event["checked_at"]
        <= event["recorded_at"]
        <= receipt["observed_at"]
    )


def test_final_recheck_clock_rollback_then_recovery_is_rejected(rig, monkeypatch):
    from datetime import timedelta

    live, _ = setup_model(rig, monkeypatch)
    tick = [live.clock()]

    def advancing():
        tick[0] += timedelta(microseconds=1)
        return tick[0]

    live.clock = advancing
    original = module.trade_paired_baseline.derive_live_baseline
    count = [0]

    def intermittent(*args):
        result = original(*args)
        count[0] += 1
        if count[0] == 4:
            result["checked_at"] = (tick[0] - timedelta(seconds=1)).isoformat()
        return result

    monkeypatch.setattr(module.trade_paired_baseline, "derive_live_baseline", intermittent)
    with pytest.raises(ValueError, match="clock moved backwards after verification"):
        module.register_live_baseline(live, POLICY)
    assert count[0] == 4
