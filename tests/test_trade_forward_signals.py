"""以隔离合成账本验证前向信号冻结和截止恢复。"""

from datetime import datetime, timedelta
from pathlib import Path

import pytest
import test_live
from test_trade_candidate_selection import POLICY
from test_trade_future_features import fixture_forecast

from fund_research import trade_forward_signals as signals

rig = test_live.rig
_REAL_HISTORICAL_CHECK = signals._historical_training_sources


@pytest.fixture(autouse=True)
def synthetic_historical_sources(monkeypatch):
    """纯合成训练案例缺少真实原件；其余测试仅隔离信号机制。"""
    monkeypatch.setattr(signals, "_historical_training_sources", lambda *args: True)


def patch_clock(monkeypatch, clock):
    class FakeDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock[0].astimezone(tz)

    monkeypatch.setattr(signals, "datetime", FakeDateTime)


def test_synthetic_idempotent_after_deadline(rig, monkeypatch, tmp_path):
    live, clock, _ = rig
    _, forecast = fixture_forecast(live, clock, monkeypatch, tmp_path)
    patch_clock(monkeypatch, clock)
    before = Path(live.paper.path).read_bytes()
    first = signals.freeze_live_signal(
        live, forecast.prediction_id, POLICY, mode="local_forward", expected_accounts=["frequency"]
    )
    clock[0] = forecast.deadline + timedelta(days=1)
    second = signals.freeze_live_signal(
        live, forecast.prediction_id, POLICY, mode="local_forward", expected_accounts=["frequency"]
    )
    assert first["created"] and not second["created"] and first["event_id"] == second["event_id"]
    assert first["clock_provenance"] == "local_system_crosscheck"
    assert first["identity"]["protocol"] == "development_signal_v3"
    assert first["timing_verification"] == "verified"
    assert first["baseline"]["identity"]["model_id"] == first["result"]["model_id"]
    assert second["verification"] == "frozen_history"
    assert Path(live.paper.path).read_bytes() == before


def test_existing_v1_remains_unpaired_history(rig, monkeypatch, tmp_path):
    import json

    from fund_research import trade_research

    live, clock, _ = rig
    _, forecast = fixture_forecast(live, clock, monkeypatch, tmp_path)
    patch_clock(monkeypatch, clock)
    signals.freeze_live_signal(
        live, forecast.prediction_id, POLICY, mode="local_forward", expected_accounts=["frequency"]
    )
    path = live.ledger.root / "trade_forward_signals.jsonl"
    item = json.loads(path.read_text())
    item["identity"]["protocol"] = "development_signal_v1"
    item["signal_id"] = trade_research._digest(item["identity"])
    item.pop("baseline")
    (live.ledger.root / "trade_forward_signal_receipts.jsonl").unlink()
    item["event_sha256"] = trade_research._digest(
        {k: v for k, v in item.items() if k != "event_sha256"}
    )
    path.write_text(json.dumps(item) + "\n")
    restored = signals.freeze_live_signal(
        live, forecast.prediction_id, POLICY, mode="local_forward", expected_accounts=["frequency"]
    )
    assert restored["verification"] == "frozen_history" and "baseline" not in restored
    assert restored["baseline_verification"] == "legacy_unpaired"
    assert len(live.ledger._read("trade_forward_signals")) == 1


def test_missed_deadline_and_synthetic_as_forward_rejected(rig, monkeypatch, tmp_path):
    live, clock, _ = rig
    _, forecast = fixture_forecast(live, clock, monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="system clock"):
        signals.freeze_live_signal(
            live,
            forecast.prediction_id,
            POLICY,
            mode="local_forward",
            expected_accounts=["frequency"],
        )
    clock[0] = forecast.deadline + timedelta(seconds=1)
    with pytest.raises(ValueError):
        signals.freeze_live_signal(
            live,
            forecast.prediction_id,
            POLICY,
            mode="local_forward",
            expected_accounts=["frequency"],
        )
    assert live.ledger._read("trade_forward_signals") == []


def test_change_after_inference_rejected(rig, monkeypatch, tmp_path):
    live, clock, _ = rig
    _, forecast = fixture_forecast(live, clock, monkeypatch, tmp_path)
    original = signals.trade_future_inference.predict_live_development

    def change(*args):
        result = original(*args)
        (live.ledger.root / "snapshots" / f"{forecast.data_snapshot_sha256}.csv").write_bytes(
            b"changed"
        )
        return result

    monkeypatch.setattr(signals.trade_future_inference, "predict_live_development", change)
    with pytest.raises(ValueError):
        signals.freeze_live_signal(
            live,
            forecast.prediction_id,
            POLICY,
            mode="local_forward",
            expected_accounts=["frequency"],
        )
    assert live.ledger._read("trade_forward_signals") == []


def test_tampered_model_even_with_rehashed_record_rejected(rig, monkeypatch, tmp_path):
    import json

    from fund_research import trade_research

    live, clock, _ = rig
    _, forecast = fixture_forecast(live, clock, monkeypatch, tmp_path)
    patch_clock(monkeypatch, clock)
    signals.freeze_live_signal(
        live, forecast.prediction_id, POLICY, mode="local_forward", expected_accounts=["frequency"]
    )
    path = live.ledger.root / "trade_forward_signals.jsonl"
    row = json.loads(path.read_text())
    row["result"]["model_id"] = "a" * 64
    row["result_sha256"] = trade_research._digest(row["result"])
    row["event_sha256"] = trade_research._digest(
        {k: v for k, v in row.items() if k != "event_sha256"}
    )
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="semantics|paired baseline|receipt"):
        signals.freeze_live_signal(
            live,
            forecast.prediction_id,
            POLICY,
            mode="local_forward",
            expected_accounts=["frequency"],
        )


def test_partial_jsonl_is_preserved_and_rejected(rig, monkeypatch, tmp_path):
    live, clock, _ = rig
    _, forecast = fixture_forecast(live, clock, monkeypatch, tmp_path)
    path = live.ledger.root / "trade_forward_signals.jsonl"
    path.write_text('{"partial":')
    with pytest.raises(ValueError):
        signals.freeze_live_signal(
            live,
            forecast.prediction_id,
            POLICY,
            mode="local_forward",
            expected_accounts=["frequency"],
        )
    assert path.read_text() == '{"partial":'


def test_synthetic_mode_cannot_write(rig, monkeypatch, tmp_path):
    live, clock, _ = rig
    _, forecast = fixture_forecast(live, clock, monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="local_forward"):
        signals.freeze_live_signal(
            live, forecast.prediction_id, POLICY, mode="synthetic", expected_accounts=["frequency"]
        )
    assert not (live.ledger.root / "trade_synthetic_signals.jsonl").exists()


@pytest.mark.parametrize("damage", ["evidence", "policy", "method", "source"])
def test_rehashed_semantic_mismatch_is_rejected(rig, monkeypatch, tmp_path, damage):
    import json

    from fund_research import trade_research

    live, clock, _ = rig
    _, forecast = fixture_forecast(live, clock, monkeypatch, tmp_path)
    patch_clock(monkeypatch, clock)
    signals.freeze_live_signal(
        live, forecast.prediction_id, POLICY, mode="local_forward", expected_accounts=["frequency"]
    )
    path = live.ledger.root / "trade_forward_signals.jsonl"
    row = json.loads(path.read_text())
    if damage == "evidence":
        row["result"]["evidence_ids"] = ["unrelated"]
    elif damage == "policy":
        row["identity"]["policy_sha256"] = "a" * 64
        row["signal_id"] = trade_research._digest(row["identity"])
    elif damage == "method":
        row["result"]["method_sha256"] = "a" * 64
    else:
        row["signal_source_sha256"] = "invalid"
    row["result_sha256"] = trade_research._digest(row["result"])
    row["event_sha256"] = trade_research._digest(
        {k: v for k, v in row.items() if k != "event_sha256"}
    )
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="semantics|receipt"):
        signals.freeze_live_signal(
            live,
            forecast.prediction_id,
            POLICY,
            mode="local_forward",
            expected_accounts=["frequency"],
        )


def test_model_change_keeps_original_frozen_history(rig, monkeypatch, tmp_path):
    live, clock, _ = rig
    _, forecast = fixture_forecast(live, clock, monkeypatch, tmp_path)
    patch_clock(monkeypatch, clock)
    first = signals.freeze_live_signal(
        live, forecast.prediction_id, POLICY, mode="local_forward", expected_accounts=["frequency"]
    )

    def changed(*args):
        raise AssertionError("current model selection must not rewrite history")

    monkeypatch.setattr(signals.trade_future_inference, "_freeze", changed)
    second = signals.freeze_live_signal(
        live, forecast.prediction_id, POLICY, mode="local_forward", expected_accounts=["frequency"]
    )
    assert second["verification"] == "frozen_history" and second["event_id"] == first["event_id"]


def test_inference_unlocked_and_account_change_prevents_commit(rig, monkeypatch, tmp_path):
    import threading
    from copy import deepcopy

    live, clock, _ = rig
    _, forecast = fixture_forecast(live, clock, monkeypatch, tmp_path)
    patch_clock(monkeypatch, clock)
    entered, release = threading.Event(), threading.Event()
    original_predict = signals.trade_future_inference.predict_live_development
    original_runs = signals.trade_research._read_runs
    changed = [False]

    def runs(*args):
        result = original_runs(*args)
        if changed[0]:
            result = deepcopy(result)
            result[-1]["identity"]["protocol"]["account_ids"] = ["sentiment"]
        return result

    def block(*args):
        entered.set()
        assert release.wait(5)
        return original_predict(*args)

    monkeypatch.setattr(signals.trade_research, "_read_runs", runs)
    monkeypatch.setattr(signals.trade_future_inference, "predict_live_development", block)
    errors = []

    def worker():
        try:
            signals.freeze_live_signal(
                live,
                forecast.prediction_id,
                POLICY,
                mode="local_forward",
                expected_accounts=["frequency"],
            )
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=worker)
    thread.start()
    try:
        assert entered.wait(5)
        with live.lock:
            changed[0] = True
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive() and errors
    assert live.ledger._read("trade_forward_signals") == []


def test_historical_account_scope_must_match(rig, monkeypatch, tmp_path):
    live, clock, _ = rig
    _, forecast = fixture_forecast(live, clock, monkeypatch, tmp_path)
    patch_clock(monkeypatch, clock)
    signals.freeze_live_signal(
        live, forecast.prediction_id, POLICY, mode="local_forward", expected_accounts=["frequency"]
    )
    with pytest.raises(ValueError, match="account scope"):
        signals.freeze_live_signal(
            live,
            forecast.prediction_id,
            POLICY,
            mode="local_forward",
            expected_accounts=["sentiment"],
        )


def test_model_registry_change_during_inference_prevents_commit(rig, monkeypatch, tmp_path):
    import threading
    import uuid

    live, clock, _ = rig
    _, forecast = fixture_forecast(live, clock, monkeypatch, tmp_path)
    patch_clock(monkeypatch, clock)
    entered, release = threading.Event(), threading.Event()
    original = signals.trade_future_inference.predict_live_development

    def block(*args):
        entered.set()
        assert release.wait(5)
        return original(*args)

    monkeypatch.setattr(signals.trade_future_inference, "predict_live_development", block)
    errors = []

    def worker():
        try:
            signals.freeze_live_signal(
                live,
                forecast.prediction_id,
                POLICY,
                mode="local_forward",
                expected_accounts=["frequency"],
            )
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=worker)
    thread.start()
    try:
        assert entered.wait(5)
        with live.lock:
            with live.ledger.lock:
                event = dict(
                    live.ledger._read("trade_model_registry")[-1], event_id=uuid.uuid4().hex
                )
                live.ledger._append("trade_model_registry", event)
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive() and errors
    assert live.ledger._read("trade_forward_signals") == []


def test_tampered_paired_probability_rejected_even_when_rehashed(rig, monkeypatch, tmp_path):
    import json

    from fund_research import trade_research

    live, clock, _ = rig
    _, forecast = fixture_forecast(live, clock, monkeypatch, tmp_path)
    patch_clock(monkeypatch, clock)
    signals.freeze_live_signal(
        live, forecast.prediction_id, POLICY, mode="local_forward", expected_accounts=["frequency"]
    )
    path = live.ledger.root / "trade_forward_signals.jsonl"
    row = json.loads(path.read_text())
    row["baseline"]["identity"]["probability"] = 0.999
    row["baseline"]["baseline_id"] = trade_research._digest(row["baseline"]["identity"])
    row["event_sha256"] = trade_research._digest(
        {k: v for k, v in row.items() if k != "event_sha256"}
    )
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="paired baseline|receipt"):
        signals.freeze_live_signal(
            live,
            forecast.prediction_id,
            POLICY,
            mode="local_forward",
            expected_accounts=["frequency"],
        )


def test_old_baseline_method_remains_readable_without_recalculation(rig, monkeypatch, tmp_path):
    live, clock, _ = rig
    _, forecast = fixture_forecast(live, clock, monkeypatch, tmp_path)
    patch_clock(monkeypatch, clock)
    first = signals.freeze_live_signal(
        live, forecast.prediction_id, POLICY, mode="local_forward", expected_accounts=["frequency"]
    )
    path = live.ledger.root / "trade_forward_signals.jsonl"
    before = path.read_bytes()
    monkeypatch.setattr(signals.trade_paired_baseline, "_method_hash", lambda: "a" * 64)

    def forbidden(*args):
        raise AssertionError("historical baseline must not be recomputed")

    monkeypatch.setattr(
        signals.trade_paired_baseline.trade_forward_evaluation, "_baseline", forbidden
    )
    recovered = signals.freeze_live_signal(
        live, forecast.prediction_id, POLICY, mode="local_forward", expected_accounts=["frequency"]
    )
    assert recovered["event_id"] == first["event_id"]
    assert recovered["baseline_verification"] == "baseline_method_unavailable"
    assert path.read_bytes() == before


def test_v3_missing_receipt_never_retroactively_certified(rig, monkeypatch, tmp_path):
    live, clock, _ = rig
    _, forecast = fixture_forecast(live, clock, monkeypatch, tmp_path)
    patch_clock(monkeypatch, clock)
    original = live.ledger._append

    def stop(name, item):
        if name == signals._RECEIPTS:
            raise OSError("receipt failure")
        return original(name, item)

    monkeypatch.setattr(live.ledger, "_append", stop)
    with pytest.raises(OSError, match="receipt failure"):
        signals.freeze_live_signal(
            live,
            forecast.prediction_id,
            POLICY,
            mode="local_forward",
            expected_accounts=["frequency"],
        )
    monkeypatch.setattr(live.ledger, "_append", original)
    result = signals.freeze_live_signal(
        live, forecast.prediction_id, POLICY, mode="local_forward", expected_accounts=["frequency"]
    )
    assert not result["created"] and result["timing_verification"] == "unverified"
    assert not (live.ledger.root / "trade_forward_signal_receipts.jsonl").exists()


def test_v3_persistence_crossing_deadline_never_receipted(rig, monkeypatch, tmp_path):
    live, clock, _ = rig
    _, forecast = fixture_forecast(live, clock, monkeypatch, tmp_path)
    patch_clock(monkeypatch, clock)
    original = live.ledger._append

    def crossing(name, item):
        result = original(name, item)
        if name == signals._NAME:
            clock[0] = forecast.deadline
        return result

    monkeypatch.setattr(live.ledger, "_append", crossing)
    with pytest.raises(ValueError, match="outside deadline"):
        signals.freeze_live_signal(
            live,
            forecast.prediction_id,
            POLICY,
            mode="local_forward",
            expected_accounts=["frequency"],
        )
    assert not (live.ledger.root / "trade_forward_signal_receipts.jsonl").exists()
    result = signals.freeze_live_signal(
        live, forecast.prediction_id, POLICY, mode="local_forward", expected_accounts=["frequency"]
    )
    assert not result["created"] and result["timing_verification"] == "unverified"


def test_v3_legacy_v2_has_no_trusted_timing(rig, monkeypatch, tmp_path):
    import json

    from fund_research import trade_research

    live, clock, _ = rig
    _, forecast = fixture_forecast(live, clock, monkeypatch, tmp_path)
    patch_clock(monkeypatch, clock)
    signals.freeze_live_signal(
        live, forecast.prediction_id, POLICY, mode="local_forward", expected_accounts=["frequency"]
    )
    path = live.ledger.root / "trade_forward_signals.jsonl"
    row = json.loads(path.read_text())
    row["identity"]["protocol"] = "development_signal_v2"
    row["signal_id"] = trade_research._digest(row["identity"])
    row["event_sha256"] = trade_research._digest(
        {k: v for k, v in row.items() if k != "event_sha256"}
    )
    path.write_text(json.dumps(row) + "\n")
    (live.ledger.root / "trade_forward_signal_receipts.jsonl").unlink()
    restored = signals.freeze_live_signal(
        live, forecast.prediction_id, POLICY, mode="local_forward", expected_accounts=["frequency"]
    )
    assert not restored["created"] and restored["timing_verification"] == "unverified"
    assert len(live.ledger._read(signals._NAME)) == 1


def test_v3_baseline_receipt_missing_and_same_time_rejected(rig, monkeypatch, tmp_path):
    import json

    from fund_research import trade_research

    live, clock, _ = rig
    _, forecast = fixture_forecast(live, clock, monkeypatch, tmp_path)
    patch_clock(monkeypatch, clock)
    path = live.ledger.root / "trade_baseline_registry_receipts.jsonl"
    original = path.read_bytes()
    path.unlink()
    with pytest.raises(ValueError, match="receipt unavailable"):
        signals.freeze_live_signal(
            live,
            forecast.prediction_id,
            POLICY,
            mode="local_forward",
            expected_accounts=["frequency"],
        )
    receipt = json.loads(original)
    receipt["observed_at"] = clock[0].isoformat()
    receipt["receipt_sha256"] = trade_research._digest(
        {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    )
    path.write_text(json.dumps(receipt) + "\n")
    with pytest.raises(ValueError, match="precede signal"):
        signals.freeze_live_signal(
            live,
            forecast.prediction_id,
            POLICY,
            mode="local_forward",
            expected_accounts=["frequency"],
        )
    assert live.ledger._read(signals._NAME) == []


def test_v3_dependency_change_during_event_write_rejected(rig, monkeypatch, tmp_path):
    live, clock, _ = rig
    _, forecast = fixture_forecast(live, clock, monkeypatch, tmp_path)
    patch_clock(monkeypatch, clock)
    original = live.ledger._append

    def change(name, item):
        result = original(name, item)
        if name == signals._NAME:
            (live.ledger.root / "snapshots" / f"{forecast.data_snapshot_sha256}.csv").write_bytes(
                b"changed"
            )
        return result

    monkeypatch.setattr(live.ledger, "_append", change)
    with pytest.raises(ValueError):
        signals.freeze_live_signal(
            live,
            forecast.prediction_id,
            POLICY,
            mode="local_forward",
            expected_accounts=["frequency"],
        )
    assert not (live.ledger.root / "trade_forward_signal_receipts.jsonl").exists()


def test_v3_later_unrelated_evidence_preserves_frozen_dependency_prefix(rig, monkeypatch, tmp_path):
    from fund_research.models import EvidenceInput

    live, clock, _ = rig
    _, forecast = fixture_forecast(live, clock, monkeypatch, tmp_path)
    patch_clock(monkeypatch, clock)
    first = signals.freeze_live_signal(
        live, forecast.prediction_id, POLICY, mode="local_forward", expected_accounts=["frequency"]
    )
    clock[0] += timedelta(minutes=2)
    live.ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/later",
            content="later",
            query="later",
            observed_at=clock[0],
            related_funds=["000001"],
        )
    )
    restored = signals.freeze_live_signal(
        live, forecast.prediction_id, POLICY, mode="local_forward", expected_accounts=["frequency"]
    )
    assert (
        restored["event_id"] == first["event_id"] and restored["timing_verification"] == "verified"
    )


def test_historical_training_sources_missing_remain_unverified(rig, monkeypatch, tmp_path):
    from fund_research import trade_candidate_live

    live, clock, _ = rig
    _, forecast = fixture_forecast(live, clock, monkeypatch, tmp_path)
    patch_clock(monkeypatch, clock)
    monkeypatch.setattr(signals, "_historical_training_sources", _REAL_HISTORICAL_CHECK)
    first = signals.freeze_live_signal(
        live, forecast.prediction_id, POLICY, mode="local_forward", expected_accounts=["frequency"]
    )
    assert (
        first["timing_verification"] == "unverified"
        and first["baseline_verification"] != "verified"
    )
    monkeypatch.setattr(
        trade_candidate_live,
        "build_live_trade_cases",
        lambda *a: (_ for _ in ()).throw(ValueError("source unavailable")),
    )
    restored = signals.freeze_live_signal(
        live, forecast.prediction_id, POLICY, mode="local_forward", expected_accounts=["frequency"]
    )
    assert (
        restored["timing_verification"] == "unverified"
        and restored["baseline_verification"] != "verified"
    )
