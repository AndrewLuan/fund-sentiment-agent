"""以隔离合成账本验证前向信号冻结和截止恢复。"""

from datetime import datetime, timedelta
from pathlib import Path

import pytest
import test_live
from test_trade_candidate_selection import POLICY
from test_trade_future_features import fixture_forecast

from fund_research import trade_forward_signals as signals

rig = test_live.rig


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
    assert second["verification"] == "frozen_history"
    assert Path(live.paper.path).read_bytes() == before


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
    with pytest.raises(ValueError, match="semantics"):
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
    with pytest.raises(ValueError, match="semantics"):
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
