"""在临时 Ledger 中核验模型清单及日期等权基线。"""

import pytest
import test_live
from test_trade_candidate_live import setup_run
from test_trade_candidate_selection import POLICY

from fund_research import trade_model_publish, trade_paired_baseline

rig = test_live.rig


def test_verified_model_baseline_deterministic(rig, monkeypatch):
    live, clock, _ = rig
    run, _, _ = setup_run(live, clock, monkeypatch)
    model = trade_model_publish.publish_live_candidate(live, run["run_id"], POLICY)
    a = trade_paired_baseline.derive_live_baseline(live, POLICY)
    b = trade_paired_baseline.derive_live_baseline(live, POLICY)
    assert a["baseline_id"] == b["baseline_id"]
    assert a["identity"]["model_id"] == model["model_id"]
    assert a["identity"]["training_manifest_sha256"] == model["manifest_sha256"]
    cases = model["manifest"]["cases"]
    assert a["identity"]["probability"] == pytest.approx(
        sum(x["label"] for x in cases) / len(cases)
    )


def test_missing_or_changed_model_bytes_rejected(rig, monkeypatch):
    live, clock, _ = rig
    run, _, _ = setup_run(live, clock, monkeypatch)
    model = trade_model_publish.publish_live_candidate(live, run["run_id"], POLICY)
    artifact = live.root / "trade-models" / (model["model_sha256"] + ".bin")
    artifact.write_bytes(b"changed")
    with pytest.raises(ValueError, match="sha256"):
        trade_paired_baseline.derive_live_baseline(live, POLICY)


def test_source_method_drift_rejected(rig, monkeypatch):
    live, clock, _ = rig
    run, _, _ = setup_run(live, clock, monkeypatch)
    trade_model_publish.publish_live_candidate(live, run["run_id"], POLICY)
    monkeypatch.setattr(trade_paired_baseline, "_method_hash", lambda: "0" * 64)
    with pytest.raises(ValueError, match="method changed"):
        trade_paired_baseline.derive_live_baseline(live, POLICY)


def test_frequency_weights_dates_not_individual_rows():
    from fund_research.trade_forward_evaluation import _baseline

    model = dict(
        model_id="m",
        event_id="e",
        recorded_at="2026-03-01T00:00:00Z",
        manifest=dict(
            cutoff="2026-02-01T00:00:00Z",
            cases=[
                dict(
                    account_id="frequency",
                    buy_order_id=str(i),
                    target_nav_date=day,
                    label=label,
                    label_available_at="2026-01-10T00:00:00Z",
                )
                for i, (day, label) in enumerate(
                    [("2026-01-01", 1), ("2026-01-01", 1), ("2026-01-02", 0)]
                )
            ],
        ),
    )
    signal = dict(result=dict(model_id="m", model_event_id="e"), recorded_at="2026-03-01T00:00:00Z")
    assert _baseline(model, signal) == pytest.approx(0.5)


def test_model_bytes_changed_during_prior_computation_rejected(rig, monkeypatch):
    live, clock, _ = rig
    run, _, _ = setup_run(live, clock, monkeypatch)
    model = trade_model_publish.publish_live_candidate(live, run["run_id"], POLICY)
    artifact = live.root / "trade-models" / (model["model_sha256"] + ".bin")
    original = trade_paired_baseline.trade_forward_evaluation._baseline

    def change(*args):
        result = original(*args)
        artifact.write_bytes(b"changed during computation")
        return result

    monkeypatch.setattr(trade_paired_baseline.trade_forward_evaluation, "_baseline", change)
    with pytest.raises(ValueError, match="sha256"):
        trade_paired_baseline.derive_live_baseline(live, POLICY)
