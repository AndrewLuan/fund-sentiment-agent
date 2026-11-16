"""验证开发概率的两次认证及锁外并发失效。"""

import threading
from datetime import timedelta
from pathlib import Path

import test_live
from sklearn.pipeline import Pipeline
from test_trade_candidate_selection import POLICY
from test_trade_future_features import fixture_forecast

from fund_research import trade_future_inference as module

rig = test_live.rig


def test_development_probability_and_no_order_mutation(rig, monkeypatch, tmp_path):
    live, clock, _ = rig
    event, forecast = fixture_forecast(live, clock, monkeypatch, tmp_path)
    before = Path(live.paper.path).read_bytes()
    result = module.predict_live_development(live, forecast.prediction_id, POLICY)
    assert result["status"] == "provisional", result
    assert result["model_id"] == event["model_id"] and result["nav_p_up"] == 0.6
    assert 0 <= result["net_profit_probability"] <= 1
    assert result["probability_target"] == "positive_final_net_profit_among_completed_nonzero_cases"
    assert Path(live.paper.path).read_bytes() == before


def test_concurrent_source_change_during_inference_invalidates(rig, monkeypatch, tmp_path):
    live, clock, _ = rig
    _, forecast = fixture_forecast(live, clock, monkeypatch, tmp_path)
    entered, release = threading.Event(), threading.Event()
    original = Pipeline.predict_proba

    def blocked(self, X, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(self, X, **kwargs)

    monkeypatch.setattr(Pipeline, "predict_proba", blocked)
    result = []
    thread = threading.Thread(
        target=lambda: result.append(
            module.predict_live_development(live, forecast.prediction_id, POLICY)
        )
    )
    thread.start()
    try:
        assert entered.wait(5)
        with live.lock:
            archive = live.ledger.root / "snapshots" / f"{forecast.data_snapshot_sha256}.csv"
            archive.write_bytes(b"tampered")
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()
    assert result[0]["status"] == "stale" and "net_profit_probability" not in result[0]


def test_deadline_passes_during_inference(rig, monkeypatch, tmp_path):
    live, clock, _ = rig
    _, forecast = fixture_forecast(live, clock, monkeypatch, tmp_path)
    original = Pipeline.predict_proba

    def expire(self, X, **kwargs):
        result = original(self, X, **kwargs)
        clock[0] = forecast.deadline + timedelta(microseconds=1)
        return result

    monkeypatch.setattr(Pipeline, "predict_proba", expire)
    result = module.predict_live_development(live, forecast.prediction_id, POLICY)
    assert result["status"] == "stale" and "net_profit_probability" not in result


def test_same_url_different_evidence_id_reports_overlap(rig, monkeypatch, tmp_path):
    import json

    live, clock, _ = rig
    _, forecast = fixture_forecast(live, clock, monkeypatch, tmp_path)
    path = live.ledger.root / "evidence.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["url"] = "https://EXAMPLE.ORG:443/post/0#fragment"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = module.predict_live_development(live, forecast.prediction_id, POLICY)
    assert result["status"] == "provisional", result
    assert result["source_independence"] == "overlap"
    assert result["source_overlap"] == {"evidence_ids": [], "urls": ["https://example.org/post/0"]}
    assert len(result["evidence_ids"]) == 2


def test_baseline_sources_and_unknown():
    training = [{"evidence": [{"evidence_id": "train", "url": "https://example.org/shared"}]}]
    predictions = [
        {
            "prediction_id": "p",
            "evidence_ids": [],
            "context_adjustment": {"baseline_prediction_id": "b"},
        },
        {"prediction_id": "b", "evidence_ids": ["future"]},
    ]
    evidence = [{"evidence_id": "future", "url": "https://example.org/shared#fragment"}]
    result = module._source_independence(training, predictions, evidence, "p")
    assert result["source_independence"] == "overlap"
    assert result["source_overlap"]["urls"] == ["https://example.org/shared"]
    evidence[0]["url"] = None
    assert (
        module._source_independence(training, predictions, evidence, "p")["source_independence"]
        == "unknown"
    )


def test_duplicate_future_evidence_cannot_hide_missing_reference():
    training = [{"evidence": [{"evidence_id": "old", "url": "https://example.org/old"}]}]
    predictions = [{"prediction_id": "p", "evidence_ids": ["a", "b"]}]
    evidence = [{"evidence_id": "a", "url": "https://example.org/new"}] * 2
    result = module._source_independence(training, predictions, evidence, "p")
    assert result == {"source_independence": "unknown", "source_overlap": None}


def test_empty_evidence_on_either_side_is_unknown():
    training = [{"evidence": [{"evidence_id": "old", "url": "https://example.org/old"}]}]
    predictions = [{"prediction_id": "p", "evidence_ids": ["new"]}]
    evidence = [{"evidence_id": "new", "url": "https://example.org/new"}]
    for cases, preds, sources in (
        ([], predictions, evidence),
        (training, [{"prediction_id": "p", "evidence_ids": []}], []),
    ):
        assert (
            module._source_independence(cases, preds, sources, "p")["source_independence"]
            == "unknown"
        )
