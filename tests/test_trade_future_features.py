"""隔离账本与合成预测的未来特征投影测试。"""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest
import test_live
from test_trade_candidate_live import setup_run
from test_trade_candidate_selection import POLICY

from fund_research import trade_future_features as module
from fund_research import trade_model_publish
from fund_research.models import EvidenceInput, ForecastInput

rig = test_live.rig


def fixture_forecast(live, clock, monkeypatch, tmp_path):
    live.initialize()
    run, _, _ = setup_run(live, clock, monkeypatch)
    registered = trade_model_publish.publish_live_candidate(live, run["run_id"], POLICY)
    clock[0] += timedelta(days=1)
    from fund_research.trade_baseline_registry import register_live_baseline

    register_live_baseline(live, POLICY)
    clock[0] += timedelta(microseconds=1)
    method = live.ledger.add_method(name="future", hypothesis="synthetic", files={"m": "p"})
    evidence = [
        live.ledger.add_evidence(
            EvidenceInput(
                url="https://example.org/1",
                content="重复",
                query="synthetic",
                observed_at=clock[0],
                related_funds=["000001"],
            )
        )
        for _ in range(2)
    ]
    path = tmp_path / "forecast.csv"
    pd.DataFrame(
        [
            dict(
                fund_code="000001",
                nav_date="2027-01-02",
                unit_nav=1,
                observed_at=clock[0].isoformat(),
                source="synthetic",
            )
        ]
    ).to_csv(path, index=False)
    request = ForecastInput(
        fund_code="000001",
        base_nav_date="2027-01-02",
        target_nav_date="2027-01-04",
        information_cutoff=clock[0],
        deadline=clock[0] + timedelta(hours=1),
        p_up=0.6,
        method_id=method.method_id,
        evidence_ids=[e.evidence_id for e in evidence],
        data_snapshot_sha256=sha256(path.read_bytes()).hexdigest(),
        rationale="synthetic",
    )
    prediction = live.ledger.add_forecast(request, snapshot=path)
    return registered, prediction


def test_future_forecast_projection_preserves_duplicates(rig, monkeypatch, tmp_path):
    live, clock, _ = rig
    event, prediction = fixture_forecast(live, clock, monkeypatch, tmp_path)
    before = Path(live.paper.path).read_bytes()
    result = module.project_live_forecast(live, prediction.prediction_id)
    assert result["model_event_id"] == event["event_id"]
    assert result["model_input"] == {"p_up": [0.6]}
    assert [e["content"] for e in result["features"]["evidence"]] == ["重复", "重复"]
    assert Path(live.paper.path).read_bytes() == before


def test_forecast_archive_corruption_rejected(rig, monkeypatch, tmp_path):
    live, clock, _ = rig
    _, prediction = fixture_forecast(live, clock, monkeypatch, tmp_path)
    (live.ledger.root / "snapshots" / f"{prediction.data_snapshot_sha256}.csv").write_bytes(
        b"broken"
    )
    with pytest.raises(ValueError, match="hash"):
        module.project_live_forecast(live, prediction.prediction_id)


def test_no_longer_future_rejected(rig, monkeypatch, tmp_path):
    live, clock, _ = rig
    _, prediction = fixture_forecast(live, clock, monkeypatch, tmp_path)
    clock[0] = datetime(2027, 1, 4, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="time"):
        module.project_live_forecast(live, prediction.prediction_id)


@pytest.mark.parametrize(
    "damage", ["future_source", "duplicate_source", "wrong_fund", "model_after_cutoff"]
)
def test_dependency_ambiguity_and_time_rejected(rig, monkeypatch, tmp_path, damage):
    import json

    live, clock, _ = rig
    _, prediction = fixture_forecast(live, clock, monkeypatch, tmp_path)
    if damage == "model_after_cutoff":
        path = live.ledger.root / "trade_model_registry.jsonl"
        item = json.loads(path.read_text())
        item["recorded_at"] = clock[0].isoformat()
        path.write_text(json.dumps(item) + "\n")
    else:
        path = live.ledger.root / "evidence.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if damage == "future_source":
            rows[0]["published_at"] = (clock[0] + timedelta(days=1)).isoformat()
        elif damage == "duplicate_source":
            rows.append(rows[0])
        else:
            rows[0]["related_funds"] = ["999999"]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError):
        module.project_live_forecast(live, prediction.prediction_id)


def test_expired_forecast_before_target_is_rejected(rig, monkeypatch, tmp_path):
    live, clock, _ = rig
    _, prediction = fixture_forecast(live, clock, monkeypatch, tmp_path)
    clock[0] = prediction.deadline + timedelta(microseconds=1)
    with pytest.raises(ValueError, match="time"):
        module.project_live_forecast(live, prediction.prediction_id)
