"""离线验证逐基金观察的缺失、冲突和只读状态。"""

from contextlib import nullcontext
from datetime import datetime, timezone
from types import SimpleNamespace

from fund_research import trade_signal_supervision as module


def test_daily_observation_preserves_prediction_when_signal_unknown(tmp_path, monkeypatch):
    prediction = dict(
        fund_code="003096",
        base_nav_date="2026-11-17",
        target_nav_date="2026-11-19",
        information_cutoff="2026-11-18T01:00:00Z",
        deadline="2026-11-18T06:00:00Z",
        p_up=0.6,
        method_id="m",
        data_snapshot_sha256="a" * 64,
        rationale="frequency",
        mode="forward",
        prediction_id="p",
        issued_at="2026-11-18T02:00:00Z",
        late=False,
    )
    records = [
        prediction,
        dict(prediction, fund_code="022653", prediction_id="p2"),
        dict(prediction, fund_code="022653", prediction_id="p3"),
    ]

    class Ledger:
        root = tmp_path
        lock = nullcontext()

        def records(self, name):
            assert name == "predictions"
            return records

    session = SimpleNamespace(
        lock=nullcontext(),
        ledger=Ledger(),
        clock=lambda: datetime(2026, 11, 18, 3, tzinfo=timezone.utc),
        funds={"003096": None, "022653": None, "023520": None},
    )
    monkeypatch.setattr(module.trade_forward_signals, "_records", lambda *_: [])
    before = list(tmp_path.iterdir())
    result = module.observe_daily_predictions(session, "2026-11-19")
    a, b, c = result["funds"]
    assert a["predictions"][0]["p_up"] == 0.6
    assert a["predictions"][0]["source_status"] == "unknown"
    assert (
        a["predictions"][0]["signal_status"]
        == a["predictions"][0]["training_label_coverage"]
        == "unknown"
    )
    assert a["paired_store_proof"] == "not_connected"
    assert b["prediction_status"] == "conflict" and c["prediction_status"] == "missing"
    assert not result["execution_authorized"] and list(tmp_path.iterdir()) == before


def test_distinct_methods_are_separate(tmp_path, monkeypatch):
    import json
    import sqlite3

    import test_live
    from typer.testing import CliRunner

    from fund_research import cli

    # 真实 session 使用已有数据库，锁文件由 FileLock 按需创建。
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(live.root)}).model_dump_json())
    row = dict(
        fund_code="000001",
        base_nav_date="2026-11-17",
        target_nav_date="2026-11-19",
        information_cutoff="2026-11-18T01:00:00Z",
        deadline="2026-11-18T06:00:00Z",
        p_up=0.6,
        method_id="frequency",
        evidence_ids=[],
        data_snapshot_sha256="a" * 64,
        rationale="fixture",
        mode="forward",
        prediction_id="p1",
        issued_at="2026-11-18T02:00:00Z",
        late=False,
    )
    live.ledger._append("predictions", row)
    live.ledger._append(
        "predictions",
        dict(row, method_id="sentiment", prediction_id="p2", evidence_ids=["e1"], late=True),
    )
    with sqlite3.connect(live.paper.path) as db:
        before = list(db.iterdump())
    before_predictions = (live.ledger.root / "predictions.jsonl").read_bytes()
    result = CliRunner().invoke(
        cli.app, ["forward-daily-observation", "2026-11-19", "--live-config", str(config)]
    )
    assert result.exit_code == 0, result.output
    output = json.loads(result.stdout)
    fund = output["funds"][0]
    assert fund["prediction_status"] == "recorded"
    assert [(p["method_id"], p["evidence_ids"]) for p in fund["predictions"]] == [
        ("frequency", []),
        ("sentiment", ["e1"]),
    ]
    assert fund["predictions"][1]["late_consistency"] == "conflict"
    assert fund["predictions"][1]["derived_late"] is False
    assert (live.ledger.root / "predictions.jsonl").read_bytes() == before_predictions
    with sqlite3.connect(live.paper.path) as db:
        assert list(db.iterdump()) == before
    assert (live.root / "cycle.lock").exists()
    assert (live.ledger.root / ".ledger.lock").exists()
