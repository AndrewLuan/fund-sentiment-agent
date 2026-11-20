"""验证主账户暂定提醒与公司行为本机复核子集独立统计。"""

from copy import deepcopy
from datetime import datetime
from threading import RLock
from types import SimpleNamespace

import pytest
from test_provisional_workflow_win_rate import audit
from test_workflow_proof_audit import frozen_trades as frozen_trades

from fund_research import reviewed_workflow_win_rate as workflow
from fund_research.provisional_alert_outbox import pending_events


@pytest.fixture
def setup_synthetic(tmp_path, monkeypatch):
    source = audit(["1"] * 11 + ["-1"] * 9)
    now = datetime.fromisoformat(source["observed_at"])
    session = SimpleNamespace(
        lock=RLock(),
        ledger=SimpleNamespace(lock=RLock()),
        paper=SimpleNamespace(path=tmp_path / "paper.db"),
        root=tmp_path,
        clock=lambda: now,
    )
    monkeypatch.setattr(workflow, "audit_proven_workflow", lambda *_: deepcopy(source))
    monkeypatch.setattr(workflow, "read_account_snapshots", lambda *_: {"state": {"account": 1}})
    return session, source


def test_provisional_outbox_remains_available_with_partial_local_coverage(setup_synthetic):
    session, _ = setup_synthetic
    report = workflow.inspect_reviewed_workflow(session, {}, record_provisional=True)
    assert report["provisional"]["provisional_alert_eligible"] is True
    assert report["reviewed_subset"]["completed"] == 0
    assert report["reviewed_subset"]["threshold_met"] is False
    assert report["unknown_count"] == 20
    assert all(row["review"]["reason"] == "evidence_not_supplied" for row in report["batches"])
    assert all(row["checked_at"] for row in report["batches"])
    assert report["provisional_outbox"]["event"]["kind"] == "threshold_crossed"
    assert len(pending_events(session.root / "provisional-alerts.sqlite3")) == 1
    second = workflow.inspect_reviewed_workflow(session, {}, record_provisional=True)
    assert second["provisional_outbox"]["events"] == []


def test_reviewed_subset_threshold_and_identity_matching(setup_synthetic, monkeypatch):
    session, source = setup_synthetic
    evidence = {b["buy_order_id"]: {"scope": {}, "capture_refs": []} for b in source["batches"]}

    def inspect(_, *, buy_order_id, **kwargs):
        item = next(row for row in source["batches"] if row["buy_order_id"] == buy_order_id)
        return dict(
            status="locally_reviewed",
            buy_order_id=buy_order_id,
            fund_code=item["fund_code"],
            profit_exact=item["ledger_profit_exact"],
            observed_at=source["observed_at"],
            coverage_assumption="declared_directory",
            independent_time_authentication="unknown",
        )

    monkeypatch.setattr(workflow, "inspect_reviewed_batch", inspect)
    report = workflow.inspect_reviewed_workflow(session, evidence)
    assert report["reviewed_subset"] == dict(
        completed=20, profitable=11, zero_profit=0, negative_profit=9, threshold_met=True
    )
    assert report["formal_complete_return"] is False
    del evidence["buy-0"]
    report = workflow.inspect_reviewed_workflow(session, evidence)
    assert report["reviewed_subset"]["completed"] == 19
    assert report["reviewed_subset"]["threshold_met"] is False
    assert report["provisional"]["provisional_alert_eligible"] is True
    evidence["buy-0"] = {"scope": {}, "capture_refs": []}
    source["batches"][0]["ledger_profit_exact"] = "0"
    source["summary"]["profitable"] = 10
    report = workflow.inspect_reviewed_workflow(session, evidence)
    assert report["reviewed_subset"]["completed"] == 20
    assert report["reviewed_subset"]["profitable"] == 10
    assert report["reviewed_subset"]["zero_profit"] == 1
    assert report["reviewed_subset"]["threshold_met"] is False


def test_mismatched_batch_yields_unknown(setup_synthetic, monkeypatch):
    session, source = setup_synthetic
    monkeypatch.setattr(
        workflow,
        "inspect_reviewed_batch",
        lambda *_, **__: dict(
            status="locally_reviewed",
            buy_order_id="buy-0",
            fund_code="000001",
            profit_exact="100",
            observed_at=source["observed_at"],
        ),
    )
    result = workflow.inspect_reviewed_workflow(
        session, {"buy-0": {"scope": {}, "capture_refs": []}}
    )
    assert result["batches"][0]["review"]["reason"] == "batch_audit_mismatch"


def test_real_synthetic_workflow_audit_records_unavailable_coverage(frozen_trades):
    session, _ = frozen_trades
    report = workflow.inspect_reviewed_workflow(session, {})
    assert report["account_id"] == "sentiment"
    assert report["provisional"]["sample"]["completed_associated"] == 1
    assert report["unknown_count"] == 1
    assert report["batches"][0]["review"]["reason"] == "evidence_not_supplied"
    assert report["provisional_outbox"] is None
