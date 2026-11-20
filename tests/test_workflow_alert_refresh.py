"""以合成账本验证暂定提醒组合入口及其可重试的事件交接。"""

from copy import deepcopy
from datetime import datetime
from types import SimpleNamespace

import pytest
from filelock import FileLock
from test_provisional_workflow_win_rate import audit

from fund_research import reviewed_workflow_discovery as discovery
from fund_research import reviewed_workflow_win_rate as workflow
from fund_research.provisional_alert_outbox import acknowledge_event, pending_events
from fund_research.workflow_alert_refresh import refresh_workflow_alert


def test_threshold_retry_and_unknown_coverage(tmp_path, monkeypatch):
    session = SimpleNamespace(
        root=tmp_path,
        lock=FileLock(str(tmp_path / "cycle.lock")),
        ledger=SimpleNamespace(lock=FileLock(str(tmp_path / "ledger.lock"))),
        paper=SimpleNamespace(path=tmp_path / "paper.sqlite3"),
        clock=lambda: datetime.fromisoformat("2026-11-03T12:02:00+00:00"),
    )
    current = [audit(["1"] * 10 + ["0"] + ["-1"] * 9)]
    monkeypatch.setattr(discovery, "audit_proven_workflow", lambda *_: deepcopy(current[0]))
    monkeypatch.setattr(workflow, "audit_proven_workflow", lambda *_: deepcopy(current[0]))
    monkeypatch.setattr(discovery, "read_account_snapshots", lambda *_: {"state": {}})
    monkeypatch.setattr(workflow, "read_account_snapshots", lambda *_: {"state": {}})
    monkeypatch.setattr(discovery, "_sources", lambda *_: ([], []))
    monkeypatch.setattr(discovery, "_choose_evidence", lambda *_: (None, {"status": "unknown"}))

    first = refresh_workflow_alert(session)
    assert first["inspection_error"] is None
    assert first["pending_events"] == []
    assert first["inspection"]["provisional"]["sample"]["zero_profit"] == 1
    assert first["inspection"]["unknown_count"] == 20

    current[0] = audit(["1"] * 11 + ["0"] + ["-1"] * 8)
    current[0]["observed_at"] = "2026-11-03T12:01:00+00:00"
    crossed = refresh_workflow_alert(session)
    event = crossed["pending_events"][0]
    assert event["sample"]["completed_associated"] == 20
    assert event["sample"]["profitable"] == 11
    assert event["sample"]["zero_profit"] == 1
    assert event["limits"]["corporate_action_coverage"] == "unknown"
    assert crossed["inspection"]["unknown_count"] == 20
    assert refresh_workflow_alert(session)["pending_events"] == [event]
    acknowledge_event(tmp_path / "provisional-alerts.sqlite3", event["event_id"])
    assert refresh_workflow_alert(session)["pending_events"] == []


def test_post_commit_read_failure_does_not_discard_event(tmp_path, monkeypatch):
    from fund_research import workflow_alert_refresh as refresh
    from fund_research.provisional_alert_outbox import record_observation

    session = SimpleNamespace(root=tmp_path, lock=FileLock(str(tmp_path / "cycle.lock")))
    source = audit(["1"] * 11 + ["-1"] * 9)

    def inspect(*_, **__):
        return record_observation(tmp_path / "provisional-alerts.sqlite3", source)

    def fail(_):
        raise OSError("synthetic read error")

    monkeypatch.setattr(refresh, "inspect_discovered_workflow", inspect)
    monkeypatch.setattr(refresh, "pending_events", fail)
    with pytest.raises(OSError, match="synthetic read error"):
        refresh_workflow_alert(session)
    assert len(pending_events(tmp_path / "provisional-alerts.sqlite3")) == 1
    monkeypatch.setattr(refresh, "pending_events", pending_events)
    assert len(refresh_workflow_alert(session)["pending_events"]) == 1


def test_inspection_failure_preserves_pending_and_reports_error(tmp_path, monkeypatch):
    from fund_research import workflow_alert_refresh as refresh
    from fund_research.provisional_alert_outbox import record_observation

    session = SimpleNamespace(root=tmp_path, lock=FileLock(str(tmp_path / "cycle.lock")))
    source = audit(["1"] * 11 + ["-1"] * 9)
    event = record_observation(tmp_path / "provisional-alerts.sqlite3", source)["event"]

    def fail(*_, **__):
        raise OSError("synthetic review error")

    monkeypatch.setattr(refresh, "inspect_discovered_workflow", fail)
    result = refresh_workflow_alert(session)
    assert result["inspection"] is None
    assert result["inspection_error"] == {"type": "OSError", "message": "synthetic review error"}
    assert result["pending_events"] == [event]
    assert refresh_workflow_alert(session)["pending_events"] == [event]

    def fail_pending(_):
        raise OSError("synthetic outbox error")

    monkeypatch.setattr(refresh, "pending_events", fail_pending)
    with pytest.raises(OSError, match="synthetic outbox error"):
        refresh_workflow_alert(session)
