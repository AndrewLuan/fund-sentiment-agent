"""检查已登记配对账户的自动发现、隔离和批次状态。"""

from datetime import datetime, timezone

from test_paid_shadow_adoption_fallback import setup_fallback

from fund_research import paid_shadow_adoption_runner as runner


def test_registered_account_advances_and_does_not_backfill(tmp_path, monkeypatch):
    session, clock, bound, _ = setup_fallback(tmp_path, monkeypatch, 0.5)
    result = runner.advance_registered(session)
    assert result["status"] == "observed", result
    assert result["items"][0]["binding_id"] == bound["binding_id"]
    assert result["items"][0]["result"]["items"][0]["result"]["created"] is True
    repeat = runner.advance_registered(session)
    assert repeat["items"][0]["result"]["items"][0]["result"]["created"] is False
    clock[0] = datetime(2026, 2, 1, tzinfo=timezone.utc)
    assert runner.advance_registered(session)["items"] == []


def test_incomplete_binding_is_visible(tmp_path, monkeypatch):
    session, _, bound, _ = setup_fallback(tmp_path, monkeypatch, 0.5)
    final_path = session.ledger.root / f"{runner.carriers._EVENTS[2]}_sync_observations.jsonl"
    final_path.unlink()
    result = runner.advance_registered(session)
    assert result["status"] == "partial"
    assert result["items"] == [
        {"binding_id": bound["binding_id"], "status": "unknown", "reason": "binding_incomplete"}
    ]


def test_account_error_does_not_block_other_accounts(tmp_path, monkeypatch):
    session, _, _, _ = setup_fallback(tmp_path, monkeypatch, 0.5)
    policy = {"start_at": "2026-01-01T00:00:00Z", "end_date": "2026-02-01", "funds": {"003096": {}}}
    monkeypatch.setattr(
        runner,
        "_discover",
        lambda _: [
            {"binding_id": "bad", "status": "discovered", "policy": {"start_at": "broken"}},
            {"binding_id": "good", "status": "discovered", "policy": policy},
        ],
    )
    monkeypatch.setattr(runner.cycle, "advance", lambda *_: {"status": "observed", "items": []})
    result = runner.advance_registered(session)
    assert result["status"] == "partial"
    assert result["items"][0]["status"] == "unknown"
    assert result["items"][1]["status"] == "observed"


def test_incomplete_nav_coverage_is_not_reported_complete(tmp_path, monkeypatch):
    session, _, bound, _ = setup_fallback(tmp_path, monkeypatch, 0.5)
    monkeypatch.setattr(
        runner.refresh,
        "_read_batch",
        lambda *_: ({"assembled_at": "2026-01-03T00:00:00Z"}, None, None, None),
    )
    monkeypatch.setattr(
        runner.refresh,
        "refresh_adoption_paired",
        lambda *_: {"created": True, "coverage_complete": False, "coverage_reasons": ["missing"]},
    )
    result = runner.refresh_registered(session, {"results": [{"fund_code": "003096"}]})
    assert result["status"] == "waiting"
    assert result["items"][0]["binding_id"] == bound["binding_id"]
    assert result["items"][0]["result"]["coverage_reasons"] == ["missing"]


def test_batch_before_account_start_waits(tmp_path, monkeypatch):
    session, _, bound, _ = setup_fallback(tmp_path, monkeypatch, 0.5)
    monkeypatch.setattr(
        runner.refresh,
        "_read_batch",
        lambda *_: ({"assembled_at": "2025-12-31T00:00:00Z"}, None, None, None),
    )
    monkeypatch.setattr(
        runner.refresh,
        "refresh_adoption_paired",
        lambda *_: (_ for _ in ()).throw(AssertionError("must not settle")),
    )
    result = runner.refresh_registered(session, {"results": [{"fund_code": "003096"}]})
    assert result["status"] == "waiting"
    assert result["items"] == [
        {"binding_id": bound["binding_id"], "status": "waiting", "reason": "batch_predates_carrier"}
    ]
