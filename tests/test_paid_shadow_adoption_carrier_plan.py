"""验证采用研究与通用载体的事前计划和恢复边界。"""

from datetime import datetime, timezone

from test_generic_paired_carrier_store import generic_policy
from test_paid_shadow_adoption_policy import setup

from fund_research import paid_shadow_adoption_carrier_plan as plans


def rig(tmp_path, monkeypatch):
    session, clock, _, _ = setup(tmp_path, monkeypatch)
    protocol = generic_policy()
    protocol["funds"] = {"003096": protocol["funds"]["003096"]}
    start = protocol["start_at"]
    carrier = {
        "status": "ready",
        "timing_status": "before_start",
        "preplan_status": "verified",
        "current_configuration_status": "matching",
        "current_source_status": "matching",
        "current_method_status": "matching",
        "protocol": protocol,
        "protocol_id": "a" * 64,
        "event_id": "carrier-event",
        "event_sha256": "b" * 64,
        "completion": {
            "completion_observation": {
                "post_sync_observation": {"observed_at": "2025-12-31T23:58:00Z"}
            }
        },
    }
    archive = {
        "status": "locally_recorded",
        "event": {
            "event_id": "archive-event",
            "event_sha256": "c" * 64,
            "identity": {"fund_code": "buy", "target_date": start, "policy_id": "policy"},
        },
    }
    old_plan = {
        "model_id": "d" * 64,
        "horizon_protocol_id": "e" * 64,
        "action": "buy",
        "target": "paid_buy_net_profit",
        "fund_codes": ["003096"],
        "forecast_start_time": "20:30",
        "start_at": "2025-12-01T12:00:00Z",
        "end_at": "2025-12-02T12:00:00Z",
    }
    monkeypatch.setattr(plans.carriers, "read_carrier", lambda *_: carrier)
    monkeypatch.setattr(plans.archives, "read_assessment", lambda *_: archive)
    monkeypatch.setattr(
        plans.policies,
        "read_policy",
        lambda *_: {"status": "locally_recorded", "event": {"identity": {"plan": old_plan}}},
    )
    session.ledger._append(
        plans.archives._EVENTS[2] + "_sync_observations",
        {"event_id": "archive-event", "observed_at": "2025-12-31T23:59:00Z"},
    )
    return session, clock, carrier, archive


def test_register_retry_conflict_and_changed_carrier(tmp_path, monkeypatch):
    session, _, carrier, _ = rig(tmp_path, monkeypatch)
    selected = {"buy": "archive", "sell": None}
    result = plans.register_plan(session, "a" * 64, selected)
    assert result["status"] == "locally_recorded", result
    assert plans.register_plan(session, "a" * 64, selected)["plan_id"] == result["plan_id"]
    assert (
        plans.register_plan(session, "a" * 64, {"buy": None, "sell": "other"})["status"]
        == "conflict"
    )
    carrier["event_sha256"] = "f" * 64
    assert plans.read_plan(session, result["plan_id"])["status"] == "unknown"


def test_late_or_wrong_action_does_not_register(tmp_path, monkeypatch):
    session, clock, _, archive = rig(tmp_path, monkeypatch)
    selected = {"buy": "archive", "sell": None}
    archive["event"]["identity"]["fund_code"] = "sell"
    assert plans.register_plan(session, "a" * 64, selected)["status"] == "unknown"
    archive["event"]["identity"]["fund_code"] = "buy"
    clock[0] = datetime.fromisoformat("2026-01-01T16:00:00+00:00")
    result = plans.register_plan(session, "a" * 64, selected)
    assert result["reason"] == "carrier_window_started"
    assert session.ledger._read(plans._EVENTS[0]) == []


def test_write_crossing_start_remains_unknown(tmp_path, monkeypatch):
    session, clock, _, _ = rig(tmp_path, monkeypatch)
    original = plans.proofs._sync

    def cross_deadline(*args):
        original(*args)
        clock[0] = datetime(2026, 1, 1, 16, tzinfo=timezone.utc)

    monkeypatch.setattr(plans.proofs, "_sync", cross_deadline)
    result = plans.register_plan(session, "a" * 64, {"buy": "archive", "sell": None})
    assert result["status"] == "unknown"
