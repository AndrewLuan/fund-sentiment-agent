# 功能概述：验证独立模拟采用政策的本地账本登记。
# 代码库关系：使用临时 Ledger 和合成未来计划。
from copy import deepcopy
from datetime import datetime, timezone
from types import SimpleNamespace

from filelock import FileLock

from fund_research import paid_shadow_adoption_policy as policy
from fund_research.ledger import Ledger


def setup(tmp_path, monkeypatch):
    now = [datetime(2026, 1, 1, tzinfo=timezone.utc)]

    def clock():
        return now[0]

    session = SimpleNamespace(
        ledger=Ledger(tmp_path / "ledger", clock=clock),
        lock=FileLock(str(tmp_path / "lock")),
        clock=clock,
    )
    plan = {
        "model_id": "a" * 64,
        "horizon_protocol_id": "b" * 64,
        "action": "buy",
        "target": "paid_buy_net_profit",
        "fund_codes": ["003096"],
        "forecast_start_time": "14:00:00",
        "forecast_window_minutes": 15,
        "start_at": "2026-01-02T00:00:00Z",
        "end_at": "2026-01-03T00:00:00Z",
    }
    dependency = {
        "status": "locally_recorded",
        "event": {"event_sha256": "c" * 64, "identity": {"plan": plan}},
        "sync_observation": {"observed_at": "2025-12-31T00:00:00Z"},
    }
    monkeypatch.setattr(policy.future, "read_plan", lambda *args: dependency)
    request = {"threshold": 0.5, "min_cases": 3, "min_dates": 2, "min_net_improvement": 0.0}
    return session, now, dependency, request


def test_registration_retry_conflict_and_dependency(tmp_path, monkeypatch):
    session, _, dependency, request = setup(tmp_path, monkeypatch)
    result = policy.register_policy(session, "plan", request)
    assert result["status"] == "locally_recorded"
    assert policy.register_policy(session, "plan", request)["policy_id"] == result["policy_id"]
    assert (
        policy.register_policy(session, "plan", {**request, "threshold": 0.6})["status"]
        == "conflict"
    )
    dependency["event"]["event_sha256"] = "d" * 64
    assert policy.read_policy(session, result["policy_id"])["status"] == "unknown"


def test_invalid_request():
    assert (
        policy.register_policy(
            None, "plan", {"threshold": 2, "min_cases": 1, "min_dates": 1, "min_net_improvement": 0}
        )["status"]
        == "unknown"
    )
    assert (
        policy.register_policy(
            None,
            "plan",
            {"threshold": True, "min_cases": 1, "min_dates": 1, "min_net_improvement": 0},
        )["status"]
        == "unknown"
    )
    assert (
        policy.register_policy(
            None,
            "plan",
            {"threshold": 0.5, "min_cases": 1, "min_dates": 2, "min_net_improvement": 0},
        )["status"]
        == "unknown"
    )
    assert (
        policy.register_policy(
            None,
            "plan",
            {"threshold": 0.5, "min_cases": 1, "min_dates": 1, "min_net_improvement": -1},
        )["status"]
        == "unknown"
    )


def test_new_policy_must_complete_before_window(tmp_path, monkeypatch):
    session, now, _, request = setup(tmp_path, monkeypatch)
    now[0] = datetime(2026, 1, 2, tzinfo=timezone.utc)
    assert policy.register_policy(session, "plan", request)["reason"] == "future_window_started"
    assert session.ledger._read(policy._NAMES[0]) == []


def test_comparison_source_change_invalidates_policy(tmp_path, monkeypatch):
    session, _, _, request = setup(tmp_path, monkeypatch)
    result = policy.register_policy(session, "plan", request)
    assert result["status"] == "locally_recorded"
    before = policy._source()
    changed = {**before, "paid_shadow_adoption_comparison.py": "0" * 64}
    monkeypatch.setattr(policy, "_source", lambda: changed)
    checked = policy.read_policy(session, result["policy_id"])
    assert checked["status"] == "unknown"
    assert "policy_identity_changed" in checked["detail"]


def test_dependency_change_during_write_blocks_registration(tmp_path, monkeypatch):
    session, _, dependency, request = setup(tmp_path, monkeypatch)
    calls = [0]

    def changing_plan(*_args):
        calls[0] += 1
        current = deepcopy(dependency)
        if calls[0] > 1:
            current["event"]["event_sha256"] = "d" * 64
        return current

    monkeypatch.setattr(policy.future, "read_plan", changing_plan)
    result = policy.register_policy(session, "plan", request)
    assert result["status"] == "unknown"
    assert result.get("reason") in {"policy_registration_unavailable", "policy_write_incomplete"}


def test_write_that_crosses_window_start_stays_unavailable(tmp_path, monkeypatch):
    session, now, _, request = setup(tmp_path, monkeypatch)
    original_sync = policy.proofs._sync

    def sync_then_expire(*args):
        original_sync(*args)
        now[0] = datetime(2026, 1, 2, tzinfo=timezone.utc)

    monkeypatch.setattr(policy.proofs, "_sync", sync_then_expire)
    result = policy.register_policy(session, "plan", request)
    assert result["status"] == "unknown"
    assert result.get("reason") in {"policy_registration_unavailable", "policy_write_incomplete"}
