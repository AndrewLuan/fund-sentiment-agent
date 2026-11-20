"""主账户 v2 规则冻结与跨版本计划互斥的离线测试。"""

import socket
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import timedelta
from threading import Event

import pytest
import test_main_strategy_policy
from filelock import Timeout

from fund_research import fixed_horizon_promotion_evaluator_binding as bindings
from fund_research import fixed_horizon_promotion_v2 as promotion
from fund_research import main_strategy_policy as legacy
from fund_research import main_strategy_policy_v2 as plans
from fund_research import main_strategy_sizing_v2 as sizing


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic plan attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    live, clock, request = test_main_strategy_policy.prepared.__wrapped__(tmp_path)
    now = legacy._instant(clock[0])
    start = (now + timedelta(hours=2)).isoformat()
    observed = (now - timedelta(seconds=1)).isoformat()
    promotion_event = {
        "event_id": "promotion-event",
        "record_id": request["promotion_id"],
        "event_sha256": "a" * 64,
        "identity": {
            "promotion": {
                "fixed_policy_id": request["fixed_policy_id"],
                "carrier_protocol_id": request["carrier_protocol_id"],
                "fixed_policy": {"start_at": start},
            }
        },
    }
    final = {"final_sha256": "b" * 64}
    sync = {
        "event_id": "promotion-event",
        "sync_observation_sha256": "c" * 64,
        "observed_at": observed,
    }
    binding_event = {
        "event_id": "binding-event",
        "record_id": "2" * 64,
        "event_sha256": "d" * 64,
        "identity": {
            "binding": {
                "promotion_id": request["promotion_id"],
                "promotion_event_id": "promotion-event",
                "promotion_event_sha256": "a" * 64,
                "promotion_final_sha256": "b" * 64,
                "promotion_final_sync_sha256": "c" * 64,
                "promotion_final_sync_observed_at": observed,
                "implementation": {"fixture": "v2"},
            }
        },
    }
    binding_sync = {
        "event_id": "binding-event",
        "sync_observation_sha256": "e" * 64,
        "observed_at": observed,
    }
    monkeypatch.setattr(
        promotion,
        "_records",
        lambda *_: (
            {"promotion-event": promotion_event},
            {"promotion-event": {}},
            {"promotion-event": final},
        ),
    )
    monkeypatch.setattr(
        bindings,
        "_records",
        lambda *_: ({"binding-event": binding_event}, {"binding-event": {}}, {"binding-event": {}}),
    )
    monkeypatch.setattr(bindings, "_policy_records", lambda *_: None)
    monkeypatch.setattr(bindings, "evaluator_identity", lambda: {"fixture": "v2"})
    monkeypatch.setattr(bindings, "_automatic_lead", lambda *_: timedelta(0))
    original = live.ledger._read

    def read(name):
        if name == promotion._FINALS + "_sync_observations":
            return [sync]
        if name == bindings._FINALS + "_sync_observations":
            return [binding_sync]
        return original(name)

    monkeypatch.setattr(live.ledger, "_read", read)
    return live, clock, request


def request_v2(request):
    return {**deepcopy(request), "evaluation_binding_id": "2" * 64}


def test_v2_freezes_rule_and_stays_waiting(prepared):
    live, _, request = prepared
    first = plans.register_main_strategy_plan(live, request_v2(request))
    assert first["registration_status"] == "observed"
    assert first["status"] == "waiting" and first["execution_authorized"] is False
    identity = first["event"]["identity"]
    assert identity["sizing_identity"]["rule"] == sizing.RULE
    assert identity["plan"]["evaluation_binding_id"] == "2" * 64
    again = plans.register_main_strategy_plan(live, request_v2(request))
    assert not again["created"] and again["event"] == first["event"]
    read = plans.read_main_strategy_plan(live, first["event"]["record_id"])
    assert read["status"] == "waiting" and read["event"] == first["event"]


@pytest.mark.parametrize("first_version", ["v1", "v2"])
def test_overlapping_registration_is_blocked_in_both_directions(prepared, first_version):
    live, _, request = prepared
    if first_version == "v1":
        legacy.register_main_strategy_plan(live, request)
        with pytest.raises(ValueError, match="overlapping"):
            plans.register_main_strategy_plan(live, request_v2(request))
    else:
        plans.register_main_strategy_plan(live, request_v2(request))
        with pytest.raises(ValueError, match="overlapping"):
            legacy.register_main_strategy_plan(live, request)


def test_adjacent_windows_are_allowed(prepared):
    live, _, request = prepared
    legacy.register_main_strategy_plan(live, request)
    later = request_v2(request)
    later["start_at"] = request["end_at"]
    later["end_at"] = (legacy._instant(later["start_at"]) + timedelta(days=10)).isoformat()
    assert plans.register_main_strategy_plan(live, later)["registration_status"] == "observed"


@pytest.mark.parametrize("first_version", ["v1", "v2"])
def test_concurrent_versions_cannot_claim_same_window(prepared, first_version):
    live, _, request = prepared
    entered, release = Event(), Event()

    def attempt(version):
        return (
            legacy.register_main_strategy_plan(live, request)
            if version == "v1"
            else plans.register_main_strategy_plan(live, request_v2(request))
        )

    def hold_and_register():
        with live.lock:
            entered.set()
            if not release.wait(timeout=10):
                raise AssertionError("registration barrier was not released")
            return attempt(first_version)

    loser = "v2" if first_version == "v1" else "v1"
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(hold_and_register)
        try:
            assert entered.wait(timeout=10), "registration did not reach held proof write"
            with pytest.raises(Timeout):
                attempt(loser)
        finally:
            release.set()
        assert future.result(timeout=10)["registration_status"] == "observed"
    assert len(live.ledger._read(legacy._EVENTS)) + len(live.ledger._read(plans._EVENTS)) == 1
    with pytest.raises(ValueError, match="overlapping"):
        attempt(loser)


def test_rule_identity_change_cannot_be_accepted(prepared, monkeypatch):
    live, _, request = prepared
    event = plans.register_main_strategy_plan(live, request_v2(request))["event"]
    monkeypatch.setattr(sizing, "RULE", "changed")
    with pytest.raises(ValueError, match="sizing rule changed"):
        plans.read_main_strategy_plan(live, event["record_id"])


def test_evaluator_completion_must_strictly_precede_registration(prepared):
    live, clock, request = prepared
    sync = live.ledger._read(bindings._FINALS + "_sync_observations")[0]
    sync["observed_at"] = legacy._instant(clock[0]).isoformat()
    with pytest.raises(ValueError, match="evaluator identity or timing"):
        plans.register_main_strategy_plan(live, request_v2(request))
    assert not live.ledger._read(plans._EVENTS)


def test_evaluator_change_during_plan_write_is_not_completed(prepared, monkeypatch):
    live, _, request = prepared
    calls = 0

    def changed():
        nonlocal calls
        calls += 1
        return {"fixture": "v2" if calls == 1 else "changed"}

    monkeypatch.setattr(bindings, "evaluator_identity", changed)
    with pytest.raises(ValueError, match="evaluator identity or timing"):
        plans.register_main_strategy_plan(live, request_v2(request))
    assert not live.ledger._read(plans._FINALS)
