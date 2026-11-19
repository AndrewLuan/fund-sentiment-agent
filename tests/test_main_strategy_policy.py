"""在临时账户中检验主策略计划的事前登记、身份和恢复。"""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Barrier

import pytest
import test_live
from filelock import Timeout
from pydantic import BaseModel

from fund_research import main_strategy_policy as plans


@pytest.fixture
def prepared(tmp_path):
    live, clock, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    start = (clock[0] + timedelta(days=1)).replace(hour=20, minute=30, second=0, microsecond=0)
    request = {
        "start_at": start.isoformat(),
        "end_at": (start + timedelta(days=10)).isoformat(),
        "candidate": {
            "nav_method_id": "a" * 64,
            "model_id": "b" * 64,
            "model_sha256": "c" * 64,
            "model_completion_sha256": "d" * 64,
            "holding_sessions": 10,
            "minimum_probability": 0.6,
            "unavailable_signal": "hold",
        },
        "promotion_id": "e" * 64,
        "carrier_protocol_id": "f" * 64,
        "fixed_policy_id": "1" * 64,
        "evaluation": {
            "min_opportunities": 20,
            "min_opportunity_dates": 10,
            "min_completed_per_arm": 10,
            "min_completed_dates_per_arm": 5,
            "min_excess_net_return": "0",
            "max_drawdown": "0.2",
            "max_single_loss": "0.1",
            "max_unknown_fraction": "0.1",
        },
        "risk": {
            "max_drawdown": "0.15",
            "max_single_loss": "0.08",
            "max_unknown_fraction": "0.05",
            "unavailable_evidence": "future_pause",
            "breach_action": "future_baseline",
        },
    }
    return live, clock, request


def test_plan_is_waiting_and_preserves_current_cycle_and_account(prepared):
    live, _, request = prepared
    live.cycle()
    cycle_path = live.root / "cycle-latest.json"
    cycle_before = cycle_path.read_bytes()
    accounts_before = live.paper.report("sentiment", [])
    forecasts_before = live.ledger._read("predictions")
    first = plans.register_main_strategy_plan(live, request)
    assert first["status"] == "waiting"
    assert first["registration_status"] == "observed"
    assert first["reason"] == "verified_paired_evaluation_adapter_unavailable"
    assert first["execution_authorized"] is False
    assert cycle_path.read_bytes() == cycle_before
    assert live.paper.report("sentiment", []) == accounts_before
    assert live.ledger._read("predictions") == forecasts_before
    repeated = plans.register_main_strategy_plan(live, request)
    assert not repeated["created"] and repeated["event"] == first["event"]
    loaded = plans.read_main_strategy_plan(live, first["event"]["record_id"])
    assert loaded["status"] == "waiting" and loaded["execution_authorized"] is False
    assert loaded["event"]["identity"]["plan"]["risk"]["existing_orders"] == "preserve"


def test_conflicting_future_windows_and_weaker_risk_are_rejected(prepared):
    live, _, request = prepared
    plans.register_main_strategy_plan(live, request)
    overlap = json.loads(json.dumps(request))
    overlap["candidate"]["model_id"] = "2" * 64
    with pytest.raises(ValueError, match="overlapping"):
        plans.register_main_strategy_plan(live, overlap)
    invalid = json.loads(json.dumps(request))
    invalid["risk"]["max_single_loss"] = "0.11"
    with pytest.raises(ValueError, match="weaker"):
        plans.register_main_strategy_plan(live, invalid)
    assert len(live.ledger._read(plans._EVENTS)) == 1


def test_open_day_and_future_start_are_required(prepared):
    live, clock, request = prepared
    late = json.loads(json.dumps(request))
    late["start_at"] = clock[0].replace(hour=20, minute=30).isoformat()
    with pytest.raises(ValueError, match="precede start"):
        plans.register_main_strategy_plan(live, late)
    weekend = json.loads(json.dumps(request))
    weekend["start_at"] = (clock[0] + timedelta(days=5)).replace(hour=20, minute=30).isoformat()
    with pytest.raises(ValueError, match="open day"):
        plans.register_main_strategy_plan(live, weekend)
    assert not live.ledger._read(plans._EVENTS)


def test_interrupted_observation_is_unknown_and_never_backfilled(prepared, monkeypatch):
    live, _, request = prepared
    original = live.ledger._append

    def interrupted(name, row):
        original(name, row)
        if name == plans._OBSERVATIONS:
            raise OSError("synthetic interruption")

    monkeypatch.setattr(live.ledger, "_append", interrupted)
    with pytest.raises(OSError, match="interruption"):
        plans.register_main_strategy_plan(live, request)
    monkeypatch.setattr(live.ledger, "_append", original)
    retry = plans.register_main_strategy_plan(live, request)
    assert retry["status"] == "unknown" and not retry["created"]
    assert not live.ledger._read(plans._FINALS)
    assert plans.read_main_strategy_plan(live, retry["event"]["record_id"])["status"] == "unknown"


def test_clock_crossing_deadline_does_not_complete_plan(prepared, monkeypatch):
    live, clock, request = prepared
    original = live.ledger._append

    def crossing(name, row):
        original(name, row)
        if name == plans._EVENTS:
            clock[0] = plans._instant(request["start_at"])

    monkeypatch.setattr(live.ledger, "_append", crossing)
    result = plans.register_main_strategy_plan(live, request)
    assert result["status"] == "unknown"
    assert not live.ledger._read(plans._FINALS)
    monkeypatch.setattr(live.ledger, "_append", original)
    retry = plans.register_main_strategy_plan(live, request)
    assert retry["status"] == "unknown" and not retry["created"]


def test_competing_calls_produce_one_plan(prepared):
    live, _, request = prepared
    barrier = Barrier(2)

    def attempt():
        barrier.wait(timeout=5)
        try:
            return plans.register_main_strategy_plan(live, request)
        except Timeout:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [
            future.result(timeout=15) for future in [pool.submit(attempt), pool.submit(attempt)]
        ]
    completed = [item for item in results if item is not None]
    assert completed and all(item["status"] == "waiting" for item in completed)
    recovered = plans.register_main_strategy_plan(live, request)
    assert not recovered["created"] and recovered["status"] == "waiting"
    assert len(live.ledger._read(plans._EVENTS)) == 1


def test_missing_final_sync_observation_stays_unknown(prepared):
    live, _, request = prepared
    result = plans.register_main_strategy_plan(live, request)
    (live.ledger.root / f"{plans._FINALS}_sync_observations.jsonl").unlink()
    loaded = plans.read_main_strategy_plan(live, result["event"]["record_id"])
    assert loaded["status"] == "unknown" and loaded["execution_authorized"] is False


def test_account_tampering_never_authorizes(prepared):
    live, _, request = prepared
    result = plans.register_main_strategy_plan(live, request)
    with live.paper._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        state = live.paper._load(db, "sentiment")
        state["policy"]["buy_threshold"] = 0.99
        live.paper._save(db, state)
        db.commit()
    with pytest.raises(ValueError, match="account or policy"):
        plans.read_main_strategy_plan(live, result["event"]["record_id"])


def test_model_replacement_is_rejected_before_registration(prepared, monkeypatch):
    live, _, request = prepared
    monkeypatch.setattr(plans, "CandidatePolicy", object)
    with pytest.raises(ValueError, match="model changed"):
        plans.register_main_strategy_plan(live, request)
    assert not live.ledger._read(plans._EVENTS)


def test_sync_and_uncertainty_failure_never_authorizes(prepared, monkeypatch):
    live, _, request = prepared
    original = live.ledger._append

    def fail_both(name, row):
        if name == plans._FINALS + "_sync_observations":
            original(name, row)
            raise OSError("synthetic final sync failure")
        if name == plans._FINALS + "_uncertainties":
            raise OSError("synthetic uncertainty failure")
        return original(name, row)

    monkeypatch.setattr(live.ledger, "_append", fail_both)
    with pytest.raises(OSError, match="uncertainty failure"):
        plans.register_main_strategy_plan(live, request)
    monkeypatch.setattr(live.ledger, "_append", original)
    record_id = live.ledger._read(plans._EVENTS)[0]["record_id"]
    loaded = plans.read_main_strategy_plan(live, record_id)
    assert loaded["status"] in {"waiting", "unknown"}
    assert loaded["execution_authorized"] is False
    if loaded["status"] == "waiting":
        assert loaded["final_observation_durability_authentication"] == "unknown"


def test_database_path_replacement_is_detected(prepared, tmp_path, monkeypatch):
    import shutil
    from pathlib import Path

    live, _, request = prepared
    original_connect = live.paper._connect
    database = Path(live.paper.path)
    replaced = tmp_path / "original.sqlite3"
    swapped = False

    def swap_after_open():
        nonlocal swapped
        connection = original_connect()
        if not swapped:
            swapped = True
            database.rename(replaced)
            shutil.copy2(replaced, database)
        return connection

    monkeypatch.setattr(live.paper, "_connect", swap_after_open)
    with pytest.raises(ValueError, match="database connection differs from fixed path"):
        plans.register_main_strategy_plan(live, request)
    assert not live.ledger._read(plans._EVENTS)


def test_connection_to_other_database_is_rejected(prepared, tmp_path, monkeypatch):
    import shutil
    from pathlib import Path

    live, _, request = prepared
    other = tmp_path / "other.sqlite3"
    shutil.copy2(Path(live.paper.path), other)
    monkeypatch.setattr(
        live.paper, "_connect", lambda: sqlite3.connect(other, isolation_level=None)
    )
    with pytest.raises(ValueError, match="connection differs"):
        plans.register_main_strategy_plan(live, request)
    assert not live.ledger._read(plans._EVENTS)


@pytest.mark.parametrize(
    "model_name", ["CandidatePolicy", "EvaluationLimits", "RiskPolicy", "MainStrategyPlan"]
)
def test_replaced_model_validate_cannot_register_invalid_plan(prepared, monkeypatch, model_name):
    live, _, request = prepared
    request["risk"]["max_single_loss"] = "0.99"
    model = getattr(plans, model_name)
    monkeypatch.setattr(model, "model_validate", classmethod(lambda cls, value, **kwargs: value))
    with pytest.raises(ValueError, match="model changed"):
        plans.register_main_strategy_plan(live, request)
    assert not live.ledger._read(plans._EVENTS)


@pytest.mark.parametrize("name", ["model_validate", "model_dump", "model_json_schema"])
def test_replaced_base_model_methods_cannot_register(prepared, monkeypatch, name):
    live, _, request = prepared

    def replacement(*args, **kwargs):
        return None

    attribute = replacement
    if name in {"model_validate", "model_json_schema"}:
        attribute = classmethod(replacement)
    monkeypatch.setattr(BaseModel, name, attribute)
    with pytest.raises(ValueError, match="model changed"):
        plans.register_main_strategy_plan(live, request)
    assert not live.ledger._read(plans._EVENTS)


def test_model_replacement_during_write_cannot_complete(prepared, monkeypatch):
    live, _, request = prepared
    original = live.ledger._append

    def mutate_after_event(name, row):
        original(name, row)
        if name == plans._EVENTS:
            monkeypatch.setattr(
                plans.MainStrategyPlan, "model_validate", classmethod(lambda cls, value: value)
            )

    monkeypatch.setattr(live.ledger, "_append", mutate_after_event)
    with pytest.raises(ValueError, match="model changed"):
        plans.register_main_strategy_plan(live, request)
    assert len(live.ledger._read(plans._EVENTS)) == 1
    assert not live.ledger._read(plans._FINALS)


def test_strategy_identity_binds_complete_plan(prepared):
    live, _, request = prepared
    result = plans.register_main_strategy_plan(live, request)
    identity = result["event"]["identity"]
    original = identity["strategy_id"]
    for change in ("risk", "window", "evaluation", "promotion"):
        variant = json.loads(json.dumps(identity["plan"]))
        if change == "risk":
            variant["risk"]["max_drawdown"] = "0.1"
        elif change == "window":
            variant["end_at"] = (plans._instant(variant["end_at"]) + timedelta(days=1)).isoformat()
        elif change == "evaluation":
            variant["evaluation"]["min_opportunities"] += 1
        else:
            variant["promotion_id"] = "2" * 64
        assert plans._strategy_identity(variant, identity["account"]) != original
