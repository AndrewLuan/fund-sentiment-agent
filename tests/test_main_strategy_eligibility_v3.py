"""使用受控时钟和临时账本测试 V3 资格事件的时间与恢复。"""

import json
import socket
from contextlib import closing
from copy import deepcopy
from datetime import timedelta

import pytest
import test_live

from fund_research import main_strategy_eligibility_v3 as receipt
from fund_research import paired_portfolio_protocol as directories
from fund_research.paper import _instant


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic eligibility attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    session, clock, _ = test_live.rig.__wrapped__(tmp_path)
    session.initialize()
    start = (_instant(clock[0]) + timedelta(days=1)).isoformat()
    plan = {
        "status": "waiting",
        "event": {
            "identity": {
                "plan": {
                    "schema_version": "main_strategy_plan_v3",
                    "start_at": start,
                    "evaluation_binding_id": "b",
                },
                "adapter_identity": {"module_sha256": "a" * 64},
            }
        },
        "observation": {},
        "final_observation": {},
        "final_sync_observation": {},
    }
    evaluation = {
        "status": "eligible",
        "input_authentication": "local_controlled_records",
        "execution_authorized": False,
        "plan_id": "p",
        "evaluation_binding_id": "b",
        "adapter_source_sha256": "a" * 64,
        "input_snapshot_sha256": "f" * 64,
        "opportunity_coverage": {"opportunities": [{"status": "completed"}]},
        "terminal": {"arms": {}},
        "thresholds": {},
        "metrics": {},
    }
    state = {
        "plan_proof": plan,
        "evaluation": evaluation,
        "evaluation_sha256": directories._digest(evaluation),
        "sources": {"adapter_identity": {"module_sha256": "a" * 64}},
    }

    def snapshot(*args, allow_started=False):
        if _instant(clock[0]) >= _instant(start) and not allow_started:
            raise ValueError("started")
        return deepcopy(state)

    monkeypatch.setattr(receipt, "_snapshot", snapshot)
    monkeypatch.setattr(
        receipt, "_sources", lambda: {"adapter_identity": {"module_sha256": "a" * 64}}
    )
    monkeypatch.setattr(receipt, "_LOCKED_READER", lambda *_: deepcopy(plan))
    return session, clock, state


def test_eligibility_observation_and_after_start_revalidation(synthetic):
    session, clock, state = synthetic
    created = receipt.record_main_strategy_eligibility(
        session, "unused", plan_id="p", binding_id="b"
    )
    assert created["status"] == "eligible"
    assert created["execution_authorized"] is False
    record_id = created["event"]["record_id"]
    clock[0] += timedelta(days=2)
    before = {p.name: p.read_bytes() for p in session.ledger.root.glob("*.jsonl")}
    read = receipt.read_main_strategy_eligibility(session, "unused", record_id)
    assert read["status"] == "eligible"
    assert before == {p.name: p.read_bytes() for p in session.ledger.root.glob("*.jsonl")}
    state["evaluation"]["input_snapshot_sha256"] = "e" * 64
    assert (
        receipt.read_main_strategy_eligibility(session, "unused", record_id)["status"] == "unknown"
    )


def test_held_database_inspection_cannot_authorize(synthetic):
    session, clock, _ = synthetic
    created = receipt.record_main_strategy_eligibility(
        session, "unused", plan_id="p", binding_id="b"
    )
    assert created["status"] == "eligible"
    clock[0] += timedelta(days=2)
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        with closing(session.paper._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            result = receipt.inspect_eligibility_locked(
                session, db, created["event"]["record_id"], clock[0], check
            )
            assert result["status"] == "waiting"
            assert result["reason"] == "full_comparison_revalidation_required"
            assert result["execution_authorized"] is False
            db.rollback()


def test_incomplete_and_late_observations_remain_unknown(synthetic):
    session, clock, _ = synthetic
    created = receipt.record_main_strategy_eligibility(
        session, "unused", plan_id="p", binding_id="b"
    )
    assert created["status"] == "eligible"
    path = session.ledger.root / f"{receipt._FINALS}_sync_observations.jsonl"
    sync = json.loads(path.read_text())
    sync["observed_at"] = created["event"]["identity"]["decision"]["deadline"]
    sync["sync_observation_sha256"] = directories._digest(
        {k: v for k, v in sync.items() if k != "sync_observation_sha256"}
    )
    path.write_text(json.dumps(sync) + "\n")
    clock[0] += timedelta(days=2)
    result = receipt.read_main_strategy_eligibility(
        session, "unused", created["event"]["record_id"]
    )
    assert result["status"] == "unknown"


def test_started_window_cannot_create_new_qualification(synthetic):
    session, clock, _ = synthetic
    clock[0] += timedelta(days=2)
    result = receipt.record_main_strategy_eligibility(
        session, "unused", plan_id="p", binding_id="b"
    )
    assert result["status"] == "unknown"
    assert session.ledger._read(receipt._EVENTS) == []
