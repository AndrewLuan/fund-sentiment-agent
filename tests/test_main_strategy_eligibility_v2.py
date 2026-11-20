"""离线验证资格事件的完成证明、数据变动及截止边界。"""

import json
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from threading import RLock
from types import SimpleNamespace

from fund_research import main_strategy_eligibility_v2 as receipt
from fund_research.ledger import Ledger


def setup_case(tmp_path, monkeypatch):
    now = datetime(2026, 1, 2, tzinfo=timezone.utc)
    clock = [now]
    session = SimpleNamespace(lock=RLock(), ledger=Ledger(tmp_path), clock=lambda: clock[0])
    plan = {"start_at": (now + timedelta(days=1)).isoformat(), "evaluation_binding_id": "b"}
    state = {
        "plan_proof": {"event": {"identity": {"plan": plan}}},
        "evaluation": {
            "opportunity_coverage": {"opportunities": [{"status": "completed"}]},
            "terminal": {"arms": {}},
            "thresholds": {},
            "metrics": {},
            "input_snapshot_sha256": "a" * 64,
        },
        "evaluation_sha256": "digest",
        "sources": {"adapter": "digest"},
    }

    def snapshot(*args, allow_started=False):
        if clock[0] >= datetime.fromisoformat(plan["start_at"]) and not allow_started:
            raise ValueError("started")
        return deepcopy(state)

    monkeypatch.setattr(receipt, "_snapshot", snapshot)
    return session, clock, state


def test_receipt_revalidates_and_detects_change(tmp_path, monkeypatch):
    session, clock, state = setup_case(tmp_path, monkeypatch)
    created = receipt.record_main_strategy_eligibility(
        session, tmp_path / "pair", plan_id="p", binding_id="b"
    )
    assert created["status"] == "eligible"
    assert created["execution_authorized"] is False
    assert (
        created["final_sync_observation"]["final_sha256"]
        == created["final_observation"]["final_sha256"]
    )
    record_id = created["event"]["record_id"]
    assert (
        receipt.read_main_strategy_eligibility(session, tmp_path / "pair", record_id)["status"]
        == "eligible"
    )
    state["evaluation"]["input_snapshot_sha256"] = "b" * 64
    assert (
        receipt.read_main_strategy_eligibility(session, tmp_path / "pair", record_id)["status"]
        == "unknown"
    )
    state["evaluation"]["input_snapshot_sha256"] = "a" * 64
    clock[0] += timedelta(days=2)
    before = {p.name: p.read_bytes() for p in session.ledger.root.glob("*.jsonl")}
    assert (
        receipt.read_main_strategy_eligibility(session, tmp_path / "pair", record_id)["status"]
        == "eligible"
    )
    assert {p.name: p.read_bytes() for p in session.ledger.root.glob("*.jsonl")} == before


def test_first_registration_after_start_is_rejected(tmp_path, monkeypatch):
    session, clock, _ = setup_case(tmp_path, monkeypatch)
    clock[0] += timedelta(days=2)
    result = receipt.record_main_strategy_eligibility(
        session, tmp_path / "pair", plan_id="p", binding_id="b"
    )
    assert result["status"] == "unknown"
    assert not session.ledger._read(receipt._EVENTS)


def test_started_read_rejects_sync_at_deadline(tmp_path, monkeypatch):
    session, clock, state = setup_case(tmp_path, monkeypatch)
    saved = receipt.record_main_strategy_eligibility(
        session, tmp_path / "pair", plan_id="p", binding_id="b"
    )
    assert saved["status"] == "eligible"
    path = session.ledger.root / f"{receipt._FINALS}_sync_observations.jsonl"
    sync = json.loads(path.read_text())
    sync["observed_at"] = state["plan_proof"]["event"]["identity"]["plan"]["start_at"]
    sync["sync_observation_sha256"] = receipt.directories._digest(
        {key: value for key, value in sync.items() if key != "sync_observation_sha256"}
    )
    path.write_text(json.dumps(sync) + "\n")
    clock[0] += timedelta(days=2)
    result = receipt.read_main_strategy_eligibility(
        session, tmp_path / "pair", saved["event"]["record_id"]
    )
    assert result["status"] == "unknown"


def test_interrupted_write_and_deadline_remain_unknown(tmp_path, monkeypatch):
    session, clock, _ = setup_case(tmp_path, monkeypatch)
    original = receipt.proofs._sync

    def interrupted(ledger, name, check):
        original(ledger, name, check)
        if name == receipt._OBSERVATIONS:
            clock[0] += timedelta(days=2)

    monkeypatch.setattr(receipt.proofs, "_sync", interrupted)
    result = receipt.record_main_strategy_eligibility(
        session, tmp_path / "pair", plan_id="p", binding_id="b"
    )
    assert result["status"] == "unknown"
    events = session.ledger._read(receipt._EVENTS)
    assert len(events) == 1
    assert (
        receipt.read_main_strategy_eligibility(session, tmp_path / "pair", events[0]["record_id"])[
            "status"
        ]
        == "unknown"
    )
    assert session.ledger._read(receipt._FINALS) == []


def test_stable_evaluation_preserves_opportunity_times():
    value = {
        "terminal": {"observed_at": "query-time", "arms": {}},
        "opportunity_coverage": {"opportunities": [{"observed_at": "evidence-time"}]},
    }
    stable = receipt._stable_evaluation(value)
    assert "observed_at" not in stable["terminal"]
    assert stable["opportunity_coverage"]["opportunities"][0]["observed_at"] == "evidence-time"
    assert value["terminal"]["observed_at"] == "query-time"


def test_snapshot_requires_frozen_identity_and_authenticated_eligible_result(tmp_path, monkeypatch):
    session, _, _ = setup_case(tmp_path, monkeypatch)
    monkeypatch.undo()
    source = {"adapter_source_sha256": "source"}
    plan = {
        "status": "waiting",
        "event": {
            "identity": {
                "plan": {"start_at": "2026-01-03T00:00:00+00:00", "evaluation_binding_id": "b"},
                "paired_identity": {"promotion": "p"},
                "adapter_identity": {"module_sha256": "source"},
            }
        },
        "observation": {},
        "final_observation": {},
        "final_sync_observation": {},
    }
    result = {
        "status": "eligible",
        "input_authentication": "local_controlled_records",
        "execution_authorized": False,
        "plan_id": "p",
        "evaluation_binding_id": "b",
        "adapter_source_sha256": "source",
        "input_snapshot_sha256": "a" * 64,
        "thresholds": {},
        "metrics": {},
        "terminal": {},
        "opportunity_coverage": {"opportunities": []},
    }
    monkeypatch.setattr(receipt, "_sources", lambda: source)
    monkeypatch.setattr(receipt, "_READER", lambda *a: deepcopy(plan))
    monkeypatch.setattr(receipt, "_ADAPTER", lambda *a, **kw: deepcopy(result))
    assert receipt._snapshot(session, tmp_path, "p", "b")["evaluation"] == result
    for key, value in (
        ("status", "waiting"),
        ("input_authentication", "unknown"),
        ("execution_authorized", True),
        ("input_snapshot_sha256", None),
        ("input_snapshot_sha256", "A" * 64),
    ):
        old = result[key]
        result[key] = value
        try:
            receipt._snapshot(session, tmp_path, "p", "b")
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted {key}={value}")
        result[key] = old
    del plan["event"]["identity"]["paired_identity"]
    try:
        receipt._snapshot(session, tmp_path, "p", "b")
    except ValueError:
        pass
    else:
        raise AssertionError("accepted missing frozen paired identity")


def test_target_date_uses_shanghai_date_for_utc_input(tmp_path, monkeypatch):
    session, _, state = setup_case(tmp_path, monkeypatch)
    state["plan_proof"]["event"]["identity"]["plan"]["start_at"] = "2026-01-02T20:00:00+00:00"
    result = receipt.record_main_strategy_eligibility(
        session, tmp_path / "pair", plan_id="p", binding_id="b"
    )
    assert result["status"] == "eligible"
    assert result["event"]["identity"]["target_date"] == "2026-01-03"
    assert (
        receipt.read_main_strategy_eligibility(
            session, tmp_path / "pair", result["event"]["record_id"]
        )["status"]
        == "eligible"
    )


def test_loaded_eligibility_function_replacement_is_rejected(monkeypatch):
    import pytest

    receipt._sources()
    monkeypatch.setattr(receipt, "_target_date", lambda _: "2026-01-01")
    with pytest.raises(ValueError, match="eligibility loaded function changed"):
        receipt._sources()
