"""仅以临时合成专库验证双臂事务和恢复。"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest
from test_paired_portfolio_protocol import protocol

from fund_research import paired_atomic_synthetic as paired
from fund_research import paired_store
from fund_research.paper import PaperStore


def fixture(tmp_path):
    path = tmp_path / "paired.sqlite"
    paired_store.initialize(
        path,
        protocol=protocol(),
        protocol_event_id="synthetic:test",
        protocol_event_sha256="a" * 64,
    )
    now = [datetime(2027, 1, 4, 12, tzinfo=timezone.utc)]

    def clock():
        return now[0]

    actions = {}
    for arm in ("baseline", "candidate"):
        actions[arm] = dict(
            intent=dict(
                request_id=arm,
                fund_code="003096",
                prediction_id="synthetic-p",
                execution_date="2027-01-05",
                deadline=(now[0] + timedelta(minutes=5)).isoformat(),
                probability=0.6,
                action="buy",
            ),
            amount="100",
            units=None,
        )
    return path, now, clock, actions


def test_atomic_concurrent_commit_and_retry_after_deadline(tmp_path):
    path, now, clock, actions = fixture(tmp_path)
    plan = paired.freeze(path, actions=actions, clock=clock)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(lambda _: paired.commit(path, plan_id=plan["plan_id"], clock=clock), range(2))
        )
    assert sorted(r["created"] for r in results) == [False, True]
    assert all(not r["execution_authorized"] for r in results)
    now[0] += timedelta(minutes=10)
    assert not paired.commit(path, plan_id=plan["plan_id"], clock=clock)["created"]
    assert all(len(s["orders"]) == 1 for s in paired_store.inspect(path)["accounts"].values())


def test_failure_and_insufficient_cash_roll_back_both(tmp_path):
    path, _, clock, actions = fixture(tmp_path)
    actions["candidate"]["amount"] = "999999"
    plan = paired.freeze(path, actions=actions, clock=clock)
    with pytest.raises(ValueError, match="insufficient cash"):
        paired.commit(path, plan_id=plan["plan_id"], clock=clock)
    assert all(
        not s["orders"] and not s.get("advices")
        for s in paired_store.inspect(path)["accounts"].values()
    )


def test_deadline_during_processing_rolls_back(tmp_path, monkeypatch):
    path, now, clock, actions = fixture(tmp_path)
    plan = paired.freeze(path, actions=actions, clock=clock)
    original = PaperStore._resolve_advice_tx

    def advance(*args, **kwargs):
        result = original(*args, **kwargs)
        if args[2].endswith("baseline"):
            now[0] += timedelta(minutes=6)
        return result

    monkeypatch.setattr(PaperStore, "_resolve_advice_tx", advance)
    with pytest.raises(ValueError, match="deadline"):
        paired.commit(path, plan_id=plan["plan_id"], clock=clock)
    assert all(not s["orders"] for s in paired_store.inspect(path)["accounts"].values())


def test_identity_and_missing_plan_refused(tmp_path):
    path, _, clock, actions = fixture(tmp_path)
    with pytest.raises(ValueError, match="frozen plan"):
        paired.commit(path, plan_id="missing", clock=clock)
    other = tmp_path / "non_synthetic.sqlite"
    paired_store.initialize(
        other, protocol=protocol(), protocol_event_id="real", protocol_event_sha256="a" * 64
    )
    with pytest.raises(ValueError, match="synthetic"):
        paired.freeze(other, actions=actions, clock=clock)


def test_conflicting_pair_rejected(tmp_path):
    path, _, clock, actions = fixture(tmp_path)
    actions["candidate"]["intent"]["prediction_id"] = "different"
    with pytest.raises(ValueError, match="identity mismatch"):
        paired.freeze(path, actions=actions, clock=clock)


def test_injected_second_arm_failure_rolls_back(tmp_path, monkeypatch):
    path, _, clock, actions = fixture(tmp_path)
    plan = paired.freeze(path, actions=actions, clock=clock)
    original = PaperStore._submit_order_tx

    def fail(store, db, account_id, *args, **kwargs):
        if account_id.endswith("candidate"):
            raise RuntimeError("synthetic interruption")
        return original(store, db, account_id, *args, **kwargs)

    monkeypatch.setattr(PaperStore, "_submit_order_tx", fail)
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        paired.commit(path, plan_id=plan["plan_id"], clock=clock)
    assert all(
        not s["orders"] and not s.get("advices")
        for s in paired_store.inspect(path)["accounts"].values()
    )


def test_pair_probability_mismatch_rejected(tmp_path):
    path, _, clock, actions = fixture(tmp_path)
    actions["candidate"]["intent"]["probability"] = 0.7
    with pytest.raises(ValueError, match="identity mismatch"):
        paired.freeze(path, actions=actions, clock=clock)


def test_commit_rechecks_frozen_probabilities(tmp_path):
    import json
    import sqlite3

    path, _, clock, actions = fixture(tmp_path)
    plan = paired.freeze(path, actions=actions, clock=clock)
    with sqlite3.connect(path) as db:
        payload = json.loads(db.execute("SELECT payload FROM paired_synthetic_plans").fetchone()[0])
        payload["actions"]["candidate"]["intent"]["probability"] = 0.7
        altered_id = paired._digest(payload)
        db.execute(
            "UPDATE paired_synthetic_plans SET id=?, payload=? WHERE id=?",
            (altered_id, json.dumps(payload), plan["plan_id"]),
        )
    with pytest.raises(ValueError, match="identity mismatch"):
        paired.commit(path, plan_id=altered_id, clock=clock)
    assert all(not s["orders"] for s in paired_store.inspect(path)["accounts"].values())
