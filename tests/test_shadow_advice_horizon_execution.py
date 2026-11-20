"""开发期离线检查固定期限退出写事务。"""

import inspect
import json
import sqlite3
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from test_shadow_advice_horizon_binding import bound as bound
from test_shadow_advice_horizon_exit_check import _prepared
from test_shadow_advice_horizon_protocol import configured as configured

from fund_research import provisional_paired_refresh as nav_batches
from fund_research import shadow_advice_horizon_execution as execution
from fund_research import shadow_advice_horizon_exit_check as checks
from fund_research import shadow_advice_horizon_protocol as protocols
from fund_research.paper import _offset
from fund_research.shadow import ShadowStore


def test_public_execution_waits_before_submission_window(bound):
    live, _, _, _, result = bound
    output = execution.submit_exit(live, result["binding_id"], entry_batch={}, current_batch={})
    assert output["status"] == "waiting"


def _ready(bound):
    live, clock, saved, _, entry, current = _prepared(bound)

    def tick():
        value = clock[0]
        clock[0] += timedelta(microseconds=1)
        return value

    live.clock = live.ledger.clock = live.paper.clock = tick
    return live, saved, entry, current


def test_private_transaction_creates_one_exit_and_retry_reads_it(bound):
    live, saved, entry, current = _ready(bound)
    result = execution.submit_exit(
        live, saved["binding_id"], entry_batch=entry, current_batch=current
    )
    assert result["status"] == "submitted" and result["created"]
    assert result["order_state_observation"] == {"value": "pending", "authentication": "unverified"}
    repeated = execution.submit_exit(
        live, saved["binding_id"], entry_batch=entry, current_batch=current
    )
    assert repeated["status"] == "submitted" and not repeated["created"]
    assert repeated["order_id"] == result["order_id"]


def test_exit_order_and_advice_rollback_together(bound):
    live, saved, entry, current = _ready(bound)
    original_clock = live.clock

    def interrupted():
        if inspect.currentframe().f_back.f_code.co_name == "_resolve_advice_tx":
            raise OSError("synthetic failure before commit")
        return original_clock()

    live.clock = live.ledger.clock = live.paper.clock = interrupted
    with pytest.raises(OSError, match="before commit"):
        execution._submit_exit(live, saved["binding_id"], entry_batch=entry, current_batch=current)
    live.clock = live.ledger.clock = live.paper.clock = original_clock
    scenario = saved["event"]["identity"]["binding"]["scenario_id"]
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        state = json.loads(
            db.execute("SELECT state FROM accounts WHERE id=?", (scenario,)).fetchone()[0]
        )
        assert len(state["orders"]) == len(state["advices"]) == 1
        assert (
            db.execute("SELECT count(*) FROM requests WHERE account=?", (scenario,)).fetchone()[0]
            == 1
        )
    again = execution._submit_exit(
        live, saved["binding_id"], entry_batch=entry, current_batch=current
    )
    assert again["status"] == "unknown" and again["reason"] == "exit_intent_incomplete"


def test_order_commit_without_completion_remains_unknown(bound, monkeypatch):
    live, saved, entry, current = _ready(bound)
    append = live.ledger._append

    def interrupted(name, row):
        value = append(name, row)
        if name == execution._ORDERS:
            raise OSError("synthetic failure after order commit")
        return value

    monkeypatch.setattr(live.ledger, "_append", interrupted)
    first = execution._submit_exit(
        live, saved["binding_id"], entry_batch=entry, current_batch=current
    )
    assert first["status"] == "unknown" and first["reason"] == "exit_order_observation_failed"
    monkeypatch.setattr(live.ledger, "_append", append)
    again = execution._submit_exit(
        live, saved["binding_id"], entry_batch=entry, current_batch=current
    )
    assert (
        again["status"] == "unknown" and again["reason"] == "in_process_exit_observation_uncertain"
    )
    scenario = saved["event"]["identity"]["binding"]["scenario_id"]
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        state = json.loads(
            db.execute("SELECT state FROM accounts WHERE id=?", (scenario,)).fetchone()[0]
        )
        assert len(state["orders"]) == 2


def test_changed_exit_request_invalidates_recovery(bound):
    live, saved, entry, current = _ready(bound)
    result = execution._submit_exit(
        live, saved["binding_id"], entry_batch=entry, current_batch=current
    )
    assert result["status"] == "submitted"
    scenario = saved["event"]["identity"]["binding"]["scenario_id"]
    request = f"horizon-exit:{saved['binding_id']}"
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        raw = db.execute(
            "SELECT payload FROM requests WHERE account=? AND request=?", (scenario, request)
        ).fetchone()[0]
        payload = json.loads(raw)
        payload["units"] = "999999"
        db.execute(
            "UPDATE requests SET payload=? WHERE account=? AND request=?",
            (json.dumps(payload, sort_keys=True), scenario, request),
        )
    again = execution._submit_exit(
        live, saved["binding_id"], entry_batch=entry, current_batch=current
    )
    assert again["status"] == "unknown" and again["reason"] == "order_or_request_changed"


def test_forged_paid_is_only_unverified_raw_state(bound):
    live, saved, entry, current = _ready(bound)
    result = execution._submit_exit(
        live, saved["binding_id"], entry_batch=entry, current_batch=current
    )
    scenario = saved["event"]["identity"]["binding"]["scenario_id"]
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        raw = db.execute("SELECT state FROM accounts WHERE id=?", (scenario,)).fetchone()[0]
        state = json.loads(raw)
        next(order for order in state["orders"] if order["order_id"] == result["order_id"])[
            "status"
        ] = "paid"
        db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), scenario))
    observed = execution._submit_exit(
        live, saved["binding_id"], entry_batch=entry, current_batch=current
    )
    assert observed["order_state_observation"] == {"value": "paid", "authentication": "unverified"}
    assert observed["paid_net_profit"] == "unknown"


@pytest.mark.parametrize("damage", ["deleted", "changed_probability"])
def test_changed_exit_advice_invalidates_recovery(bound, damage):
    live, saved, entry, current = _ready(bound)
    result = execution._submit_exit(
        live, saved["binding_id"], entry_batch=entry, current_batch=current
    )
    assert result["status"] == "submitted"
    scenario = saved["event"]["identity"]["binding"]["scenario_id"]
    request = f"horizon-exit:{saved['binding_id']}"
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        state = json.loads(
            db.execute("SELECT state FROM accounts WHERE id=?", (scenario,)).fetchone()[0]
        )
        if damage == "deleted":
            state["advices"] = [
                advice for advice in state["advices"] if advice["intent"]["request_id"] != request
            ]
        else:
            next(
                advice for advice in state["advices"] if advice["intent"]["request_id"] == request
            )["intent"]["probability"] = 0.123
        db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), scenario))
    observed = execution._submit_exit(
        live, saved["binding_id"], entry_batch=entry, current_batch=current
    )
    assert observed["status"] == "unknown" and observed["reason"] == "order_or_request_changed"


def test_private_exit_reaches_paid_using_existing_shadow_refresh(bound):
    live, saved, entry, current = _ready(bound)
    result = execution._submit_exit(
        live, saved["binding_id"], entry_batch=entry, current_batch=current
    )
    item = saved["event"]["identity"]["binding"]
    plan = protocols.read_historical_protocol(live, item["protocol_id"])
    policy = protocols._policy(plan["event"]["identity"]["policy"])
    rules = policy.funds[item["fund_code"]].rules
    target = datetime.fromisoformat(result["completion_event"]["identity"]["target_date"]).date()
    store = ShadowStore(live.root / "shadow.sqlite3", clock=live.clock).paper
    fixed_clock = bound[1]

    def advance(day):
        fixed_clock[0] = datetime.combine(day, time(20, 30), ZoneInfo("Asia/Shanghai"))
        batch = live._capture_refresh_history()[3]
        history = nav_batches._read_batch(live, batch, policy.funds, live.clock())[1]
        store.advance(history, record_equity=False)

    advance(target)
    mid = execution._submit_exit(
        live, saved["binding_id"], entry_batch=entry, current_batch=current
    )
    assert mid["status"] == "submitted" and mid["order_state_observation"] == {
        "value": "executed",
        "authentication": "unverified",
    }
    advance(_offset(target, rules.redemption_payment_sessions, rules))
    paid = execution._submit_exit(
        live, saved["binding_id"], entry_batch=entry, current_batch=current
    )
    assert paid["status"] == "submitted" and paid["order_state_observation"] == {
        "value": "paid",
        "authentication": "unverified",
    }
    assert paid["paid_net_profit"] == "unknown"
    assert paid["order_id"] == result["order_id"]


def test_in_memory_precheck_replacement_and_forged_lot_are_rejected(bound, monkeypatch):
    live, saved, entry, current = _ready(bound)
    item = saved["event"]["identity"]["binding"]
    scenario = item["scenario_id"]
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        state = json.loads(
            db.execute("SELECT state FROM accounts WHERE id=?", (scenario,)).fetchone()[0]
        )
        state["lots"][0]["units"] = "9999"
        db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), scenario))
    monkeypatch.setattr(
        checks.accounting,
        "precheck_entry_state",
        lambda *args, **kwargs: {"status": "verified", "units_exact": "9999"},
    )
    with pytest.raises(ValueError, match="dependency"):
        execution._submit_exit(live, saved["binding_id"], entry_batch=entry, current_batch=current)
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        state = json.loads(
            db.execute("SELECT state FROM accounts WHERE id=?", (scenario,)).fetchone()[0]
        )
    assert all(order["side"] != "sell" for order in state["orders"])


@pytest.mark.parametrize("removed", ["entry_nav", "binding_event", "plan_event"])
def test_evidence_deleted_after_order_commit_keeps_order_and_unknown(bound, monkeypatch, removed):
    live, saved, entry, current = _ready(bound)
    item = saved["event"]["identity"]["binding"]
    snapshot = Path(
        next(
            row["snapshot"]["path"]
            for row in entry["results"]
            if row["fund_code"] == item["fund_code"]
        )
    )
    append = live.ledger._append

    def remove(name, row):
        result = append(name, row)
        if name == execution._ORDERS:
            if removed == "entry_nav":
                snapshot.unlink()
            elif removed == "binding_event":
                (live.ledger.root / "shadow_advice_horizon_bindings.jsonl").unlink()
            else:
                (live.ledger.root / "shadow_advice_horizon_protocols.jsonl").unlink()
        return result

    monkeypatch.setattr(live.ledger, "_append", remove)
    first = execution._submit_exit(
        live, saved["binding_id"], entry_batch=entry, current_batch=current
    )
    assert first["status"] == "unknown" and first["reason"] == "exit_order_observation_failed"
    monkeypatch.setattr(live.ledger, "_append", append)
    again = execution._submit_exit(
        live, saved["binding_id"], entry_batch=entry, current_batch=current
    )
    assert (
        again["status"] == "unknown" and again["reason"] == "in_process_exit_observation_uncertain"
    )
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        state = json.loads(
            db.execute("SELECT state FROM accounts WHERE id=?", (item["scenario_id"],)).fetchone()[
                0
            ]
        )
    assert len([order for order in state["orders"] if order["side"] == "sell"]) == 1


def test_sync_and_uncertainty_write_failure_stays_unknown_in_process(bound, monkeypatch):
    live, saved, entry, current = _ready(bound)
    append = live.ledger._append

    def fail(name, row):
        if name == execution._ORDER_FINALS + "_sync_observations":
            append(name, row)
            raise OSError("observation failed after append")
        if name == execution._ORDER_FINALS + "_uncertainties":
            raise OSError("uncertainty write failed")
        return append(name, row)

    monkeypatch.setattr(live.ledger, "_append", fail)
    first = execution._submit_exit(
        live, saved["binding_id"], entry_batch=entry, current_batch=current
    )
    assert first["status"] == "unknown" and first["reason"] == "exit_order_observation_failed"
    monkeypatch.setattr(live.ledger, "_append", append)
    result = execution._submit_exit(
        live, saved["binding_id"], entry_batch=entry, current_batch=current
    )
    assert (
        result["status"] == "unknown"
        and result["reason"] == "in_process_exit_observation_uncertain"
    )
    assert result["final_observation_durability_authentication"] == "unknown"
