"""在临时账户验证 V3 占位的时序、冲突与中断恢复。"""

import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Barrier

import pytest
import test_main_strategy_policy
from filelock import Timeout

from fund_research import forward_cycle_registry as cycles
from fund_research import main_strategy_cycle_v3 as v3
from fund_research import main_strategy_policy as plans


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    live, clock, request = test_main_strategy_policy.prepared.__wrapped__(tmp_path)
    plan = plans.register_main_strategy_plan(live, request)
    clock[0] = plans._instant(request["start_at"]) + timedelta(minutes=1)
    state = next(
        cell.cell_contents
        for cell in live.fetcher.__closure__
        if isinstance(cell.cell_contents, dict) and "last" in cell.cell_contents
    )
    state["last"] = clock[0].date()
    original = cycles.freeze_cycle

    def stop(*args, **kwargs):
        raise SystemExit("prepared v2 context")

    monkeypatch.setattr(cycles, "freeze_cycle", stop)
    with pytest.raises(SystemExit, match="prepared v2"):
        live.cycle()
    monkeypatch.setattr(cycles, "freeze_cycle", original)
    context = json.loads((live.root / "cycle-latest.json").read_text())["registry"]["context"]
    return live, clock, context, plan["event"]["record_id"]


def test_waiting_is_idempotent_and_precedes_v2_registration(prepared):
    live, clock, context, plan_id = prepared
    first = v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)
    assert first["status"] == "waiting" and first["created"]
    assert first["execution_authorized"] is False
    assert first["legacy_path_guard"] == "not_integrated"
    assert first["prior_failure_resolution_authentication"] == "unknown"
    assert first["waiting_evidence_scope"] == "currently_visible_local_records_only"
    assert v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)["created"] is False
    assert v3.read_waiting_sidecar(live, first["sidecar_id"])["status"] == "waiting"
    clock[0] += timedelta(microseconds=1)
    cycles.freeze_cycle(live.ledger, live.paper, context)
    assert v3.read_waiting_sidecar(live, first["sidecar_id"])["status"] == "waiting"
    assert not live.ledger._read("predictions")
    assert all(not live.paper.report(a, [])["orders"] for a in live.paper.accounts())


def test_same_day_conflicting_context_is_rejected(prepared):
    live, _, context, plan_id = prepared
    v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)
    changed = {**context, "method_id": "e" * 64}
    with pytest.raises(ValueError, match="already claimed"):
        v3.register_waiting_sidecar(live, context=changed, plan_id=plan_id)
    assert len(live.ledger._read(v3._EVENTS)) == 1


def test_v2_already_registered_refuses_new_sidecar(prepared):
    live, _, context, plan_id = prepared
    cycles.freeze_cycle(live.ledger, live.paper, context)
    with pytest.raises(ValueError, match="already registered"):
        v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)
    assert not live.ledger._read(v3._EVENTS)


@pytest.mark.parametrize("stage", [v3._EVENTS, v3._ACKS, v3._COMPLETIONS])
def test_interrupted_write_is_never_backfilled(prepared, monkeypatch, stage):
    live, _, context, plan_id = prepared
    original = live.ledger._append

    def interrupted(name, row):
        if name == stage:
            if stage == v3._EVENTS:
                original(name, row)
            raise OSError("interrupted")
        return original(name, row)

    monkeypatch.setattr(live.ledger, "_append", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)
    monkeypatch.setattr(live.ledger, "_append", original)
    retry = v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)
    assert retry["status"] == "unknown" and retry["execution_authorized"] is False
    assert not live.ledger._read(v3._COMPLETIONS)
    assert not live.ledger._read("predictions")


def test_final_database_commit_past_deadline_is_unknown(prepared, monkeypatch):
    live, clock, context, plan_id = prepared
    connect = live.paper._connect

    class Connection:
        def __init__(self):
            self.db, self.commits = connect(), 0

        def __getattr__(self, name):
            return getattr(self.db, name)

        def commit(self):
            self.db.commit()
            self.commits += 1
            if self.commits == 2:
                clock[0] = plans._instant(context["deadline"])

    monkeypatch.setattr(live.paper, "_connect", Connection)
    first = v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)
    assert first["status"] == "unknown" and first["reason"] == "claim_final_commit_timing_unknown"
    monkeypatch.setattr(live.paper, "_connect", connect)
    retry = v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)
    assert retry["status"] == "unknown"
    assert not live.ledger._read(v3._COMPLETIONS)


def test_completion_sync_crossing_deadline_remains_unknown(prepared, monkeypatch):
    live, clock, context, plan_id = prepared
    append = live.ledger._append

    def crossing(name, row):
        append(name, row)
        if name == v3._COMPLETIONS:
            clock[0] = plans._instant(context["deadline"])

    monkeypatch.setattr(live.ledger, "_append", crossing)
    first = v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)
    assert first["status"] == "unknown" and first["reason"] == "completion_sync_timing_unknown"
    monkeypatch.setattr(live.ledger, "_append", append)
    assert (
        v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)["status"] == "unknown"
    )
    assert not live.ledger._read(v3._CONFIRMATIONS)


def test_final_confirmation_sync_crossing_deadline_remains_unknown(prepared, monkeypatch):
    live, clock, context, plan_id = prepared
    fsync = os.fsync
    confirmation_path = live.ledger.root / f"{v3._CONFIRMATIONS}.jsonl"
    calls = 0

    def crossing(fd):
        nonlocal calls
        if confirmation_path.exists() and os.fstat(fd).st_ino == confirmation_path.stat().st_ino:
            calls += 1
            if calls == 2:
                clock[0] = plans._instant(context["deadline"])
        return fsync(fd)

    monkeypatch.setattr(os, "fsync", crossing)
    result = v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)
    assert result["status"] == "unknown"
    assert result["reason"] == "completion_confirmation_timing_unknown"
    monkeypatch.setattr(os, "fsync", fsync)
    assert calls == 2
    assert (
        v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)["status"] == "unknown"
    )
    assert v3.read_waiting_sidecar(live, result["sidecar_id"])["status"] == "unknown"
    assert not live.ledger._read(v3._CONFIRMATION_OBSERVATIONS)


def test_final_confirmation_write_after_append_error_remains_unknown(prepared, monkeypatch):
    live, _, context, plan_id = prepared
    append = live.ledger._append

    def interrupted(name, row):
        append(name, row)
        if name == v3._CONFIRMATIONS:
            raise OSError("after confirmation append")

    monkeypatch.setattr(live.ledger, "_append", interrupted)
    with pytest.raises(OSError, match="after confirmation append"):
        v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)
    monkeypatch.setattr(live.ledger, "_append", append)
    event = live.ledger._read(v3._EVENTS)[0]
    assert (
        v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)["status"] == "unknown"
    )
    assert v3.read_waiting_sidecar(live, event["record_id"])["status"] == "unknown"
    assert not live.ledger._read(v3._CONFIRMATION_OBSERVATIONS)


def test_final_confirmation_sync_error_remains_unknown(prepared, monkeypatch):
    live, _, context, plan_id = prepared
    fsync = os.fsync
    confirmation_path = live.ledger.root / f"{v3._CONFIRMATIONS}.jsonl"
    calls = 0

    def interrupted(fd):
        nonlocal calls
        if confirmation_path.exists() and os.fstat(fd).st_ino == confirmation_path.stat().st_ino:
            calls += 1
            if calls == 2:
                raise OSError("confirmation sync failed")
        return fsync(fd)

    monkeypatch.setattr(os, "fsync", interrupted)
    with pytest.raises(OSError, match="confirmation sync failed"):
        v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)
    monkeypatch.setattr(os, "fsync", fsync)
    assert calls == 2
    event = live.ledger._read(v3._EVENTS)[0]
    assert (
        v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)["status"] == "unknown"
    )
    assert v3.read_waiting_sidecar(live, event["record_id"])["status"] == "unknown"
    assert not live.ledger._read(v3._CONFIRMATION_OBSERVATIONS)


@pytest.mark.parametrize("failure", ["cross_deadline", "write_error", "sync_error"])
def test_final_observation_write_uncertainty_is_retained(prepared, monkeypatch, failure):
    live, clock, context, plan_id = prepared
    append, fsync = live.ledger._append, os.fsync
    path = live.ledger.root / f"{v3._CONFIRMATION_OBSERVATIONS}.jsonl"
    calls = 0

    def observe(name, row):
        append(name, row)
        if name == v3._CONFIRMATION_OBSERVATIONS:
            if failure == "cross_deadline":
                clock[0] = plans._instant(context["deadline"])
            elif failure == "write_error":
                raise OSError("final observation failed after append")

    def sync(fd):
        nonlocal calls
        if path.exists() and os.fstat(fd).st_ino == path.stat().st_ino:
            calls += 1
            if failure == "sync_error" and calls == 2:
                raise OSError("final observation sync failed")
        return fsync(fd)

    monkeypatch.setattr(live.ledger, "_append", observe)
    monkeypatch.setattr(os, "fsync", sync)
    result = v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)
    assert result["status"] == "unknown" and result["uncertainty_persistence"] == "ledger"
    assert len(live.ledger._read(v3._UNCERTAINTIES)) == 1
    monkeypatch.setattr(live.ledger, "_append", append)
    monkeypatch.setattr(os, "fsync", fsync)
    assert v3.read_waiting_sidecar(live, result["sidecar_id"])["status"] == "unknown"
    assert (
        v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)["status"] == "unknown"
    )


def test_uncertainty_ledger_failure_uses_sqlite_fallback(prepared, monkeypatch):
    live, _, context, plan_id = prepared
    append = live.ledger._append

    def interrupted(name, row):
        if name == v3._UNCERTAINTIES:
            raise OSError("uncertainty ledger unavailable")
        append(name, row)
        if name == v3._CONFIRMATION_OBSERVATIONS:
            raise OSError("final observation failed after append")

    monkeypatch.setattr(live.ledger, "_append", interrupted)
    result = v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)
    assert result["status"] == "unknown" and result["uncertainty_persistence"] == "sqlite_fallback"
    monkeypatch.setattr(live.ledger, "_append", append)
    assert v3.read_waiting_sidecar(live, result["sidecar_id"])["status"] == "unknown"
    assert (
        v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)["status"] == "unknown"
    )


def test_uncertainty_both_persistence_paths_failing_is_reported(prepared, monkeypatch):
    live, _, context, plan_id = prepared
    append, connect = live.ledger._append, live.paper._connect

    def interrupted(name, row):
        if name == v3._UNCERTAINTIES:
            raise OSError("uncertainty ledger unavailable")
        append(name, row)
        if name == v3._CONFIRMATION_OBSERVATIONS:
            raise OSError("final observation failed after append")

    class Connection:
        def __init__(self):
            self.db = connect()

        def __getattr__(self, name):
            return getattr(self.db, name)

        def execute(self, statement, *args):
            if "SET state='uncertain'" in statement:
                raise sqlite3.OperationalError("uncertainty database unavailable")
            return self.db.execute(statement, *args)

    monkeypatch.setattr(live.ledger, "_append", interrupted)
    monkeypatch.setattr(live.paper, "_connect", Connection)
    result = v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)
    assert result["status"] == "unknown" and result["uncertainty_persistence"] == "unknown"
    monkeypatch.setattr(live.ledger, "_append", append)
    monkeypatch.setattr(live.paper, "_connect", connect)
    loaded = v3.read_waiting_sidecar(live, result["sidecar_id"])
    assert loaded["status"] == "waiting"
    assert loaded["prior_failure_resolution_authentication"] == "unknown"
    assert loaded["final_observation_durability_authentication"] == "unknown"
    assert loaded["execution_authorized"] is False


def test_alternate_database_connection_is_rejected(prepared, tmp_path, monkeypatch):
    live, _, context, plan_id = prepared
    alternate = tmp_path / "alternate.sqlite"
    with sqlite3.connect(live.paper.path) as source, sqlite3.connect(alternate) as target:
        source.backup(target)
    monkeypatch.setattr(live.paper, "_connect", lambda: sqlite3.connect(alternate))
    with pytest.raises(ValueError, match="database connection differs"):
        v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)
    assert not live.ledger._read(v3._EVENTS)


def test_source_helper_replacement_is_rejected(prepared, monkeypatch):
    live, _, context, plan_id = prepared
    monkeypatch.setattr(v3, "_sources", lambda: {})
    with pytest.raises(ValueError, match="loaded source differs"):
        v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)
    assert not live.ledger._read(v3._EVENTS)


def test_cycle_model_validation_replacement_is_rejected(prepared, monkeypatch):
    live, _, context, plan_id = prepared
    monkeypatch.setattr(cycles.CycleContextV2, "model_validate", classmethod(lambda cls, x: x))
    with pytest.raises(ValueError, match="model identity changed"):
        v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)
    assert not live.ledger._read(v3._EVENTS)


def test_missing_confirmation_and_changed_claim_are_unknown(prepared):
    live, _, context, plan_id = prepared
    result = v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)
    confirmation = live.ledger.root / f"{v3._CONFIRMATIONS}.jsonl"
    saved = confirmation.read_bytes()
    confirmation.unlink()
    assert v3.read_waiting_sidecar(live, result["sidecar_id"])["status"] == "unknown"
    confirmation.write_bytes(saved)
    with sqlite3.connect(live.paper.path) as db:
        original_time = db.execute(
            "SELECT created_at FROM main_strategy_cycle_v3_claims"
        ).fetchone()[0]
        db.execute(
            "UPDATE main_strategy_cycle_v3_claims SET created_at = ?",
            ("2000-01-01T00:00:00+00:00",),
        )
        db.commit()
    assert v3.read_waiting_sidecar(live, result["sidecar_id"])["status"] == "unknown"
    with sqlite3.connect(live.paper.path) as db:
        db.execute("UPDATE main_strategy_cycle_v3_claims SET created_at = ?", (original_time,))
        db.execute("UPDATE main_strategy_cycle_v3_claims SET event_sha256 = ?", ("0" * 64,))
        db.commit()
    assert v3.read_waiting_sidecar(live, result["sidecar_id"])["status"] == "unknown"


def test_same_instant_base_freeze_cannot_prove_order(prepared):
    live, _, context, plan_id = prepared
    result = v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)
    cycles.freeze_cycle(live.ledger, live.paper, context)
    loaded = v3.read_waiting_sidecar(live, result["sidecar_id"])
    assert loaded["status"] == "unknown" and loaded["reason"] == "base_cycle_order_unknown"


def test_missing_v2_before_and_after_deadline(prepared):
    live, clock, context, plan_id = prepared
    result = v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)
    assert v3.read_waiting_sidecar(live, result["sidecar_id"])["status"] == "waiting"
    clock[0] = plans._instant(context["deadline"])
    loaded = v3.read_waiting_sidecar(live, result["sidecar_id"])
    assert loaded["status"] == "unknown"
    assert loaded["reason"] == "base_cycle_missing_after_deadline"
    retry = v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)
    assert retry["status"] == "unknown" and retry["reason"] == loaded["reason"]
    assert not live.ledger._read(cycles._EVENTS)


def test_competing_calls_share_one_reservation(prepared):
    live, _, context, plan_id = prepared
    barrier = Barrier(2)

    def attempt():
        barrier.wait(timeout=5)
        try:
            return v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)
        except Timeout:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(attempt), pool.submit(attempt)]
        results = [item.result(timeout=30) for item in futures]
    completed = [row for row in results if row is not None]
    assert completed and all(row["status"] == "waiting" for row in completed)
    assert sum(row["created"] for row in completed) == 1
    assert not v3.register_waiting_sidecar(live, context=context, plan_id=plan_id)["created"]
    assert len(live.ledger._read(v3._EVENTS)) == 1
