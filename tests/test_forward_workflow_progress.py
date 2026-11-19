from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Barrier, RLock
from types import SimpleNamespace

import pytest
from test_forward_cycle_registry import rig as rig

from fund_research import forward_workflow_progress as progress


@pytest.fixture
def run_context(tmp_path, monkeypatch):
    class Clock:
        value = datetime(2026, 11, 19, 12, 30, tzinfo=timezone.utc)

        def __call__(self):
            return self.value

    clock = Clock()
    ledger = SimpleNamespace(lock=RLock())
    session = SimpleNamespace(
        root=tmp_path, lock=RLock(), ledger=ledger, clock=clock, funds={"003096": {}, "022653": {}}
    )
    context = {
        "funds": {"003096": {}, "022653": {}},
        "deadline": (clock.value + timedelta(minutes=15)).isoformat(),
        "target_nav_date": "2026-11-20",
    }
    monkeypatch.setattr(
        progress.forward_cycle_registry,
        "read_cycle",
        lambda _ledger, cycle_id: {"context": context} if cycle_id == "cycle" else None,
    )
    return session, clock, context


def forecast(session):
    return progress.start_run(session, kind="forecast", slot="2026-11-19-2030", cycle_id="cycle")


def test_per_fund_stages_preserve_declarations_and_idempotency(run_context):
    session, _, _ = run_context
    run = forecast(session)
    assert forecast(session)["created"] is False
    run_id = run["run_id"]
    first = progress.start_stage(
        session, run_id, stage="prediction", fund_code="003096", attempt_key="a"
    )
    assert first["created"] is True
    assert (
        progress.start_stage(
            session, run_id, stage="prediction", fund_code="003096", attempt_key="a"
        )["created"]
        is False
    )
    with pytest.raises(ValueError, match="unfinished"):
        progress.start_stage(
            session, run_id, stage="prediction", fund_code="003096", attempt_key="b"
        )
    done = progress.finish_stage(
        session,
        run_id,
        stage="prediction",
        fund_code="003096",
        attempt_key="a",
        outcome="success",
        refs={"prediction_id": "p"},
    )
    assert done["created"] is True
    assert (
        progress.finish_stage(
            session,
            run_id,
            stage="prediction",
            fund_code="003096",
            attempt_key="a",
            outcome="success",
            refs={"prediction_id": "p"},
        )["created"]
        is False
    )
    with pytest.raises(ValueError, match="conflicts"):
        progress.finish_stage(
            session,
            run_id,
            stage="prediction",
            fund_code="003096",
            attempt_key="a",
            outcome="failed",
        )
    result = progress.inspect_run(session, run_id)
    assert result["cycle_status"] == "verified"
    assert result["stages"][0]["evidence_status"] == "caller_declared"
    assert result["stages"][0]["timing"] == "on_time"
    assert result["independent_time_authentication"] == "unknown"
    assert (
        next(
            x
            for x in result["next_steps"]
            if x["stage"] == "prediction" and x["fund_code"] == "003096"
        )["recommendation"]
        == "verify_business_result"
    )
    assert (
        next(
            x
            for x in result["next_steps"]
            if x["stage"] == "prediction" and x["fund_code"] == "022653"
        )["state"]
        == "missing"
    )


def test_interrupted_order_stays_unknown_and_does_not_auto_retry(run_context):
    session, _, _ = run_context
    run_id = forecast(session)["run_id"]
    progress.start_stage(
        session, run_id, stage="application", fund_code="003096", attempt_key="first"
    )
    result = progress.inspect_run(session, run_id)
    assert result["unfinished"][0]["outcome"] == "unknown"
    assert (
        next(
            x
            for x in result["next_steps"]
            if x["stage"] == "application" and x["fund_code"] == "003096"
        )["recommendation"]
        == "inspect_before_retry"
    )
    with pytest.raises(ValueError, match="unfinished"):
        progress.start_stage(
            session, run_id, stage="application", fund_code="003096", attempt_key="second"
        )


def test_deadline_never_backdates_missing_or_late_results(run_context):
    session, clock, context = run_context
    run_id = forecast(session)["run_id"]
    progress.start_stage(session, run_id, stage="prediction", fund_code="003096", attempt_key="a")
    clock.value = datetime.fromisoformat(context["deadline"]) + timedelta(seconds=1)
    assert forecast(session)["created"] is False
    with pytest.raises(ValueError, match="deadline"):
        progress.start_stage(
            session, run_id, stage="application", fund_code="003096", attempt_key="a"
        )
    progress.finish_stage(
        session, run_id, stage="prediction", fund_code="003096", attempt_key="a", outcome="success"
    )
    result = progress.inspect_run(session, run_id)
    assert result["stages"][0]["timing"] == "late"
    assert (
        next(
            x
            for x in result["next_steps"]
            if x["stage"] == "prediction" and x["fund_code"] == "022653"
        )["state"]
        == "expired_missing"
    )


def test_clock_rollback_and_cycle_change_fail_closed(run_context):
    session, clock, context = run_context
    run_id = forecast(session)["run_id"]
    clock.value -= timedelta(seconds=1)
    with pytest.raises(ValueError, match="clock"):
        progress.start_stage(session, run_id, stage="collection", attempt_key="a")
    clock.value += timedelta(seconds=2)
    context["target_nav_date"] = "2026-11-23"
    with pytest.raises(ValueError, match="cycle identity changed"):
        progress.start_stage(session, run_id, stage="collection", attempt_key="a")
    assert progress.inspect_run(session, run_id)["cycle_status"] == "unknown"


def test_concurrent_same_stage_has_one_attempt(run_context):
    session, _, _ = run_context
    run_id = forecast(session)["run_id"]
    barrier = Barrier(2)
    other = SimpleNamespace(
        root=session.root,
        lock=RLock(),
        ledger=SimpleNamespace(lock=RLock()),
        clock=session.clock,
        funds=session.funds,
    )

    def worker(key):
        barrier.wait(timeout=5)
        try:
            return progress.start_stage(
                session if key == "a" else other,
                run_id,
                stage="application",
                fund_code="003096",
                attempt_key=key,
            )
        except ValueError as exc:
            return str(exc)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(worker, ("a", "b")))
    assert sum(isinstance(result, dict) and result["created"] for result in results) == 1
    assert sum(isinstance(result, str) and "unfinished" in result for result in results) == 1
    assert len(progress.inspect_run(session, run_id)["stages"]) == 1


def test_refresh_progress_covers_alert_and_unfinished(run_context):
    session, _, _ = run_context
    run_id = progress.start_run(session, kind="refresh", slot="2026-11-19-2230")["run_id"]
    for stage in ("refresh", "shadow", "research", "alert"):
        progress.start_stage(session, run_id, stage=stage, attempt_key="a")
        progress.finish_stage(
            session, run_id, stage=stage, attempt_key="a", outcome="missing", detail="not available"
        )
    result = progress.inspect_run(session, run_id)
    assert {x["stage"] for x in result["next_steps"]} == {"refresh", "shadow", "research", "alert"}
    assert all(x["recommendation"] == "inspect_before_retry" for x in result["next_steps"])
    with pytest.raises(ValueError, match="stage does not match"):
        progress.start_stage(
            session, run_id, stage="prediction", fund_code="003096", attempt_key="bad"
        )


def test_retry_requires_explicit_declared_recovery_evidence(run_context):
    session, _, _ = run_context
    run_id = forecast(session)["run_id"]
    progress.start_stage(
        session, run_id, stage="application", fund_code="003096", attempt_key="first"
    )
    progress.finish_stage(
        session,
        run_id,
        stage="application",
        fund_code="003096",
        attempt_key="first",
        outcome="unknown",
        detail="response lost",
    )
    with pytest.raises(ValueError, match="recovery assessment"):
        progress.start_stage(
            session, run_id, stage="application", fund_code="003096", attempt_key="second"
        )
    recovery = {"assessment": "same_idempotent_request", "reference": "verified-request-identity"}
    progress.start_stage(
        session,
        run_id,
        stage="application",
        fund_code="003096",
        attempt_key="second",
        recovery=recovery,
    )
    row = progress.inspect_run(session, run_id)["stages"][-1]
    assert row["recovery"] == recovery
    assert row["recovery_authentication"] == "caller_declared"
    assert row["timing_authentication"] == "local_clock_commit_time_unknown"


def test_real_cycle_registry_is_rechecked_without_reading_financial_services(rig, tmp_path):
    ledger, paper, context, now = rig
    cycle = progress.forward_cycle_registry.freeze_cycle(ledger, paper, context)
    session = SimpleNamespace(
        root=tmp_path,
        lock=RLock(),
        ledger=ledger,
        clock=lambda: now[0],
        funds={code: {} for code in context["funds"]},
    )
    run = progress.start_run(
        session, kind="forecast", slot="registry-test", cycle_id=cycle["cycle_id"]
    )
    assert progress.inspect_run(session, run["run_id"])["cycle_status"] == "verified"
    from pathlib import Path

    Path(context["snapshot_path"]).write_text("modified fixture", encoding="utf-8")
    assert progress.inspect_run(session, run["run_id"])["cycle_status"] == "unknown"
    with pytest.raises(ValueError):
        progress.start_stage(session, run["run_id"], stage="collection", attempt_key="a")


def test_deadline_crossed_during_validation_does_not_start_stage(run_context):
    session, clock, context = run_context
    run_id = forecast(session)["run_id"]
    deadline = datetime.fromisoformat(context["deadline"])
    observed = iter((deadline, deadline + timedelta(microseconds=1)))
    session.clock = lambda: next(observed)
    with pytest.raises(ValueError, match="deadline"):
        progress.start_stage(session, run_id, stage="collection", attempt_key="a")
    session.clock = clock
    assert progress.inspect_run(session, run_id)["stages"] == []
