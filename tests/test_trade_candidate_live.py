"""隔离 Ledger 测试暂定候选包装的冻结、锁与失效边界。"""

import threading
from copy import deepcopy
from datetime import datetime, timezone

import pytest
import test_live
from test_trade_candidate_selection import POLICY, make_run

from fund_research import trade_candidate_live as live_selector
from fund_research import trade_research

rig = test_live.rig


def setup_run(live, clock, monkeypatch):
    run, payload, events = make_run()
    clock[0] = datetime(2027, 1, 2, tzinfo=timezone.utc)
    for event in events:
        event["previous_event_id"] = None
    run["identity"]["method_sha256"] = trade_research._LOADED_METHOD_SHA256
    run["run_id"] = trade_research._digest(run["identity"])
    run["result"]["case_input_manifest"] = dict(
        generated_at=payload["generated_at"],
        event_ids=[e["event_id"] for e in events],
        input_sha256=trade_research._digest(payload),
    )
    run["result_sha256"] = trade_research._digest(run["result"])
    run.update(attempt=1, event_id="research-1")
    with live.ledger.lock:
        for event in events:
            live.ledger._append("trade_case_archive", event)
        live.ledger._append("trade_research", run)
    monkeypatch.setattr(
        live_selector, "build_live_trade_cases", lambda session, accounts: deepcopy(payload)
    )
    return run, payload, events


def test_current_completed_and_stale(rig, monkeypatch):
    live, clock, _ = rig
    run, payload, events = setup_run(live, clock, monkeypatch)
    result = live_selector.plan_live_candidate(live, run["run_id"], POLICY)
    assert result["selected"] == "numeric_logistic" and result["research_event_id"] == "research-1"
    stale = dict(run, event_id="research-2", attempt=2, status="stale")
    with live.ledger.lock:
        live.ledger._append("trade_research", stale)
    result = live_selector.plan_live_candidate(live, run["run_id"], POLICY)
    assert result["selected"] == "baseline" and "not completed" in result["reasons"][0]


def test_sources_and_manifest_failure_fallback(rig, monkeypatch):
    live, clock, _ = rig
    run, payload, events = setup_run(live, clock, monkeypatch)
    modified = deepcopy(payload)
    modified["cases"][0]["label"] = "zero"
    monkeypatch.setattr(live_selector, "build_live_trade_cases", lambda *args: modified)
    result = live_selector.plan_live_candidate(live, run["run_id"], POLICY)
    assert result["selected"] == "baseline" and "changed" in result["reasons"][0]


def test_selection_is_unlocked_and_concurrent_stale_invalidates(rig, monkeypatch):
    live, clock, _ = rig
    run, payload, events = setup_run(live, clock, monkeypatch)
    entered, release = threading.Event(), threading.Event()
    original = live_selector.trade_candidate_selection.plan_candidate

    def slow(run_input, *args):
        if run_input:
            entered.set()
            assert release.wait(5)
        return original(run_input, *args)

    monkeypatch.setattr(live_selector.trade_candidate_selection, "plan_candidate", slow)
    output, errors = [], []

    def worker():
        try:
            output.append(live_selector.plan_live_candidate(live, run["run_id"], POLICY))
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=worker)
    thread.start()
    try:
        assert entered.wait(5)
        with live.lock:
            with live.ledger.lock:
                live.ledger._append(
                    "trade_research", dict(run, event_id="research-2", attempt=2, status="stale")
                )
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive() and not errors
    assert output[0]["selected"] == "baseline" and output[0]["status"] == "provisional"


def test_future_case_event_and_missing_database_fail_closed(rig, monkeypatch):
    import os

    live, clock, _ = rig
    run, payload, events = setup_run(live, clock, monkeypatch)
    clock[0] = datetime(2027, 1, 1, 0, 0, 2, tzinfo=timezone.utc)
    result = live_selector.plan_live_candidate(live, run["run_id"], POLICY)
    assert result["selected"] == "baseline" and "time invalid" in result["reasons"][0]
    from fund_research.trade_cases import build_live_trade_cases

    monkeypatch.setattr(live_selector, "build_live_trade_cases", build_live_trade_cases)
    clock[0] = datetime(2027, 1, 2, tzinfo=timezone.utc)
    os.unlink(live.paper.path)
    result = live_selector.plan_live_candidate(live, run["run_id"], POLICY)
    assert result["selected"] == "baseline" and not os.path.exists(live.paper.path)


@pytest.mark.parametrize("damage", ["change", "delete"])
def test_real_account_archive_source_changes_during_selection(rig, monkeypatch, damage):
    from test_trade_research import _completed_fixture

    import fund_research.trade_research as research

    live, clock, market = rig
    source, _, buy = _completed_fixture(live, clock, market)

    def fake_development(data, **kwargs):
        return dict(
            evaluation_mode="development_only",
            preparation_status="ready",
            input_sha256=trade_research._digest(data),
            baseline={"status": "ok"},
            candidates={"model": {"status": "ok"}},
        )

    monkeypatch.setattr(research.trade_training, "evaluate_trade_candidates", fake_development)
    run = research.research_live_trade_cases(live, ["frequency"])
    assert run["status"] == "completed"
    with live.paper._connect() as db:
        before = live.paper._load(db, "frequency")["orders"]
    original = live_selector.trade_candidate_selection.plan_candidate

    def scoring(run_input, policy, cases, events):
        if not run_input:
            return original(run_input, policy, cases, events)
        assert any(
            c["buy_order_id"] == buy["order_id"]
            and c["status"] == "unresolved"
            and c["reasons"] == ["coverage_verification_unavailable"]
            for c in cases["cases"]
        )
        if damage == "change":
            source.write_text("changed")
        else:
            source.unlink()
        return dict(
            evaluation_mode="development_only",
            status="provisional",
            selected="model",
            reasons=[],
            candidates={},
        )

    monkeypatch.setattr(live_selector.trade_candidate_selection, "plan_candidate", scoring)
    result = live_selector.plan_live_candidate(live, run["run_id"], POLICY)
    assert result["selected"] == "baseline"
    assert "changed" in result["reasons"][0]
    with live.paper._connect() as db:
        assert live.paper._load(db, "frequency")["orders"] == before
