"""使用临时账本测试研究交接记录。"""

from datetime import datetime, timedelta, timezone
from hashlib import sha256

import pytest

from fund_research.ledger import Ledger
from fund_research.models import SearchRunInput
from fund_research.terra_handoff import freeze_plan, record_capture, summarize


def setup(tmp_path):
    now = datetime(2027, 1, 1, 12, tzinfo=timezone.utc)
    clock = [now]
    ledger = Ledger(tmp_path / "ledger", clock=lambda: clock[0])
    snapshot = tmp_path / "nav.csv"
    snapshot.write_bytes(b"nav")
    cycle = dict(
        base_nav_date="2027-01-01",
        target_nav_date="2027-01-04",
        deadline=(now + timedelta(minutes=15)).isoformat(),
        snapshot=str(snapshot),
        snapshot_sha256=sha256(b"nav").hexdigest(),
        frequency_method_id="frequency",
        baseline_status="ready",
        fund_rules={"003096": {}, "022653": {}, "023520": {}},
    )
    budget = dict(search=2, open=1, read=1)
    return ledger, clock, cycle, budget


def test_plan_idempotency_and_unobserved_state(tmp_path):
    ledger, clock, cycle, budget = setup(tmp_path)
    codes = list(cycle["fund_rules"])
    plan = freeze_plan(ledger, cycle=cycle, fund_codes=codes, budget=budget)
    assert freeze_plan(ledger, cycle=cycle, fund_codes=codes, budget=budget) == plan
    summary = summarize(ledger, plan["plan_id"])
    assert summary["captures"] == []
    assert all(
        f["prediction_status"] == "missing_or_ambiguous" and f["evidence_status"] == "missing"
        for f in summary["funds"].values()
    )
    assert summary["deadline_status"] == "open"
    clock[0] += timedelta(minutes=16)
    assert summarize(ledger, plan["plan_id"])["deadline_status"] == "expired"
    with pytest.raises(ValueError, match="deadline"):
        freeze_plan(ledger, cycle=cycle, fund_codes=codes, budget=budget)


def test_duplicate_content_failure_budget_and_recovery(tmp_path):
    ledger, clock, cycle, budget = setup(tmp_path)
    plan = freeze_plan(ledger, cycle=cycle, fund_codes=list(cycle["fund_rules"]), budget=budget)
    path = tmp_path / "raw.txt"
    path.write_text("重复", encoding="utf-8")

    def add(outcome, error):
        return ledger.add_search_run(
            SearchRunInput(
                provider="test",
                query="相同",
                started_at=clock[0],
                completed_at=clock[0],
                outcome=outcome,
                error=error,
                results=[],
                raw_response="重复",
            )
        )

    first, second = add("completed", None), add("failed", "offline failure")
    a = record_capture(
        ledger, plan_id=plan["plan_id"], kind="search", search_run_id=first.search_run_id, path=path
    )
    assert (
        record_capture(
            ledger,
            plan_id=plan["plan_id"],
            kind="search",
            search_run_id=first.search_run_id,
            path=path,
        )
        == a
    )
    record_capture(
        ledger,
        plan_id=plan["plan_id"],
        kind="search",
        search_run_id=second.search_run_id,
        path=path,
    )
    rows = summarize(ledger, plan["plan_id"])["captures"]
    assert len(rows) == 2 and rows[1]["error"] == "offline failure"
    with pytest.raises(ValueError, match="budget"):
        record_capture(
            ledger,
            plan_id=plan["plan_id"],
            kind="search",
            search_run_id=add("completed", None).search_run_id,
            path=path,
        )
    path.write_text("改写", encoding="utf-8")
    assert all(
        row["source_status"] == "unavailable_or_changed"
        for row in summarize(ledger, plan["plan_id"])["captures"]
    )
    with pytest.raises(ValueError, match="recorded raw response"):
        record_capture(
            ledger,
            plan_id=plan["plan_id"],
            kind="search",
            search_run_id=first.search_run_id,
            path=path,
        )


def test_cycle_snapshot_scope_and_budget_validation(tmp_path):
    ledger, _, cycle, budget = setup(tmp_path)
    with pytest.raises(ValueError, match="scope"):
        freeze_plan(ledger, cycle=cycle, fund_codes=["003096"], budget=budget)
    with pytest.raises(ValueError, match="budget"):
        freeze_plan(
            ledger,
            cycle=cycle,
            fund_codes=list(cycle["fund_rules"]),
            budget={**budget, "search": True},
        )
    Path = __import__("pathlib").Path
    Path(cycle["snapshot"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="snapshot"):
        freeze_plan(ledger, cycle=cycle, fund_codes=list(cycle["fund_rules"]), budget=budget)


def test_late_and_kind_are_not_assumed(tmp_path):
    ledger, clock, cycle, budget = setup(tmp_path)
    plan = freeze_plan(ledger, cycle=cycle, fund_codes=list(cycle["fund_rules"]), budget=budget)
    clock[0] += timedelta(minutes=16)
    raw = tmp_path / "raw"
    raw.write_text("x")
    run = ledger.add_search_run(
        SearchRunInput(
            provider="test",
            query="q",
            started_at=clock[0],
            completed_at=clock[0],
            outcome="completed",
            results=[],
            raw_response="x",
            parameters={"search_query": [{"q": "q"}]},
        )
    )
    with pytest.raises(ValueError, match="kind"):
        record_capture(
            ledger, plan_id=plan["plan_id"], kind="open", search_run_id=run.search_run_id, path=raw
        )
    row = record_capture(
        ledger, plan_id=plan["plan_id"], kind="search", search_run_id=run.search_run_id, path=raw
    )
    assert row["temporal_status"] == "late"
    assert summarize(ledger, plan["plan_id"])["budget_scope"] == "recorded_calls_only"


def test_cycle_and_snapshot_are_rechecked(tmp_path, monkeypatch):
    import json

    import fund_research.terra_handoff as handoff

    ledger, _, cycle, budget = setup(tmp_path)
    cycle_path = tmp_path / "cycle.json"
    cycle_path.write_text(json.dumps(cycle))
    original = handoff._sources_match

    def swap(plan):
        Path = __import__("pathlib").Path
        Path(cycle["snapshot"]).write_bytes(b"changed")
        return original(plan)

    monkeypatch.setattr(handoff, "_sources_match", swap)
    with pytest.raises(ValueError, match="changed"):
        freeze_plan(
            ledger,
            cycle=cycle,
            fund_codes=list(cycle["fund_rules"]),
            budget=budget,
            cycle_path=cycle_path,
        )
    assert ledger._read("terra_handoff_plans") == []
    monkeypatch.setattr(handoff, "_sources_match", original)
    __import__("pathlib").Path(cycle["snapshot"]).write_bytes(b"nav")
    plan = freeze_plan(
        ledger,
        cycle=cycle,
        fund_codes=list(cycle["fund_rules"]),
        budget=budget,
        cycle_path=cycle_path,
    )
    assert summarize(ledger, plan["plan_id"])["cycle_source_status"] == "matching_caller_declared"
    cycle_path.write_text("{}")
    report = summarize(ledger, plan["plan_id"])
    assert report["cycle_source_status"] == report["snapshot_status"] == "unknown"


def test_capture_recorded_after_deadline_and_old_row_summary(tmp_path):
    ledger, clock, cycle, budget = setup(tmp_path)
    plan = freeze_plan(ledger, cycle=cycle, fund_codes=list(cycle["fund_rules"]), budget=budget)
    raw = tmp_path / "raw"
    raw.write_text("abc")
    run = ledger.add_search_run(
        SearchRunInput(
            provider="fixture",
            query="q",
            parameters={"search_query": [{"q": "q"}]},
            started_at=clock[0],
            completed_at=clock[0],
            outcome="completed",
            results=[],
            raw_response="abc",
        )
    )
    clock[0] += timedelta(minutes=16)
    result = record_capture(
        ledger, plan_id=plan["plan_id"], kind="search", search_run_id=run.search_run_id, path=raw
    )
    assert result["temporal_status"] == "late"
    assert (
        record_capture(
            ledger,
            plan_id=plan["plan_id"],
            kind="search",
            search_run_id=run.search_run_id,
            path=raw,
        )
        == result
    )
    report = summarize(ledger, plan["plan_id"])
    assert report["captures"][0]["effective_temporal_status"] == "late"


def test_capture_source_mutation_before_append(tmp_path, monkeypatch):
    from pathlib import Path

    ledger, clock, cycle, budget = setup(tmp_path)
    plan = freeze_plan(ledger, cycle=cycle, fund_codes=list(cycle["fund_rules"]), budget=budget)
    raw = tmp_path / "raw"
    raw.write_text("abc")
    run = ledger.add_search_run(
        SearchRunInput(
            provider="fixture",
            query="q",
            started_at=clock[0],
            completed_at=clock[0],
            outcome="completed",
            results=[],
            raw_response="abc",
        )
    )
    original = Path.read_bytes

    def replace(path):
        data = original(path)
        if path == raw:
            path.write_text("changed")
        return data

    monkeypatch.setattr(Path, "read_bytes", replace)
    with pytest.raises(ValueError, match="source changed"):
        record_capture(
            ledger,
            plan_id=plan["plan_id"],
            kind="search",
            search_run_id=run.search_run_id,
            path=raw,
        )
    assert ledger._read("terra_handoff_captures") == []


def test_retry_capture_source_mutation_is_rejected(tmp_path, monkeypatch):
    from pathlib import Path

    ledger, clock, cycle, budget = setup(tmp_path)
    plan = freeze_plan(ledger, cycle=cycle, fund_codes=list(cycle["fund_rules"]), budget=budget)
    raw = tmp_path / "raw"
    raw.write_text("abc")
    run = ledger.add_search_run(
        SearchRunInput(
            provider="fixture",
            query="q",
            started_at=clock[0],
            completed_at=clock[0],
            outcome="completed",
            results=[],
            raw_response="abc",
        )
    )
    record_capture(
        ledger, plan_id=plan["plan_id"], kind="search", search_run_id=run.search_run_id, path=raw
    )
    original = Path.read_bytes

    def replace(path):
        data = original(path)
        if path == raw:
            path.write_text("changed")
        return data

    monkeypatch.setattr(Path, "read_bytes", replace)
    with pytest.raises(ValueError, match="source changed"):
        record_capture(
            ledger,
            plan_id=plan["plan_id"],
            kind="search",
            search_run_id=run.search_run_id,
            path=raw,
        )
    assert len(ledger._read("terra_handoff_captures")) == 1
