"""使用合成时钟和临时账本验证广域采集的派发、汇合与截止时间。"""

import json
from datetime import timedelta

import pytest
from test_terra_handoff import setup

from fund_research.collection_dispatch import (
    freeze_dispatch,
    record_worker_result,
    summarize_dispatch,
)
from fund_research.collection_report_diagnostics import summarize_with_report_status
from fund_research.models import SearchRunInput
from fund_research.terra_handoff import freeze_plan, record_capture


def make_plan(tmp_path):
    ledger, clock, cycle, budget = setup(tmp_path)
    handoff = freeze_plan(ledger, cycle=cycle, fund_codes=list(cycle["fund_rules"]), budget=budget)
    root = tmp_path / "raw"
    workers = [
        dict(
            worker_id="a",
            scope="市场和财经媒体，可扩展来源",
            output_dir=str(root / "a"),
            budget=dict(search=1, open=1, read=0),
        ),
        dict(
            worker_id="b",
            scope="社区和其他来源",
            output_dir=str(root / "b"),
            budget=dict(search=1, open=0, read=1),
        ),
    ]
    args = dict(
        handoff_plan_id=handoff["plan_id"],
        output_root=root,
        join_deadline=clock[0] + timedelta(minutes=5),
        information_cutoff=clock[0] + timedelta(minutes=10),
        workers=workers,
    )
    return ledger, clock, handoff, args


def capture(ledger, clock, handoff, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text("重复表达", encoding="utf-8")
    run = ledger.add_search_run(
        SearchRunInput(
            provider="synthetic",
            query="同一话题",
            started_at=clock[0],
            completed_at=clock[0],
            outcome="completed",
            results=[],
            raw_response="重复表达",
            parameters={"search_query": [{"q": "同一话题"}]},
        )
    )
    record_capture(
        ledger,
        plan_id=handoff["plan_id"],
        kind="search",
        search_run_id=run.search_run_id,
        path=path,
    )
    return str(run.search_run_id)


def test_plan_limits_worker_budgets_and_unique_directories(tmp_path):
    ledger, clock, _, args = make_plan(tmp_path)
    plan = freeze_dispatch(ledger, **args)
    assert freeze_dispatch(ledger, **args) == plan
    assert all(worker["requested_model"] == "gpt-6.1-terra" for worker in plan["workers"])
    assert all(worker["requested_reasoning_effort"] == "medium" for worker in plan["workers"])
    summary = summarize_with_report_status(ledger, plan["dispatch_id"])
    assert all(item["status"] == "awaiting_or_unreported" for item in summary["workers"])
    assert all(item["usage"]["search"] is None for item in summary["workers"])
    bad = make_plan(tmp_path / "overbudget")
    bad[3]["workers"][0]["budget"]["search"] = 2
    with pytest.raises(ValueError, match="exceed"):
        freeze_dispatch(bad[0], **bad[3])
    bad = make_plan(tmp_path / "overlap")
    bad[3]["workers"][1]["output_dir"] = bad[3]["workers"][0]["output_dir"]
    with pytest.raises(ValueError, match="disjoint"):
        freeze_dispatch(bad[0], **bad[3])
    clock[0] += timedelta(minutes=5)
    assert freeze_dispatch(ledger, **args) == plan


def test_expired_new_plan_and_clock_rollback_are_rejected(tmp_path):
    ledger, clock, _, args = make_plan(tmp_path)
    clock[0] += timedelta(minutes=5)
    with pytest.raises(ValueError, match="window"):
        freeze_dispatch(ledger, **args)
    clock[0] -= timedelta(minutes=6)
    with pytest.raises(ValueError, match="window"):
        freeze_dispatch(ledger, **args)


def test_duplicate_expressions_remain_separate_and_cutoff_is_distinct(tmp_path):
    ledger, clock, handoff, args = make_plan(tmp_path)
    plan = freeze_dispatch(ledger, **args)
    first = capture(ledger, clock, handoff, tmp_path / "raw/a", "1.txt")
    request = dict(
        dispatch_id=plan["dispatch_id"],
        worker_id="a",
        status="completed",
        started_at=clock[0],
        completed_at=clock[0],
        usage=dict(search=1, open=0, read=0),
        capture_ids=[first],
    )
    result = record_worker_result(ledger, **request)
    assert record_worker_result(ledger, **request) == result
    clock[0] += timedelta(minutes=5)
    timeout = record_worker_result(
        ledger,
        dispatch_id=plan["dispatch_id"],
        worker_id="b",
        status="timed_out",
        started_at=None,
        completed_at=None,
        usage=dict(search=None, open=None, read=None),
        capture_ids=[],
        error="worker did not return",
    )
    clock[0] += timedelta(minutes=6)
    second = capture(ledger, clock, handoff, tmp_path / "raw/b", "2.txt")
    late = record_worker_result(
        ledger,
        dispatch_id=plan["dispatch_id"],
        worker_id="b",
        status="completed",
        started_at=clock[0] - timedelta(minutes=11),
        completed_at=clock[0],
        usage=dict(search=1, open=0, read=0),
        capture_ids=[second],
    )
    assert late["previous_event_id"] == timeout["event_id"]
    assert first != second
    summary = summarize_with_report_status(ledger, plan["dispatch_id"])
    a, b = summary["workers"]
    assert a["captures"][0]["available_before_cutoff"] is True
    assert a["captures"][0]["worker_report_status"] == "reported_before_cutoff"
    assert b["captures"][0]["available_before_cutoff"] is False
    assert b["captures"][0]["worker_report_status"] == "reported_after_cutoff"
    assert b["result"]["completed_at"] == clock[0].isoformat()
    assert summary["information_cutoff_status"] == "passed"


def test_completed_worker_identifies_omitted_registered_capture(tmp_path):
    ledger, clock, handoff, args = make_plan(tmp_path)
    args["workers"][0]["budget"]["search"] = 2
    args["workers"][1]["budget"]["search"] = 0
    plan = freeze_dispatch(ledger, **args)
    first = capture(ledger, clock, handoff, tmp_path / "raw/a", "1.txt")
    second = capture(ledger, clock, handoff, tmp_path / "raw/a", "2.txt")
    record_worker_result(
        ledger,
        dispatch_id=plan["dispatch_id"],
        worker_id="a",
        status="completed",
        started_at=clock[0],
        completed_at=clock[0],
        usage=dict(search=2, open=0, read=0),
        capture_ids=[first],
    )
    items = {
        row["search_run_id"]: row
        for row in summarize_with_report_status(ledger, plan["dispatch_id"])["workers"][0][
            "captures"
        ]
    }
    assert items[first]["worker_report_status"] == "reported_before_cutoff"
    assert items[first]["prediction_input_status"] == "available_caller_declared"
    assert items[second]["worker_report_status"] == "unreported"
    assert items[second]["prediction_input_status"] == "unavailable"


def test_report_without_persistence_observation_is_distinct(tmp_path):
    ledger, clock, handoff, args = make_plan(tmp_path)
    plan = freeze_dispatch(ledger, **args)
    first = capture(ledger, clock, handoff, tmp_path / "raw/a", "1.txt")
    record_worker_result(
        ledger,
        dispatch_id=plan["dispatch_id"],
        worker_id="a",
        status="completed",
        started_at=clock[0],
        completed_at=clock[0],
        usage=dict(search=1, open=0, read=0),
        capture_ids=[first],
    )
    (ledger.root / "collection_dispatch_result_observations.jsonl").unlink()
    item = summarize_with_report_status(ledger, plan["dispatch_id"])["workers"][0]["captures"][0]
    assert item["worker_report_status"] == "report_observation_missing"
    assert item["prediction_input_status"] == "unavailable"


def test_failed_or_unreported_work_is_never_invented_as_zero(tmp_path):
    ledger, clock, _, args = make_plan(tmp_path)
    plan = freeze_dispatch(ledger, **args)
    row = record_worker_result(
        ledger,
        dispatch_id=plan["dispatch_id"],
        worker_id="a",
        status="failed",
        started_at=clock[0],
        completed_at=clock[0],
        usage=dict(search=None, open=None, read=None),
        capture_ids=[],
        error="capture lost",
    )
    assert row["usage"]["search"] is None
    summary = summarize_dispatch(ledger, plan["dispatch_id"])
    assert summary["workers"][0]["status"] == "failed"
    assert summary["workers"][1]["status"] == "awaiting_or_unreported"
    assert summary["workers"][1]["usage"]["search"] is None
    with pytest.raises(ValueError, match="terminal"):
        record_worker_result(
            ledger,
            dispatch_id=plan["dispatch_id"],
            worker_id="a",
            status="completed",
            started_at=clock[0],
            completed_at=clock[0],
            usage=dict(search=0, open=0, read=0),
            capture_ids=[],
        )


def test_results_cannot_claim_other_workers_calls_or_exceed_budget(tmp_path):
    ledger, clock, handoff, args = make_plan(tmp_path)
    plan = freeze_dispatch(ledger, **args)
    first = capture(ledger, clock, handoff, tmp_path / "raw/a", "1.txt")
    request = dict(
        dispatch_id=plan["dispatch_id"],
        worker_id="b",
        status="completed",
        started_at=clock[0],
        completed_at=clock[0],
        usage=dict(search=1, open=0, read=0),
        capture_ids=[first],
    )
    with pytest.raises(ValueError, match="reference"):
        record_worker_result(ledger, **request)
    request.update(worker_id="a", usage=dict(search=2, open=0, read=0))
    with pytest.raises(ValueError, match="budget"):
        record_worker_result(ledger, **request)
    request["usage"] = dict(search=0, open=0, read=0)
    with pytest.raises(ValueError, match="exceed declared"):
        record_worker_result(ledger, **request)
    request["capture_ids"] = []
    with pytest.raises(ValueError, match="exceed declared"):
        record_worker_result(ledger, **request)


def test_capture_before_dispatch_cannot_be_claimed_by_worker(tmp_path):
    ledger, clock, handoff, args = make_plan(tmp_path)
    first = capture(ledger, clock, handoff, tmp_path / "raw/a", "1.txt")
    clock[0] += timedelta(seconds=1)
    plan = freeze_dispatch(ledger, **args)
    with pytest.raises(ValueError, match="predates dispatch"):
        record_worker_result(
            ledger,
            dispatch_id=plan["dispatch_id"],
            worker_id="a",
            status="completed",
            started_at=clock[0],
            completed_at=clock[0],
            usage=dict(search=1, open=0, read=0),
            capture_ids=[first],
        )


def test_late_handoff_does_not_make_early_capture_available_at_cutoff(tmp_path):
    ledger, clock, handoff, args = make_plan(tmp_path)
    plan = freeze_dispatch(ledger, **args)
    start = clock[0]
    first = capture(ledger, clock, handoff, tmp_path / "raw/a", "1.txt")
    assert (
        summarize_dispatch(ledger, plan["dispatch_id"])["workers"][0]["captures"][0][
            "available_before_cutoff"
        ]
        is False
    )
    clock[0] += timedelta(minutes=11)
    record_worker_result(
        ledger,
        dispatch_id=plan["dispatch_id"],
        worker_id="a",
        status="completed",
        started_at=start,
        completed_at=start,
        usage=dict(search=1, open=0, read=0),
        capture_ids=[first],
    )
    result = summarize_dispatch(ledger, plan["dispatch_id"])
    assert result["workers"][0]["captures"][0]["available_before_cutoff"] is False


def test_changed_raw_bytes_invalidate_previously_available_capture(tmp_path):
    ledger, clock, handoff, args = make_plan(tmp_path)
    plan = freeze_dispatch(ledger, **args)
    first = capture(ledger, clock, handoff, tmp_path / "raw/a", "1.txt")
    record_worker_result(
        ledger,
        dispatch_id=plan["dispatch_id"],
        worker_id="a",
        status="completed",
        started_at=clock[0],
        completed_at=clock[0],
        usage=dict(search=1, open=0, read=0),
        capture_ids=[first],
    )
    (tmp_path / "raw/a/1.txt").write_text("changed", encoding="utf-8")
    item = summarize_dispatch(ledger, plan["dispatch_id"])["workers"][0]["captures"][0]
    assert item["source_status"] == "unavailable_or_changed"
    assert item["available_before_cutoff"] is False


def test_result_recorded_time_is_hashed_and_future_record_is_rejected(tmp_path):
    ledger, clock, _, args = make_plan(tmp_path)
    plan = freeze_dispatch(ledger, **args)
    record_worker_result(
        ledger,
        dispatch_id=plan["dispatch_id"],
        worker_id="a",
        status="completed",
        started_at=clock[0],
        completed_at=clock[0],
        usage=dict(search=0, open=0, read=0),
        capture_ids=[],
    )
    path = ledger.root / "collection_dispatch_results.jsonl"
    row = json.loads(path.read_text())
    row["recorded_at"] = (clock[0] + timedelta(seconds=1)).isoformat()
    path.write_text(json.dumps(row) + "\n")
    clock[0] += timedelta(seconds=2)
    with pytest.raises(ValueError, match="chain"):
        summarize_dispatch(ledger, plan["dispatch_id"])


def test_capture_registration_after_result_is_not_accepted_as_preexisting(tmp_path):
    ledger, clock, handoff, args = make_plan(tmp_path)
    plan = freeze_dispatch(ledger, **args)
    first = capture(ledger, clock, handoff, tmp_path / "raw/a", "1.txt")
    record_worker_result(
        ledger,
        dispatch_id=plan["dispatch_id"],
        worker_id="a",
        status="completed",
        started_at=clock[0],
        completed_at=clock[0],
        usage=dict(search=1, open=0, read=0),
        capture_ids=[first],
    )
    path = ledger.root / "terra_handoff_captures.jsonl"
    row = json.loads(path.read_text())
    row["recorded_at"] = (clock[0] + timedelta(seconds=1)).isoformat()
    path.write_text(json.dumps(row) + "\n")
    clock[0] += timedelta(seconds=2)
    with pytest.raises(ValueError, match="timeline"):
        summarize_dispatch(ledger, plan["dispatch_id"])


def test_plan_directory_sync_failure_recovers_original_after_join(tmp_path, monkeypatch):
    from fund_research import collection_dispatch

    ledger, clock, _, args = make_plan(tmp_path)
    original = collection_dispatch.directories._sync_ledger_directory

    def fail_once(_ledger):
        raise OSError("directory sync failed")

    monkeypatch.setattr(collection_dispatch.directories, "_sync_ledger_directory", fail_once)
    with pytest.raises(OSError, match="directory sync"):
        freeze_dispatch(ledger, **args)
    original_rows = ledger._read("collection_dispatch_plans")
    assert len(original_rows) == 1
    monkeypatch.setattr(collection_dispatch.directories, "_sync_ledger_directory", original)
    clock[0] += timedelta(minutes=6)
    assert (
        summarize_dispatch(ledger, original_rows[0]["dispatch_id"])["plan_join_timeliness"]
        == "unknown"
    )
    recovered = freeze_dispatch(ledger, **args)
    assert recovered["dispatch_id"] == original_rows[0]["dispatch_id"]
    assert recovered["persistence_observation"]["observed_at"] == clock[0].isoformat()
    assert summarize_dispatch(ledger, recovered["dispatch_id"])["plan_join_timeliness"] == "late"
    assert ledger._read("collection_dispatch_plans") == original_rows


def test_result_directory_sync_failure_recovers_without_duplicate(tmp_path, monkeypatch):
    from fund_research import collection_dispatch

    ledger, clock, _, args = make_plan(tmp_path)
    plan = freeze_dispatch(ledger, **args)
    start = clock[0]
    request = dict(
        dispatch_id=plan["dispatch_id"],
        worker_id="a",
        status="completed",
        started_at=start,
        completed_at=start,
        usage=dict(search=0, open=0, read=0),
        capture_ids=[],
    )
    original = collection_dispatch.directories._sync_ledger_directory
    path = ledger.root / "collection_dispatch_results.jsonl"

    def fail_after_append(value):
        if path.exists():
            raise OSError("directory sync failed")
        return original(value)

    monkeypatch.setattr(
        collection_dispatch.directories, "_sync_ledger_directory", fail_after_append
    )
    with pytest.raises(OSError, match="directory sync"):
        record_worker_result(ledger, **request)
    original_rows = ledger._read("collection_dispatch_results")
    assert len(original_rows) == 1
    monkeypatch.setattr(collection_dispatch.directories, "_sync_ledger_directory", original)
    clock[0] += timedelta(minutes=11)
    assert (
        summarize_dispatch(ledger, plan["dispatch_id"])["workers"][0][
            "information_cutoff_timeliness"
        ]
        == "unknown"
    )
    recovered = record_worker_result(ledger, **request)
    assert recovered["event_id"] == original_rows[0]["event_id"]
    assert recovered["persistence_observation"]["observed_at"] == clock[0].isoformat()
    assert (
        summarize_dispatch(ledger, plan["dispatch_id"])["workers"][0][
            "information_cutoff_timeliness"
        ]
        == "late"
    )
    assert ledger._read("collection_dispatch_results") == original_rows


def test_worker_result_crosses_cutoff_during_sync_and_is_late(tmp_path, monkeypatch):
    from fund_research import collection_dispatch

    ledger, clock, handoff, args = make_plan(tmp_path)
    plan = freeze_dispatch(ledger, **args)
    started = clock[0]
    first = capture(ledger, clock, handoff, tmp_path / "raw/a", "1.txt")
    original = collection_dispatch._sync
    crossed = False

    def sync_and_advance(store, name):
        nonlocal crossed
        original(store, name)
        if (
            name == "collection_dispatch_results"
            and (store.root / f"{name}.jsonl").exists()
            and not crossed
        ):
            crossed = True
            clock[0] += timedelta(minutes=11)

    monkeypatch.setattr(collection_dispatch, "_sync", sync_and_advance)
    row = record_worker_result(
        ledger,
        dispatch_id=plan["dispatch_id"],
        worker_id="a",
        status="completed",
        started_at=started,
        completed_at=started,
        usage=dict(search=1, open=0, read=0),
        capture_ids=[first],
    )
    assert row["recorded_at"] == started.isoformat()
    assert row["persistence_observation"]["observed_at"] == clock[0].isoformat()
    worker = summarize_dispatch(ledger, plan["dispatch_id"])["workers"][0]
    assert worker["join_timeliness"] == "late"
    assert worker["information_cutoff_timeliness"] == "late"
    assert worker["captures"][0]["available_before_cutoff"] is False


def test_join_deadline_and_information_cutoff_are_distinct(tmp_path):
    ledger, clock, handoff, args = make_plan(tmp_path)
    plan = freeze_dispatch(ledger, **args)
    started = clock[0]
    clock[0] += timedelta(minutes=6)
    first = capture(ledger, clock, handoff, tmp_path / "raw/a", "1.txt")
    record_worker_result(
        ledger,
        dispatch_id=plan["dispatch_id"],
        worker_id="a",
        status="completed",
        started_at=started,
        completed_at=clock[0],
        usage=dict(search=1, open=0, read=0),
        capture_ids=[first],
    )
    worker = summarize_dispatch(ledger, plan["dispatch_id"])["workers"][0]
    assert worker["join_timeliness"] == "late"
    assert worker["information_cutoff_timeliness"] == "on_time"
    assert worker["captures"][0]["available_before_cutoff"] is True


def test_plan_crosses_join_during_sync_without_faking_dispatch_time(tmp_path, monkeypatch):
    from fund_research import collection_dispatch

    ledger, clock, handoff, args = make_plan(tmp_path)
    original = collection_dispatch._sync
    crossed = False

    def sync_and_advance(store, name):
        nonlocal crossed
        original(store, name)
        if (
            name == "collection_dispatch_plans"
            and (store.root / f"{name}.jsonl").exists()
            and not crossed
        ):
            crossed = True
            clock[0] += timedelta(minutes=6)

    monkeypatch.setattr(collection_dispatch, "_sync", sync_and_advance)
    plan = freeze_dispatch(ledger, **args)
    assert plan["persistence_observation"]["observed_at"] == clock[0].isoformat()
    first = capture(ledger, clock, handoff, tmp_path / "raw/a", "1.txt")
    record_worker_result(
        ledger,
        dispatch_id=plan["dispatch_id"],
        worker_id="a",
        status="completed",
        started_at=clock[0],
        completed_at=clock[0],
        usage=dict(search=1, open=0, read=0),
        capture_ids=[first],
    )
    summary = summarize_dispatch(ledger, plan["dispatch_id"])
    assert summary["plan_join_timeliness"] == "late"
    assert summary["workers"][0]["captures"][0]["available_before_cutoff"] is False


def test_unknown_kind_read_can_be_available_with_honest_authentication(tmp_path):
    ledger, clock, handoff, args = make_plan(tmp_path)
    plan = freeze_dispatch(ledger, **args)
    folder = tmp_path / "raw/b"
    folder.mkdir(parents=True)
    path = folder / "read.txt"
    path.write_text("原站正文", encoding="utf-8")
    run = ledger.add_search_run(
        SearchRunInput(
            provider="synthetic",
            query="read",
            started_at=clock[0],
            completed_at=clock[0],
            outcome="completed",
            results=[],
            raw_response="原站正文",
            parameters={"requests_get": {"url": "https://example.org/article"}},
        )
    )
    record_capture(
        ledger, plan_id=handoff["plan_id"], kind="read", search_run_id=run.search_run_id, path=path
    )
    record_worker_result(
        ledger,
        dispatch_id=plan["dispatch_id"],
        worker_id="b",
        status="completed",
        started_at=clock[0],
        completed_at=clock[0],
        usage=dict(search=0, open=0, read=1),
        capture_ids=[str(run.search_run_id)],
    )
    item = summarize_dispatch(ledger, plan["dispatch_id"])["workers"][1]["captures"][0]
    assert item["kind_authentication"] == "caller_declared_unknown"
    assert item["source_authentication"] == "unknown"
    assert item["available_before_cutoff"] is True


def test_registered_over_budget_is_conflict_even_if_usage_unknown(tmp_path):
    ledger, clock, handoff, args = make_plan(tmp_path)
    plan = freeze_dispatch(ledger, **args)
    first = capture(ledger, clock, handoff, tmp_path / "raw/a", "1.txt")
    second = capture(ledger, clock, handoff, tmp_path / "raw/a", "2.txt")
    clock[0] += timedelta(minutes=5)
    record_worker_result(
        ledger,
        dispatch_id=plan["dispatch_id"],
        worker_id="a",
        status="timed_out",
        started_at=None,
        completed_at=None,
        usage=dict(search=None, open=None, read=None),
        capture_ids=[first, second],
        error="missing worker report",
    )
    worker = summarize_dispatch(ledger, plan["dispatch_id"])["workers"][0]
    assert worker["budget_status"] == "conflict"
    assert all(item["available_before_cutoff"] for item in worker["captures"])
    assert all(item["prediction_input_status"] == "budget_conflict" for item in worker["captures"])


def test_cycle_snapshot_change_during_summary_invalidates_all_material(tmp_path, monkeypatch):
    from fund_research import collection_dispatch

    ledger, clock, handoff, args = make_plan(tmp_path)
    plan = freeze_dispatch(ledger, **args)
    first = capture(ledger, clock, handoff, tmp_path / "raw/a", "1.txt")
    record_worker_result(
        ledger,
        dispatch_id=plan["dispatch_id"],
        worker_id="a",
        status="completed",
        started_at=clock[0],
        completed_at=clock[0],
        usage=dict(search=1, open=0, read=0),
        capture_ids=[first],
    )
    original = collection_dispatch.terra_handoff._sources_match
    calls = 0

    def swap(source):
        nonlocal calls
        calls += 1
        if calls == 2:
            from pathlib import Path

            Path(source["cycle"]["snapshot"]).write_bytes(b"changed")
        return original(source)

    monkeypatch.setattr(collection_dispatch.terra_handoff, "_sources_match", swap)
    summary = summarize_dispatch(ledger, plan["dispatch_id"])
    assert summary["snapshot_consistency"] == "unknown"
    assert summary["handoff_source_status"] == "unknown"
    assert summary["workers"][0]["captures"][0]["prediction_input_status"] == "unknown"


def test_capture_bytes_change_during_summary_invalidates_all_material(tmp_path, monkeypatch):
    from pathlib import Path

    ledger, clock, handoff, args = make_plan(tmp_path)
    plan = freeze_dispatch(ledger, **args)
    first = capture(ledger, clock, handoff, tmp_path / "raw/a", "1.txt")
    record_worker_result(
        ledger,
        dispatch_id=plan["dispatch_id"],
        worker_id="a",
        status="completed",
        started_at=clock[0],
        completed_at=clock[0],
        usage=dict(search=1, open=0, read=0),
        capture_ids=[first],
    )
    target = (tmp_path / "raw/a/1.txt").resolve()
    original = Path.read_bytes
    changed = False

    def swap(path):
        nonlocal changed
        result = original(path)
        if path == target and not changed:
            changed = True
            path.write_bytes(b"changed")
        return result

    monkeypatch.setattr(Path, "read_bytes", swap)
    summary = summarize_dispatch(ledger, plan["dispatch_id"])
    assert summary["snapshot_consistency"] == "unknown"
    assert summary["workers"][0]["captures"][0]["available_before_cutoff"] is False
    assert summary["workers"][0]["captures"][0]["prediction_input_status"] == "unknown"


def test_summary_that_finishes_after_cutoff_cannot_feed_current_prediction(tmp_path, monkeypatch):
    from fund_research import collection_dispatch

    ledger, clock, handoff, args = make_plan(tmp_path)
    plan = freeze_dispatch(ledger, **args)
    first = capture(ledger, clock, handoff, tmp_path / "raw/a", "1.txt")
    record_worker_result(
        ledger,
        dispatch_id=plan["dispatch_id"],
        worker_id="a",
        status="completed",
        started_at=clock[0],
        completed_at=clock[0],
        usage=dict(search=1, open=0, read=0),
        capture_ids=[first],
    )
    original = collection_dispatch.terra_handoff._sources_match
    calls = 0

    def slow_check(source):
        nonlocal calls
        calls += 1
        valid = original(source)
        if calls == 2:
            clock[0] += timedelta(minutes=11)
        return valid

    monkeypatch.setattr(collection_dispatch.terra_handoff, "_sources_match", slow_check)
    summary = summarize_dispatch(ledger, plan["dispatch_id"])
    assert summary["information_cutoff_assembly_timeliness"] == "late"
    assert summary["workers"][0]["captures"][0]["available_before_cutoff"] is True
    assert summary["workers"][0]["captures"][0]["prediction_input_status"] == "summary_after_cutoff"


def test_worker_directory_symlink_cannot_claim_another_workers_capture(tmp_path):
    ledger, clock, handoff, args = make_plan(tmp_path)
    plan = freeze_dispatch(ledger, **args)
    identity = capture(ledger, clock, handoff, tmp_path / "raw/b", "1.txt")
    (tmp_path / "raw/a").symlink_to(tmp_path / "raw/b", target_is_directory=True)
    with pytest.raises(ValueError, match="worker output directory changed"):
        summarize_dispatch(ledger, plan["dispatch_id"])
    with pytest.raises(ValueError, match="worker output directory changed"):
        record_worker_result(
            ledger,
            dispatch_id=plan["dispatch_id"],
            worker_id="a",
            status="completed",
            started_at=clock[0],
            completed_at=clock[0],
            usage=dict(search=1, open=0, read=0),
            capture_ids=[identity],
        )
    assert ledger._read("collection_dispatch_results") == []


def test_symlink_replacement_during_capture_scan_is_rejected(tmp_path, monkeypatch):
    from fund_research import collection_dispatch

    ledger, clock, handoff, args = make_plan(tmp_path)
    plan = freeze_dispatch(ledger, **args)
    capture(ledger, clock, handoff, tmp_path / "raw/b", "1.txt")
    original = collection_dispatch._captures
    changed = False

    def swap(store, current_plan, slot):
        nonlocal changed
        if slot["worker_id"] == "b" and not changed:
            changed = True
            (tmp_path / "raw/a").symlink_to(tmp_path / "raw/b", target_is_directory=True)
        return original(store, current_plan, slot)

    monkeypatch.setattr(collection_dispatch, "_captures", swap)
    with pytest.raises(ValueError, match="worker output directory changed"):
        summarize_dispatch(ledger, plan["dispatch_id"])


def test_same_capture_cannot_be_claimed_by_two_workers(tmp_path, monkeypatch):
    from fund_research import collection_dispatch

    ledger, clock, handoff, args = make_plan(tmp_path)
    plan = freeze_dispatch(ledger, **args)
    capture(ledger, clock, handoff, tmp_path / "raw/b", "1.txt")
    original = collection_dispatch._captures

    def duplicate(store, current_plan, slot):
        if slot["worker_id"] == "a":
            return original(store, current_plan, current_plan["workers"][1])
        return original(store, current_plan, slot)

    monkeypatch.setattr(collection_dispatch, "_captures", duplicate)
    with pytest.raises(ValueError, match="capture claimed by multiple workers"):
        summarize_dispatch(ledger, plan["dispatch_id"])
