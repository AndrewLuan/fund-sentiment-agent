"""以临时模拟账户验证影子日度案例的快照、版本、回执和恢复。"""

import json
import sqlite3
import threading
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest
import test_live

from fund_research.shadow_learning_archive import archive_shadow_daily_cases
from fund_research.shadow_learning_cases import build_shadow_daily_cases


def live_shadow(tmp_path, action="buy"):
    live, clock, market = test_live.rig.__wrapped__(tmp_path)
    codes = list(live.funds)
    settings = {
        "daily_supervision_enabled": True,
        "shadow_enabled": True,
        "shadow_buy_amounts": {code: "100" for code in codes},
        "shadow_buy_sources": {code: "fixture" for code in codes},
    }
    if action == "sell":
        fetch = live.fetcher

        def falling(code):
            frame = fetch(code)
            frame["unit_nav"] = list(reversed(frame["unit_nav"].tolist()))
            return frame

        live.fetcher = falling
        settings["shadow_sell_policies"] = {
            code: {
                "units": "10",
                "holding_days": 10,
                "cost_basis": "units_times_latest_nav",
                "assumption_source": "fixture",
                "nav_source": "fixture",
            }
            for code in codes
        }
    live.settings = live.settings.model_copy(update=settings)
    live.cycle()
    clock[0] += timedelta(days=2)
    market["last"] = date(2025, 3, 5)
    report = live.refresh()
    return live, clock, report


@pytest.mark.parametrize("action", ["buy", "sell"])
def test_empty_rows_recompute_existing_real_synthetic_daily_view(tmp_path, action):
    live, clock, report = live_shadow(tmp_path, action)
    expected = build_shadow_daily_cases(
        report["advice_view"], live.ledger.records("predictions"), observed_at=clock[0]
    )
    recomputed = build_shadow_daily_cases(
        live._advice_daily_report([]), live.ledger.records("predictions"), observed_at=clock[0]
    )
    expected_cases = [case for case in expected["cases"] if case["status"] == "observed"]
    assert expected_cases
    assert expected_cases == [case for case in recomputed["cases"] if case["status"] == "observed"]
    output = archive_shadow_daily_cases(live)
    cases = [case for case in output["cases"] if case["status"] == "observed"]
    assert len(cases) == len(expected_cases)
    assert all(case["action"] == action for case in cases)
    assert all(case["label_available_at"] == case["archive_receipt_observed_at"] for case in cases)
    assert all(case["included_in_account_win_rate"] is False for case in cases)


def test_retry_reuses_written_receipt_and_preserves_known_and_unknown(tmp_path):
    live, clock, _ = live_shadow(tmp_path)
    first = archive_shadow_daily_cases(live)
    assert first["cases"]
    before = {
        path: path.read_bytes() for path in live.ledger.root.glob("shadow_learning_case_*.jsonl")
    }
    clock[0] += timedelta(minutes=2)
    second = archive_shadow_daily_cases(live)
    assert [case["archive_event_id"] for case in first["cases"]] == [
        case["archive_event_id"] for case in second["cases"]
    ]
    assert [case["label_available_at"] for case in first["cases"]] == [
        case["label_available_at"] for case in second["cases"]
    ]
    assert before == {path: path.read_bytes() for path in before}


def test_lost_current_observation_becomes_unknown_and_restoration_versions(tmp_path, monkeypatch):
    live, clock, _ = live_shadow(tmp_path)
    first = archive_shadow_daily_cases(live)
    original = live._advice_daily_report

    def omit(rows):
        view = original(rows)
        view["shadow"][0]["observations"] = []
        return view

    monkeypatch.setattr(live, "_advice_daily_report", omit)
    clock[0] += timedelta(minutes=1)
    missing = archive_shadow_daily_cases(live)
    changed = [
        case for case in missing["cases"] if case["reasons"] == ["current_observation_unavailable"]
    ]
    assert changed and changed[0]["label"] == "unknown"
    assert changed[0]["label_available_at"] is None
    monkeypatch.setattr(live, "_advice_daily_report", original)
    clock[0] += timedelta(minutes=1)
    restored = archive_shadow_daily_cases(live)
    restored_case = next(
        case for case in restored["cases"] if case["scenario_id"] == changed[0]["scenario_id"]
    )
    old_case = next(
        case for case in first["cases"] if case["scenario_id"] == changed[0]["scenario_id"]
    )
    assert restored_case["label"] == old_case["label"]
    assert (
        len(
            {
                restored_case["archive_event_id"],
                old_case["archive_event_id"],
                changed[0]["archive_event_id"],
            }
        )
        == 3
    )
    assert restored_case["label_available_at"] > old_case["label_available_at"]


def test_both_databases_are_write_reserved_while_event_is_appended(tmp_path, monkeypatch):
    live, _, _ = live_shadow(tmp_path)
    append = live.ledger._append
    checked = []

    def capture(name, event):
        if name == "shadow_learning_case_events":
            for path in (live.paper.path, live.root / "shadow.sqlite3"):
                with sqlite3.connect(path, timeout=0, isolation_level=None) as db:
                    with pytest.raises(sqlite3.OperationalError, match="locked"):
                        db.execute("BEGIN IMMEDIATE")
                checked.append(str(path))
        return append(name, event)

    monkeypatch.setattr(live.ledger, "_append", capture)
    archive_shadow_daily_cases(live)
    assert str(live.paper.path) in checked
    assert str(live.root / "shadow.sqlite3") in checked


def test_bad_existing_event_rejects_without_appending(tmp_path):
    live, _, _ = live_shadow(tmp_path)
    archive_shadow_daily_cases(live)
    path = live.ledger.root / "shadow_learning_case_events.jsonl"
    rows = path.read_text().splitlines()
    event = json.loads(rows[0])
    event["recorded_at"] = "2999-01-01T00:00:00+00:00"
    rows[0] = json.dumps(event)
    path.write_text("\n".join(rows) + "\n")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="version chain"):
        archive_shadow_daily_cases(live)
    assert path.read_bytes() == before


def test_modified_label_is_rejected_even_when_content_hash_is_recomputed(tmp_path):
    from fund_research.trade_case_archive import _content_hash

    live, _, _ = live_shadow(tmp_path)
    archive_shadow_daily_cases(live)
    path = live.ledger.root / "shadow_learning_case_events.jsonl"
    rows = path.read_text().splitlines()
    event = json.loads(rows[0])
    assert event["case"]["status"] == "observed"
    event["case"]["label"] = "negative" if event["case"]["label"] != "negative" else "positive"
    event["content_sha256"] = _content_hash(event["case"])
    rows[0] = json.dumps(event)
    path.write_text("\n".join(rows) + "\n")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="version chain"):
        archive_shadow_daily_cases(live)
    assert path.read_bytes() == before


@pytest.mark.parametrize("tamper", ["captured_after_generated", "valuation_after_capture"])
def test_event_case_time_conflicts_rejected_even_with_recomputed_hash(tmp_path, tamper):
    from fund_research.trade_case_archive import _content_hash

    live, clock, _ = live_shadow(tmp_path)
    archive_shadow_daily_cases(live)
    events_path = live.ledger.root / "shadow_learning_case_events.jsonl"
    receipts_path = live.ledger.root / "shadow_learning_case_receipts.jsonl"
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    receipts = [json.loads(line) for line in receipts_path.read_text().splitlines()]
    event = next(item for item in events if item["case"]["status"] == "observed")
    if tamper == "captured_after_generated":
        event["case"]["snapshot_captured_at"] = (
            datetime.fromisoformat(event["generated_at"]) + timedelta(seconds=1)
        ).isoformat()
    else:
        event["case"]["valuation_date"] = (
            date.fromisoformat(event["case"]["valuation_date"]) + timedelta(days=1)
        ).isoformat()
    event["content_sha256"] = _content_hash(event["case"])
    next(receipt for receipt in receipts if receipt["event_id"] == event["event_id"])[
        "content_sha256"
    ] = event["content_sha256"]
    events_path.write_text("".join(json.dumps(item) + "\n" for item in events))
    receipts_path.write_text("".join(json.dumps(item) + "\n" for item in receipts))
    before = {path: path.read_bytes() for path in (events_path, receipts_path)}
    clock[0] += timedelta(minutes=1)
    with pytest.raises(ValueError, match="version chain"):
        archive_shadow_daily_cases(live)
    assert {path: path.read_bytes() for path in before} == before


def test_receipt_sync_failure_retains_original_observation_time(tmp_path, monkeypatch):
    from fund_research import shadow_learning_archive as archive

    live, clock, _ = live_shadow(tmp_path)
    sync = archive._sync_file
    failed = []

    def interrupt(ledger, name, check_root):
        if name == "shadow_learning_case_receipts" and not failed:
            failed.append(True)
            raise OSError("synthetic directory sync failure")
        return sync(ledger, name, check_root)

    monkeypatch.setattr(archive, "_sync_file", interrupt)
    with pytest.raises(OSError, match="synthetic directory sync"):
        archive_shadow_daily_cases(live)
    path = live.ledger.root / "shadow_learning_case_receipts.jsonl"
    prior = json.loads(path.read_text().splitlines()[0])
    clock[0] += timedelta(minutes=1)
    retried = archive_shadow_daily_cases(live)
    restored = next(
        case for case in retried["cases"] if case["archive_event_id"] == prior["event_id"]
    )
    assert restored["archive_receipt_observed_at"] == prior["observed_at"]
    assert restored["label_available_at"] == prior["observed_at"]


def test_method_source_change_is_versioned_and_unexpected_change_is_rejected(tmp_path, monkeypatch):
    from fund_research import shadow_learning_archive as archive

    live, clock, _ = live_shadow(tmp_path)
    first = archive_shadow_daily_cases(live)
    event_path = live.ledger.root / "shadow_learning_case_events.jsonl"
    before = event_path.read_bytes()
    replacement = "f" * 64
    monkeypatch.setattr(archive, "_method_hash", lambda: replacement)
    with pytest.raises(RuntimeError, match="source changed"):
        archive_shadow_daily_cases(live)
    assert event_path.read_bytes() == before
    monkeypatch.setattr(archive, "_LOADED_METHOD_SHA256", replacement)
    clock[0] += timedelta(minutes=1)
    newer = archive_shadow_daily_cases(live)
    assert all(case["method_sha256"] == replacement for case in newer["cases"])
    assert {case["archive_event_id"] for case in newer["cases"]}.isdisjoint(
        {case["archive_event_id"] for case in first["cases"]}
    )


def test_unavailable_live_view_does_not_change_archive(tmp_path, monkeypatch):
    live, _, _ = live_shadow(tmp_path)
    archive_shadow_daily_cases(live)
    paths = list(live.ledger.root.glob("shadow_learning_case_*.jsonl"))
    before = {path: path.read_bytes() for path in paths}
    monkeypatch.setattr(
        live,
        "_advice_daily_report",
        lambda _: {"status": "partial", "supervision_enabled": True, "errors": ["missing"]},
    )
    with pytest.raises(ValueError, match="daily view unavailable"):
        archive_shadow_daily_cases(live)
    assert {path: path.read_bytes() for path in paths} == before


def test_source_changed_after_view_is_rejected_before_any_archive_write(tmp_path, monkeypatch):
    from fund_research import shadow_learning_archive as archive

    live, _, _ = live_shadow(tmp_path)
    read_view = archive._read_view

    def replace_after_view(session):
        result = read_view(session)
        case = next(item for item in result["cases"] if item["status"] == "observed")
        Path(case["source"]["path"]).write_bytes(b"synthetic replaced source")
        return result

    monkeypatch.setattr(archive, "_read_view", replace_after_view)
    with pytest.raises(ValueError, match="source changed"):
        archive_shadow_daily_cases(live)
    assert not list(live.ledger.root.glob("shadow_learning_case_*.jsonl"))


@pytest.mark.parametrize("stage", ["event", "receipt"])
def test_concurrent_source_replace_during_archive_refuses_result_and_recovers(
    tmp_path, monkeypatch, stage
):
    live, clock, _ = live_shadow(tmp_path)
    view = live._advice_daily_report([])
    observation = next(
        entry
        for scenario in view["shadow"]
        for entry in scenario["observations"]
        if entry.get("verified") is True and entry.get("source_status") == "verified"
    )
    source = Path(observation["source"]["path"])
    original_source = source.read_bytes()
    ready, done = threading.Event(), threading.Event()
    worker_errors, targeted_event = [], []
    original_append = live.ledger._append

    def replace_source():
        if not ready.wait(10):
            worker_errors.append("archive did not reach target write")
            return
        try:
            source.write_bytes(b"synthetic concurrent replacement")
        except Exception as exc:
            worker_errors.append(str(exc))
        finally:
            done.set()

    def append_and_release(name, item):
        value = original_append(name, item)
        if name == "shadow_learning_case_events" and (item["case"].get("source") or {}).get(
            "path"
        ) == str(source):
            targeted_event.append(item["event_id"])
            should_replace = stage == "event"
        else:
            should_replace = (
                stage == "receipt"
                and name == "shadow_learning_case_receipts"
                and targeted_event
                and item["event_id"] == targeted_event[-1]
            )
        if should_replace:
            ready.set()
            if not done.wait(10):
                raise AssertionError("source replacement did not finish")
        return value

    monkeypatch.setattr(live.ledger, "_append", append_and_release)
    worker = threading.Thread(target=replace_source)
    worker.start()
    try:
        with pytest.raises(ValueError, match="source changed"):
            archive_shadow_daily_cases(live)
    finally:
        ready.set()
        worker.join(timeout=10)
    assert not worker.is_alive()
    assert not worker_errors
    assert len(targeted_event) == 1
    events_path = live.ledger.root / "shadow_learning_case_events.jsonl"
    assert any(
        json.loads(line)["event_id"] == targeted_event[0]
        for line in events_path.read_text().splitlines()
    )
    source.write_bytes(original_source)
    monkeypatch.setattr(live.ledger, "_append", original_append)
    clock[0] += timedelta(minutes=1)
    restored = archive_shadow_daily_cases(live)
    assert any(
        case["archive_event_id"] == targeted_event[0] and case["status"] == "observed"
        for case in restored["cases"]
    )


def test_missing_shadow_database_does_not_create_one(tmp_path):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    path = live.root / "shadow.sqlite3"
    with pytest.raises(FileNotFoundError):
        archive_shadow_daily_cases(live)
    assert not path.exists()
