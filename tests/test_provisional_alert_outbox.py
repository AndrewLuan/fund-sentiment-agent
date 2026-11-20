"""验证模拟胜率提醒的事务、重复观察和历史批次修订。"""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from types import SimpleNamespace

import pytest
from filelock import FileLock
from test_provisional_workflow_win_rate import audit, batch

from fund_research.provisional_alert_outbox import (
    acknowledge_event,
    pending_events,
    record_live_observation,
    record_observation,
)


def test_crossing_is_recorded_once_and_acknowledgement_is_idempotent(tmp_path):
    path = tmp_path / "alerts.sqlite3"
    assert record_observation(path, audit(["1"] * 19))["event"] is None
    source = audit(["1"] * 11 + ["-1"] * 9)
    source["observed_at"] = "2026-11-03T12:01:00+00:00"
    event = record_observation(path, source)["event"]
    assert event["kind"] == "threshold_crossed"
    assert event["sample"]["completed_associated"] == 20
    assert event["sample"]["profitable"] == 11
    assert event["delivery_status"] == "unknown"
    assert event["limits"]["corporate_action_coverage"] == "unknown"
    assert record_observation(path, deepcopy(source))["event"] is None
    assert pending_events(path) == [event]
    acknowledge_event(path, event["event_id"])
    acknowledge_event(path, event["event_id"])
    assert pending_events(path) == []
    with pytest.raises(ValueError, match="unknown alert"):
        acknowledge_event(path, "missing")


def test_old_batch_revision_has_correction_and_a_later_crossing(tmp_path):
    path = tmp_path / "alerts.sqlite3"
    source = audit(["1"] * 11 + ["-1"] * 9)
    first = record_observation(path, source)["event"]
    revised = deepcopy(source)
    revised["observed_at"] = "2026-11-03T12:01:00+00:00"
    revised["batches"][0]["ledger_profit_exact"] = "-1"
    revised["summary"]["profitable"] -= 1
    correction = record_observation(path, revised)["event"]
    assert correction["kind"] == "correction"
    assert correction["corrected_event_ids"] == [first["event_id"]]
    change = correction["corrections"][0]
    assert change["before"]["profitable"] == 11
    assert change["after"]["profitable"] == 10
    assert change["after"]["original_size"] == 20
    assert change["changes"][0]["buy_order_id"] == "buy-0"
    assert correction["provisional_alert_eligible"] is False
    assert record_observation(path, revised)["event"] is None
    # 保留历史批次修订，新增两个盈利批次以再次跨过门槛。
    new_source = deepcopy(revised)
    new_source["observed_at"] = "2026-11-03T12:02:00+00:00"
    new_source["batches"] += [batch(20), batch(21)]
    new_source["summary"].update(associated_completed=22, profitable=12)
    second = record_observation(path, new_source)["event"]
    assert second["kind"] == "threshold_crossed"
    assert len({first["event_id"], correction["event_id"], second["event_id"]}) == 3
    assert len(pending_events(path)) == 3


def test_new_completed_batch_does_not_repeat_alert_and_equal_amount_is_stable(tmp_path):
    path = tmp_path / "alerts.sqlite3"
    record_observation(path, audit(["1"] * 20))
    source = audit(["1"] * 21)
    source["observed_at"] = "2026-11-03T12:01:00+00:00"
    source["batches"][0]["ledger_profit_exact"] = "1.00"
    assert record_observation(path, source)["event"] is None
    assert len(pending_events(path)) == 1


def test_v3_source_mixed_with_legacy_crosses_only_above_half(tmp_path):
    path = tmp_path / "alerts.sqlite3"

    def tagged(profits):
        source = audit(profits)
        source["application_authentication"] = "local_v3_and_legacy_sources"
        for index, case in enumerate(source["batches"]):
            if index % 2:
                case["identity"]["buy"]["decision_source"] = "fixed_horizon_signal"
                case["identity"]["sales"][0]["decision_source"] = "nav_baseline"
        return source

    not_over = tagged(["1"] * 10 + ["0"] + ["-1"] * 9)
    assert record_observation(path, not_over)["event"] is None
    over = tagged(["1"] * 11 + ["0"] + ["-1"] * 8)
    over["observed_at"] = "2026-11-03T12:01:00+00:00"
    event = record_observation(path, over)["event"]
    assert event["kind"] == "threshold_crossed"
    assert event["sample"]["completed_associated"] == 20
    assert event["sample"]["profitable"] == 11
    assert event["sample"]["zero_profit"] == 1
    assert record_observation(path, over)["event"] is None
    assert len(pending_events(path)) == 1


def test_reported_cohort_is_monitored_after_rate_falls_below_threshold(tmp_path):
    path = tmp_path / "alerts.sqlite3"
    first_source = audit(["1"] * 11 + ["-1"] * 9)
    first = record_observation(path, first_source)["event"]
    lower = audit(["1"] * 11 + ["-1"] * 11)
    lower["observed_at"] = "2026-11-03T12:01:00+00:00"
    assert record_observation(path, lower)["event"] is None
    revised = deepcopy(lower)
    revised["observed_at"] = "2026-11-03T12:02:00+00:00"
    revised["batches"][0]["ledger_profit_exact"] = "-1"
    revised["summary"]["profitable"] -= 1
    correction = record_observation(path, revised)["event"]
    assert correction["kind"] == "correction"
    assert correction["corrected_event_ids"] == [first["event_id"]]
    assert correction["sample"]["completed_associated"] == 22
    assert correction["corrections"][0]["after"]["original_size"] == 20
    assert correction["corrections"][0]["after"]["profitable"] == 10


def test_unreported_new_batch_revision_does_not_correct_past_alert(tmp_path):
    path = tmp_path / "alerts.sqlite3"
    record_observation(path, audit(["1"] * 20))
    newer = audit(["1"] * 21)
    newer["observed_at"] = "2026-11-03T12:01:00+00:00"
    record_observation(path, newer)
    newer["observed_at"] = "2026-11-03T12:02:00+00:00"
    newer["batches"][20]["ledger_profit_exact"] = "2"
    assert record_observation(path, newer)["events"] == []


def test_revision_and_new_crossing_are_both_retained(tmp_path):
    path = tmp_path / "alerts.sqlite3"
    first = record_observation(path, audit(["1"] * 11 + ["-1"] * 9))["event"]
    lower = audit(["1"] * 11 + ["-1"] * 11)
    lower["observed_at"] = "2026-11-03T12:01:00+00:00"
    record_observation(path, lower)
    updated = deepcopy(lower)
    updated["observed_at"] = "2026-11-03T12:02:00+00:00"
    updated["batches"][0]["ledger_profit_exact"] = "2"
    updated["batches"] += [batch(22), batch(23)]
    updated["summary"].update(associated_completed=24, profitable=13)
    events = record_observation(path, updated)["events"]
    assert [event["kind"] for event in events] == ["correction", "threshold_crossed"]
    assert events[0]["corrected_event_ids"] == [first["event_id"]]
    assert len(pending_events(path)) == 3


def test_temporarily_missing_proof_restoration_does_not_repeat_crossing(tmp_path):
    path = tmp_path / "alerts.sqlite3"
    source = audit(["1"] * 11 + ["-1"] * 9)
    first = record_observation(path, source)["event"]
    missing = deepcopy(source)
    missing["observed_at"] = "2026-11-03T12:01:00+00:00"
    missing["batches"][0]["identity"]["buy"]["cycle_order_authentication"] = "unknown"
    assert record_observation(path, missing)["event"]["kind"] == "correction"
    source["observed_at"] = "2026-11-03T12:02:00+00:00"
    restored = record_observation(path, source)["events"]
    assert [event["kind"] for event in restored] == ["correction"]
    assert restored[0]["corrected_event_ids"] == [first["event_id"]]


def test_correction_also_tracks_the_current_sample_it_reports(tmp_path):
    path = tmp_path / "alerts.sqlite3"
    record_observation(path, audit(["1"] * 11 + ["-1"] * 9))
    expanded = audit(["1"] * 11 + ["-1"] * 9 + ["1"])
    expanded["observed_at"] = "2026-11-03T12:01:00+00:00"
    assert record_observation(path, expanded)["event"] is None
    revised = deepcopy(expanded)
    revised["observed_at"] = "2026-11-03T12:02:00+00:00"
    revised["batches"][0]["ledger_profit_exact"] = "2"
    correction = record_observation(path, revised)["event"]
    assert correction["sample"]["completed_associated"] == 21
    revised["observed_at"] = "2026-11-03T12:03:00+00:00"
    revised["batches"][20]["ledger_profit_exact"] = "-1"
    revised["summary"]["profitable"] -= 1
    second = record_observation(path, revised)["event"]
    assert second["kind"] == "correction"
    assert correction["event_id"] in second["corrected_event_ids"]


def test_invalid_audit_does_not_change_state(tmp_path):
    path = tmp_path / "alerts.sqlite3"
    source = audit(["1"] * 20)
    event = record_observation(path, source)["event"]
    source["summary"]["profitable"] = 0
    with pytest.raises(ValueError):
        record_observation(path, source)
    assert pending_events(path) == [event]


def test_concurrent_crossings_commit_one_event(tmp_path):
    path = tmp_path / "alerts.sqlite3"
    source = audit(["1"] * 20)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: record_observation(path, source), range(4)))
    assert sum(item["event"] is not None for item in results) == 1
    assert len(pending_events(path)) == 1


def test_stale_or_conflicting_observations_cannot_rewrite_state(tmp_path):
    path = tmp_path / "alerts.sqlite3"
    original = audit(["1"] * 20)
    original["observed_at"] = "2026-11-03T12:01:00+00:00"
    event = record_observation(path, original)["event"]
    stale = audit(["-1"] * 20)
    with pytest.raises(ValueError, match="precedes latest"):
        record_observation(path, stale)
    stale["observed_at"] = original["observed_at"]
    with pytest.raises(ValueError, match="conflicting observations"):
        record_observation(path, stale)
    assert pending_events(path) == [event]


def test_live_observation_audits_and_records_under_session_lock(tmp_path, monkeypatch):
    from fund_research import workflow_proof_audit

    session = SimpleNamespace(root=tmp_path, lock=FileLock(str(tmp_path / "cycle.lock")))

    def fake_audit(observed_session, account):
        assert observed_session is session
        assert observed_session.lock.is_locked
        assert account == "sentiment"
        return audit(["1"] * 20)

    monkeypatch.setattr(workflow_proof_audit, "audit_proven_workflow", fake_audit)
    event = record_live_observation(session)["event"]
    assert event["kind"] == "threshold_crossed"
    assert pending_events(tmp_path / "provisional-alerts.sqlite3") == [event]
