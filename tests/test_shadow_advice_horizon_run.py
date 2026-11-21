"""离线模拟已登记建议从刷新到到账归档的日常步骤。"""

import json
import sqlite3
import subprocess
import sys
from datetime import datetime, time, timedelta
from time import perf_counter
from zoneinfo import ZoneInfo

import pytest
from test_shadow_advice_horizon_binding import bound as bound
from test_shadow_advice_horizon_execution import _ready
from test_shadow_advice_horizon_protocol import configured as configured

from fund_research import shadow_advice_horizon_archive as archive
from fund_research import shadow_advice_horizon_delay as delays
from fund_research import shadow_advice_horizon_execution as execution
from fund_research import shadow_advice_horizon_incremental as incremental
from fund_research import shadow_advice_horizon_protocol as plans
from fund_research import shadow_advice_horizon_run as daily
from fund_research.paper import _offset


def test_verified_refresh_is_reflected_in_daily_freshness(bound):
    live, saved, _, _ = _ready(bound)
    live.settings = live.settings.model_copy(update={"daily_supervision_enabled": True})
    live.refresh()
    result = daily.advance_registered_advice(live)
    item = next(row for row in result["items"] if row.get("binding_id") == saved["binding_id"])
    assert item["daily_supervision"]["status"] == "observed", item
    assert item["daily_freshness"]["status"] == "current", item
    assert item["daily_coverage"]["scope"] == "dates_present_in_locally_verified_refresh_batch"
    assert item["daily_coverage"]["daily_completion"] == "unknown"
    assert any(row["status"] == "matched_value" for row in item["daily_coverage"]["dates"]), item


def test_state_rejects_mismatched_request_payload(bound):
    live, saved, _, _ = _ready(bound)
    account = saved["event"]["identity"]["binding"]["scenario_id"]
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        payload = json.loads(
            db.execute(
                "SELECT payload FROM requests WHERE account=? AND request=?", (account, account)
            ).fetchone()[0]
        )
        payload["fund_code"] = "999999"
        db.execute(
            "UPDATE requests SET payload=? WHERE account=? AND request=?",
            (json.dumps(payload), account, account),
        )
    with pytest.raises(ValueError, match="request association unavailable"):
        daily._state(live, account, account)


def test_paid_buy_has_verified_exit_day_snapshot(bound):
    live, saved, _, _ = _ready(bound)
    live.settings = live.settings.model_copy(update={"daily_supervision_enabled": True})
    item = saved["event"]["identity"]["binding"]
    policy = plans._policy(
        plans.read_historical_protocol(live, item["protocol_id"])["event"]["identity"]["policy"]
    )
    rules = policy.funds[item["fund_code"]].rules
    live.refresh()
    first = daily.advance_registered_advice(live)
    submitted = next(row for row in first["items"] if row.get("binding_id") == saved["binding_id"])
    assert submitted["status"] == "submitted", submitted
    target = datetime.fromisoformat(
        submitted["exit"]["completion_event"]["identity"]["target_date"]
    ).date()
    clock = bound[1]
    for day in (target, _offset(target, rules.redemption_payment_sessions, rules)):
        clock[0] = datetime.combine(day, time(20, 30), ZoneInfo("Asia/Shanghai"))
        live.refresh()
    result = daily.advance_registered_advice(live)
    row = next(row for row in result["items"] if row.get("binding_id") == saved["binding_id"])
    assert row["daily_freshness"]["status"] == "ended", row
    assert row["daily_freshness"]["latest_nav_date"] == target.isoformat()
    assert row["daily_freshness"]["intermediate_date_coverage"] == "unknown"


def test_buy_daily_refresh_order_payment_and_archive(bound, tmp_path):
    live, saved, _, _ = _ready(bound)
    item = saved["event"]["identity"]["binding"]
    policy = plans._policy(
        plans.read_historical_protocol(live, item["protocol_id"])["event"]["identity"]["policy"]
    )
    rules = policy.funds[item["fund_code"]].rules
    clock = bound[1]
    live.refresh()
    first = daily.advance_registered_advice(live)
    assert first["status"] == "observed", first
    selected = next(row for row in first["items"] if row.get("binding_id") == saved["binding_id"])
    assert selected["status"] == "submitted", selected
    request = selected["exit"]["order_id"]
    again = daily.advance_registered_advice(live)
    pending = next(row for row in again["items"] if row.get("binding_id") == saved["binding_id"])
    assert pending["status"] == "waiting" and pending["reason"] == "exit_payment_pending"
    assert pending["exit_order_status"] == "pending"
    target = datetime.fromisoformat(
        selected["exit"]["completion_event"]["identity"]["target_date"]
    ).date()

    def refresh(day):
        clock[0] = datetime.combine(day, time(20, 30), ZoneInfo("Asia/Shanghai"))
        return live.refresh()

    refresh(target)
    payment_day = _offset(target, rules.redemption_payment_sessions, rules)
    refresh(payment_day)
    finished = daily.advance_registered_advice(live)
    outcome = next(row for row in finished["items"] if row.get("binding_id") == saved["binding_id"])
    assert outcome["status"] == "observed", outcome
    assert outcome["archive"]["event"]["identity"]["case"]["content"]["result"]["label"][
        "outcome"
    ] in {"profit", "loss", "zero"}
    assert outcome["archive"]["included_in_main_account_win_rate"] is False
    assert outcome["archive"]["incremental_hint"]["status"] == "recorded", outcome
    unchanged = incremental.existing_hint(live, saved["binding_id"])
    assert unchanged["status"] == "archived_unchanged", unchanged
    assert unchanged["cross_process_completion_authentication"] == "unknown"
    key = (str(live.ledger.root.absolute()), saved["binding_id"], "buy")
    archive._COMPLETED.pop(key)
    events_before = [
        row
        for row in live.ledger._read(archive._EVENTS)
        if row["identity"]["case"]["binding_id"] == saved["binding_id"]
    ]
    repeated = daily.advance_registered_advice(live)
    cached = next(row for row in repeated["items"] if row.get("binding_id") == saved["binding_id"])
    assert cached["status"] == "archived_unchanged", cached
    assert [
        row
        for row in live.ledger._read(archive._EVENTS)
        if row["identity"]["case"]["binding_id"] == saved["binding_id"]
    ] == events_before
    config = tmp_path / "restart-config.json"
    config.write_text(live.settings.model_dump_json())
    script = """
import json, sys
from pathlib import Path
from fund_research.live import LiveSession, LiveSettings
from fund_research.shadow_advice_horizon_incremental import existing_hint
settings = LiveSettings.model_validate_json(Path(sys.argv[2]).read_text())
session = LiveSession(settings, Path(sys.argv[1]))
print(json.dumps(existing_hint(session, sys.argv[3])))
"""
    restart_started = perf_counter()
    restarted = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), str(config), saved["binding_id"]],
        capture_output=True,
        text=True,
        check=True,
        timeout=90,
    )
    print(f"INCREMENTAL_RESTART_SECONDS={perf_counter() - restart_started:.3f}", flush=True)
    assert json.loads(restarted.stdout)["status"] == "archived_unchanged"
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        raw = db.execute(
            "SELECT state FROM accounts WHERE id=?", (item["scenario_id"],)
        ).fetchone()[0]
        state = json.loads(raw)
        state["equity_curve"].append({"valuation_date": "2099-01-01", "equity": "1"})
        db.execute(
            "UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), item["scenario_id"])
        )
    assert incremental.existing_hint(live, saved["binding_id"])["status"] == "archived_unchanged"
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        state["cash"] = "999999"
        db.execute(
            "UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), item["scenario_id"])
        )
    assert incremental.existing_hint(live, saved["binding_id"])["status"] == "changed"
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        db.execute("UPDATE accounts SET state=? WHERE id=?", (raw, item["scenario_id"]))
    old_fetch = live.fetcher

    def corrected(code):
        frame = old_fetch(code)
        if code == item["fund_code"]:
            for index, value in enumerate(frame["nav_date"]):
                if value.date() == target:
                    frame.loc[index, "unit_nav"] += 0.01
        return frame

    live.fetcher = corrected
    clock[0] += timedelta(days=1)
    live._capture_refresh_history()
    assert incremental.existing_hint(live, saved["binding_id"])["status"] == "changed"
    conflict = daily.advance_registered_advice(live)
    conflicted = next(
        row for row in conflict["items"] if row.get("binding_id") == saved["binding_id"]
    )
    assert conflicted["status"] == "unknown", conflicted
    assert conflicted["archive"]["incremental_hint"]["status"] == "recorded", conflicted
    hint_count = len(live.ledger._read(incremental._EVENTS))
    skipped = daily.advance_registered_advice(live)
    unchanged_conflict = next(
        row for row in skipped["items"] if row.get("binding_id") == saved["binding_id"]
    )
    assert unchanged_conflict["status"] == "unknown"
    assert unchanged_conflict["reason"] == "previous_deterministic_conflict"
    assert len(live.ledger._read(incremental._EVENTS)) == hint_count
    live.fetcher = old_fetch
    clock[0] += timedelta(seconds=1)
    live._capture_refresh_history()
    assert incremental.existing_hint(live, saved["binding_id"])["status"] == "changed"
    reviewed = daily.advance_registered_advice(live)
    refreshed = next(
        row for row in reviewed["items"] if row.get("binding_id") == saved["binding_id"]
    )
    assert refreshed["status"] == "observed", refreshed
    assert refreshed["archive"]["event"]["event_id"] != outcome["archive"]["event"]["event_id"]
    assert plans._instant(
        refreshed["archive"]["same_process_completion_observed_at"]
    ) > plans._instant(outcome["archive"]["same_process_completion_observed_at"])
    assert request


def test_missed_exit_is_recorded_and_submitted_on_real_later_day(bound):
    live, saved, _, _ = _ready(bound)
    item = saved["event"]["identity"]["binding"]
    policy = plans._policy(
        plans.read_historical_protocol(live, item["protocol_id"])["event"]["identity"]["policy"]
    )
    rules = policy.funds[item["fund_code"]].rules
    first = daily.advance_registered_advice(live)
    pending = next(row for row in first["items"] if row.get("binding_id") == saved["binding_id"])
    assert pending["status"] == "waiting" and pending["reason"] == "refresh_batch_unavailable"
    assert pending["delay_observation"]["status"] == "recorded"
    assert (
        pending["delay_observation"]["event"]["identity"]["earlier_missed_run_cause"] == "unknown"
    )
    prior_day = bound[1][0].date()
    later_day = _offset(prior_day, 1, rules)
    bound[1][0] = datetime.combine(later_day, time(20, 30), ZoneInfo("Asia/Shanghai"))
    live.refresh()
    resumed = daily.advance_registered_advice(live)
    row = next(
        value for value in resumed["items"] if value.get("binding_id") == saved["binding_id"]
    )
    assert row["status"] == "submitted", row
    assert row["schedule"]["would_be_delayed"] is True
    completion = row["exit"]["completion_event"]["identity"]
    intents = execution._records(live, plans._instant(live.clock()))[0]
    terms = next(
        event["identity"]
        for event in intents.values()
        if event["event_sha256"] == completion["intent_sha256"]
    )
    assert terms["delayed"] is True
    assert datetime.fromisoformat(terms["target_date"]).date() == _offset(later_day, 1, rules)
    assert (
        datetime.fromisoformat(terms["target_date"]).date()
        > datetime.fromisoformat(terms["planned_exit_date"]).date()
    )
    records = live.ledger._read(delays._EVENTS)
    assert any(event["identity"]["reason"] == "refresh_batch_unavailable" for event in records)
    assert any(
        event["identity"]["reason"] == "exit_request_not_present_at_observation"
        for event in records
    )
