"""离线核验单建议的退出前置条件和净值证据。"""

from datetime import datetime, time, timedelta
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
from test_shadow_advice_horizon_binding import bound as bound
from test_shadow_advice_horizon_protocol import configured as configured

from fund_research import provisional_paired_refresh as nav_batches
from fund_research import shadow_advice_horizon_exit_check as exit_check
from fund_research import shadow_advice_horizon_protocol as protocols
from fund_research import shadow_advice_horizon_schedule as schedules
from fund_research.shadow import ShadowStore


def test_exit_check_waits_before_window_without_creating_order(bound):
    live, _, _, _, saved = bound
    result = exit_check.inspect_exit(live, saved["binding_id"], entry_batch={}, current_batch={})
    assert result["status"] == "waiting" and result["reason"] == "before_submission"
    assert result["execution_authorized"] is False


def _prepared(bound):
    live, clock, _, _, saved = bound
    item = saved["event"]["identity"]["binding"]
    plan = protocols.read_protocol(live, item["protocol_id"])
    policy = protocols._policy(plan["event"]["identity"]["policy"])
    store = ShadowStore(live.root / "shadow.sqlite3", clock=live.clock).paper

    def fetch(code):
        dates = pd.bdate_range(end=clock[0].date(), periods=25)
        return pd.DataFrame(
            {
                "fund_code": code,
                "nav_date": dates,
                "unit_nav": [1 + (day.toordinal() % 1000) / 1000 for day in dates],
                "observed_at": clock[0].isoformat(),
                "source": "synthetic",
            }
        )

    live.fetcher = fetch

    def capture(day):
        clock[0] = datetime.combine(
            datetime.fromisoformat(day).date(), time(20, 30), ZoneInfo("Asia/Shanghai")
        )
        batch = live._capture_refresh_history()[3]
        history = nav_batches._read_batch(live, batch, policy.funds, clock[0])[1]
        store.advance(history, record_equity=False)
        return batch

    entry = capture(item["target_date"])
    confirm_day = schedules._offset(
        datetime.fromisoformat(item["target_date"]).date(), 1, policy.funds[item["fund_code"]].rules
    )
    capture(confirm_day.isoformat())
    first = schedules.schedule(live, saved["binding_id"])["first_submission_date"]
    current = capture(first)
    return live, clock, saved, item, entry, current


def test_confirmed_buy_requires_entry_and_current_raw_nav_versions(bound):
    live, _, saved, _, entry, current = _prepared(bound)
    result = exit_check.inspect_exit(
        live, saved["binding_id"], entry_batch=entry, current_batch=current
    )
    assert result["status"] == "ready_for_transaction_check"
    assert result["entry"]["status"] == "verified"
    assert result["execution_authorized"] is False
    assert (
        exit_check.inspect_exit(live, saved["binding_id"], entry_batch={}, current_batch=current)[
            "status"
        ]
        == "unknown"
    )


def test_delayed_morning_waits_for_same_day_official_nav(bound):
    live, clock, saved, item, entry, current = _prepared(bound)
    plan = protocols.read_historical_protocol(live, item["protocol_id"])
    rules = protocols._policy(plan["event"]["identity"]["policy"]).funds[item["fund_code"]].rules
    day = schedules._offset(clock[0].astimezone(schedules._ZONE).date(), 1, rules)
    clock[0] = datetime.combine(day, time(8, 30), ZoneInfo("Asia/Shanghai"))
    timing = schedules.schedule(live, saved["binding_id"])
    assert timing["would_be_delayed"] is True
    assert timing["possible_execution_date"] == schedules._offset(day, 1, rules).isoformat()
    result = exit_check.inspect_exit(
        live, saved["binding_id"], entry_batch=entry, current_batch=current
    )
    assert result["status"] == "waiting"
    assert result["reason"] == "current_nav_date_unavailable"


def test_entry_snapshot_deleted_during_final_binding_read_is_unknown(bound, monkeypatch):
    live, _, saved, item, entry, current = _prepared(bound)
    path = Path(
        next(
            row["snapshot"]["path"]
            for row in entry["results"]
            if row["fund_code"] == item["fund_code"]
        )
    )
    read = exit_check.bindings.read_binding
    count = [0]

    def remove_after_read(*args, **kwargs):
        result = read(*args, **kwargs)
        count[0] += 1
        if count[0] == 2:
            path.unlink()
        return result

    monkeypatch.setattr(exit_check, "bindings", SimpleNamespace(read_binding=remove_after_read))
    result = exit_check.inspect_exit(
        live, saved["binding_id"], entry_batch=entry, current_batch=current
    )
    assert result["status"] == "unknown" and result["reason"] == "exit_evidence_unavailable"


def test_cutoff_crossed_during_final_binding_read_is_unknown(bound, monkeypatch):
    live, clock, saved, _, entry, current = _prepared(bound)
    read = exit_check.bindings.read_binding
    count = [0]

    def cross_after_read(*args, **kwargs):
        result = read(*args, **kwargs)
        count[0] += 1
        if count[0] == 2:
            clock[0] += timedelta(minutes=16)
        return result

    monkeypatch.setattr(exit_check, "bindings", SimpleNamespace(read_binding=cross_after_read))
    result = exit_check.inspect_exit(
        live, saved["binding_id"], entry_batch=entry, current_batch=current
    )
    assert result["status"] == "unknown" and result["reason"] == "exit_evidence_unavailable"
