"""离线验证卖出建议的实际日常推进与持有对照到账。"""

import json
import sqlite3
from datetime import datetime, time
from time import perf_counter
from zoneinfo import ZoneInfo

import pandas as pd
from test_shadow_advice_horizon_control import sell_binding as sell_binding
from test_shadow_advice_horizon_protocol import configured as configured

from fund_research import shadow_advice_horizon_control as controls
from fund_research import shadow_advice_horizon_protocol as plans
from fund_research import shadow_advice_horizon_run as daily
from fund_research.paper import _offset


def test_sell_awaiting_payment_has_current_verified_daily_snapshot(sell_binding):
    live, saved = sell_binding
    item = saved["event"]["identity"]["binding"]
    policy = plans._policy(
        plans.read_historical_protocol(live, item["protocol_id"])["event"]["identity"]["policy"]
    )
    rules = policy.funds[item["fund_code"]].rules
    assert controls.create_control(live, saved["binding_id"])["status"] == "created"
    live.settings = live.settings.model_copy(update={"daily_supervision_enabled": True})
    execution_day = datetime.fromisoformat(item["target_date"]).date()
    payment_pending_day = _offset(execution_day, rules.confirmation_sessions, rules)
    clock = live._synthetic_control_clock
    clock[0] = datetime.combine(payment_pending_day, time(20, 30), ZoneInfo("Asia/Shanghai"))
    live._synthetic_fetch_state["last"] = payment_pending_day
    live.refresh()
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        state = json.loads(
            db.execute("SELECT state FROM accounts WHERE id=?", (item["scenario_id"],)).fetchone()[
                0
            ]
        )
    original = next(order for order in state["orders"] if order["order_id"] == item["order_id"])
    assert original["status"] == "awaiting_payment"
    result = daily.advance_registered_advice(live)
    row = next(row for row in result["items"] if row.get("binding_id") == saved["binding_id"])
    assert row["daily_freshness"]["status"] == "current", row


def test_sell_daily_refresh_holding_control_and_paid_comparison(sell_binding, monkeypatch):
    live, saved = sell_binding
    item = saved["event"]["identity"]["binding"]
    policy = plans._policy(
        plans.read_historical_protocol(live, item["protocol_id"])["event"]["identity"]["policy"]
    )
    rules = policy.funds[item["fund_code"]].rules
    clock = live._synthetic_control_clock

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
    advance_one = daily._advance_one
    discover = daily.discovery.discover_registered_advice

    def timed_advance(session, row, current):
        started = perf_counter()
        result = advance_one(session, row, current)
        print(
            f"SHADOW_STAGE fund={row.get('fund_code')} action={row.get('action')} "
            f"status={result.get('status')} reason={result.get('reason')} "
            f"seconds={perf_counter() - started:.3f}",
            flush=True,
        )
        return result

    monkeypatch.setattr(daily, "_advance_one", timed_advance)

    def timed_discover(session):
        started = perf_counter()
        result = discover(session)
        print(
            f"SHADOW_DISCOVERY items={len(result.get('items', []))} "
            f"status={result.get('status')} seconds={perf_counter() - started:.3f}",
            flush=True,
        )
        return result

    monkeypatch.setattr(daily.discovery, "discover_registered_advice", timed_discover)
    first = daily.advance_registered_advice(live)
    item_result = next(
        row for row in first["items"] if row.get("binding_id") == saved["binding_id"]
    )
    assert item_result["status"] == "waiting" and item_result["reason"] == "before_submission"

    def refresh(day):
        clock[0] = datetime.combine(day, time(20, 30), ZoneInfo("Asia/Shanghai"))
        started = perf_counter()
        result = live.refresh()
        print(f"SHADOW_REFRESH date={day} seconds={perf_counter() - started:.3f}", flush=True)
        return result

    original_day = datetime.fromisoformat(item["target_date"]).date()
    refresh(original_day)
    refresh(_offset(original_day, rules.redemption_payment_sessions, rules))
    scheduled = datetime.fromisoformat(item_result["schedule"]["first_submission_date"]).date()
    refresh(scheduled)
    submitted = daily.advance_registered_advice(live)
    target = next(row for row in submitted["items"] if row.get("binding_id") == saved["binding_id"])
    assert target["status"] == "submitted", target
    target_day = datetime.fromisoformat(
        target["exit"]["completion_event"]["identity"]["target_date"]
    ).date()
    refresh(target_day)
    refresh(_offset(target_day, rules.redemption_payment_sessions, rules))
    complete = daily.advance_registered_advice(live)
    outcome = next(row for row in complete["items"] if row.get("binding_id") == saved["binding_id"])
    assert outcome["status"] == "observed", outcome
    content = outcome["archive"]["event"]["identity"]["case"]["content"]["result"]
    assert content["scope"] == "local_shadow_assumed_holding"
    assert content["comparison"]["sell_minus_hold_exact"] is not None
    assert outcome["archive"]["included_in_main_account_win_rate"] is False
