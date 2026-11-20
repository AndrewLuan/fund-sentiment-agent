"""离线核对固定期限卖出对照的退出条件。"""

import json
import sqlite3
from datetime import datetime, time
from zoneinfo import ZoneInfo

import pandas as pd
from test_shadow_advice_horizon_control import sell_binding as sell_binding
from test_shadow_advice_horizon_protocol import configured as configured

from fund_research import shadow_advice_horizon_control as controls
from fund_research import shadow_advice_horizon_control_check as checks
from fund_research import shadow_advice_horizon_schedule as schedules


def _ready(sell_binding):
    live, saved = sell_binding
    created = controls._create_control(live, saved["binding_id"])
    assert created["status"] == "created"
    assert (
        checks.inspect_control_exit(live, saved["binding_id"], current_batch={})["reason"]
        == "before_submission"
    )
    day = datetime.fromisoformat(
        schedules.schedule(live, saved["binding_id"])["first_submission_date"]
    ).date()
    clock = live._synthetic_control_clock
    clock[0] = datetime.combine(day, time(20, 30), ZoneInfo("Asia/Shanghai"))

    def fetch(code):
        dates = pd.bdate_range(end=day, periods=25)
        return pd.DataFrame(
            {
                "fund_code": code,
                "nav_date": dates,
                "unit_nav": [1 + (value.toordinal() % 1000) / 1000 for value in dates],
                "observed_at": clock[0].isoformat(),
                "source": "synthetic",
            }
        )

    live.fetcher = fetch
    batch = live._capture_refresh_history()[3]
    return live, saved, created, batch


def test_control_exit_checks_frozen_holding_and_current_nav(sell_binding):
    live, saved, created, batch = _ready(sell_binding)
    result = checks.inspect_control_exit(live, saved["binding_id"], current_batch=batch)
    assert result["status"] == "ready_for_transaction_check"
    assert result["execution_authorized"] is False
    assert result["holding"]["units_exact"] == "10"
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        raw = db.execute(
            "SELECT state FROM accounts WHERE id=?", (created["control_id"],)
        ).fetchone()[0]
        state = json.loads(raw)
        state["lots"][0]["units"] = "9999"
        db.execute(
            "UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), created["control_id"])
        )
    assert (
        checks.inspect_control_exit(live, saved["binding_id"], current_batch=batch)["status"]
        == "unknown"
    )
