"""离线核验假设持仓卖出到账、费用与原始净值。"""

import json
import sqlite3
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from test_shadow_advice_horizon_control import sell_binding as sell_binding
from test_shadow_advice_horizon_protocol import configured as configured

from fund_research import provisional_paired_refresh as nav_batches
from fund_research import shadow_advice_horizon_protocol as protocols
from fund_research import shadow_advice_horizon_sell_audit as sell_audit
from fund_research.paper import _offset
from fund_research.shadow import ShadowStore


def test_sell_assumption_net_profit_requires_payment_and_raw_nav(sell_binding, monkeypatch):
    live, saved = sell_binding
    item = saved["event"]["identity"]["binding"]
    policy = protocols._policy(
        protocols.read_historical_protocol(live, item["protocol_id"])["event"]["identity"]["policy"]
    )
    clock = live._synthetic_control_clock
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
        clock[0] = datetime.combine(day, time(20, 30), ZoneInfo("Asia/Shanghai"))
        batch = live._capture_refresh_history()[3]
        store.advance(
            nav_batches._read_batch(live, batch, policy.funds, live.clock())[1], record_equity=False
        )
        return batch

    target = datetime.fromisoformat(item["target_date"]).date()
    sale_batch = capture(target)
    assert (
        sell_audit.audit_paid_sell(live, saved["binding_id"], sale_batch=sale_batch)["status"]
        == "waiting"
    )
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        raw_before_payment = db.execute(
            "SELECT state FROM accounts WHERE id=?", (item["scenario_id"],)
        ).fetchone()[0]
        forged = json.loads(raw_before_payment)
        sale = next(order for order in forged["orders"] if order["order_id"] == item["order_id"])
        sale["status"] = "paid"
        sale["confirmed_recorded_at"] = sale["executed_recorded_at"]
        sale["paid_recorded_at"] = sale["executed_recorded_at"]
        forged["cash"] = sale["proceeds"]
        db.execute(
            "UPDATE accounts SET state=? WHERE id=?", (json.dumps(forged), item["scenario_id"])
        )
    assert (
        sell_audit.audit_paid_sell(live, saved["binding_id"], sale_batch=sale_batch)["status"]
        == "unknown"
    )
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        db.execute(
            "UPDATE accounts SET state=? WHERE id=?", (raw_before_payment, item["scenario_id"])
        )
    capture(
        _offset(
            target,
            policy.funds[item["fund_code"]].rules.redemption_payment_sessions,
            policy.funds[item["fund_code"]].rules,
        )
    )
    result = sell_audit.audit_paid_sell(live, saved["binding_id"], sale_batch=sale_batch)
    assert result["status"] == "observed"
    assert result["label"]["cost_basis"] == "hypothetical_initial_holding"
    assert result["included_in_main_account_win_rate"] is False
    assert result["hold_control_comparison"] == "waiting" and result["training_eligible"] is False
    with monkeypatch.context() as patch:
        patch.setattr(sell_audit.nav_audit, "_implementation", lambda: "forged")
        patch.setattr(sell_audit.nav_audit, "_nav", lambda *args, **kwargs: {})
        assert (
            sell_audit.audit_paid_sell(live, saved["binding_id"], sale_batch=sale_batch)["status"]
            == "unknown"
        )
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        raw = db.execute(
            "SELECT state FROM accounts WHERE id=?", (item["scenario_id"],)
        ).fetchone()[0]
        state = json.loads(raw)
        state["initial_holding"]["cost"] = "999"
        state["initial_cash"] = "999"
        state["lots"][0]["initial_cost_exact"] = "999"
        state["orders"][0]["allocations"][0]["allocated_cost_exact"] = "999"
        db.execute(
            "UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), item["scenario_id"])
        )
    assert (
        sell_audit.audit_paid_sell(live, saved["binding_id"], sale_batch=sale_batch)["status"]
        == "unknown"
    )
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        state = json.loads(raw)
        state["lots"].append({"fund_code": item["fund_code"], "units": "5"})
        db.execute(
            "UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), item["scenario_id"])
        )
    assert (
        sell_audit.audit_paid_sell(live, saved["binding_id"], sale_batch=sale_batch)["status"]
        == "unknown"
    )
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        state = json.loads(raw)
        state["cash"] = "999999"
        db.execute(
            "UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), item["scenario_id"])
        )
    assert (
        sell_audit.audit_paid_sell(live, saved["binding_id"], sale_batch=sale_batch)["status"]
        == "unknown"
    )
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        db.execute("UPDATE accounts SET state=? WHERE id=?", (raw, item["scenario_id"]))
    Path(
        next(
            row["snapshot"]["path"]
            for row in sale_batch["results"]
            if row["fund_code"] == item["fund_code"]
        )
    ).unlink()
    assert (
        sell_audit.audit_paid_sell(live, saved["binding_id"], sale_batch=sale_batch)["status"]
        == "unknown"
    )
