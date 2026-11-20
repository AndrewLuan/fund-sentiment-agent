"""离线验证既有影子日度观察的身份与未知边界。"""

import copy
import sqlite3

from test_shadow_advice_horizon_binding import bound as bound
from test_shadow_advice_horizon_protocol import configured as configured

from fund_research import daily_supervision as daily
from fund_research import shadow_advice_horizon_daily as horizon_daily
from fund_research.shadow import ShadowStore


def test_daily_snapshots_are_versioned_observations_not_paid_profit(bound):
    live, clock, _, _, saved = bound
    binding_id = saved["binding_id"]
    before = horizon_daily.observations(live, binding_id)
    assert before["status"] == "waiting" and before["observations"] == []
    item = saved["event"]["identity"]["binding"]
    store = ShadowStore(live.root / "shadow.sqlite3", clock=live.clock).paper
    day = clock[0].astimezone().date().isoformat()
    row = daily.refresh(store, item["scenario_id"], item["order_id"], day, None, None)
    result = horizon_daily.observations(live, binding_id)
    assert result["status"] == "observed"
    assert result["paid_net_profit"] == "unknown" and result["raw_nav_association"] == "unknown"
    assert result["observations"][0]["fingerprint"] == row["fingerprint"]
    assert result["observations"][0]["calculation_verified"] is True
    assert result["observations"][0]["result"]["buy_status"] == "pending"
    assert "final_profit_exact" not in result["observations"][0]["result"]
    assert result["observations"][0]["source_file_integrity"] == "missing"
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        db.execute("UPDATE daily_supervision SET fingerprint=?", ("0" * 64,))
    damaged = horizon_daily.observations(live, binding_id)
    assert damaged["status"] == "unknown"
    assert damaged["observations"][0]["calculation_verified"] is False
    assert damaged["observations"][0]["result"] is None


def test_different_fund_self_consistent_snapshot_is_not_attributed(bound, monkeypatch):
    live, clock, _, _, saved = bound
    item = saved["event"]["identity"]["binding"]
    store = ShadowStore(live.root / "shadow.sqlite3", clock=live.clock).paper
    load = store._load

    def forged(db, account):
        state = copy.deepcopy(load(db, account))
        state["orders"][0]["fund_code"] = "000999"
        return state

    monkeypatch.setattr(store, "_load", forged)
    daily.refresh(
        store,
        item["scenario_id"],
        item["order_id"],
        clock[0].date(),
        {
            "fund_code": "000999",
            "nav_date": clock[0].date().isoformat(),
            "nav": "999",
            "observed_at": clock[0].isoformat(),
        },
        None,
    )
    monkeypatch.setattr(store, "_load", load)
    result = horizon_daily.observations(live, saved["binding_id"])
    assert result["status"] == "unknown"
    assert result["observations"][0]["calculation_verified"] is False
    assert result["observations"][0]["result"] is None
