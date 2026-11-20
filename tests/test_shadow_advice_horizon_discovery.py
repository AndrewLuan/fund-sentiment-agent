"""离线验证已登记影子建议发现与持有对照准备。"""

import sqlite3
from datetime import timedelta

from test_shadow_advice_horizon_binding import bound as bound
from test_shadow_advice_horizon_control import sell_binding as sell_binding
from test_shadow_advice_horizon_protocol import configured as configured

from fund_research import shadow_advice_horizon_binding as bindings
from fund_research import shadow_advice_horizon_control as controls
from fund_research import shadow_advice_horizon_discovery as discovery
from fund_research import shadow_advice_horizon_protocol as plans


def test_discovery_recovers_existing_buy_binding(bound):
    live, _, _, scenario, saved = bound
    result = discovery.discover_registered_advice(live)
    assert result["status"] == "observed", result
    item = next(row for row in result["items"] if row["scenario_id"] == scenario)
    assert item["status"] == "ready" and item["binding_id"] == saved["binding_id"]
    count = len(live.ledger._read(bindings._EVENTS))
    repeated = discovery.discover_registered_advice(live)
    assert repeated["status"] == "observed"
    assert len(live.ledger._read(bindings._EVENTS)) == count
    urgent = discovery.discover_registered_advice(live, timely_only=True)
    assert urgent["discovery_order"] == "deadline_ascending_scenario_id_ascending"
    assert (
        next(row for row in urgent["items"] if row["scenario_id"] == scenario)["status"] == "ready"
    )


def test_discovery_creates_and_reuses_holding_control(sell_binding):
    live, saved = sell_binding
    scenario = saved["event"]["identity"]["binding"]["scenario_id"]
    result = discovery.discover_registered_advice(live, timely_only=True)
    item = next(row for row in result["items"] if row["scenario_id"] == scenario)
    assert item["status"] == "ready", item
    assert item["control_id"]
    count = len(live.ledger._read(controls._CREATIONS))
    repeated = discovery.discover_registered_advice(live)
    again = next(row for row in repeated["items"] if row["scenario_id"] == scenario)
    assert again["status"] == "ready" and again["control_id"] == item["control_id"]
    assert len(live.ledger._read(controls._CREATIONS)) == count


def test_urgent_scan_recovers_sell_control_after_temporary_failure(sell_binding, monkeypatch):
    live, saved = sell_binding
    scenario = saved["event"]["identity"]["binding"]["scenario_id"]
    with monkeypatch.context() as patch:
        patch.setattr(
            controls,
            "create_control",
            lambda *_: {"status": "unknown", "reason": "synthetic_interruption"},
        )
        first = discovery.discover_registered_advice(live, timely_only=True)
    assert (
        next(row for row in first["items"] if row["scenario_id"] == scenario)["status"] == "unknown"
    )
    recovered = discovery.discover_registered_advice(live, timely_only=True)
    item = next(row for row in recovered["items"] if row["scenario_id"] == scenario)
    assert item["status"] == "ready" and item["control_id"]


def test_expired_unbound_advice_is_not_backfilled(configured):
    live, clock, policy = configured
    plan = plans.register_protocol(live, policy)
    clock[0] = plans._instant(policy["start_at"]) + timedelta(minutes=1)
    live._synthetic_fetch_state["last"] = clock[0].astimezone(plans._ZONE).date()
    live.cycle()
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        scenario = db.execute(
            "SELECT id FROM shadow_advice WHERE status=? LIMIT 1", ("submitted",)
        ).fetchone()[0]
    clock[0] += timedelta(days=1)
    result = discovery.discover_registered_advice(live)
    item = next(row for row in result["items"] if row["scenario_id"] == scenario)
    assert item["status"] == "unknown"
    assert item["protocol_id"] == plan["protocol_id"]
    assert not live.ledger._read(bindings._EVENTS)
    urgent = discovery.discover_registered_advice(live, timely_only=True)
    assert all(row["scenario_id"] != scenario for row in urgent["items"])
