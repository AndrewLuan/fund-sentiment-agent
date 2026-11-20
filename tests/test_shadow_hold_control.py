"""离线验证卖出场景衍生的独立假设持有账户。"""

import hashlib
import json
import sqlite3
from datetime import timedelta

import pytest
from test_live import rig as rig

from fund_research.paper import _instant
from fund_research.shadow import ShadowStore
from fund_research.shadow_advice import prepare


@pytest.fixture
def sell_scenario(tmp_path, rig):
    live, clock, _ = rig
    fetch = live.fetcher

    def falling(code):
        frame = fetch(code)
        frame["unit_nav"] = list(reversed(frame["unit_nav"].tolist()))
        return frame

    live.fetcher = falling
    live.cycle()
    cycle = json.loads((live.root / "cycle-latest.json").read_text())
    with live.paper._connect() as db:
        advice = live.paper._load(db, "frequency")["advices"][0]["intent"]
    fund = advice["fund_code"]
    store = ShadowStore(tmp_path / "shadow-control.db", lambda: clock[0])
    result = prepare(
        store,
        intent=advice,
        strategy_account="frequency",
        method_id=cycle["frequency_method_id"],
        snapshot_path=cycle["snapshot"],
        snapshot_sha256=cycle["snapshot_sha256"],
        rules=live.funds[fund].rules,
        sell_assumption={
            "units": "10",
            "cost": "11",
            "confirm_date": "2025-02-01",
            "available_date": "2025-02-03",
            "nav_observation": {
                "fund_code": fund,
                "nav_date": "2025-02-28",
                "nav": "1",
                "observed_at": "2025-02-28T12:00:00+00:00",
            },
            "nav_source": "fixture",
        },
        live_session=live,
    )
    assert result["status"] == "submitted"
    return store, clock, result["scenario_id"]


def test_hold_control_clones_assumption_without_creating_order(sell_scenario):
    store, clock, source = sell_scenario
    binding_id = hashlib.sha256(b"synthetic binding").hexdigest()
    result = store.create_hold_control(source_scenario_id=source, binding_id=binding_id)
    assert result["status"] == "created"
    with sqlite3.connect(store.path) as db:
        original = json.loads(
            db.execute("SELECT state FROM accounts WHERE id=?", (source,)).fetchone()[0]
        )
        control = json.loads(
            db.execute(
                "SELECT state FROM accounts WHERE id=?", (result["scenario_id"],)
            ).fetchone()[0]
        )
        assert control["orders"] == []
        assert control["initial_holding"]["units"] == original["initial_holding"]["units"]
        assert control["initial_holding"]["cost"] == original["initial_holding"]["cost"]
        assert _instant(control["initial_holding"]["created_at"]) == _instant(clock[0])
    clock[0] += timedelta(days=1)
    assert (
        store.create_hold_control(source_scenario_id=source, binding_id=binding_id)["status"]
        == "existing"
    )


def test_hold_control_does_not_backfill_after_deadline(sell_scenario):
    store, clock, source = sell_scenario
    clock[0] += timedelta(days=1)
    with pytest.raises(ValueError, match="timing unavailable"):
        store.create_hold_control(
            source_scenario_id=source, binding_id=hashlib.sha256(b"late").hexdigest()
        )
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT count(*) FROM scenarios").fetchone()[0] == 1


def test_control_creation_respects_caller_transaction_rollback(sell_scenario):
    store, _, source = sell_scenario
    binding_id = hashlib.sha256(b"rollback").hexdigest()
    with sqlite3.connect(store.path, isolation_level=None) as db:
        db.execute("BEGIN IMMEDIATE")
        created = store._create_hold_control_tx(
            db, source_scenario_id=source, binding_id=binding_id
        )
        assert created["created"]
        db.rollback()
    with sqlite3.connect(store.path) as db:
        assert (
            db.execute(
                "SELECT count(*) FROM accounts WHERE id=?", (created["scenario_id"],)
            ).fetchone()[0]
            == 0
        )
        assert (
            db.execute(
                "SELECT count(*) FROM scenarios WHERE id=?", (created["scenario_id"],)
            ).fetchone()[0]
            == 0
        )


def test_control_refuses_account_trigger(sell_scenario):
    store, _, source = sell_scenario
    with sqlite3.connect(store.path) as db:
        db.execute(
            "CREATE TRIGGER poison_control AFTER INSERT ON accounts WHEN NEW.id LIKE 'shadow-control-%' BEGIN UPDATE accounts SET state=json_set(NEW.state, '$.initial_holding.units', '9999') WHERE id=NEW.id; END"
        )
    with pytest.raises(ValueError, match="trigger unavailable"):
        store.create_hold_control(
            source_scenario_id=source, binding_id=hashlib.sha256(b"trigger").hexdigest()
        )
    with sqlite3.connect(store.path) as db:
        assert (
            db.execute("SELECT count(*) FROM accounts WHERE id LIKE 'shadow-control-%'").fetchone()[
                0
            ]
            == 0
        )
