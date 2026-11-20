"""离线验证逐建议卖出持有对照的事前身份和写后观察。"""

import json
import sqlite3
import types
from datetime import timedelta

import pytest
from test_shadow_advice_horizon_protocol import configured as configured

from fund_research import shadow_advice_horizon_binding as bindings
from fund_research import shadow_advice_horizon_control as controls
from fund_research import shadow_advice_horizon_protocol as protocols


@pytest.fixture
def sell_binding(configured):
    live, clock, policy = configured
    for code in live.funds:
        policy["funds"][code]["sell_holding"]["nav_source"] = "fixture"
    live.settings = live.settings.model_copy(
        update={
            "shadow_sell_policies": {
                code: policy["funds"][code]["sell_holding"] for code in live.funds
            }
        }
    )
    plan = protocols.register_protocol(live, policy)
    clock[0] = protocols._instant(policy["start_at"]) + timedelta(minutes=1)
    live._synthetic_fetch_state["last"] = clock[0].astimezone(protocols._ZONE).date()

    def tick():
        value = clock[0]
        clock[0] += timedelta(microseconds=1)
        return value

    live.clock = live.ledger.clock = live.paper.clock = tick
    fetch = live.fetcher

    def falling(code):
        frame = fetch(code)
        frame["unit_nav"] = list(reversed(frame["unit_nav"].tolist()))
        return frame

    live.fetcher = falling
    live.cycle()
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        rows = db.execute("SELECT id,payload FROM shadow_advice").fetchall()
    scenario = next(key for key, raw in rows if json.loads(raw)["intent"]["action"] == "sell")
    saved = bindings.register_binding(live, protocol_id=plan["protocol_id"], scenario_id=scenario)
    assert saved["status"] == "ready"
    live._synthetic_control_clock = clock
    return live, saved


def test_public_control_is_separate_and_idempotent(sell_binding):
    live, saved = sell_binding
    result = controls.create_control(live, saved["binding_id"])
    assert result["status"] == "created" and result["created"]
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        original = json.loads(
            db.execute(
                "SELECT state FROM accounts WHERE id=?",
                (saved["event"]["identity"]["binding"]["scenario_id"],),
            ).fetchone()[0]
        )
        control = json.loads(
            db.execute("SELECT state FROM accounts WHERE id=?", (result["control_id"],)).fetchone()[
                0
            ]
        )
    assert control["orders"] == []
    assert control["initial_holding"]["units"] == original["initial_holding"]["units"]
    assert control["initial_holding"]["cost"] == original["initial_holding"]["cost"]
    item = saved["event"]["identity"]["binding"]
    controls._validate_fresh_control(control, item, result["control_id"])
    tampered = json.loads(json.dumps(control))
    tampered["initial_holding"]["units"] = "9999"
    with pytest.raises(ValueError, match="initial assumption changed"):
        controls._validate_fresh_control(tampered, item, result["control_id"])
    repeat = controls.create_control(live, saved["binding_id"])
    assert repeat["status"] == "created" and not repeat["created"]
    assert repeat["control_id"] == result["control_id"]


def test_control_cannot_backdate_after_deadline(sell_binding):
    live, saved = sell_binding
    cutoff = protocols._instant(saved["event"]["identity"]["binding"]["deadline"])
    live.clock = live.ledger.clock = live.paper.clock = lambda: cutoff
    result = controls._create_control(live, saved["binding_id"])
    assert result["status"] == "unknown" and result["reason"] == "control_timing_unavailable"
    assert not live.ledger._read(controls._EVENTS)


def test_control_creation_observation_double_failure_stays_unknown(sell_binding, monkeypatch):
    live, saved = sell_binding
    append = live.ledger._append

    def fail(name, row):
        if name == controls._CREATION_FINALS + "_sync_observations":
            append(name, row)
            raise OSError("observation failed after append")
        if name == controls._CREATION_FINALS + "_uncertainties":
            raise OSError("uncertainty write failed")
        return append(name, row)

    monkeypatch.setattr(live.ledger, "_append", fail)
    first = controls._create_control(live, saved["binding_id"])
    assert first["status"] == "unknown" and first["reason"] == "control_creation_observation_failed"
    monkeypatch.setattr(live.ledger, "_append", append)
    result = controls._create_control(live, saved["binding_id"])
    assert (
        result["status"] == "unknown"
        and result["reason"] == "in_process_control_observation_uncertain"
    )
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        count = db.execute(
            "SELECT count(*) FROM scenarios WHERE id LIKE 'shadow-control-%'"
        ).fetchone()[0]
    assert count == 1


def test_binding_deleted_after_control_commit_keeps_control_unknown(sell_binding, monkeypatch):
    live, saved = sell_binding
    append = live.ledger._append

    def remove(name, row):
        result = append(name, row)
        if name == controls._CREATIONS:
            (live.ledger.root / f"{bindings._EVENTS}.jsonl").unlink()
        return result

    monkeypatch.setattr(live.ledger, "_append", remove)
    first = controls._create_control(live, saved["binding_id"])
    assert first["status"] == "unknown" and first["reason"] == "control_creation_observation_failed"
    monkeypatch.setattr(live.ledger, "_append", append)
    result = controls._create_control(live, saved["binding_id"])
    assert (
        result["status"] == "unknown"
        and result["reason"] == "in_process_control_observation_uncertain"
    )
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        count = db.execute(
            "SELECT count(*) FROM scenarios WHERE id LIKE 'shadow-control-%'"
        ).fetchone()[0]
    assert count == 1


def test_cloned_validator_with_foreign_globals_is_rejected(sell_binding, monkeypatch):
    live, saved = sell_binding
    original = controls._validate_fresh_control
    forged = types.FunctionType(
        original.__code__,
        dict(original.__globals__),
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )
    monkeypatch.setattr(controls, "_validate_fresh_control", forged)
    with pytest.raises(ValueError, match="loaded code changed"):
        controls._create_control(live, saved["binding_id"])
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        assert (
            db.execute(
                "SELECT count(*) FROM scenarios WHERE id LIKE 'shadow-control-%'"
            ).fetchone()[0]
            == 0
        )
