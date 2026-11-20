"""离线验证已登记影子建议发现与持有对照准备。"""

import json
import sqlite3
from contextlib import nullcontext
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from test_shadow_advice_horizon_binding import bound as bound
from test_shadow_advice_horizon_control import sell_binding as sell_binding
from test_shadow_advice_horizon_protocol import configured as configured

from fund_research import shadow_advice_horizon_binding as bindings
from fund_research import shadow_advice_horizon_control as controls
from fund_research import shadow_advice_horizon_discovery as discovery
from fund_research import shadow_advice_horizon_protocol as plans
from fund_research.paper import AdviceIntent


def test_discovery_recovers_existing_buy_binding(bound):
    live, _, _, scenario, saved = bound
    row, verified = discovery._read_advice(live, scenario)
    intent = AdviceIntent.model_validate(json.loads(row[1])["intent"])
    prediction, fixed = discovery._frozen_prediction(verified, row[1], intent)
    assert prediction.prediction_id == intent.prediction_id and fixed is None
    proof = json.loads(verified[1])
    proof.update(origin="main_strategy_v3", horizon_protocol_id="a" * 64)
    assert (
        discovery._frozen_prediction((verified[0], json.dumps(proof)), row[1], intent)[1]
        == "a" * 64
    )
    proof.pop("horizon_protocol_id")
    with pytest.raises(ValueError, match="v3 horizon identity unavailable"):
        discovery._frozen_prediction((verified[0], json.dumps(proof)), row[1], intent)
    with pytest.raises(ValueError, match="shadow prediction proof unavailable"):
        discovery._frozen_prediction(("wrong-hash", verified[1]), row[1], intent)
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


def test_changed_prediction_proof_cannot_reuse_existing_binding(bound):
    live, _, _, scenario, _ = bound
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        raw = db.execute(
            "SELECT proof FROM shadow_advice_verified WHERE id=?", (scenario,)
        ).fetchone()[0]
        proof = json.loads(raw)
        proof["prediction"]["p_up"] = 0.123
        db.execute(
            "UPDATE shadow_advice_verified SET proof=? WHERE id=?", (json.dumps(proof), scenario)
        )
        db.commit()
    result = discovery._process_one(live, scenario)
    assert result["status"] == "unknown"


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


def test_real_protocols_bind_advice_when_deadline_crosses_midnight(configured):
    live, clock, policy = configured
    live.settings = live.settings.model_copy(update={"forecast_time": "23:55"})
    first_day = plans._instant(policy["start_at"]).astimezone(plans._ZONE).date() + timedelta(
        days=3
    )
    first_start = datetime.combine(first_day, datetime.min.time(), plans._ZONE).replace(
        hour=20, minute=30
    )
    first_policy = {
        **policy,
        "start_at": first_start.isoformat(),
        "end_date": first_day.isoformat(),
    }
    next_start = datetime.combine(first_day + timedelta(days=1), datetime.min.time(), plans._ZONE)
    second_policy = {**policy, "start_at": next_start.isoformat()}
    first = plans.register_protocol(live, first_policy)
    second = plans.register_protocol(live, second_policy)
    assert first["status"] == second["status"] == "ready"
    clock[0] = datetime.combine(first_day, datetime.min.time(), plans._ZONE).replace(
        hour=23, minute=56
    )
    live._synthetic_fetch_state["last"] = first_day
    live.cycle()
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        scenario = db.execute(
            "SELECT id FROM shadow_advice WHERE status='submitted' LIMIT 1"
        ).fetchone()[0]
    item = discovery._process_one(live, scenario)
    assert item["status"] == "ready", item
    assert item["protocol_id"] == first["protocol_id"]
    saved = bindings.read_binding(live, item["binding_id"])
    assert saved["status"] == "ready"
    assert plans._instant(saved["event"]["identity"]["binding"]["deadline"]).astimezone(
        plans._ZONE
    ).date() == first_day + timedelta(days=1)
    repeated = discovery._process_one(live, scenario)
    assert repeated["binding_id"] == item["binding_id"]


@pytest.mark.parametrize("action", ["buy", "sell"])
@pytest.mark.parametrize("v3", [False, True])
def test_discovery_uses_information_cutoff_across_protocol_boundary(monkeypatch, action, v3):
    cutoff = datetime(2026, 1, 1, 15, 59, tzinfo=timezone.utc)
    deadline = datetime(2026, 1, 1, 16, 1, tzinfo=timezone.utc)
    session = SimpleNamespace(
        lock=nullcontext(), ledger=SimpleNamespace(lock=nullcontext()), clock=lambda: cutoff
    )
    payload = json.dumps(
        {
            "intent": {
                "request_id": "request",
                "fund_code": "000001",
                "prediction_id": "prediction",
                "execution_date": "2026-01-02",
                "deadline": deadline.isoformat(),
                "probability": 0.7,
                "action": action,
            }
        }
    )
    monkeypatch.setattr(
        discovery,
        "_read_advice",
        lambda *_: (("scenario", payload, "submitted", None), ("sha", "proof")),
    )
    monkeypatch.setattr(
        discovery,
        "_frozen_prediction",
        lambda *_: (SimpleNamespace(information_cutoff=cutoff), "old" if v3 else None),
    )
    old = {"record_id": "old", "identity": {"policy": {"which": "old"}}}
    new = {"record_id": "new", "identity": {"policy": {"which": "new"}}}
    monkeypatch.setattr(plans, "_records", lambda *_: ({"old": old, "new": new}, {}, {}))
    monkeypatch.setattr(
        plans,
        "_policy",
        lambda policy: SimpleNamespace(
            start_at="2025-12-01T00:00:00+00:00"
            if policy["which"] == "old"
            else "2026-01-01T16:00:00+00:00",
            end_date=date(2026, 1, 1) if policy["which"] == "old" else date(2026, 1, 31),
            funds={"000001": {}},
        ),
    )
    monkeypatch.setattr(bindings, "_records", lambda *_: ({}, {}, {}))
    selected = []
    monkeypatch.setattr(
        bindings,
        "register_binding",
        lambda _session, **kwargs: (
            selected.append(kwargs["protocol_id"])
            or {
                "status": "ready",
                "binding_id": "binding",
                "event": {"identity": {"binding": {"fund_code": "000001", "action": action}}},
            }
        ),
    )
    monkeypatch.setattr(
        controls, "create_control", lambda *_: {"status": "created", "control_id": "control"}
    )
    result = discovery._process_one(session, "scenario")
    assert result["status"] == "ready" and selected == ["old"]
    monkeypatch.setattr(
        bindings,
        "_records",
        lambda *_: (
            {
                "existing": {
                    "identity": {"binding": {"scenario_id": "scenario", "protocol_id": "new"}}
                }
            },
            {},
            {},
        ),
    )
    selected.clear()
    existing = discovery._process_one(session, "scenario")
    if v3:
        assert existing["status"] == "unknown" and selected == []
    else:
        assert existing["status"] == "ready" and selected == ["new"]
