"""离线核对期限协议与单笔影子建议的事前绑定。"""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Barrier
from types import SimpleNamespace

import pytest
import test_live
from test_sentiment_missing_decision import _make_rig
from test_shadow_advice_horizon_protocol import configured as configured

from fund_research import sentiment_missing_apply, sentiment_missing_decision
from fund_research import shadow_advice_horizon_binding as binding
from fund_research import shadow_advice_horizon_protocol as protocol
from fund_research.shadow import scenario_identity


@pytest.fixture
def bound(configured):
    live, clock, policy = configured
    plan = protocol.register_protocol(live, policy)
    clock[0] = protocol._instant(policy["start_at"]) + timedelta(minutes=1)
    live._synthetic_fetch_state["last"] = clock[0].astimezone(protocol._ZONE).date()
    live.cycle()
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        scenario_id = db.execute("SELECT id FROM shadow_advice LIMIT 1").fetchone()[0]
    result = binding.register_binding(
        live, protocol_id=plan["protocol_id"], scenario_id=scenario_id
    )
    return live, clock, plan, scenario_id, result


def test_bind_existing_frequency_shadow_order(bound):
    live, clock, plan, scenario_id, result = bound
    assert result["status"] == "ready"
    assert result["execution_authorized"] is False
    assert binding.read_binding(live, result["binding_id"])["status"] == "ready"
    again = binding.register_binding(live, protocol_id=plan["protocol_id"], scenario_id=scenario_id)
    assert again["binding_id"] == result["binding_id"]
    assert len(live.ledger._read(binding._EVENTS)) == 1
    clock[0] += timedelta(days=1)
    assert binding.read_binding(live, result["binding_id"])["status"] == "ready"


def test_changed_order_or_dependency_does_not_remain_ready(bound, monkeypatch):
    live, _, _, scenario_id, result = bound
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        db.execute(
            "UPDATE shadow_advice SET detail = ? WHERE id = ?", ("different-order", scenario_id)
        )
    assert binding.read_binding(live, result["binding_id"])["status"] == "unknown"
    monkeypatch.setattr(binding.shadow_advice, "find_verified_order", lambda *a, **kw: None)
    read = binding.read_binding(live, result["binding_id"])
    assert read["status"] == "unknown" and read["reason"] == "binding_source_unavailable"


def test_forged_buy_request_payload_invalidates_binding(bound):
    live, _, _, scenario_id, result = bound
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        raw = db.execute(
            "SELECT payload FROM requests WHERE account=? AND request=?", (scenario_id, scenario_id)
        ).fetchone()[0]
        payload = json.loads(raw)
        payload["amount"] = "999999"
        db.execute(
            "UPDATE requests SET payload=? WHERE account=? AND request=?",
            (json.dumps(payload, sort_keys=True), scenario_id, scenario_id),
        )
    assert binding.read_binding(live, result["binding_id"])["status"] == "unknown"


def test_new_binding_rechecks_configuration_under_account_lock(configured, monkeypatch):
    live, clock, policy = configured
    plan = protocol.register_protocol(live, policy)
    clock[0] = protocol._instant(policy["start_at"]) + timedelta(minutes=1)
    live._synthetic_fetch_state["last"] = clock[0].astimezone(protocol._ZONE).date()
    live.cycle()
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        scenario = db.execute("SELECT id FROM shadow_advice LIMIT 1").fetchone()[0]
    connect, calls = live.paper._connect, [0]

    def changed():
        calls[0] += 1
        if calls[0] == 2:
            live.settings = live.settings.model_copy(update={"shadow_enabled": False})
        return connect()

    monkeypatch.setattr(live.paper, "_connect", changed)
    with pytest.raises(ValueError, match="shadow configuration unavailable"):
        binding.register_binding(live, protocol_id=plan["protocol_id"], scenario_id=scenario)
    assert not live.ledger._read(binding._EVENTS)


def test_existing_binding_keeps_frozen_rules_after_configuration_changes(bound):
    live, _, plan, scenario, result = bound
    live.settings = live.settings.model_copy(
        update={
            "enabled": False,
            "shadow_enabled": False,
            "shadow_buy_amounts": {code: "1" for code in live.funds},
        }
    )
    assert protocol.read_protocol(live, plan["protocol_id"])["status"] == "unknown"
    assert protocol.read_historical_protocol(live, plan["protocol_id"])["status"] == "ready"
    assert (
        protocol.read_historical_protocol(live, plan["protocol_id"])["current_configuration"]
        == "not_checked"
    )
    assert binding.read_binding(live, result["binding_id"])["status"] == "ready"
    assert (
        binding.register_binding(live, protocol_id=plan["protocol_id"], scenario_id=scenario)[
            "status"
        ]
        == "ready"
    )
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        other = db.execute(
            "SELECT id FROM shadow_advice WHERE id != ? LIMIT 1", (scenario,)
        ).fetchone()[0]
    assert (
        binding.register_binding(live, protocol_id=plan["protocol_id"], scenario_id=other)["status"]
        == "unknown"
    )
    with sqlite3.connect(live.paper.path) as db:
        row = db.execute("SELECT state FROM accounts WHERE id='sentiment'").fetchone()
        account = json.loads(row[0])
        account["name"] = "different account"
        db.execute("UPDATE accounts SET state=? WHERE id='sentiment'", (json.dumps(account),))
    assert protocol.read_historical_protocol(live, plan["protocol_id"])["status"] == "unknown"


def test_binding_after_deadline_never_appends(configured):
    live, clock, policy = configured
    plan = protocol.register_protocol(live, policy)
    clock[0] = protocol._instant(policy["start_at"]) + timedelta(minutes=1)
    live._synthetic_fetch_state["last"] = clock[0].astimezone(protocol._ZONE).date()
    live.cycle()
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        scenario_id = db.execute("SELECT id FROM shadow_advice LIMIT 1").fetchone()[0]
    clock[0] += timedelta(days=1)
    result = binding.register_binding(
        live, protocol_id=plan["protocol_id"], scenario_id=scenario_id
    )
    assert result["status"] == "unknown" and result["reason"] == "binding_deadline_passed"
    assert not live.ledger._read(binding._EVENTS)


@pytest.mark.parametrize(
    "stage", [binding._EVENTS, binding._FINALS, binding._FINALS + "_sync_observations"]
)
def test_interrupted_binding_remains_unknown(configured, monkeypatch, stage):
    live, clock, policy = configured
    plan = protocol.register_protocol(live, policy)
    clock[0] = protocol._instant(policy["start_at"]) + timedelta(minutes=1)
    live._synthetic_fetch_state["last"] = clock[0].astimezone(protocol._ZONE).date()
    live.cycle()
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        scenario_id = db.execute("SELECT id FROM shadow_advice LIMIT 1").fetchone()[0]
    append = live.ledger._append

    def interrupt(name, row):
        value = append(name, row)
        if name == stage:
            raise OSError("synthetic write interruption")
        return value

    monkeypatch.setattr(live.ledger, "_append", interrupt)
    with pytest.raises(OSError, match="synthetic write interruption"):
        binding.register_binding(live, protocol_id=plan["protocol_id"], scenario_id=scenario_id)
    monkeypatch.setattr(live.ledger, "_append", append)
    assert (
        binding.register_binding(live, protocol_id=plan["protocol_id"], scenario_id=scenario_id)[
            "status"
        ]
        == "unknown"
    )
    assert len(live.ledger._read(binding._EVENTS)) == 1
    from fund_research import shadow_advice_horizon_discovery as discovery

    result = discovery.discover_registered_advice(live, timely_only=True)
    item = next(row for row in result["items"] if row["scenario_id"] == scenario_id)
    assert item["status"] == "unknown"


def test_concurrent_binding_does_not_duplicate(configured):
    live, clock, policy = configured
    plan = protocol.register_protocol(live, policy)
    clock[0] = protocol._instant(policy["start_at"]) + timedelta(minutes=1)
    live._synthetic_fetch_state["last"] = clock[0].astimezone(protocol._ZONE).date()
    live.cycle()
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        scenario_id = db.execute("SELECT id FROM shadow_advice LIMIT 1").fetchone()[0]
    barrier = Barrier(2)

    def attempt():
        barrier.wait(timeout=5)
        return binding.register_binding(
            live, protocol_id=plan["protocol_id"], scenario_id=scenario_id
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(attempt), pool.submit(attempt)]
        results = [job.result(timeout=30) for job in jobs]
    assert any(item["status"] == "ready" for item in results)
    assert all(item["status"] in {"ready", "waiting"} for item in results)
    assert len(live.ledger._read(binding._EVENTS)) == 1


@pytest.mark.parametrize("falling", [False, True], ids=["buy", "sell"])
def test_missing_fallback_shadow_has_separate_origin_and_historical_binding(
    tmp_path, monkeypatch, falling
):
    original = test_live.rig.__wrapped__
    registered = {}

    def with_plan(path):
        live, clock, state = original(path)
        clock[0] -= timedelta(minutes=4)
        sell = {
            code: {
                "units": "10",
                "holding_days": 30,
                "cost_basis": "units_times_latest_nav",
                "assumption_source": "synthetic holding",
                "nav_source": "fixture",
            }
            for code in live.funds
        }
        live.settings = live.settings.model_copy(
            update={
                "shadow_enabled": True,
                "shadow_buy_amounts": {code: "100" for code in live.funds},
                "shadow_buy_sources": {code: "synthetic" for code in live.funds},
                "shadow_sell_policies": sell,
            }
        )
        live.initialize()
        start = clock[0] + timedelta(minutes=1)
        policy = {
            "start_at": start.isoformat(),
            "end_date": (start + timedelta(days=30)).date().isoformat(),
            "exit_submission_cutoff": "20:45:00",
            "funds": {
                code: {
                    "rules": fund.rules.model_dump(mode="json"),
                    "rule_sources": fund.rule_sources,
                    "buy_amount": "100",
                    "buy_amount_source": "synthetic",
                    "sell_holding": sell[code],
                }
                for code, fund in live.funds.items()
            },
        }
        registered["plan"] = protocol.register_protocol(live, policy)["protocol_id"]
        clock[0] += timedelta(minutes=4)
        return live, clock, state

    monkeypatch.setattr(test_live, "rig", SimpleNamespace(__wrapped__=with_plan))
    live, clock, _, ids = _make_rig(tmp_path, ticking=True, falling=falling)
    clock[0] += timedelta(minutes=5)
    decision = sentiment_missing_decision.freeze_missing_decision(live, **ids)
    clock[0] += timedelta(microseconds=1)
    if not falling:
        with sqlite3.connect(live.paper.path) as db:
            row = db.execute("SELECT state FROM accounts WHERE id='sentiment'").fetchone()
            account = json.loads(row[0])
            account["cash"] = "0"
            db.execute("UPDATE accounts SET state=? WHERE id='sentiment'", (json.dumps(account),))
    result = sentiment_missing_apply.apply_missing_decision(live, decision["event"]["record_id"])
    intent = result["advice"]["intent"]
    assert intent["action"] == ("sell" if falling else "buy")
    assert result["status"] == "blocked"
    scenario = scenario_identity("sentiment", intent["request_id"], "1")
    saved = binding.register_binding(live, protocol_id=registered["plan"], scenario_id=scenario)
    assert saved["status"] == "ready"
    assert saved["event"]["identity"]["binding"]["origin"] == "missing_evidence_fallback"
    assert saved["event"]["identity"]["binding"]["sentiment_success_eligible"] is False
    clock[0] += timedelta(days=1)
    assert binding.read_binding(live, saved["binding_id"])["status"] == "ready"
    live._test_fetch_state["last"] = clock[0].astimezone(protocol._ZONE).date()
    live.cycle()
    assert binding.read_binding(live, saved["binding_id"])["status"] == "ready"
    live.settings = live.settings.model_copy(update={"enabled": False, "shadow_enabled": False})
    assert binding.read_binding(live, saved["binding_id"])["status"] == "ready"
    if falling:
        with sqlite3.connect(live.root / "shadow.sqlite3") as db:
            raw = db.execute(
                "SELECT payload FROM requests WHERE account=? AND request=?", (scenario, scenario)
            ).fetchone()[0]
            forged = json.loads(raw)
            forged["units"] = "999999"
            db.execute(
                "UPDATE requests SET payload=? WHERE account=? AND request=?",
                (json.dumps(forged, sort_keys=True), scenario, scenario),
            )
        assert binding.read_binding(live, saved["binding_id"])["status"] == "unknown"
