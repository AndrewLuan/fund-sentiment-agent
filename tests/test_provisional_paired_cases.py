"""以合成账户验证配对逐批审计及原策略账户边界。

复用受控配对初始化、合成预测和净值 fixture，覆盖持有、待到账、已结清及
写后回执缺失。所有账本位于临时目录，测试不访问真实行情或创建真实交易。
"""

import json
import sqlite3
from datetime import date, datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

import pytest
from test_paired_complete_chain import _forecast
from test_paired_complete_chain import complete_setup as complete_setup
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_liquidation_terms import controlled as controlled
from test_provisional_paired_control import ticking_prepared as ticking_prepared
from test_provisional_paired_daily import setup as setup
from test_provisional_paired_lot_liquidation import _two_buys
from test_provisional_paired_lot_liquidation import configured as configured
from test_provisional_paired_refresh import _capture

from fund_research import provisional_future_signal as signals
from fund_research import provisional_liquidation_terms as terms
from fund_research import provisional_paired_cases as cases
from fund_research import provisional_paired_control as control
from fund_research import provisional_paired_daily as daily
from fund_research import provisional_paired_liquidation as liquidation
from fund_research import provisional_paired_lot_liquidation as lot_liquidation
from fund_research import provisional_paired_refresh as refresh
from fund_research.paper import _offset


@pytest.fixture(params=["v1", "v2"])
def liquidated_case(request, completed_run, tmp_path, monkeypatch):
    version = request.param
    original = control.initialize_comparison

    def initialize_with_terms(session, policy):
        result = original(session, policy)
        protocol_id = result["protocol"]["protocol_id"]
        if version == "v1":
            terms.register_liquidation_terms(session, protocol_id, {})
        else:
            lot_liquidation.register_lot_terms(session, protocol_id)
        return result

    monkeypatch.setattr(control, "initialize_comparison", initialize_with_terms)
    setup = complete_setup.__wrapped__(completed_run, tmp_path)
    live, clock, path, protocol, _, intent, prediction = setup
    buy = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    clock[0] += timedelta(seconds=1)
    daily.apply_decision(live, path, decision_id=buy["decision_id"])
    for day in ("2026-05-19", "2026-05-20"):
        refresh.refresh_paired(live, path, _capture(setup, day))
    last = date.fromisoformat(protocol["protocol"]["end_date"])
    clock[0] = datetime.combine(
        last + timedelta(days=1), datetime.min.time(), ZoneInfo("Asia/Shanghai")
    ) + timedelta(hours=20, minutes=30)
    module = liquidation if version == "v1" else lot_liquidation
    submit = module.liquidate_paired if version == "v1" else module.liquidate_lots
    assert submit(live, path, protocol_id=protocol["protocol_id"])["created_orders"] == 2
    execution = _offset(clock[0].date(), 1, live.funds[prediction.fund_code].rules)
    for day in (execution, _offset(execution, 4, live.funds[prediction.fund_code].rules)):
        refresh.refresh_paired(live, path, _capture(setup, day.isoformat()))
    return setup, version, module


def test_liquidation_cases_have_terms_and_order_proofs(liquidated_case):
    setup, version, _ = liquidated_case
    live, _, path, *_ = setup
    audit = cases.audit_paired_cases(live, path)
    for arm in audit["arms"].values():
        batch = arm["batches"][0]
        assert batch["status"] == "completed", batch
        proof = next(p for p in batch["order_proofs"] if p.get("kind") == "liquidation_" + version)
        assert proof["terms_receipt_sha256"] and proof["liquidation_order_sha256"]
        assert proof["nav_proof"]["version_id"]


def test_v2_proves_multiple_fifo_lots_with_ordered_payment(configured):
    live, _, path, protocol_id = configured
    _two_buys(configured)
    assert (
        lot_liquidation.liquidate_lots(live, path, protocol_id=protocol_id)["created_orders"] == 2
    )
    for day in ("2026-05-26", "2026-05-27", "2026-05-28"):
        refresh.refresh_paired(live, path, _capture(configured, day))
    assert (
        lot_liquidation.liquidate_lots(live, path, protocol_id=protocol_id)["created_orders"] == 2
    )
    for day in ("2026-05-29", "2026-06-01", "2026-06-02"):
        refresh.refresh_paired(live, path, _capture(configured, day))
    with (
        live.lock,
        live.ledger.lock,
        cases.directories._pinned_root(live.ledger) as check,
        cases.cases._reserve_account(live) as reserved,
        refresh._database(path, live.clock) as (db, view, _),
    ):
        db.execute("PRAGMA query_only = ON")
        binding = control.verify_controlled_binding(
            live, path, protocol_id, reserved_account=reserved, db=db
        )
        proofs = cases._liquidation_proofs(
            live, db, view, binding["protocol"], binding, live.clock(), check
        )
    assert len(proofs) == 4
    assert all(proof["kind"] == "liquidation_v2" for proof in proofs.values())


@pytest.mark.parametrize("damage", ["proof", "request", "terms_receipt"])
def test_liquidation_case_missing_or_tampered_proof_is_unresolved(liquidated_case, damage):
    setup, version, module = liquidated_case
    live, _, path, *_ = setup
    if damage == "terms_receipt":
        name = terms._RECEIPTS if version == "v1" else lot_liquidation._RECEIPTS
        (live.ledger.root / f"{name}.jsonl").write_text("")
    else:
        with sqlite3.connect(path) as db:
            request_id = db.execute(f"SELECT request_id FROM {module._TABLE} LIMIT 1").fetchone()[0]
            if damage == "proof":
                db.execute(f"DELETE FROM {module._TABLE} WHERE request_id=?", (request_id,))
            else:
                db.execute(
                    "UPDATE requests SET request=? WHERE request=?",
                    ("altered-" + request_id, request_id),
                )
    audit = cases.audit_paired_cases(live, path)
    assert any(arm["batches"][0]["status"] == "unresolved" for arm in audit["arms"].values())


def test_liquidation_receipt_changed_during_audit_rejects(liquidated_case, monkeypatch):
    setup, version, _ = liquidated_case
    live, _, path, *_ = setup
    name = terms._RECEIPTS if version == "v1" else lot_liquidation._RECEIPTS
    receipt_path = live.ledger.root / f"{name}.jsonl"
    original = cases._nav_proof
    changed = []

    def change_receipt(*args):
        proof = original(*args)
        if args[4]["prediction_id"] is None and not changed:
            receipt_path.write_text("")
            changed.append(True)
        return proof

    monkeypatch.setattr(cases, "_nav_proof", change_receipt)
    with pytest.raises(ValueError, match="liquidation terms receipt"):
        cases.audit_paired_cases(live, path)
    assert changed


def test_controlled_paired_cases_through_payment_and_missing_receipt(complete_setup, monkeypatch):
    live, clock, path, protocol, _, intent, prediction = complete_setup
    empty = cases.audit_paired_cases(live, path)
    assert all(not item["batches"] for item in empty["arms"].values())

    buy = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    clock[0] += timedelta(seconds=1)
    daily.apply_decision(live, path, decision_id=buy["decision_id"])
    buy_batch = _capture(complete_setup, "2026-05-19")
    refresh.refresh_paired(live, path, buy_batch)
    refresh.refresh_paired(live, path, _capture(complete_setup, "2026-05-20"))
    holding = cases.audit_paired_cases(live, path)
    assert all(item["batches"][0]["status"] == "holding" for item in holding["arms"].values())
    assert all(item["batches"][0]["buy_proof"] for item in holding["arms"].values())

    live.cycle()
    cycle = json.loads((live.root / "cycle-latest.json").read_bytes())
    clock[0] += timedelta(seconds=1)
    sell_intent, sell_prediction = _forecast(
        live, clock, cycle, intent["request"].method_id, prediction.fund_code, 0.2
    )
    sell = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=sell_intent["event"]["intent_id"],
        prediction_id=sell_prediction.prediction_id,
    )
    clock[0] += timedelta(seconds=1)
    daily.apply_decision(live, path, decision_id=sell["decision_id"])
    refresh.refresh_paired(live, path, _capture(complete_setup, "2026-05-21"))
    pending = cases.audit_paired_cases(live, path)
    assert all(
        item["batches"][0]["status"] == "pending_payment" for item in pending["arms"].values()
    )
    latest_batch = _capture(complete_setup, "2026-05-25")
    refresh.refresh_paired(live, path, latest_batch)
    settled = cases.audit_paired_cases(live, path)
    assert settled["included_in_account_win_rate"] is False
    for item in settled["arms"].values():
        batch = item["batches"][0]
        assert batch["status"] == "completed"
        assert Decimal(batch["ledger_profit_exact"]).is_finite()
        assert len(batch["order_proofs"]) == 2
        assert all(proof["nav_proof"]["version_id"] for proof in batch["order_proofs"])
        assert item["summary"]["completed"] == 1

    source = next(
        entry["snapshot"]["path"]
        for entry in buy_batch["results"]
        if entry["fund_code"] == prediction.fund_code
    )
    original_source = open(source, "rb").read()
    with open(source, "ab") as stream:
        stream.write(b"corrupt")
    broken = cases.audit_paired_cases(live, path)
    assert all(item["batches"][0]["status"] == "unresolved" for item in broken["arms"].values())
    with open(source, "wb") as stream:
        stream.write(original_source)

    latest_source = latest_batch["manifest"]["path"]
    original_latest = open(latest_source, "rb").read()
    with open(latest_source, "ab") as stream:
        stream.write(b"corrupt")
    historical = cases.audit_paired_cases(live, path)
    assert all(
        item["batches"][0]["status"] == "completed" for item in historical["arms"].values()
    ), historical
    with open(latest_source, "wb") as stream:
        stream.write(original_latest)

    with sqlite3.connect(path) as db:
        account_id, original_state = db.execute("SELECT id, state FROM accounts LIMIT 1").fetchone()
        state = json.loads(original_state)
        first_order = state["orders"][0]
        request_id, original_request = db.execute(
            "SELECT request, payload FROM requests WHERE account=? AND order_id=?",
            (account_id, first_order["order_id"]),
        ).fetchone()
        request = json.loads(original_request)
        first_order["rules"]["closed_dates"].append("2020-01-01")
        request["rules"]["closed_dates"].append("2020-01-01")
        db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), account_id))
        db.execute(
            "UPDATE requests SET payload=? WHERE account=? AND request=?",
            (json.dumps(request), account_id, request_id),
        )
    altered = cases.audit_paired_cases(live, path)
    assert sorted(item["batches"][0]["status"] for item in altered["arms"].values()) == [
        "completed",
        "unresolved",
    ]
    with sqlite3.connect(path) as db:
        db.execute("UPDATE accounts SET state=? WHERE id=?", (original_state, account_id))
        db.execute(
            "UPDATE requests SET payload=? WHERE account=? AND request=?",
            (original_request, account_id, request_id),
        )

    receipts_path = live.ledger.root / f"{daily._RECEIPTS}.jsonl"
    original_receipts = receipts_path.read_bytes()
    original_audit = cases.ledger_net_audit._audit_paired_ledger
    calls = []

    def mutate_during_audit(*args):
        result = original_audit(*args)
        calls.append(1)
        if len(calls) == 2:
            with receipts_path.open("ab") as stream:
                stream.write(b"{}\n")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(cases.ledger_net_audit, "_audit_paired_ledger", mutate_during_audit)
        with pytest.raises(ValueError, match="paired daily receipt"):
            cases.audit_paired_cases(live, path)
    receipts_path.write_bytes(original_receipts)

    receipts = live.ledger.root / f"{daily._RECEIPTS}.jsonl"
    rows = [json.loads(line) for line in receipts.read_text().splitlines()]
    receipts.write_text(
        "".join(json.dumps(row) + "\n" for row in rows if row["decision_id"] != sell["decision_id"])
    )
    damaged = cases.audit_paired_cases(live, path)
    assert all(item["batches"][0]["status"] == "unresolved" for item in damaged["arms"].values())
    assert all(item["summary"]["completed"] == 0 for item in damaged["arms"].values())


def test_partial_batch_proves_available_fund(complete_setup):
    live, clock, path, protocol, _, intent, prediction = complete_setup
    decision = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    clock[0] += timedelta(seconds=1)
    daily.apply_decision(live, path, decision_id=decision["decision_id"])
    other = next(code for code in live.funds if code != prediction.fund_code)
    refresh.refresh_paired(live, path, _capture(complete_setup, "2026-05-19", unavailable={other}))
    result = cases.audit_paired_cases(live, path)
    assert all(a["batches"][0]["status"] == "holding" for a in result["arms"].values())
    assert all(a["batches"][0]["buy_proof"]["nav_proof"] for a in result["arms"].values())


def test_signal_based_baseline_order_is_proven(complete_setup):
    live, clock, path, protocol, model, intent, prediction = complete_setup
    signal = signals.freeze_provisional_profit_signal(
        live,
        model_id=model["model_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    clock[0] += timedelta(seconds=1)
    decision = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
        signal_id=signal["signal_id"],
    )
    clock[0] += timedelta(seconds=1)
    daily.apply_decision(live, path, decision_id=decision["decision_id"])
    audited = cases.audit_paired_cases(live, path)
    assert audited["arms"]["baseline"]["batches"][0]["status"] == "holding"
    assert audited["arms"]["candidate"]["batches"] == []


def test_missing_control_binding_rejects_account(complete_setup):
    live, _, path, _, _, _, _ = complete_setup
    (live.ledger.root / f"{control._BINDINGS}.jsonl").unlink()
    with pytest.raises(ValueError, match="binding unavailable"):
        cases.audit_paired_cases(live, path)
