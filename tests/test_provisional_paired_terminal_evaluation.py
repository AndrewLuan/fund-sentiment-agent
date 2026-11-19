"""以合成账本验证配对清算终点的证据、资金和状态。"""

import json
import socket
import sqlite3
from copy import deepcopy
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from test_paired_complete_chain import _forecast
from test_paired_complete_chain import complete_setup as complete_setup
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_paired_cases import liquidated_case as liquidated_case
from test_provisional_paired_refresh import _capture

from fund_research import provisional_liquidation_terms as terms
from fund_research import provisional_paired_control as control
from fund_research import provisional_paired_daily as daily
from fund_research import provisional_paired_lot_liquidation as lot_liquidation
from fund_research import provisional_paired_refresh as refresh
from fund_research import provisional_paired_terminal_evaluation as terminal
from fund_research.paper import _offset


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def deny(*_args, **_kwargs):
        raise AssertionError("synthetic tests must remain offline")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket.socket, "connect_ex", deny)


def test_v1_and_v2_terminal_results_reconcile_both_arms(liquidated_case):
    setup, version, _ = liquidated_case
    live, _, path, protocol, *_ = setup
    result = terminal.evaluate_paired_terminal(live, path)
    assert result["status"] == "observed", result
    assert result["protocol_id"] == protocol["protocol_id"]
    assert result["liquidation_version"] == version
    assert result["included_in_account_win_rate"] is False
    assert Decimal(result["candidate_minus_baseline_net_profit"]) == 0
    assert all(arm["status"] == "completed" for arm in result["arms"].values())


@pytest.mark.parametrize("field", ["cash", "fees_paid"])
def test_tampered_account_totals_never_report_returns(liquidated_case, field):
    setup, _, _ = liquidated_case
    live, _, path, *_ = setup
    with sqlite3.connect(path) as db:
        account_id, raw = db.execute("SELECT id,state FROM accounts LIMIT 1").fetchone()
        state = json.loads(raw)
        state[field] = str(Decimal(state[field]) + 1)
        db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), account_id))
    result = terminal.evaluate_paired_terminal(live, path)
    assert result["status"] == "unknown", result
    assert "candidate_minus_baseline_net_profit" not in result


def test_legacy_plan_without_liquidation_terms_is_unknown(complete_setup):
    live, clock, path, protocol, *_ = complete_setup
    clock[0] = datetime.fromisoformat(
        protocol["protocol"]["end_date"] + "T20:30:00+08:00"
    ) + timedelta(days=1)
    result = terminal.evaluate_paired_terminal(live, path)
    assert result["status"] == "unknown"
    assert result["reason"] == "liquidation_terms_unavailable"


def test_read_failure_can_retry_without_writing_records(liquidated_case, monkeypatch):
    setup, _, _ = liquidated_case
    live, _, path, *_ = setup
    before = {item.name: item.read_bytes() for item in live.ledger.root.glob("*.jsonl")}
    original = terminal.paired_cases.audit_paired_cases

    def failure(*_args):
        raise OSError("synthetic read interruption")

    monkeypatch.setattr(terminal.paired_cases, "audit_paired_cases", failure)
    assert terminal.evaluate_paired_terminal(live, path)["status"] == "unknown"
    monkeypatch.setattr(terminal.paired_cases, "audit_paired_cases", original)
    assert terminal.evaluate_paired_terminal(live, path)["status"] == "observed"
    assert {item.name: item.read_bytes() for item in live.ledger.root.glob("*.jsonl")} == before


def test_pending_sale_is_not_terminal(completed_run, tmp_path, monkeypatch):
    original = control.initialize_comparison

    def initialize_with_terms(session, policy):
        result = original(session, policy)
        terms.register_liquidation_terms(session, result["protocol"]["protocol_id"], {})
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
    clock[0] = datetime.combine(
        date.fromisoformat(protocol["protocol"]["end_date"]) + timedelta(days=1),
        datetime.min.time(),
        ZoneInfo("Asia/Shanghai"),
    ) + timedelta(hours=20, minutes=30)
    from fund_research import provisional_paired_liquidation

    provisional_paired_liquidation.liquidate_paired(live, path, protocol_id=protocol["protocol_id"])
    execution = _offset(clock[0].date(), 1, live.funds[prediction.fund_code].rules)
    refresh.refresh_paired(live, path, _capture(setup, execution.isoformat()))
    result = terminal.evaluate_paired_terminal(live, path)
    assert result["status"] == "pending", result
    assert "candidate_minus_baseline_net_profit" not in result
    with sqlite3.connect(path) as db:
        account_id, raw = db.execute("SELECT id,state FROM accounts LIMIT 1").fetchone()
        state = json.loads(raw)
        state["cash"] = str(Decimal(state["cash"]) + 1)
        db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), account_id))
    assert terminal.evaluate_paired_terminal(live, path)["status"] == "unknown"


def test_concurrent_account_change_rejected(liquidated_case, monkeypatch):
    setup, _, _ = liquidated_case
    live, _, path, *_ = setup
    original = terminal._snapshot
    calls = 0

    def change_after_snapshot(*args):
        nonlocal calls
        result = original(*args)
        calls += 1
        if calls == 1:
            with sqlite3.connect(path) as db:
                account_id, raw = db.execute("SELECT id,state FROM accounts LIMIT 1").fetchone()
                state = json.loads(raw)
                state["cash"] = str(Decimal(state["cash"]) + 1)
                db.execute(
                    "UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), account_id)
                )
        return result

    monkeypatch.setattr(terminal, "_snapshot", change_after_snapshot)
    assert terminal.evaluate_paired_terminal(live, path)["status"] == "unknown"


def test_missing_nav_source_prevents_terminal_result(liquidated_case):
    setup, _, _ = liquidated_case
    live, _, path, *_ = setup
    audited = terminal.paired_cases.audit_paired_cases(live, path)
    proof = audited["arms"]["candidate"]["batches"][0]["buy_proof"]["nav_proof"]
    Path(proof["snapshot_path"]).unlink()
    result = terminal.evaluate_paired_terminal(live, path)
    assert result["status"] == "unknown"
    assert "candidate_minus_baseline_net_profit" not in result


@pytest.mark.parametrize("damage", ["nav", "account"])
def test_change_after_second_snapshot_is_unknown(liquidated_case, monkeypatch, damage):
    setup, _, _ = liquidated_case
    live, _, path, *_ = setup
    audited = terminal.paired_cases.audit_paired_cases(live, path)
    proof = audited["arms"]["candidate"]["batches"][0]["buy_proof"]["nav_proof"]
    original = terminal._snapshot
    calls = 0

    def change_between_verifications(*args):
        nonlocal calls
        result = original(*args)
        calls += 1
        if calls == 2:
            if damage == "nav":
                Path(proof["snapshot_path"]).write_bytes(b"synthetic corruption")
            else:
                with sqlite3.connect(path) as db:
                    account_id, raw = db.execute("SELECT id,state FROM accounts LIMIT 1").fetchone()
                    state = json.loads(raw)
                    state["cash"] = str(Decimal(state["cash"]) + 1)
                    db.execute(
                        "UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), account_id)
                    )
        return result

    monkeypatch.setattr(terminal, "_snapshot", change_between_verifications)
    result = terminal.evaluate_paired_terminal(live, path)
    assert result["status"] == "unknown", result
    assert "candidate_minus_baseline_net_profit" not in result


def test_pending_result_revalidates_source(liquidated_case, monkeypatch):
    setup, _, _ = liquidated_case
    live, _, path, *_ = setup
    audited = terminal.paired_cases.audit_paired_cases(live, path)
    source = Path(
        audited["arms"]["candidate"]["batches"][0]["buy_proof"]["nav_proof"]["snapshot_path"]
    )
    original = terminal._snapshot
    calls = 0

    def change_between_verifications(*args):
        nonlocal calls
        result = original(*args)
        calls += 1
        if calls == 2:
            source.write_bytes(b"synthetic corruption")
        return result

    monkeypatch.setattr(terminal, "_snapshot", change_between_verifications)
    monkeypatch.setattr(terminal, "_reconcile", lambda *_args: {"status": "pending"})
    assert terminal.evaluate_paired_terminal(live, path)["status"] == "unknown"


def test_two_proven_batches_with_different_sale_days(completed_run, tmp_path, monkeypatch):
    original = control.initialize_comparison

    def initialize_with_terms(session, policy):
        result = original(session, policy)
        lot_liquidation.register_lot_terms(session, result["protocol"]["protocol_id"])
        return result

    monkeypatch.setattr(control, "initialize_comparison", initialize_with_terms)
    setup = complete_setup.__wrapped__(completed_run, tmp_path)
    live, clock, path, protocol, _, first_intent, first_prediction = setup

    def apply(intent, prediction):
        action = daily.freeze_action(
            live,
            path,
            protocol_id=protocol["protocol_id"],
            intent_id=intent["event"]["intent_id"],
            prediction_id=prediction.prediction_id,
        )
        clock[0] += timedelta(seconds=1)
        daily.apply_decision(live, path, decision_id=action["decision_id"])

    apply(first_intent, first_prediction)
    for day in ("2026-05-19", "2026-05-20"):
        refresh.refresh_paired(live, path, _capture(setup, day))
    live.cycle()
    cycle = json.loads((live.root / "cycle-latest.json").read_bytes())
    clock[0] += timedelta(seconds=1)
    sell_intent, sell_prediction = _forecast(
        live, clock, cycle, first_intent["request"].method_id, first_prediction.fund_code, 0.2
    )
    apply(sell_intent, sell_prediction)
    for day in ("2026-05-21", "2026-05-25"):
        refresh.refresh_paired(live, path, _capture(setup, day))
    live.cycle()
    cycle = json.loads((live.root / "cycle-latest.json").read_bytes())
    clock[0] += timedelta(seconds=1)
    second_intent, second_prediction = _forecast(
        live, clock, cycle, first_intent["request"].method_id, first_prediction.fund_code, 0.8
    )
    apply(second_intent, second_prediction)
    for day in ("2026-05-26", "2026-05-27"):
        refresh.refresh_paired(live, path, _capture(setup, day))
    clock[0] = datetime.combine(
        date.fromisoformat(protocol["protocol"]["end_date"]) + timedelta(days=1),
        datetime.min.time(),
        ZoneInfo("Asia/Shanghai"),
    ) + timedelta(hours=20, minutes=30)
    assert (
        lot_liquidation.liquidate_lots(live, path, protocol_id=protocol["protocol_id"])[
            "created_orders"
        ]
        == 2
    )
    execution = _offset(clock[0].date(), 1, live.funds[first_prediction.fund_code].rules)
    for day in (execution, _offset(execution, 4, live.funds[first_prediction.fund_code].rules)):
        refresh.refresh_paired(live, path, _capture(setup, day.isoformat()))
    result = terminal.evaluate_paired_terminal(live, path)
    assert result["status"] == "observed", result
    assert all(arm["completed_buy_batches"] == 2 for arm in result["arms"].values())
    assert sell_prediction.target_nav_date != execution


def test_reconciliation_checks_multiple_paid_lots_and_different_sale_days():
    """逐批审计已经验证订单细节；这里独立核对多笔现金与手续费。"""
    state = {
        "initial_cash": "1000",
        "cash": "1035",
        "fees_paid": "5",
        "orders": [
            {
                "order_id": "b1",
                "side": "buy",
                "amount": "400",
                "fee": "1",
                "status": "confirmed",
                "fund_code": "000001",
            },
            {
                "order_id": "s1",
                "side": "sell",
                "proceeds": "420",
                "fee": "1",
                "status": "paid",
                "fund_code": "000001",
                "execution_date": "2025-01-03",
            },
            {
                "order_id": "b2",
                "side": "buy",
                "amount": "300",
                "fee": "1",
                "status": "confirmed",
                "fund_code": "000001",
            },
            {
                "order_id": "s2",
                "side": "sell",
                "proceeds": "315",
                "fee": "2",
                "status": "paid",
                "fund_code": "000001",
                "execution_date": "2025-01-07",
            },
        ],
        "lots": [{"units": "0"}, {"units": "0"}],
        "cash_dividends": [],
    }
    proofs = [
        {"order_id": item["order_id"], "nav_proof": {"version_id": item["order_id"]}}
        for item in state["orders"]
    ]
    audit = {
        "batches": [
            {"status": "completed", "ledger_profit_exact": "20", "order_proofs": proofs[:2]},
            {"status": "completed", "ledger_profit_exact": "15", "order_proofs": proofs[2:]},
        ]
    }
    result = terminal._reconcile(state, audit)
    assert result["status"] == "completed"
    assert result["net_profit"] == "35"
    damaged = deepcopy(state)
    damaged["cash"] = "1036"
    assert terminal._reconcile(damaged, audit)["status"] == "unknown"

    dividend_state = deepcopy(state)
    dividend_audit = deepcopy(audit)
    dividend_state["cash_dividends"] = [
        {"status": "receivable", "event": {"fund_code": "000001"}, "amount_exact": "5"}
    ]
    dividend_audit["batches"][0]["status"] = "pending"
    assert terminal._reconcile(dividend_state, dividend_audit)["status"] == "pending"
    dividend_state["cash"] = "1040"
    dividend_state["cash_dividends"][0]["status"] = "paid"
    dividend_audit["batches"][0]["status"] = "completed"
    dividend_audit["batches"][0]["ledger_profit_exact"] = "25"
    result = terminal._reconcile(dividend_state, dividend_audit)
    assert result["status"] == "completed"
    assert result["paid_registered_dividends"] == "5"
    assert result["net_profit"] == "40"


def test_fixed_terminal_reconciles_exact_decimal_replay_and_rounding_adjustment():
    state = {
        "initial_cash": "100000",
        "cash": "126069.5187165775347593582888",
        "fees_paid": "0",
        "orders": [
            {
                "order_id": "buy",
                "side": "buy",
                "status": "confirmed",
                "fund_code": "000001",
                "amount": "50000",
                "fee": "0",
            },
            {
                "order_id": "sell",
                "side": "sell",
                "status": "paid",
                "fund_code": "000001",
                "proceeds": "76069.51871657753475935828876",
                "fee": "0",
            },
        ],
        "lots": [{"units": "0"}],
    }
    audit = {
        "batches": [
            {
                "status": "completed",
                "ledger_profit_exact": "26069.51871657753475935828876",
                "order_proofs": [
                    {"order_id": key, "nav_proof": {"version": key}} for key in ("buy", "sell")
                ],
            }
        ],
        "cash_conservation": {
            "status": "consistent_under_assumed_context",
            "cash_context_assumption": "decimal28_half_even",
            "cash_exact": state["cash"],
            "fees_exact": "0",
            "historical_decimal_context_authentication": "unknown",
        },
    }
    result = terminal._reconcile(state, audit)
    assert result["status"] == "completed"
    assert result["net_profit"] == "26069.5187165775347593582888"
    assert result["ledger_batch_profit"] == "26069.51871657753475935828876"
    assert Decimal(result["cash_rounding_adjustment"]) == Decimal("4e-23")
    assert result["historical_decimal_context_authentication"] == "unknown"
    for location, field, value in (
        ("account", "cash", "126069.51871657753475935828876"),
        ("account", "fees_paid", "1"),
        ("buy", "amount", "49999"),
        ("sell", "proceeds", "76069"),
        ("sell", "fee", "1"),
    ):
        damaged = deepcopy(state)
        target = (
            damaged
            if location == "account"
            else next(row for row in damaged["orders"] if row["order_id"] == location)
        )
        target[field] = value
        assert terminal._reconcile(damaged, audit)["status"] == "unknown"
