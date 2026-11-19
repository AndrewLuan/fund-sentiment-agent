"""以合成账户验证配对逐批审计及原策略账户边界。

复用受控配对初始化、合成预测和净值 fixture，覆盖持有、待到账、已结清及
写后回执缺失。所有账本位于临时目录，测试不访问真实行情或创建真实交易。
"""

import json
import sqlite3
from datetime import timedelta
from decimal import Decimal

import pytest
from test_paired_complete_chain import _forecast
from test_paired_complete_chain import complete_setup as complete_setup
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_paired_daily import setup as setup
from test_provisional_paired_refresh import _capture

from fund_research import provisional_future_signal as signals
from fund_research import provisional_paired_cases as cases
from fund_research import provisional_paired_control as control
from fund_research import provisional_paired_daily as daily
from fund_research import provisional_paired_refresh as refresh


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
