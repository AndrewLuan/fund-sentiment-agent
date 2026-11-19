"""用稳定合成净值验证影子固定期限结果的证据与资金核对。

测试完整买卖到账、现金和费用篡改、凭证缺失、净值修正与延迟退出；
数据全部来自临时目录，联网获取由合成 fetcher 代替。
"""

import json
import sqlite3
from copy import deepcopy
from datetime import datetime
from decimal import Decimal
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from test_provisional_candidate_selection import completed_run as completed_run
from test_shadow_counterfactual_scenario import setup as setup

from fund_research import shadow_counterfactual_audit as audit
from fund_research import shadow_counterfactual_exit as exits
from fund_research import shadow_counterfactual_scenario as scenarios
from fund_research.paper import _offset


def _capture(setup, day, *, revise=None, flat=False):
    live, clock, *_ = setup
    clock[0] = datetime.fromisoformat(day).replace(
        hour=20, minute=30, tzinfo=ZoneInfo("Asia/Shanghai")
    )

    def fetch(code):
        dates = pd.bdate_range(end=clock[0].date(), periods=25)
        values = [1.0 if flat else 1.0 + (date.toordinal() - 739700) / 10000 for date in dates]
        if revise and code == revise[0]:
            values = [
                value + 0.05 if date.date().isoformat() == revise[1] else value
                for value, date in zip(values, dates, strict=True)
            ]
        return pd.DataFrame(
            dict(
                fund_code=code,
                nav_date=dates,
                unit_nav=values,
                observed_at=clock[0].isoformat(),
                source="synthetic",
            )
        )

    live.fetcher = fetch
    return live._capture_refresh_history()[3]


def _completed(setup, *, delayed=False, flat=False):
    live, _, plan, _, intent, prediction = setup
    entry = scenarios.create_scenario(
        live,
        plan_id=plan["plan_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    key = entry["event"]["scenario_key"]
    exits.refresh_scenario(
        live, scenario_key=key, nav_batch=_capture(setup, "2026-05-19", flat=flat)
    )
    exits.refresh_scenario(
        live, scenario_key=key, nav_batch=_capture(setup, "2026-05-20", flat=flat)
    )
    rules = live.funds[prediction.fund_code].rules
    planned = _offset(prediction.target_nav_date, plan["protocol"]["holding_sessions"], rules)
    submit = planned if delayed else exits._previous_session(planned, rules)
    submitted = exits.refresh_scenario(
        live, scenario_key=key, nav_batch=_capture(setup, submit.isoformat(), flat=flat)
    )
    assert submitted["status"] == "submitted"
    target = _offset(submit, 1, rules)
    exits.refresh_scenario(
        live, scenario_key=key, nav_batch=_capture(setup, target.isoformat(), flat=flat)
    )
    payment = _offset(target, rules.redemption_payment_sessions, rules)
    exits.refresh_scenario(
        live, scenario_key=key, nav_batch=_capture(setup, payment.isoformat(), flat=flat)
    )
    return entry, key, prediction, payment


def test_verified_fixed_horizon_label_and_cash_reconciliation(setup):
    live, _, *_ = setup
    _, key, _, _ = _completed(setup)
    result = audit.audit_scenario(live, scenario_key=key)
    assert result["status"] == "observed", result
    assert result["label"] == "positive" and result["binary_label"] == 1
    assert Decimal(result["accounting"]["cash"]) - Decimal(
        result["accounting"]["initial_cash"]
    ) == Decimal(result["accounting"]["net_profit"])
    assert result["nav_proofs"]["buy"]["batch_id"] != result["nav_proofs"]["sell"]["batch_id"]
    assert result["corporate_action_coverage"] == "unknown"
    assert result["label_available_at"] is None and result["archive_required_for_training"] is True


@pytest.mark.parametrize("field", ["cash", "fees_paid"])
def test_cash_or_fees_tamper_cannot_produce_label(setup, field):
    live, _, *_ = setup
    entry, key, _, _ = _completed(setup)
    with sqlite3.connect(entry["scenario_path"]) as db:
        account, raw = db.execute("SELECT id,state FROM accounts").fetchone()
        state = json.loads(raw)
        state[field] = str(Decimal(state[field]) + 1)
        db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), account))
    result = audit.audit_scenario(live, scenario_key=key)
    assert result["status"] == "unknown" and result["label"] is None
    assert "reconcile" in result["reason"]


def test_missing_exit_confirmation_cannot_produce_label(setup):
    live, _, *_ = setup
    _, key, _, _ = _completed(setup)
    (live.ledger.root / f"{exits._CONFIRMATIONS}.jsonl").unlink()
    result = audit.audit_scenario(live, scenario_key=key)
    assert result["status"] == "unknown" and result["label"] is None
    assert "persistence proof incomplete" in result["reason"]


def test_missing_raw_nav_snapshot_cannot_produce_label(setup):
    live, _, *_ = setup
    _, key, _, _ = _completed(setup)
    first = audit.audit_scenario(live, scenario_key=key)
    assert first["status"] == "observed"
    digest = first["nav_proofs"]["buy"]["snapshot_sha256"]
    (live.root / "nav-captures" / "snapshots" / f"{digest}.bin").unlink()
    result = audit.audit_scenario(live, scenario_key=key)
    assert result["status"] == "unknown" and result["label"] is None


@pytest.mark.parametrize(
    "ledger_name",
    [audit.plans._RECEIPTS, scenarios._RECEIPTS, exits._RECEIPTS, audit.versions._RECEIPTS],
)
def test_proof_ledger_corruption_during_audit_never_produces_label(setup, monkeypatch, ledger_name):
    live, _, *_ = setup
    _, key, _, _ = _completed(setup)
    original = audit._nav_proof
    calls = []

    def corrupt_after_proof(*args):
        result = original(*args)
        calls.append(1)
        if len(calls) == 2:
            with (live.ledger.root / f"{ledger_name}.jsonl").open("ab") as stream:
                stream.write(b"{}\n")
        return result

    monkeypatch.setattr(audit, "_nav_proof", corrupt_after_proof)
    result = audit.audit_scenario(live, scenario_key=key)
    assert result["status"] == "unknown" and result["label"] is None
    assert result["binary_label"] is None


def test_source_corruption_during_audit_never_produces_label(setup, monkeypatch):
    live, _, *_ = setup
    _, key, _, _ = _completed(setup)
    original = audit._nav_proof
    calls = []

    def corrupt_after_proof(*args):
        result = original(*args)
        calls.append(1)
        if len(calls) == 2:
            snapshot = live.root / "nav-captures" / "snapshots" / f"{result['snapshot_sha256']}.bin"
            with snapshot.open("ab") as stream:
                stream.write(b"corrupt")
        return result

    monkeypatch.setattr(audit, "_nav_proof", corrupt_after_proof)
    result = audit.audit_scenario(live, scenario_key=key)
    assert result["status"] == "unknown" and result["label"] is None
    assert result["binary_label"] is None


def test_zero_net_profit_is_not_binary_training_label(setup):
    live, _, *_ = setup
    _, key, _, _ = _completed(setup, flat=True)
    result = audit.audit_scenario(live, scenario_key=key)
    assert result["status"] == "observed", result
    assert result["label"] == "zero" and result["binary_label"] is None


def test_nav_revision_cannot_produce_label(setup):
    live, _, *_ = setup
    _, key, prediction, payment = _completed(setup)
    next_open = _offset(payment, 1, live.funds[prediction.fund_code].rules)
    _capture(
        setup,
        next_open.isoformat(),
        revise=(prediction.fund_code, prediction.target_nav_date.isoformat()),
    )
    result = audit.audit_scenario(live, scenario_key=key)
    assert result["status"] == "unknown" and result["label"] is None
    assert "revised" in result["reason"]


def test_delayed_exit_is_excluded_even_after_payment(setup):
    live, _, *_ = setup
    _, key, _, _ = _completed(setup, delayed=True)
    result = audit.audit_scenario(live, scenario_key=key)
    assert result["status"] == "excluded_delayed", result
    assert result["label"] is None and result["binary_label"] is None
    assert result["accounting"] is not None


@pytest.mark.parametrize("damage", ["none", "lot_units", "lot_cost", "cash", "fees", "rules"])
def test_precheck_holding_uses_same_transaction_state_and_rejects_tampering(setup, damage):
    live, clock, plan, _, intent, prediction = setup
    entry = scenarios.create_scenario(
        live,
        plan_id=plan["plan_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    key = entry["event"]["scenario_key"]
    exits.refresh_scenario(live, scenario_key=key, nav_batch=_capture(setup, "2026-05-19"))
    exits.refresh_scenario(live, scenario_key=key, nav_batch=_capture(setup, "2026-05-20"))
    with sqlite3.connect(entry["scenario_path"]) as db:
        state = json.loads(db.execute("SELECT state FROM accounts").fetchone()[0])
    state = deepcopy(state)
    if damage == "lot_units":
        state["lots"][0]["units"] = "9999"
    elif damage == "lot_cost":
        state["lots"][0]["cost_remaining_exact"] = "1"
    elif damage == "cash":
        state["cash"] = "1"
    elif damage == "fees":
        state["fees_paid"] = "1"
    elif damage == "rules":
        state["orders"][0]["rules"]["purchase_fee_rate"] = "0.3"
    fund = plan["protocol"]["funds"][prediction.fund_code]
    result = audit.precheck_entry_state(
        state,
        expected_account_id=entry["event"]["scenario_id"],
        buy_order_id=entry["order"]["order_id"],
        expected_amount=fund["amount"],
        expected_rules=fund["rules"],
        observed_at=clock[0],
    )
    assert result["status"] == ("verified" if damage == "none" else "unknown"), result
    if damage == "none":
        assert Decimal(result["units_exact"]) == Decimal(state["orders"][0]["units"])
