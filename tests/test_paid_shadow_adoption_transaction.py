"""用真实临时配对账户验证双臂订单事务和失败回滚。"""

import json
import sqlite3
from copy import deepcopy
from datetime import datetime, timezone

import pytest
from test_paid_shadow_adoption_action import rig as action_rig
from test_provisional_comparison_policy import policy

from fund_research import paid_shadow_adoption_action as actions
from fund_research import paid_shadow_adoption_transaction as transaction
from fund_research import provisional_paired_store as paired
from fund_research.paired_portfolio_protocol import _digest


def setup_pair(tmp_path, monkeypatch, baseline="buy", candidate="hold"):
    session, now, _ = action_rig(tmp_path, monkeypatch, baseline, candidate)
    frozen = actions.freeze_action(session, "assessment", "signal")
    assert frozen["status"] == "locally_recorded"
    verified = actions.read_action(session, frozen["action_id"])
    assert verified["execution_valid"] is True
    path = tmp_path / "paired.sqlite3"

    def initial_clock():
        return datetime(2026, 1, 1, tzinfo=timezone.utc)

    store = paired.initialize(
        path,
        protocol=policy(),
        protocol_event_id="synthetic",
        protocol_event_sha256="a" * 64,
        clock=initial_clock,
    )
    return path, session, now, verified, store["identity_sha256"]


def test_real_paired_transaction_submits_buy_and_records_hold(tmp_path, monkeypatch):
    path, session, _, verified, carrier = setup_pair(tmp_path, monkeypatch)
    with sqlite3.connect(path, isolation_level=None) as db:
        db.execute("BEGIN IMMEDIATE")
        result = transaction.apply_pair_tx(
            db,
            paired_path=path,
            clock=session.clock,
            verified_action=verified,
            carrier_identity_sha256=carrier,
        )
        assert result["arms"]["baseline"]["advice"]["status"] == "submitted"
        assert result["arms"]["candidate"]["advice"]["status"] == "hold"
        retry = transaction.apply_pair_tx(
            db,
            paired_path=path,
            clock=session.clock,
            verified_action=verified,
            carrier_identity_sha256=carrier,
        )
        assert retry["status"] == "existing"
        assert retry["receipt"] == result["receipt"]
        db.commit()
    with sqlite3.connect(path) as db:
        states = [json.loads(row[0]) for row in db.execute("SELECT state FROM accounts")]
    assert sorted(len(state["orders"]) for state in states) == [0, 1]


def test_historical_receipt_and_tampering_are_checked(tmp_path, monkeypatch):
    path, session, now, verified, carrier = setup_pair(tmp_path, monkeypatch)
    with sqlite3.connect(path, isolation_level=None) as db:
        db.execute("BEGIN IMMEDIATE")
        transaction.apply_pair_tx(
            db,
            paired_path=path,
            clock=session.clock,
            verified_action=verified,
            carrier_identity_sha256=carrier,
        )
        db.commit()
    now[0] = datetime(2026, 1, 5, tzinfo=timezone.utc)
    historical = actions.read_action(session, verified["action_id"], historical=True)
    assert historical["execution_valid"] is False
    with sqlite3.connect(path, isolation_level=None) as db:
        db.execute("BEGIN IMMEDIATE")
        assert (
            transaction.read_pair_tx(
                db,
                paired_path=path,
                clock=session.clock,
                verified_action=historical,
                carrier_identity_sha256=carrier,
            )["status"]
            == "observed"
        )
        row = db.execute(f"SELECT payload FROM {transaction._TABLE}").fetchone()
        altered = json.loads(row[0])
        altered["arms"]["baseline"]["intent"]["action"] = "sell"
        db.execute(f"UPDATE {transaction._TABLE} SET payload=?", (json.dumps(altered),))
        with pytest.raises(ValueError, match="receipt identity"):
            transaction.read_pair_tx(
                db,
                paired_path=path,
                clock=session.clock,
                verified_action=historical,
                carrier_identity_sha256=carrier,
            )
        altered = json.loads(row[0])
        altered["fund_code"] = "999999"
        altered["payload_sha256"] = _digest(
            {key: value for key, value in altered.items() if key != "payload_sha256"}
        )
        db.execute(f"UPDATE {transaction._TABLE} SET payload=?", (json.dumps(altered),))
        with pytest.raises(ValueError, match="receipt identity"):
            transaction.read_pair_tx(
                db,
                paired_path=path,
                clock=session.clock,
                verified_action=historical,
                carrier_identity_sha256=carrier,
            )
        db.rollback()


def test_different_action_cannot_claim_same_fund_and_date(tmp_path, monkeypatch):
    path, session, _, verified, carrier = setup_pair(tmp_path, monkeypatch)
    with sqlite3.connect(path, isolation_level=None) as db:
        db.execute("BEGIN IMMEDIATE")
        transaction.apply_pair_tx(
            db,
            paired_path=path,
            clock=session.clock,
            verified_action=verified,
            carrier_identity_sha256=carrier,
        )
        other = deepcopy(verified)
        other["event"]["identity"]["decision"]["observed_at"] = "2026-01-04T00:00:01+00:00"
        other["event"]["record_id"] = _digest(other["event"]["identity"])
        other["event"]["event_sha256"] = _digest(
            {k: v for k, v in other["event"].items() if k != "event_sha256"}
        )
        other["action_id"] = other["event"]["record_id"]
        with pytest.raises(ValueError, match="already have paired action"):
            transaction.apply_pair_tx(
                db,
                paired_path=path,
                clock=session.clock,
                verified_action=other,
                carrier_identity_sha256=carrier,
            )
        db.rollback()


def test_second_arm_failure_rolls_back_first_within_outer_transaction(tmp_path, monkeypatch):
    path, session, _, verified, carrier = setup_pair(tmp_path, monkeypatch)
    original = transaction.daily._execute_arm
    calls = []

    def fail_second(*args):
        calls.append(args[3])
        if len(calls) == 2:
            raise RuntimeError("synthetic failure")
        return original(*args)

    monkeypatch.setattr(transaction.daily, "_execute_arm", fail_second)
    with sqlite3.connect(path, isolation_level=None) as db:
        db.execute("BEGIN IMMEDIATE")
        with pytest.raises(RuntimeError, match="synthetic failure"):
            transaction.apply_pair_tx(
                db,
                paired_path=path,
                clock=session.clock,
                verified_action=verified,
                carrier_identity_sha256=carrier,
            )
        assert db.in_transaction
        states = [json.loads(row[0]) for row in db.execute("SELECT state FROM accounts")]
        assert all(not state["orders"] for state in states)
        assert (
            db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (transaction._TABLE,)
            ).fetchone()
            is None
        )
        db.rollback()


def test_rejects_wrong_carrier_and_expired_action(tmp_path, monkeypatch):
    path, session, now, verified, carrier = setup_pair(tmp_path, monkeypatch)
    with sqlite3.connect(path, isolation_level=None) as db:
        db.execute("BEGIN IMMEDIATE")
        with pytest.raises(ValueError, match="carrier identity"):
            transaction.apply_pair_tx(
                db,
                paired_path=path,
                clock=session.clock,
                verified_action=verified,
                carrier_identity_sha256="0" * 64,
            )
        now[0] = datetime(2026, 1, 5, tzinfo=timezone.utc)
        with pytest.raises(ValueError, match="deadline"):
            transaction.apply_pair_tx(
                db,
                paired_path=path,
                clock=session.clock,
                verified_action=verified,
                carrier_identity_sha256=carrier,
            )
        db.rollback()


def test_sell_without_available_units_blocks_both_arms(tmp_path, monkeypatch):
    path, session, _, verified, carrier = setup_pair(tmp_path, monkeypatch, "sell", "sell")
    with sqlite3.connect(path, isolation_level=None) as db:
        db.execute("BEGIN IMMEDIATE")
        result = transaction.apply_pair_tx(
            db,
            paired_path=path,
            clock=session.clock,
            verified_action=verified,
            carrier_identity_sha256=carrier,
        )
        assert all(row["advice"]["status"] == "blocked" for row in result["arms"].values())
        assert all(
            row["advice"]["result"]["reason"] == "no_available_units"
            for row in result["arms"].values()
        )
        db.rollback()


def test_crossing_deadline_rolls_back_staged_arms(tmp_path, monkeypatch):
    path, session, now, verified, carrier = setup_pair(tmp_path, monkeypatch)
    calls = [0]

    def clock():
        calls[0] += 1
        return now[0] if calls[0] < 4 else datetime(2026, 1, 5, tzinfo=timezone.utc)

    with sqlite3.connect(path, isolation_level=None) as db:
        db.execute("BEGIN IMMEDIATE")
        with pytest.raises(ValueError):
            transaction.apply_pair_tx(
                db,
                paired_path=path,
                clock=clock,
                verified_action=verified,
                carrier_identity_sha256=carrier,
            )
        states = [json.loads(row[0]) for row in db.execute("SELECT state FROM accounts")]
        assert all(not state["orders"] for state in states)
        db.rollback()
