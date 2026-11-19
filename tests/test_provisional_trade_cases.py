"""验证暂定交易案例的实际冻结链、写后标签时间及不足样本行为。"""

import json
import sqlite3
import uuid
from copy import deepcopy
from datetime import timedelta

import pytest
import test_live
from test_workflow_proof_audit import frozen_trades as frozen_trades

from fund_research import provisional_trade_cases as cases
from fund_research.trade_learning import prepare_trade_learning


def test_completed_case_archives_provisional_label_and_reuses_receipt(frozen_trades):
    live, _ = frozen_trades
    result = cases.archive_provisional_trade_cases(live)
    case = result["case_output"]["cases"][0]
    assert case["status"] == "completed"
    assert case["label"] == "positive"
    assert case["label_quality"] == "provisional_simulated_ledger"
    assert case["audit_limits"]["corporate_action_coverage"] == "unknown"
    assert case["independent_time_authentication"] == "unknown"
    assert case["label_available_at"] is not None
    assert "verified_snapshot" not in case
    assert case["grouping"]["holding_start"] <= case["grouping"]["holding_end"]
    with sqlite3.connect(live.paper.path) as db:
        state = json.loads(
            db.execute("SELECT state FROM accounts WHERE id='sentiment'").fetchone()[0]
        )
    buy = next(order for order in state["orders"] if order["order_id"] == case["buy_order_id"])
    assert case["grouping"]["holding_start"] == buy["execution_date"]
    assert buy["execution_date"] < buy["confirm_date"]
    assert result["preparation"]["status"] == "insufficient_data"
    assert len(result["preparation"]["samples"]) == 1
    assert result["preparation"]["samples"][0]["label_quality"] == case["label_quality"]
    assert case["archive_content_sha256"]
    assert case["archive_receipt_observed_at"] == case["label_available_at"]
    event = case["archive_event_id"]
    repeated = cases.archive_provisional_trade_cases(live)
    assert repeated["case_output"]["cases"][0]["archive_event_id"] == event
    assert len(live.ledger._read(cases._EVENTS)) == 1
    assert len(live.ledger._read(cases._RECEIPTS)) == 1


def test_no_orders_is_normal_insufficient_data(tmp_path):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    result = cases.archive_provisional_trade_cases(live)
    assert result["case_output"]["cases"] == []
    assert result["preparation"]["status"] == "insufficient_data"


def test_missing_advice_proof_excludes_only_that_case(frozen_trades):
    live, _ = frozen_trades
    next((live.root / "applications").glob("*.json")).unlink()
    result = cases.archive_provisional_trade_cases(live)
    case = result["case_output"]["cases"][0]
    assert case["status"] == "unresolved" and case["label"] == "unknown"
    assert case["label_available_at"] is None
    assert case["reasons"] and result["preparation"]["samples"] == []


def test_receipt_loss_recovers_with_current_observation(frozen_trades):
    live, _ = frozen_trades
    first = cases.archive_provisional_trade_cases(live)
    path = live.ledger.root / f"{cases._RECEIPTS}.jsonl"
    path.unlink()
    recovered = cases.archive_provisional_trade_cases(live)
    assert (
        recovered["case_output"]["cases"][0]["archive_event_id"]
        == (first["case_output"]["cases"][0]["archive_event_id"])
    )
    assert len(live.ledger._read(cases._RECEIPTS)) == 1


def test_receipt_directory_sync_failure_retries_before_handoff(frozen_trades, monkeypatch):
    live, _ = frozen_trades
    original_sync = cases._sync_receipts

    def fail_directory_sync(ledger, check_root):
        def fail(_ledger):
            raise OSError("synthetic receipt directory sync failure")

        with monkeypatch.context() as patch:
            patch.setattr(cases.directories, "_sync_ledger_directory", fail)
            return original_sync(ledger, check_root)

    monkeypatch.setattr(cases, "_sync_receipts", fail_directory_sync)
    with pytest.raises(OSError, match="receipt directory sync failure"):
        cases.archive_provisional_trade_cases(live)
    event_path = live.ledger.root / f"{cases._EVENTS}.jsonl"
    receipt_path = live.ledger.root / f"{cases._RECEIPTS}.jsonl"
    before = event_path.read_bytes(), receipt_path.read_bytes()
    with pytest.raises(OSError, match="receipt directory sync failure"):
        cases.archive_provisional_trade_cases(live)
    with pytest.raises(OSError, match="receipt directory sync failure"):
        with cases.verified_provisional_case_snapshot(live):
            pytest.fail("unsynced receipt must not be handed off")
    assert (event_path.read_bytes(), receipt_path.read_bytes()) == before
    monkeypatch.setattr(cases, "_sync_receipts", original_sync)
    recovered = cases.archive_provisional_trade_cases(live)["case_output"]["cases"][0]
    receipt = json.loads(receipt_path.read_text())
    assert recovered["archive_event_id"] == receipt["event_id"]
    assert recovered["label_available_at"] == receipt["observed_at"]
    assert (event_path.read_bytes(), receipt_path.read_bytes()) == before
    with cases.verified_provisional_case_snapshot(live) as refs:
        assert refs[0]["event_id"] == receipt["event_id"]


def test_conflicting_receipt_is_rejected(frozen_trades):
    live, _ = frozen_trades
    cases.archive_provisional_trade_cases(live)
    path = live.ledger.root / f"{cases._RECEIPTS}.jsonl"
    receipt = json.loads(path.read_text().strip())
    receipt["content_sha256"] = "0" * 64
    path.write_text(json.dumps(receipt) + "\n")
    with pytest.raises(ValueError, match="receipt"):
        cases.archive_provisional_trade_cases(live)


def test_invalid_parameters_do_not_archive(frozen_trades):
    live, _ = frozen_trades
    with pytest.raises(ValueError, match="n_splits"):
        cases.archive_provisional_trade_cases(live, n_splits=1)
    assert not (live.ledger.root / f"{cases._EVENTS}.jsonl").exists()


def test_future_orphan_event_rejected_for_empty_account(tmp_path):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    case = dict(
        account_id="sentiment",
        buy_order_id="old-buy",
        label_quality=cases._QUALITY,
        label_available_at=None,
        status="unresolved",
        label="unknown",
        final_profit_exact=None,
    )
    event = dict(
        event_id=uuid.uuid4().hex,
        previous_event_id=None,
        content_sha256=cases._content_hash(case),
        generated_at="2999-01-01T00:00:00+00:00",
        recorded_at="2999-01-01T00:00:00+00:00",
        case=case,
    )
    live.ledger._append(cases._EVENTS, event)
    path = live.ledger.root / f"{cases._EVENTS}.jsonl"
    before = path.read_bytes()
    with pytest.raises(ValueError, match="version chain"):
        cases.archive_provisional_trade_cases(live)
    assert path.read_bytes() == before
    assert not (live.ledger.root / f"{cases._RECEIPTS}.jsonl").exists()


def test_archived_buy_disappearing_is_not_silent(frozen_trades):
    live, _ = frozen_trades
    cases.archive_provisional_trade_cases(live)
    with sqlite3.connect(live.paper.path) as db:
        state = json.loads(
            db.execute("SELECT state FROM accounts WHERE id='sentiment'").fetchone()[0]
        )
        state.update(orders=[], lots=[], advices=[], cash=state["initial_cash"], fees_paid="0")
        db.execute("UPDATE accounts SET state=? WHERE id='sentiment'", (json.dumps(state),))
        db.execute("DELETE FROM requests WHERE account='sentiment'")
    paths = [live.ledger.root / f"{name}.jsonl" for name in (cases._EVENTS, cases._RECEIPTS)]
    before = [path.read_bytes() for path in paths]
    with pytest.raises(ValueError, match="previously archived buy"):
        cases.archive_provisional_trade_cases(live)
    assert [path.read_bytes() for path in paths] == before


@pytest.mark.parametrize(
    "kind", ["duplicate_event", "duplicate_receipt", "unknown_receipt", "future_receipt"]
)
def test_invalid_archive_references_never_append(frozen_trades, kind):
    live, _ = frozen_trades
    cases.archive_provisional_trade_cases(live)
    event_path = live.ledger.root / f"{cases._EVENTS}.jsonl"
    receipt_path = live.ledger.root / f"{cases._RECEIPTS}.jsonl"
    event_line = event_path.read_text().strip()
    receipt_line = receipt_path.read_text().strip()
    if kind == "duplicate_event":
        event_path.write_text(event_line + "\n" + event_line + "\n")
    elif kind == "duplicate_receipt":
        receipt_path.write_text(receipt_line + "\n" + receipt_line + "\n")
    else:
        receipt = json.loads(receipt_line)
        if kind == "unknown_receipt":
            receipt["event_id"] = uuid.uuid4().hex
        else:
            receipt["observed_at"] = "2999-01-01T00:00:00+00:00"
        receipt_path.write_text(json.dumps(receipt) + "\n")
    before = (event_path.read_bytes(), receipt_path.read_bytes())
    with pytest.raises(ValueError):
        cases.archive_provisional_trade_cases(live)
    assert (event_path.read_bytes(), receipt_path.read_bytes()) == before


def test_revision_creates_new_version_and_later_label_time(frozen_trades, monkeypatch):
    live, _ = frozen_trades
    first = cases.archive_provisional_trade_cases(live)["case_output"]["cases"][0]
    original_build, original_clock = cases._build_reserved, live.clock

    def revised(*args):
        result = deepcopy(original_build(*args))
        result["cases"][0].update(final_profit_exact="-1", label="negative")
        return result

    monkeypatch.setattr(cases, "_build_reserved", revised)
    monkeypatch.setattr(live, "clock", lambda: original_clock() + timedelta(seconds=1))
    second = cases.archive_provisional_trade_cases(live)["case_output"]["cases"][0]
    events = live.ledger._read(cases._EVENTS)
    assert second["label"] == "negative"
    assert second["archive_event_id"] != first["archive_event_id"]
    assert second["label_available_at"] > first["label_available_at"]
    assert events[1]["previous_event_id"] == first["archive_event_id"]
    assert events[0]["case"]["label"] == "positive"


def test_account_write_lock_remains_held_until_archive_receipt(frozen_trades, monkeypatch):
    live, _ = frozen_trades
    original = live.ledger._append
    observed = []

    def check_lock(name, item):
        if name in (cases._EVENTS, cases._RECEIPTS):
            with sqlite3.connect(live.paper.path, timeout=0) as db:
                with pytest.raises(sqlite3.OperationalError, match="locked"):
                    db.execute("BEGIN IMMEDIATE")
            observed.append(name)
        return original(name, item)

    monkeypatch.setattr(live.ledger, "_append", check_lock)
    cases.archive_provisional_trade_cases(live)
    assert observed == [cases._EVENTS, cases._RECEIPTS]


def test_verified_snapshot_holds_lock_and_rejects_changed_case(frozen_trades):
    live, _ = frozen_trades
    recorded = cases.archive_provisional_trade_cases(live)["case_output"]["cases"][0]
    with cases.verified_provisional_case_snapshot(live) as refs:
        assert refs == [
            dict(
                account_id="sentiment",
                buy_order_id=recorded["buy_order_id"],
                event_id=recorded["archive_event_id"],
                content_sha256=recorded["archive_content_sha256"],
                receipt_observed_at=recorded["archive_receipt_observed_at"],
            )
        ]
        with sqlite3.connect(live.paper.path, timeout=0) as db:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                db.execute("BEGIN IMMEDIATE")
    next((live.root / "applications").glob("*.json")).unlink()
    with pytest.raises(ValueError, match="version or receipt changed"):
        with cases.verified_provisional_case_snapshot(live):
            pass


def test_different_funds_with_overlapping_execution_intervals_are_grouped(frozen_trades):
    live, _ = frozen_trades
    output = cases.archive_provisional_trade_cases(live)["case_output"]
    first = output["cases"][0]
    second = deepcopy(first)
    second["buy_order_id"] = "other-buy"
    second["grouping"].update(
        fund_code="000002",
        target_nav_date="2025-03-03",
        holding_start="2025-03-03",
        holding_end="2025-03-04",
    )
    second["prediction"].update(
        fund_code="000002",
        target_nav_date="2025-03-03",
        prediction_id="other-prediction",
        evidence_ids=["other-evidence"],
    )
    second["evidence"][0].update(
        evidence_id="other-evidence", url="https://example.org/other", related_funds=["000002"]
    )
    for base in second["baseline_predictions"]:
        base.update(fund_code="000002", target_nav_date="2025-03-03", prediction_id="other-base")
    first["grouping"]["holding_end"] = "2025-03-05"
    output["cases"].append(second)
    result = prepare_trade_learning(output)
    assert len(result["samples"]) == 2
    assert len(result["groups"]) == 1
