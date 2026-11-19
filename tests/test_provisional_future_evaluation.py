"""验证未来净盈利信号的账本配对、时间和暂定评价边界。"""

import json
import uuid
from copy import deepcopy
from datetime import timedelta

import pytest
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_future_signal import freeze
from test_provisional_future_signal import future as future
from test_trade_learning import case

from fund_research import provisional_future_evaluation as evaluation
from fund_research import provisional_future_signal as signals
from fund_research import provisional_model_registry as models
from fund_research import provisional_trade_cases as cases
from fund_research import provisional_trade_research as research
from fund_research.trade_forward_evaluation import _baseline


@pytest.fixture
def settled(future, monkeypatch):
    live, clock, synthetic, _, _, prediction = future
    signal = freeze(future)
    order = {
        "order_id": "future-buy",
        "prediction_id": prediction.prediction_id,
        "side": "buy",
        "fund_code": prediction.fund_code,
        "execution_date": prediction.target_nav_date.isoformat(),
        "submitted_at": (clock[0] + timedelta(seconds=1)).isoformat(),
        "status": "confirmed",
    }
    item = case(40)
    item.update(
        account_id="sentiment",
        buy_order_id=order["order_id"],
        status="completed",
        label="positive",
        label_available_at=None,
        label_quality="provisional_simulated_ledger",
        final_profit_exact="2.50",
        workflow_status="associated",
        workflow_identity={
            "buy": {
                "prediction_id": prediction.prediction_id,
                "cycle_order_authentication": "recorded_before",
            },
            "sales": [
                {"prediction_id": "future-sale", "cycle_order_authentication": "recorded_before"}
            ],
        },
        reasons=[],
        prediction=prediction.model_dump(mode="json"),
        grouping={
            "fund_code": prediction.fund_code,
            "target_nav_date": prediction.target_nav_date.isoformat(),
            "holding_start": prediction.target_nav_date.isoformat(),
            "holding_end": (prediction.target_nav_date + timedelta(days=1)).isoformat(),
        },
    )
    synthetic.append(item)
    clock[0] += timedelta(days=4)
    cases.archive_provisional_trade_cases(live, min_train_samples=2)
    original = evaluation.read_account_snapshots

    def account(path, name, **kwargs):
        view = original(path, name, **kwargs)
        view["state"]["orders"] = [deepcopy(order)]
        return view

    monkeypatch.setattr(evaluation, "read_account_snapshots", account)
    return live, clock, synthetic, signal, order


def test_completed_buy_is_paired_with_frozen_training_prior(settled):
    live, _, _, signal, _ = settled
    result = evaluation.evaluate_provisional_future_signals(live)
    assert result["status_counts"] == {"eligible": 1}
    row = result["signals"][0]
    assert row["signal_id"] == signal["signal_id"]
    assert row["buy_order_id"] == "future-buy"
    assert row["label"] == 1
    assert row["baseline_probability"] == pytest.approx(
        signal["result"]["training_prior_probability"]
    )
    assert row["label_available_at"] > signal["durability_receipt"]["observed_at"]
    assert result["models"][0]["completed_nonzero"] == 1
    assert result["models"][0]["metrics"]["brier_score"] >= 0
    assert result["included_in_account_win_rate"] is False
    assert result["formal_model_authorization"] is False
    assert result["corporate_action_coverage"] == "unknown"


def test_no_buy_is_untraded_without_fabricated_outcome(future):
    live, _, _, _, _, _ = future
    freeze(future)
    result = evaluation.evaluate_provisional_future_signals(live)
    assert result["status_counts"] == {"untraded": 1}
    assert result["models"] == []


def test_signal_must_precede_buy_submission(settled):
    live, _, _, signal, order = settled
    order["submitted_at"] = signal["durability_receipt"]["observed_at"]
    result = evaluation.evaluate_provisional_future_signals(live)
    assert result["signals"][0]["status"] == "unknown"
    assert "order identity or timing" in result["signals"][0]["reason"]
    assert result["models"] == []


def test_changed_current_case_does_not_reuse_old_profit(settled):
    live, _, synthetic, _, _ = settled
    synthetic[-1]["final_profit_exact"] = "3.50"
    result = evaluation.evaluate_provisional_future_signals(live)
    assert result["signals"][0]["status"] == "unknown"
    assert "workflow case" in result["signals"][0]["reason"]
    assert result["models"] == []


@pytest.mark.parametrize("status", ["holding", "pending_payment", "unresolved"])
def test_incomplete_lot_is_preserved_without_label(settled, status):
    live, _, synthetic, _, _ = settled
    synthetic[-1].update(status=status, label="unknown", final_profit_exact=None)
    result = evaluation.evaluate_provisional_future_signals(live)
    assert result["signals"][0]["status"] == status
    assert "label" not in result["signals"][0]
    assert result["models"] == []


def test_pending_confirmation_and_completed_without_case_receipt_are_distinct(settled):
    live, _, synthetic, _, order = settled
    synthetic.pop()
    order["status"] = "pending"
    result = evaluation.evaluate_provisional_future_signals(live)
    assert result["status_counts"] == {"pending_confirmation": 1}


def test_signal_with_late_receipt_is_never_scored(settled):
    live, _, _, signal, _ = settled
    path = live.ledger.root / f"{signals._RECEIPTS}.jsonl"
    receipt = json.loads(path.read_text())
    receipt["observed_at"] = (
        evaluation._instant(signal["deadline"]) + timedelta(seconds=1)
    ).isoformat()
    receipt["receipt_sha256"] = research._digest(
        {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    )
    path.write_text(json.dumps(receipt) + "\n")
    result = evaluation.evaluate_provisional_future_signals(live)
    assert result["status_counts"] == {"late_signal": 1}
    assert result["models"] == []


def test_competing_model_signals_cannot_double_count_one_buy(settled):
    live, _, _, signal, _ = settled
    duplicate = {
        key: deepcopy(value)
        for key, value in signal.items()
        if key not in {"created", "timing_status", "durability_receipt"}
    }
    duplicate["event_id"] = str(uuid.uuid4())
    duplicate["identity"]["model_id"] = "f" * 64
    duplicate["signal_id"] = research._digest(duplicate["identity"])
    duplicate["event_sha256"] = research._digest(
        {key: value for key, value in duplicate.items() if key != "event_sha256"}
    )
    receipt = signals._new_receipt(duplicate, evaluation._instant(duplicate["recorded_at"]))
    live.ledger._append(signals._NAME, duplicate)
    live.ledger._append(signals._RECEIPTS, receipt)
    result = evaluation.evaluate_provisional_future_signals(live)
    assert result["status_counts"] == {"ambiguous": 2}
    assert result["models"] == []


def test_rehashed_changed_frozen_baseline_cannot_change_comparison(settled):
    live, _, _, _, _ = settled
    path = live.ledger.root / f"{signals._NAME}.jsonl"
    event = json.loads(path.read_text())
    event["result"]["training_prior_probability"] = 0.99
    event["event_sha256"] = research._digest(
        {key: value for key, value in event.items() if key != "event_sha256"}
    )
    path.write_text(json.dumps(event) + "\n")
    receipt_path = live.ledger.root / f"{signals._RECEIPTS}.jsonl"
    receipt = json.loads(receipt_path.read_text())
    receipt["event_sha256"] = event["event_sha256"]
    receipt["receipt_sha256"] = research._digest(
        {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    )
    receipt_path.write_text(json.dumps(receipt) + "\n")
    result = evaluation.evaluate_provisional_future_signals(live)
    assert result["status_counts"] == {"unknown": 1}
    assert "baseline mismatch" in result["signals"][0]["reason"]


@pytest.mark.parametrize("field", ["label", "target_nav_date"])
def test_rehashed_manifest_must_match_original_training_case(settled, field):
    live, _, _, _, _ = settled
    model_path = live.ledger.root / f"{models._NAME}.jsonl"
    model = json.loads(model_path.read_text())
    training_case = model["manifest"]["cases"][0]
    if field == "label":
        training_case["label"] = 1 - training_case["label"]
    else:
        training_case["target_nav_date"] = "2026-01-01"
    model["manifest_sha256"] = research._digest(model["manifest"])
    model["identity"]["manifest_sha256"] = model["manifest_sha256"]
    model["model_id"] = research._digest(model["identity"])
    model["event_sha256"] = research._digest(
        {key: value for key, value in model.items() if key != "event_sha256"}
    )
    model_path.write_text(json.dumps(model) + "\n")
    receipt_path = live.ledger.root / f"{models._RECEIPTS}.jsonl"
    receipt = json.loads(receipt_path.read_text())
    receipt.update(
        model_id=model["model_id"],
        event_sha256=model["event_sha256"],
        manifest_sha256=model["manifest_sha256"],
    )
    receipt["receipt_sha256"] = research._digest(
        {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    )
    receipt_path.write_text(json.dumps(receipt) + "\n")
    path = live.ledger.root / f"{signals._NAME}.jsonl"
    event = json.loads(path.read_text())
    event["identity"]["model_id"] = model["model_id"]
    event["signal_id"] = research._digest(event["identity"])
    event["result"]["model_receipt_sha256"] = receipt["receipt_sha256"]
    event["result"]["training_prior_probability"] = _baseline(
        model,
        {
            "recorded_at": event["recorded_at"],
            "result": {"model_id": model["model_id"], "model_event_id": model["event_id"]},
        },
    )
    event["event_sha256"] = research._digest(
        {key: value for key, value in event.items() if key != "event_sha256"}
    )
    path.write_text(json.dumps(event) + "\n")
    signal_receipt_path = live.ledger.root / f"{signals._RECEIPTS}.jsonl"
    signal_receipt = json.loads(signal_receipt_path.read_text())
    signal_receipt.update(signal_id=event["signal_id"], event_sha256=event["event_sha256"])
    signal_receipt["receipt_sha256"] = research._digest(
        {key: value for key, value in signal_receipt.items() if key != "receipt_sha256"}
    )
    signal_receipt_path.write_text(json.dumps(signal_receipt) + "\n")
    result = evaluation.evaluate_provisional_future_signals(live)
    assert result["status_counts"] == {"unknown": 1}
    assert "training case" in result["signals"][0]["reason"]
    assert result["models"] == []


def test_rehashed_false_overlap_does_not_change_source_status(settled):
    live, _, _, _, _ = settled
    path = live.ledger.root / f"{signals._NAME}.jsonl"
    event = json.loads(path.read_text())
    event["result"]["source_independence"] = {
        "source_independence": "overlap",
        "source_overlap": {"evidence_ids": ["fabricated"], "urls": []},
    }
    event["event_sha256"] = research._digest(
        {key: value for key, value in event.items() if key != "event_sha256"}
    )
    path.write_text(json.dumps(event) + "\n")
    receipt_path = live.ledger.root / f"{signals._RECEIPTS}.jsonl"
    receipt = json.loads(receipt_path.read_text())
    receipt["event_sha256"] = event["event_sha256"]
    receipt["receipt_sha256"] = research._digest(
        {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    )
    receipt_path.write_text(json.dumps(receipt) + "\n")
    result = evaluation.evaluate_provisional_future_signals(live)
    row = result["signals"][0]
    assert row["status"] == "eligible"
    assert row["source_independence"] == "unknown"
    assert row["source_independence_recheck"] == "mismatch"


@pytest.mark.parametrize("recomputed", ["overlap", "unknown"])
def test_recomputed_overlap_or_unknown_never_excludes_trade(settled, monkeypatch, recomputed):
    live, _, _, _, _ = settled
    monkeypatch.setattr(
        evaluation.trade_future_inference,
        "_source_independence",
        lambda *_: {
            "source_independence": recomputed,
            "source_overlap": None
            if recomputed == "unknown"
            else {"evidence_ids": ["shared"], "urls": []},
        },
    )
    result = evaluation.evaluate_provisional_future_signals(live)
    row = result["signals"][0]
    assert row["status"] == "eligible"
    assert row["source_independence"] == "unknown"
    assert row["source_independence_recheck"] == (
        "unknown" if recomputed == "unknown" else "mismatch"
    )
