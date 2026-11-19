"""用合成账户案例验证暂定候选选择、回执校验和时间隔离。"""

import json
from copy import deepcopy
from datetime import datetime, timedelta, timezone

import pytest
import test_live
from test_trade_learning import case

from fund_research import provisional_candidate_selection as selection
from fund_research import provisional_trade_cases as cases
from fund_research import provisional_trade_research as research

POLICY = dict(
    min_cases=2,
    min_dates=2,
    min_per_class=1,
    min_brier_improvement=0.0,
    candidate_order=["numeric_logistic", "char_tfidf_logistic"],
    evaluation_mode="development_only",
    status="provisional",
)


@pytest.fixture
def completed_run(tmp_path, monkeypatch):
    live, clock, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    synthetic = []

    def build(_session, _path):
        return {"generated_at": clock[0].isoformat(), "cases": deepcopy(synthetic)}

    monkeypatch.setattr(cases, "_build_reserved", build)
    for index in range(12):
        value = case(index)
        value["account_id"] = "sentiment"
        value["label_available_at"] = None
        value["prediction"]["p_up"] = 0.9 if value["label"] == "positive" else 0.1
        value.update(
            label_quality="provisional_simulated_ledger",
            final_profit_exact="1" if value["label"] == "positive" else "-1",
            workflow_status="associated",
            workflow_identity={"fixture": "local"},
            reasons=[],
        )
        synthetic.append(value)
        clock[0] = datetime(2026, 1, 4, 12, tzinfo=timezone.utc) + timedelta(days=10 * index)
        cases.archive_provisional_trade_cases(live, min_train_samples=2)
    clock[0] += timedelta(hours=1)
    result = research.research_provisional_trade_cases(live, min_train_samples=2)
    assert result["status"] == "completed"
    return live, clock, synthetic, result


def test_selects_paired_candidate_without_changing_data(completed_run):
    live, _, _, run = completed_run
    before = {p: p.read_bytes() for p in live.ledger.root.glob("*.jsonl")}
    result = selection.plan_provisional_candidate(live, run["run_id"], POLICY)
    assert result["selected"] == "numeric_logistic", result
    assert result["label_quality"] == "provisional_simulated_ledger"
    assert result["probability_target"] == "positive_final_net_profit_among_completed_nonzero_cases"
    assert result["formal_model_authorization"] is False
    assert result["research_event_id"] == run["event_id"]
    assert result["candidates"]["numeric_logistic"]["improvement"] >= 0
    assert {p: p.read_bytes() for p in live.ledger.root.glob("*.jsonl")} == before


def test_insufficient_data_and_policy_validation(tmp_path):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    run = research.research_provisional_trade_cases(live)
    result = selection.plan_provisional_candidate(live, run["run_id"], POLICY)
    assert result["selected"] == "baseline"
    assert "completed provisional research unavailable" in result["reasons"][0]
    with pytest.raises(ValueError):
        selection.plan_provisional_candidate(live, run["run_id"], {})


def test_missing_or_changed_receipt_returns_baseline(completed_run):
    live, _, _, run = completed_run
    path = live.ledger.root / f"{cases._RECEIPTS}.jsonl"
    lines = path.read_text().splitlines()
    receipt = json.loads(lines[0])
    receipt["content_sha256"] = "0" * 64
    lines[0] = json.dumps(receipt)
    path.write_text("\n".join(lines) + "\n")
    result = selection.plan_provisional_candidate(live, run["run_id"], POLICY)
    assert result["selected"] == "baseline"
    assert "receipt" in result["reasons"][0]


def test_account_case_change_during_scoring_returns_baseline(completed_run, monkeypatch):
    live, _, synthetic, run = completed_run
    original = selection._score

    def change_case(*args):
        assert not live.lock.is_locked and not live.ledger.lock.is_locked
        score = original(*args)
        synthetic[0]["final_profit_exact"] = "-2"
        return score

    monkeypatch.setattr(selection, "_score", change_case)
    result = selection.plan_provisional_candidate(live, run["run_id"], POLICY)
    assert result["selected"] == "baseline"
    assert "case version" in result["reasons"][0]


def test_altered_paired_label_and_baseline_are_rejected(completed_run):
    live, _, _, run = completed_run
    with live.lock, live.ledger.lock:
        original, payload, _ = selection._freeze(live, run["run_id"])
    changed = deepcopy(original)
    changed["result"]["baseline"]["oof"][0]["probability"] = 0.99
    with pytest.raises(ValueError, match="baseline"):
        selection._score(changed, payload, POLICY)
    changed = deepcopy(original)
    changed["result"]["baseline"]["oof"][0]["label"] ^= 1
    with pytest.raises(ValueError, match="paired validation"):
        selection._score(changed, payload, POLICY)


def test_rehashed_fabricated_candidate_probabilities_are_rejected(completed_run):
    live, _, _, run = completed_run
    path = live.ledger.root / f"{research._NAME}.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    event = next(item for item in events if item["event_id"] == run["event_id"])
    row = event["result"]["candidates"]["numeric_logistic"]["oof"][0]
    row["probability"] = 0.0 if row["probability"] > 0.5 else 1.0
    event["result_sha256"] = research._digest(event["result"])
    event["event_sha256"] = research._digest(
        {key: value for key, value in event.items() if key != "event_sha256"}
    )
    path.write_text("".join(json.dumps(item) + "\n" for item in events))
    policy = {**POLICY, "candidate_order": ["numeric_logistic"]}
    result = selection.plan_provisional_candidate(live, run["run_id"], policy)
    assert result["selected"] == "baseline"
    assert result["candidates"]["numeric_logistic"]["status"] == "failed"
    assert (
        "candidate predictions do not match replay"
        in result["candidates"]["numeric_logistic"]["reason"]
    )


def test_replay_accepts_roundoff_and_rejects_material_probability_change(completed_run):
    live, _, _, run = completed_run
    with live.lock, live.ledger.lock:
        original, payload, _ = selection._freeze(live, run["run_id"])
    changed = deepcopy(original)
    row = changed["result"]["candidates"]["numeric_logistic"]["oof"][0]
    row["probability"] += 1e-13
    _, metrics = selection._score(changed, payload, POLICY)
    assert metrics["numeric_logistic"]["status"] == "eligible"
    row["probability"] = 0.0 if row["probability"] > 0.5 else 1.0
    _, metrics = selection._score(changed, payload, POLICY)
    assert metrics["numeric_logistic"]["status"] == "failed"
    assert "candidate predictions do not match replay" in metrics["numeric_logistic"]["reason"]


def test_candidate_order_and_minimum_thresholds(completed_run):
    live, _, _, run = completed_run
    strict = {**POLICY, "min_cases": 1000}
    result = selection.plan_provisional_candidate(live, run["run_id"], strict)
    assert result["selected"] == "baseline"
    assert "sample thresholds" in result["reasons"][0]
