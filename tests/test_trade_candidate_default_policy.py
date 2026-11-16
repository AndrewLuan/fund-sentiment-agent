"""核对固定开发筛选策略与样本、Brier 门槛。"""

import json
from pathlib import Path

from test_trade_learning import case

from fund_research.trade_candidate_selection import plan_candidate
from fund_research.trade_research import _digest
from fund_research.trade_training import evaluate_trade_candidates


def make_input():
    payload = dict(generated_at="2027-01-01T00:00:00+00:00", cases=[case(i) for i in range(30)])
    events = [
        dict(
            event_id=f"e{i}",
            account_id=c["account_id"],
            buy_order_id=c["buy_order_id"],
            case=c,
            content_sha256=_digest(c),
            generated_at=payload["generated_at"],
            recorded_at="2027-01-01T00:00:01+00:00",
        )
        for i, c in enumerate(payload["cases"])
    ]
    result = evaluate_trade_candidates(payload, n_splits=2, min_train_samples=2)
    for row in result["candidates"]["numeric_logistic"]["oof"]:
        row["probability"] = float(row["label"])
    identity = dict(
        protocol=dict(
            evaluation_mode="development_only",
            n_splits=2,
            min_train_samples=2,
            account_ids=["frequency"],
        ),
        case_events=[
            {k: e[k] for k in ("event_id", "account_id", "buy_order_id", "content_sha256")}
            for e in events
        ],
        method_sha256="a" * 64,
    )
    run = dict(
        identity=identity,
        run_id=_digest(identity),
        result=result,
        result_sha256=_digest(result),
        status="completed",
        generated_at="2027-01-01T00:00:02+00:00",
        recorded_at="2027-01-01T00:00:03+00:00",
    )
    return run, payload, events


def test_policy_schema_and_candidate_thresholds():
    policy = json.loads(
        (
            Path(__file__).resolve().parents[1] / "config/trade-candidate-development-policy.json"
        ).read_text()
    )
    assert policy == dict(
        min_cases=20,
        min_dates=10,
        min_per_class=5,
        min_brier_improvement=0.01,
        candidate_order=["numeric_logistic", "char_tfidf_logistic"],
        evaluation_mode="development_only",
        status="provisional",
    )
    run, payload, events = make_input()
    chosen = plan_candidate(run, policy, payload, events)
    assert chosen["selected"] == "numeric_logistic", chosen
    assert len(run["result"]["baseline"]["oof"]) == 20
    assert (
        "sample thresholds not met"
        in plan_candidate(run, dict(policy, min_cases=21), payload, events)["reasons"]
    )
    assert (
        "sample thresholds not met"
        in plan_candidate(run, dict(policy, min_dates=21), payload, events)["reasons"]
    )
    assert (
        "sample thresholds not met"
        in plan_candidate(run, dict(policy, min_per_class=11), payload, events)["reasons"]
    )
    gain = chosen["candidates"]["numeric_logistic"]["improvement"]
    assert (
        plan_candidate(run, dict(policy, min_brier_improvement=gain), payload, events)[
            "candidates"
        ]["numeric_logistic"]["status"]
        == "eligible"
    )
    assert (
        plan_candidate(run, dict(policy, min_brier_improvement=gain + 0.001), payload, events)[
            "candidates"
        ]["numeric_logistic"]["status"]
        == "below_threshold"
    )
