"""用合成归档事件验证重建切分、基线和候选选择。"""

import pytest
from test_trade_learning import case

from fund_research.trade_candidate_selection import plan_candidate
from fund_research.trade_research import _digest
from fund_research.trade_training import evaluate_trade_candidates


def make_run():
    payload = dict(generated_at="2027-01-01T00:00:00+00:00", cases=[case(i) for i in range(10)])
    events = [
        dict(
            event_id=f"e{i}",
            account_id=c["account_id"],
            buy_order_id=c["buy_order_id"],
            case=c,
            content_sha256=_digest(c),
            generated_at="2027-01-01T00:00:00+00:00",
            recorded_at="2027-01-01T00:00:01+00:00",
        )
        for i, c in enumerate(payload["cases"])
    ]
    result = evaluate_trade_candidates(payload, n_splits=2, min_train_samples=2)
    for row in result["candidates"]["numeric_logistic"]["oof"]:
        row["probability"] = 0.9 if row["label"] else 0.1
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


POLICY = dict(
    min_cases=2,
    min_dates=2,
    min_per_class=1,
    min_brier_improvement=0.01,
    candidate_order=["numeric_logistic"],
    evaluation_mode="development_only",
    status="provisional",
)


def test_selection_and_tamper_fallback():
    run, payload, events = make_run()
    assert plan_candidate(run, POLICY, payload, events)["selected"] == "numeric_logistic"
    run["result"]["candidates"]["numeric_logistic"]["oof"][0]["probability"] = 0.8
    assert plan_candidate(run, POLICY, payload, events)["selected"] == "baseline"
    with pytest.raises(ValueError):
        plan_candidate(run, {}, payload, events)


def test_same_tampered_label_and_duplicate_indices_rejected():
    run, payload, events = make_run()
    run["result"]["baseline"]["oof"][0]["label"] ^= 1
    run["result"]["candidates"]["numeric_logistic"]["oof"][0]["label"] ^= 1
    run["result_sha256"] = _digest(run["result"])
    assert plan_candidate(run, POLICY, payload, events)["selected"] == "baseline"
    run, payload, events = make_run()
    run["result"]["folds"][0]["validation_indices"][1] = run["result"]["folds"][0][
        "validation_indices"
    ][0]
    run["result_sha256"] = _digest(run["result"])
    assert plan_candidate(run, POLICY, payload, events)["selected"] == "baseline"


def test_reconstructed_baseline_and_event_identity():
    run, payload, events = make_run()
    row = run["result"]["baseline"]["oof"][0]
    row["probability"] = row["baseline_probability"] = 0.99
    run["result_sha256"] = _digest(run["result"])
    assert plan_candidate(run, POLICY, payload, events)["selected"] == "baseline"
    run, payload, events = make_run()
    events[0]["case"]["label"] = "positive"
    assert plan_candidate(run, POLICY, payload, events)["selected"] == "baseline"


def test_pairing_missing_fold_and_insufficient():
    run, payload, events = make_run()
    run["result"]["candidates"]["numeric_logistic"]["oof"].pop()
    run["result_sha256"] = _digest(run["result"])
    assert plan_candidate(run, POLICY, payload, events)["selected"] == "baseline"
    run, payload, events = make_run()
    assert (
        plan_candidate(run, dict(POLICY, min_dates=100), payload, events)["selected"] == "baseline"
    )
    run["status"] = "stale"
    assert plan_candidate(run, POLICY, payload, events)["selected"] == "baseline"


def test_swapped_event_cases_rehashed_and_boolean_fold_rejected():
    from fund_research.trade_learning import prepare_trade_learning

    run, payload, events = make_run()
    events[0]["case"], events[1]["case"] = events[1]["case"], events[0]["case"]
    for i in (0, 1):
        events[i]["content_sha256"] = _digest(events[i]["case"])
        run["identity"]["case_events"][i]["content_sha256"] = events[i]["content_sha256"]
    payload["cases"] = [event["case"] for event in events]
    prepared = prepare_trade_learning(payload, n_splits=2, min_train_samples=2)
    run["result"]["input_sha256"] = prepared["input_sha256"]
    run["run_id"] = _digest(run["identity"])
    run["result_sha256"] = _digest(run["result"])
    outcome = plan_candidate(run, POLICY, payload, events)
    assert outcome["selected"] == "baseline" and "case event content mismatch" in outcome["reasons"]
    run, payload, events = make_run()
    for rows in (
        run["result"]["baseline"]["oof"],
        run["result"]["candidates"]["numeric_logistic"]["oof"],
    ):
        next(row for row in rows if row["fold"] == 1)["fold"] = True
    run["result_sha256"] = _digest(run["result"])
    assert plan_candidate(run, POLICY, payload, events)["selected"] == "baseline"


def test_bool_fold_index_and_wrong_account_protocol_rejected():
    run, payload, events = make_run()
    run["result"]["folds"][0]["validation_indices"][0] = True
    run["result_sha256"] = _digest(run["result"])
    assert plan_candidate(run, POLICY, payload, events)["selected"] == "baseline"


def test_research_and_event_time_sequence_rejected():
    run, payload, events = make_run()
    run["generated_at"] = "2025-01-01T00:00:00+00:00"
    assert plan_candidate(run, POLICY, payload, events)["selected"] == "baseline"
    run, payload, events = make_run()
    events[0]["recorded_at"] = "2027-01-01T00:01:00+00:00"
    assert plan_candidate(run, POLICY, payload, events)["selected"] == "baseline"
    run, payload, events = make_run()
    run["result"]["baseline"]["folds"][0]["fold"] = True
    run["result_sha256"] = _digest(run["result"])
    assert plan_candidate(run, POLICY, payload, events)["selected"] == "baseline"
    run, payload, events = make_run()
    run["identity"]["protocol"]["account_ids"] = ["sentiment"]
    run["run_id"] = _digest(run["identity"])
    assert plan_candidate(run, POLICY, payload, events)["selected"] == "baseline"
