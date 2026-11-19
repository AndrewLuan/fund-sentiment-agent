"""固定期限案例训练的离线隔离、门槛和并发回归。"""

from copy import deepcopy
from datetime import date, timedelta

import pytest
from test_provisional_candidate_selection import completed_run as completed_run
from test_shadow_counterfactual_scenario import cold_setup as cold_setup

from fund_research import shadow_counterfactual_training as training

POLICY = {
    "min_cases": 20,
    "min_dates": 10,
    "min_per_class": 5,
    "min_brier_improvement": 0.01,
    "candidate_order": ["numeric_logistic", "char_tfidf_logistic"],
    "evaluation_mode": "development_only",
    "status": "provisional",
}


def samples(n=36):
    result = []
    for i in range(n):
        day = date(2024, 1, 1) + timedelta(days=i)
        end = day + timedelta(days=1)
        label = i % 2
        result.append(
            {
                "case_id": f"case-{i}",
                "scenario_id": f"scenario-{i}",
                "fund_code": "003096",
                "target_nav_date": day.isoformat(),
                "holding_start": day.isoformat(),
                "holding_end": end.isoformat(),
                "information_cutoff": f"{day.isoformat()}T01:00:00+00:00",
                "label_available_at": f"{end.isoformat()}T01:00:00+00:00",
                "prediction_ids": [f"prediction-{i}"],
                "evidence_ids": [f"evidence-{i}"],
                "source_urls": [f"https://example.org/{i}"],
                "label": label,
                "features": {
                    "p_up": 0.9 if label else 0.1,
                    "evidence": [{"content": "涨幅很大" if label else "跌幅很大"}],
                },
            }
        )
    return result


def test_fixed_horizon_evaluation_uses_disjoint_purged_folds():
    rows = samples()
    result = training._evaluate({"samples": rows}, POLICY, 2, 4)
    assert result["status"] == "completed"
    assert result["baseline"]["metrics"]["n"] == 24
    assert result["selected"] in POLICY["candidate_order"]
    for fold in result["folds"]:
        cutoff = min(rows[i]["information_cutoff"] for i in fold["validation_indices"])
        start = min(rows[i]["holding_start"] for i in fold["validation_indices"])
        for i in fold["train_indices"]:
            assert rows[i]["label_available_at"] < cutoff
            assert rows[i]["holding_end"] < start
        assert any("label_not_available" in x["reasons"] for x in fold["purged"])


def test_shared_evidence_and_source_purged_without_deleting_samples():
    rows = samples()
    rows[0]["evidence_ids"] = rows[12]["evidence_ids"][:]
    rows[1]["source_urls"] = rows[12]["source_urls"][:]
    result = training._evaluate({"samples": rows}, POLICY, 2, 4)
    purged = {x["index"]: x["reasons"] for x in result["folds"][0]["purged"]}
    assert "shared_evidence" in purged[0]
    assert "shared_source" in purged[1]
    assert len(rows) == 36


def test_validation_threshold_waits_and_no_complete_fold_waits():
    result = training._evaluate({"samples": samples(18)}, POLICY, 2, 4)
    assert result["status"] == "waiting"
    assert "validation_sample_thresholds_not_met" in result["reasons"]
    result = training._evaluate({"samples": samples(3)}, POLICY, 2, 4)
    assert result["status"] == "waiting"


def test_snapshot_changed_during_fit_returns_stale(monkeypatch):
    calls = iter([{"samples": samples()}, {"samples": samples(35)}])
    monkeypatch.setattr(training, "_snapshot", lambda *args: next(calls))
    result = training.evaluate_counterfactual_candidates(
        None, plan_id="x", training_cutoff="2025-01-01T00:00:00Z", policy=POLICY
    )
    assert result == {"status": "stale", "reasons": ["training_inputs_changed"]}


def test_concurrent_policy_mutation_does_not_change_evaluation(monkeypatch):
    policy = deepcopy(POLICY)
    expected = deepcopy(policy)
    prepared = {
        "samples": samples(),
        "training_cutoff": "2025-01-01T00:00:00+00:00",
        "excluded": [],
    }

    def snapshot(*args):
        policy["min_cases"] = 0
        policy["candidate_order"].clear()
        return deepcopy(prepared)

    monkeypatch.setattr(training, "_snapshot", snapshot)
    result = training.evaluate_counterfactual_candidates(
        None, plan_id="x", training_cutoff="2025-01-01T00:00:00Z", policy=policy
    )
    assert result["status"] == "completed"
    assert result["selection_policy"] == expected
    assert result["selection_policy_sha256"] == training.directories._digest(expected)
    assert set(result["candidates"]) == set(expected["candidate_order"])
    policy["candidate_order"].append("mutated_after_return")
    assert result["selection_policy"] == expected


def test_runtime_change_during_fit_returns_stale(monkeypatch):
    prepared = {"samples": samples()}
    monkeypatch.setattr(training, "_snapshot", lambda *args: deepcopy(prepared))
    identity = training._runtime_identity()
    changed = deepcopy(identity)
    changed["environment"]["libraries"]["scikit-learn"] = "changed"
    calls = iter([identity, changed])
    monkeypatch.setattr(training, "_runtime_identity", lambda: next(calls))
    result = training.evaluate_counterfactual_candidates(
        None, plan_id="x", training_cutoff="2025-01-01T00:00:00Z", policy=POLICY
    )
    assert result == {"status": "stale", "reasons": ["training_runtime_changed"]}


def test_source_changed_since_import_returns_stale(monkeypatch):
    identity = training._runtime_identity()
    identity["source"]["files"]["features"] = "changed"
    monkeypatch.setattr(training, "_runtime_identity", lambda: identity)
    result = training.evaluate_counterfactual_candidates(
        None, plan_id="x", training_cutoff="2025-01-01T00:00:00Z", policy=POLICY
    )
    assert result == {"status": "stale", "reasons": ["training_source_changed"]}


def test_existing_policy_validation_and_target_separation():
    with pytest.raises(ValueError):
        training._policy({**POLICY, "min_cases": 0})
    with pytest.raises(ValueError):
        training._policy({**POLICY, "candidate_order": ["unknown"]})
    assert "fixed_holding_sessions" in training._TARGET


def test_model_free_completed_archive_enters_training_but_waits(cold_setup):
    from test_shadow_counterfactual_audit import _completed

    from fund_research import shadow_counterfactual_archive as archive

    live, clock, plan, *_ = cold_setup
    _, key, _, _ = _completed(cold_setup)
    saved = archive.archive_scenario(live, scenario_key=key)
    clock[0] += timedelta(seconds=1)
    result = training.evaluate_counterfactual_candidates(
        live, plan_id=plan["plan_id"], training_cutoff=clock[0], policy=POLICY
    )
    assert result["status"] == "waiting", result
    assert result["sample_count"] == 1, result
    assert result["samples"][0]["case_id"] == saved["event"]["event_id"]
    assert result["label_target"] == training._TARGET
    assert result["formal_model_authorization"] is False
