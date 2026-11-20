"""验证到账案例、信号和采用比较的投影范围。"""

from copy import deepcopy

import pytest
from test_paid_shadow_adoption_assessment import ready

from fund_research import paid_shadow_adoption_assessment as adoption_assessment
from fund_research.paid_shadow_adoption_projection import (
    capture_current_assessment,
    project_assessment,
)


def sample():
    evaluation = {
        "target": "paid_buy_net_profit",
        "coverage": {
            "status": "observed",
            "plan_id": "plan",
            "scope": "local_account_advice_records",
            "absence_authentication": "unknown",
            "rows": [
                {
                    "binding_id": "a",
                    "signal_id": "sa",
                    "status": "paid_unverified",
                    "fund_code": "003096",
                    "target_date": "2026-01-02",
                },
                {
                    "binding_id": "b",
                    "signal_id": "sb",
                    "status": "paid_unverified",
                    "fund_code": "003096",
                    "target_date": "2026-01-03",
                },
            ],
        },
        "paired_cases": [
            {
                "binding_id": "a",
                "fund_code": "003096",
                "target_date": "2026-01-02",
                "net_value_exact": "-2",
                "model_probability": 0.3,
            }
        ],
        "outcomes": [{"binding_id": "b", "status": "zero_outcome", "net_value_exact": "0"}],
    }
    assessment = {
        "status": "observed",
        "policy_id": "policy",
        "plan_id": "plan",
        "main_strategy_authorized": False,
        "outcome": "research_threshold_reached",
        "comparison": {
            "target": "paid_buy_net_profit",
            "cases": [
                {"binding_id": "a", "target_date": "2026-01-02"},
                {"binding_id": "b", "target_date": "2026-01-03"},
            ],
        },
    }
    return evaluation, assessment


def test_projection_preserves_zero_and_signal_and_changes_with_input():
    evaluation, assessment = sample()
    saved = project_assessment(evaluation, assessment)
    assert saved["projection"]["coverage_rows"][1]["signal_id"] == "sb"
    assert saved["projection"]["zero_outcomes"][0]["net_value_exact"] == "0"
    changed = deepcopy(evaluation)
    changed["paired_cases"][0]["model_probability"] = 0.4
    assert (
        project_assessment(changed, assessment)["projection_sha256"] != saved["projection_sha256"]
    )


def test_projection_rejects_missing_duplicate_or_unverified_cases():
    evaluation, assessment = sample()
    assessment["comparison"]["cases"].pop()
    with pytest.raises(ValueError, match="coverage"):
        project_assessment(evaluation, assessment)
    evaluation, assessment = sample()
    evaluation["outcomes"][0]["status"] = "unknown"
    with pytest.raises(ValueError, match="coverage"):
        project_assessment(evaluation, assessment)
    evaluation, assessment = sample()
    evaluation["coverage"]["rows"][0]["signal_id"] = None
    with pytest.raises(ValueError, match="signal"):
        project_assessment(evaluation, assessment)


def test_projection_accepts_actual_assessment_with_synthetic_evaluation(tmp_path, monkeypatch):
    session, _, policy_id, evaluation = ready(tmp_path, monkeypatch, "buy")
    evaluation["coverage"]["rows"][0]["signal_id"] = "signal"
    assessed = adoption_assessment.assess_policy(session, policy_id)
    assert assessed["status"] == "observed"
    result = project_assessment(evaluation, assessed)
    assert result["projection"]["policy_id"] == policy_id
    assert result["projection"]["coverage_rows"][0]["signal_id"] == "signal"
    assert result["projection"]["comparison"]["cases"][0]["binding_id"] == "binding"


def test_capture_uses_one_evaluation_snapshot(tmp_path, monkeypatch):
    session, _, policy_id, evaluation = ready(tmp_path, monkeypatch, "buy")
    evaluation["coverage"]["rows"][0]["signal_id"] = "signal"
    calls = []

    def evaluate(*args):
        calls.append(args)
        return evaluation

    monkeypatch.setattr(adoption_assessment.evaluation, "evaluate", evaluate)
    result = capture_current_assessment(session, policy_id)
    assert result["status"] == "observed"
    assert len(calls) == 1
    assert result["projection"]["coverage_rows"][0]["signal_id"] == "signal"
    assert "evaluation_snapshot" not in result["assessment"]
