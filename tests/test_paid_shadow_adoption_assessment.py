"""验证冻结政策、未来到账覆盖及同例收益门槛的衔接。"""

import json
from contextlib import nullcontext
from datetime import datetime, timezone

import pytest
from test_paid_shadow_adoption_policy import setup
from test_paid_shadow_freeze import rig as rig
from test_paid_shadow_future import setup_future as setup_future
from typer.testing import CliRunner

from fund_research import cli
from fund_research import paid_shadow_adoption_assessment as assessment
from fund_research import paid_shadow_adoption_policy as policies
from fund_research import paid_shadow_future as future


def ready(tmp_path, monkeypatch, action):
    session, clock, dependency, request = setup(tmp_path, monkeypatch)
    spec = dependency["event"]["identity"]["plan"]
    spec["action"] = action
    spec["target"] = {
        "buy": "paid_buy_net_profit",
        "sell": "paid_sell_minus_holding_control_net_profit",
    }[action]
    request.update(min_cases=1, min_dates=1, min_net_improvement=0.0)
    policy = policies.register_policy(session, "plan", request)
    assert policy["status"] == "locally_recorded"
    clock[0] = datetime(2026, 1, 4, tzinfo=timezone.utc)
    row = {
        "binding_id": "binding",
        "fund_code": "003096",
        "target_date": "2026-01-02",
        "account_advice_status": "submitted",
        "status": "paid_unverified",
    }
    result = {
        "status": "observed",
        "target": spec["target"],
        "observed_at": "2026-01-04T00:00:00+00:00",
        "coverage": {
            "status": "observed",
            "plan_id": "plan",
            "rows": [row],
            "blocked_count": 0,
            "absence_authentication": "unknown",
        },
        "paired_cases": [
            {
                **{
                    k: row[k]
                    for k in ("binding_id", "fund_code", "target_date", "account_advice_status")
                },
                "action": action,
                "target": spec["target"],
                "model_probability": 0.4,
                "net_value_exact": "-2.00",
                "label_observed_at": "2026-01-03T00:00:00+00:00",
                "source_overlap": "unknown",
            }
        ],
        "outcomes": [],
        "source_overlap_counts": {"unknown": 1},
        "corporate_action_coverage": "unknown",
    }
    monkeypatch.setattr(assessment.evaluation, "evaluate", lambda *_: result)
    return session, clock, policy["policy_id"], result


@pytest.mark.parametrize("action", ["buy", "sell"])
def test_uses_frozen_policy_and_same_paid_cases(tmp_path, monkeypatch, action):
    session, _, policy_id, _ = ready(tmp_path, monkeypatch, action)
    result = assessment.assess_policy(session, policy_id)
    assert result["outcome"] == "research_threshold_reached"
    assert result["comparison"]["net_difference_equal_date_decimal"] == "2.00"
    assert result["source_overlap_counts"] == {"unknown": 1}
    assert result["main_strategy_authorized"] is False
    assert result["portfolio_constraints_verified"] is False


def test_waits_for_window_and_incomplete_cases(tmp_path, monkeypatch):
    session, clock, policy_id, result = ready(tmp_path, monkeypatch, "buy")
    clock[0] = datetime(2026, 1, 2, tzinfo=timezone.utc)
    assert assessment.assess_policy(session, policy_id)["reason"] == "future_window_open"
    clock[0] = datetime(2026, 1, 4, tzinfo=timezone.utc)
    result["coverage"]["rows"].append({"status": "waiting_exit"})
    assert assessment.assess_policy(session, policy_id)["reason"] == "coverage_incomplete"


def test_rejects_changed_or_missing_case(tmp_path, monkeypatch):
    session, _, policy_id, result = ready(tmp_path, monkeypatch, "buy")
    result["paired_cases"][0]["target_date"] = "2026-01-03"
    assert assessment.assess_policy(session, policy_id)["status"] == "unknown"
    result["paired_cases"] = []
    assert assessment.assess_policy(session, policy_id)["status"] == "unknown"


def test_rejects_policy_dependency_changed_during_assessment(tmp_path, monkeypatch):
    session, _, policy_id, result = ready(tmp_path, monkeypatch, "buy")
    original = policies._source()

    def evaluation_that_changes_source(*_args):
        monkeypatch.setattr(
            policies,
            "_source",
            lambda: {**original, "paid_shadow_adoption_comparison.py": "0" * 64},
        )
        return result

    monkeypatch.setattr(assessment.evaluation, "evaluate", evaluation_that_changes_source)
    checked = assessment.assess_policy(session, policy_id)
    assert checked["status"] == "unknown"
    assert "policy_changed_during_evaluation" in checked["detail"]


def test_zero_outcomes_are_included_in_daily_and_case_denominators(tmp_path, monkeypatch):
    session, _, policy_id, result = ready(tmp_path, monkeypatch, "buy")
    for binding, day in [("zero-same", "2026-01-02"), ("zero-other", "2026-01-03")]:
        result["coverage"]["rows"].append(
            {
                "binding_id": binding,
                "signal_id": binding,
                "fund_code": "003096",
                "target_date": day,
                "account_advice_status": "submitted",
                "status": "paid_unverified",
            }
        )
        result["outcomes"].append(
            {"binding_id": binding, "status": "zero_outcome", "net_value_exact": "0.00"}
        )

    monkeypatch.setattr(
        future,
        "read_signal",
        lambda _session, key: {
            "status": "locally_recorded",
            "event": {
                "identity": {
                    "plan_id": "plan",
                    "binding_id": key,
                    "signal": {"model_probability": 0.4},
                }
            },
        },
    )
    checked = assessment.assess_policy(session, policy_id)
    assert checked["status"] == "observed"
    assert checked["comparison"]["case_count"] == 3
    assert checked["comparison"]["date_count"] == 2
    assert checked["comparison"]["net_difference_equal_date_decimal"] == "0.50"
    assert checked["zero_outcome_count"] == 2


def test_all_zero_cases_complete_without_claiming_improvement(tmp_path, monkeypatch):
    session, _, policy_id, result = ready(tmp_path, monkeypatch, "sell")
    row = result["coverage"]["rows"][0]
    row["signal_id"] = "signal"
    result.update(status="waiting", reason="no_paid_nonzero_pairs", paired_cases=[])
    result["outcomes"] = [
        {"binding_id": "binding", "status": "zero_outcome", "net_value_exact": "0"}
    ]
    monkeypatch.setattr(
        future,
        "read_signal",
        lambda *_: {
            "status": "locally_recorded",
            "event": {
                "identity": {
                    "plan_id": "plan",
                    "binding_id": "binding",
                    "signal": {"model_probability": 0.4},
                }
            },
        },
    )
    checked = assessment.assess_policy(session, policy_id)
    assert checked["status"] == "observed"
    assert checked["outcome"] == "research_threshold_not_reached"
    assert checked["comparison"]["case_count"] == 1


def test_cli_exposes_registration_read_and_assessment(tmp_path, monkeypatch):
    session = object()
    monkeypatch.setattr(
        cli,
        "_existing_research_session",
        lambda _root, _config, accounts, **_options: (
            nullcontext(session) if accounts == ["frequency", "sentiment"] else None
        ),
    )
    monkeypatch.setattr(
        policies,
        "register_policy",
        lambda actual, plan, request: (
            {"status": "locally_recorded", "plan": plan, "request": request}
            if actual is session
            else None
        ),
    )
    monkeypatch.setattr(
        policies, "read_policy", lambda actual, key: {"status": "waiting", "key": key}
    )
    monkeypatch.setattr(
        assessment, "assess_policy", lambda actual, key: {"status": "observed", "key": key}
    )
    request = tmp_path / "policy.json"
    request.write_text('{"threshold": 0.5}', encoding="utf-8")
    runner = CliRunner()
    commands = [
        (["forward-shadow-paid-adoption-register", "plan", str(request)], "locally_recorded"),
        (["forward-shadow-paid-adoption-read", "policy"], "waiting"),
        (["forward-shadow-paid-adoption-assess", "policy"], "observed"),
    ]
    for arguments, expected in commands:
        response = runner.invoke(cli.app, arguments)
        assert response.exit_code == 0, response.output
        assert json.loads(response.stdout)["status"] == expected


def test_policy_binds_real_registered_synthetic_future_plan(setup_future):
    session, clock, request, _ = setup_future
    plan = future.register_plan(session, request)
    assert plan["status"] == "locally_recorded"
    policy = policies.register_policy(
        session,
        plan["plan_id"],
        {"threshold": 0.5, "min_cases": 1, "min_dates": 1, "min_net_improvement": 0},
    )
    assert policy["status"] == "locally_recorded", policy
    assert policies.read_policy(session, policy["policy_id"])["status"] == "locally_recorded"
    clock[0] = datetime(2027, 1, 2, 12, 0, tzinfo=timezone.utc)
    assert assessment.assess_policy(session, policy["policy_id"])["reason"] == "future_window_open"
