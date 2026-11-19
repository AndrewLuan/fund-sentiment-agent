"""用离线合成配对载体验证晋升协议、日期网格和暂定门槛。"""

from copy import deepcopy
from datetime import timedelta

import pytest
from test_fixed_horizon_paired_evidence import fixed as fixed
from test_fixed_horizon_paired_evidence import register
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_liquidation_terms import controlled as controlled
from test_provisional_paired_control import ticking_prepared as ticking_prepared

from fund_research import fixed_horizon_paired_policy as mapping
from fund_research import fixed_horizon_promotion as promotion
from fund_research import provisional_paired_live_evaluation as live_evaluation
from fund_research.paper import _instant


def _registered(fixed):
    live, _, initialized, _ = fixed
    policy = register(fixed)
    assert policy["status"] == "observed"
    result = promotion.register_promotion(
        live, initialized["paired_path"], fixed_policy_id=policy["event"]["record_id"]
    )
    assert result["status"] == "observed"
    return result


def test_register_before_window_binds_policy_and_is_idempotent(fixed):
    live, _, initialized, _ = fixed
    first = _registered(fixed)
    second = promotion.register_promotion(
        live, initialized["paired_path"], fixed_policy_id=first["event"]["identity"]["policy_id"]
    )
    assert first["created"] is True and second["created"] is False
    read = promotion.read_promotion(live, initialized["paired_path"], first["event"]["record_id"])
    assert read["status"] == "registered"
    assert read["promotion"]["opportunity_independence_unit"] == "target_nav_date"
    assert read["promotion"]["fixed_policy_id"] == first["event"]["identity"]["policy_id"]
    assert read["execution_authorized"] is False
    assert read["independent_time_authentication"] == "unknown"


def test_uncertain_registration_remains_unknown(fixed, monkeypatch):
    live, _, initialized, _ = fixed
    fixed_event = register(fixed)["event"]
    original = promotion.evidence.control._sync

    def interrupted(ledger, name, check):
        original(ledger, name, check)
        if name == promotion._OBSERVATIONS:
            raise OSError("fixture interruption")

    monkeypatch.setattr(promotion.evidence.control, "_sync", interrupted)
    with pytest.raises(OSError, match="fixture interruption"):
        promotion.register_promotion(
            live, initialized["paired_path"], fixed_policy_id=fixed_event["record_id"]
        )
    monkeypatch.setattr(promotion.evidence.control, "_sync", original)
    retry = promotion.register_promotion(
        live, initialized["paired_path"], fixed_policy_id=fixed_event["record_id"]
    )
    assert retry["status"] == "unknown"
    assert retry["created"] is False


def test_registration_after_start_refuses_new_proof(fixed):
    live, clock, initialized, policy = fixed
    fixed_event = register(fixed)["event"]
    clock[0] = _instant(policy["start_at"]) + timedelta(seconds=1)
    with pytest.raises(ValueError, match="deadline"):
        promotion.register_promotion(
            live, initialized["paired_path"], fixed_policy_id=fixed_event["record_id"]
        )
    assert live.ledger._read(promotion._EVENTS) == []


def _synthetic_inputs(content):
    policy = mapping.FixedHorizonPairedPolicy.model_validate(content["fixed_policy"])
    as_of = _instant(policy.start_at) + timedelta(days=200)
    assert as_of.astimezone(promotion._ZONE).date() > policy.end_date
    carrier = promotion.ProvisionalComparisonPolicy.model_validate(content["carrier_policy"])
    carrier = carrier.model_copy(update={"start_at": policy.start_at})
    dates = live_evaluation.expected_observation_dates(carrier, as_of=as_of)
    points = {
        "protocol_id": content["carrier_protocol_id"],
        "expected_dates": len(dates),
        "comparable_dates": len(dates),
        "unknown_dates": 0,
        "points": [{"valuation_date": day, "status": "comparable"} for day in dates],
        "max_drawdown": {"baseline": "0.07", "candidate": "0.05"},
    }
    opportunities = [
        {"fund_code": code, "target_nav_date": day, "status": "verified"}
        for code, day in sorted(promotion._opportunity_grid(policy))
    ]
    amount = content["thresholds"]["min_completed"]
    cases = {
        arm: [
            {
                "case_id": f"{arm}-{index}",
                "status": "completed",
                "net_profit": "1" if arm == "baseline" else "2",
                "buy_amount": "100",
            }
            for index in range(amount)
        ]
        for arm in ("baseline", "candidate")
    }
    terminal = {
        "status": "observed",
        "protocol_id": content["carrier_protocol_id"],
        "candidate_minus_baseline_net_return": "0.01",
        "arms": {
            "baseline": {
                "initial_cash": str(amount * 100),
                "net_profit": str(amount),
                "net_return": "0.01",
                "completed_buy_batches": amount,
            },
            "candidate": {
                "initial_cash": str(amount * 100),
                "net_profit": str(amount * 2),
                "net_return": "0.02",
                "completed_buy_batches": amount,
            },
        },
    }
    return dict(
        points=points, terminal=terminal, cases_by_arm=cases, opportunities=opportunities, now=as_of
    )


def test_local_metrics_are_caller_declared_and_independent_days_are_counted(fixed):
    content = _registered(fixed)["event"]["identity"]["promotion"]
    inputs = _synthetic_inputs(content)
    result = promotion.assess_local_snapshot(content, **inputs)
    assert result["status"] == "eligible", result
    assert result["input_authentication"] == "caller_supplied"
    assert result["formal_model_authorization"] is False
    assert result["execution_authorized"] is False
    assert (
        result["metrics"]["valid_opportunities"] >= result["metrics"]["distinct_opportunity_dates"]
    )
    assert result["corporate_action_coverage"] == "unknown"


def test_missing_opportunities_and_few_distinct_days_cannot_pass(fixed):
    content = _registered(fixed)["event"]["identity"]["promotion"]
    inputs = _synthetic_inputs(content)
    short = deepcopy(inputs)
    short["opportunities"].pop()
    result = promotion.assess_local_snapshot(content, **short)
    assert result["status"] == "waiting"
    assert "opportunity window incomplete" in result["reasons"][0]
    few = deepcopy(inputs)
    days = sorted({x["target_nav_date"] for x in few["opportunities"]})
    for x in few["opportunities"]:
        if x["target_nav_date"] != days[0]:
            x["status"] = "missing"
    permissive = deepcopy(content)
    permissive["thresholds"]["max_unknown_fraction"] = "1"
    permissive["thresholds"]["min_opportunities"] = 1
    permissive["thresholds"]["min_opportunity_dates"] = 2
    assert promotion.assess_local_snapshot(permissive, **few)["reasons"] == [
        "opportunity_sample_threshold_unmet"
    ]


def test_thresholds_and_incomplete_evidence(fixed):
    content = _registered(fixed)["event"]["identity"]["promotion"]
    inputs = _synthetic_inputs(content)
    bad_loss = deepcopy(inputs)
    bad_loss["cases_by_arm"]["candidate"][0]["net_profit"] = "-50"
    bad_loss["cases_by_arm"]["candidate"][1]["net_profit"] = "54"
    assert promotion.assess_local_snapshot(content, **bad_loss)["status"] == "threshold_unmet"
    bad_coverage = deepcopy(inputs)
    bad_coverage["points"]["points"].pop()
    bad_coverage["points"]["expected_dates"] -= 1
    bad_coverage["points"]["comparable_dates"] -= 1
    assert promotion.assess_local_snapshot(content, **bad_coverage)["status"] == "waiting"
    pending = deepcopy(inputs)
    pending["terminal"]["status"] = "pending"
    assert promotion.assess_local_snapshot(content, **pending)["reasons"] == [
        "terminal_liquidation_unavailable"
    ]
    duplicate = deepcopy(inputs)
    duplicate["cases_by_arm"]["candidate"][1]["case_id"] = duplicate["cases_by_arm"]["candidate"][
        0
    ]["case_id"]
    assert promotion.assess_local_snapshot(content, **duplicate)["status"] == "waiting"


def test_real_fixed_executor_adapter_status_is_waiting(fixed, monkeypatch):
    live, clock, initialized, _ = fixed
    result = _registered(fixed)
    clock[0] = _instant(
        result["event"]["identity"]["promotion"]["fixed_policy"]["start_at"]
    ) + timedelta(days=200)
    monkeypatch.setattr(
        promotion.live_evaluation,
        "evaluate_saved_paired",
        lambda *_: {"protocol_id": initialized["protocol"]["protocol_id"]},
    )
    monkeypatch.setattr(
        promotion.terminal_evaluation, "evaluate_paired_terminal", lambda *_: {"status": "pending"}
    )
    answer = promotion.evaluate_promotion(
        live, initialized["paired_path"], result["event"]["record_id"]
    )
    assert answer["status"] == "waiting", answer
    assert answer["reason"] == "fixed_executor_case_adapter_unavailable"
    assert answer["execution_authorized"] is False


def test_missing_fixed_policy_reports_waiting_without_registration(fixed):
    live, _, initialized, _ = fixed
    result = promotion.register_promotion(
        live, initialized["paired_path"], fixed_policy_id="missing"
    )
    assert result["status"] == "waiting"
    assert result["reason"] == "fixed_policy_dependency_unavailable"
    assert not live.ledger._read(promotion._EVENTS)


def test_final_sync_and_uncertainty_marker_failure_remains_unknown(fixed, monkeypatch):
    live, _, initialized, _ = fixed
    fixed_event = register(fixed)["event"]
    original_sync = promotion.evidence.control._sync
    original_append = live.ledger._append

    def fail_sync(ledger, name, check):
        if name == promotion._FINALS:
            raise OSError("final sync failed")
        return original_sync(ledger, name, check)

    def fail_marker(name, value):
        if name == promotion._FINALS + "_uncertainties":
            raise OSError("marker failed")
        return original_append(name, value)

    monkeypatch.setattr(promotion.evidence.control, "_sync", fail_sync)
    monkeypatch.setattr(live.ledger, "_append", fail_marker)
    with pytest.raises(OSError, match="marker failed"):
        promotion.register_promotion(
            live, initialized["paired_path"], fixed_policy_id=fixed_event["record_id"]
        )
    monkeypatch.setattr(promotion.evidence.control, "_sync", original_sync)
    monkeypatch.setattr(live.ledger, "_append", original_append)
    result = promotion.register_promotion(
        live, initialized["paired_path"], fixed_policy_id=fixed_event["record_id"]
    )
    assert result["status"] == "unknown"
    assert result["created"] is False


def test_changed_executor_source_identity_blocks_read(fixed, monkeypatch):
    live, _, initialized, _ = fixed
    result = _registered(fixed)
    monkeypatch.setattr(
        promotion.guard,
        "executor_identity",
        lambda: {"schema": "fixed_horizon_paired_executor_v1", "changed": True},
    )
    with pytest.raises(ValueError, match="guard unavailable"):
        promotion.read_promotion(live, initialized["paired_path"], result["event"]["record_id"])


def test_terminal_profit_must_equal_completed_cases(fixed):
    content = _registered(fixed)["event"]["identity"]["promotion"]
    inputs = _synthetic_inputs(content)
    inputs["cases_by_arm"]["candidate"][0]["net_profit"] = "500"
    answer = promotion.assess_local_snapshot(content, **inputs)
    assert answer["status"] == "waiting"
    assert "terminal case profit mismatch" in answer["reasons"][0]


def test_changed_assessment_source_blocks_existing_promotion(fixed, monkeypatch):
    live, _, initialized, _ = fixed
    result = _registered(fixed)
    altered = deepcopy(promotion._LOADED_ASSESSMENT_SOURCE)
    altered["terminal_source_sha256"] = "0" * 64
    monkeypatch.setattr(promotion, "_assessment_source", lambda: altered)
    with pytest.raises(ValueError, match="implementation changed"):
        promotion.read_promotion(live, initialized["paired_path"], result["event"]["record_id"])


def test_missing_valuation_within_coverage_limit_cannot_pass_drawdown(fixed):
    content = _registered(fixed)["event"]["identity"]["promotion"]
    inputs = _synthetic_inputs(content)
    points = inputs["points"]
    points["points"][0]["status"] = "unknown"
    points["comparable_dates"] -= 1
    points["unknown_dates"] += 1
    assert 1 / points["expected_dates"] <= float(content["thresholds"]["max_unknown_fraction"])
    assert points["max_drawdown"] is not None
    result = promotion.assess_local_snapshot(content, **inputs)
    assert result["status"] == "waiting"
    assert result["reasons"] == ["complete_drawdown_unavailable"]


def test_equal_net_return_does_not_satisfy_default_excess_gate(fixed):
    content = _registered(fixed)["event"]["identity"]["promotion"]
    inputs = _synthetic_inputs(content)
    assert content["excess_return_rule"] == "strictly_positive_and_meets_frozen_minimum"
    assert float(content["thresholds"]["min_excess_return"]) == 0
    for case in inputs["cases_by_arm"]["candidate"]:
        case["net_profit"] = "1"
    baseline = inputs["terminal"]["arms"]["baseline"]
    inputs["terminal"]["arms"]["candidate"].update(
        net_profit=baseline["net_profit"], net_return=baseline["net_return"]
    )
    inputs["terminal"]["candidate_minus_baseline_net_return"] = "0"
    result = promotion.assess_local_snapshot(content, **inputs)
    assert result["status"] == "threshold_unmet"
    assert result["metrics"]["excess_net_return"] == "0"
