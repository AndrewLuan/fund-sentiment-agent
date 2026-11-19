"""验证固定期限策略按完整机会网格进行本地投影。"""

from copy import deepcopy
from datetime import timedelta
from decimal import Decimal

import pytest
from test_fixed_horizon_paired_evidence import fixed as fixed
from test_fixed_horizon_promotion import _registered, _synthetic_inputs
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_liquidation_terms import controlled as controlled
from test_provisional_paired_control import ticking_prepared as ticking_prepared

from fund_research import fixed_horizon_paired_policy as mapping
from fund_research import fixed_horizon_promotion as promotion
from fund_research import fixed_horizon_promotion_opportunities as opportunities
from fund_research import fixed_horizon_promotion_v2_evaluation as runtime
from fund_research.generic_paired_carrier_policy import GenericPairedCarrierPolicy


def test_opportunity_grid_keeps_skips_missing_late_and_unknown(fixed):
    _, _, _, policy = fixed
    expected = sorted(
        promotion._opportunity_grid(mapping.FixedHorizonPairedPolicy.model_validate(policy))
    )
    assert len(expected) >= 5

    def row(key, **values):
        return {"fund_code": key[0], "target_date": key[1], **values}

    actions = [
        row(expected[0], action_id="one", status="applied", observation_status="observed"),
        row(expected[1], action_id="two", status="expired", observation_status="observed"),
        row(expected[2], action_id="three", status="unknown", observation_status="unknown"),
    ]
    skips = [row(expected[3], skip_id="skip", observation_status="observed", reason="missing")]
    result = opportunities.project_opportunities(
        policy, actions=actions, skips=skips, result_verification="verified"
    )
    states = {(r["fund_code"], r["target_nav_date"]): r["status"] for r in result["opportunities"]}
    assert len(states) == len(expected) == result["expected_opportunities"]
    assert [states[key] for key in expected[:5]] == [
        "verified",
        "late",
        "unknown",
        "skipped",
        "missing",
    ]
    assert result["input_authentication"] == "caller_supplied"
    assert result["execution_authorized"] is False
    unknown = opportunities.project_opportunities(
        policy, actions=actions, skips=skips, result_verification="unknown"
    )
    assert unknown["opportunities"][0]["status"] == "unknown"
    with pytest.raises(ValueError, match="duplicated"):
        opportunities.project_opportunities(
            policy, actions=actions, skips=[*skips, skips[0]], result_verification="verified"
        )


def test_generic_local_assessment_checks_dates_and_exact_cash_adjustment(fixed):
    content = _registered(fixed)["event"]["identity"]["promotion"]
    inputs = _synthetic_inputs(content)
    old = content["carrier_policy"]
    content["carrier_policy"] = GenericPairedCarrierPolicy.model_validate(
        {
            **{
                key: old[key]
                for key in (
                    "nav_method_id",
                    "frozen_at",
                    "start_at",
                    "end_date",
                    "funds",
                    "buy_threshold",
                    "sell_threshold",
                    "evaluation",
                )
            },
            "fixed_template_sha256": "a" * 64,
        }
    ).model_dump(mode="json")
    keys = inputs["opportunities"]
    for arm, cases in inputs["cases_by_arm"].items():
        for index, case in enumerate(cases):
            case.update(
                fund_code=keys[index]["fund_code"], target_nav_date=keys[index]["target_nav_date"]
            )
        terminal = inputs["terminal"]["arms"][arm]
        terminal.update(
            ledger_batch_profit=terminal["net_profit"],
            cash_rounding_adjustment="0",
            cash_context_assumption="decimal28_half_even",
            historical_decimal_context_authentication="unknown",
        )
    candidate = inputs["terminal"]["arms"]["candidate"]
    candidate["cash_rounding_adjustment"] = "0.00000000000000000000004"
    candidate["net_profit"] = str(
        Decimal(candidate["ledger_batch_profit"]) + Decimal("0.00000000000000000000004")
    )
    candidate["net_return"] = str(
        Decimal(candidate["net_profit"]) / Decimal(candidate["initial_cash"])
    )
    inputs["terminal"]["candidate_minus_baseline_net_return"] = str(
        Decimal(candidate["net_return"])
        - Decimal(inputs["terminal"]["arms"]["baseline"]["net_return"])
    )
    result = promotion.assess_local_snapshot(content, **inputs)
    assert result["status"] == "eligible", result
    assert result["input_authentication"] == "caller_supplied"
    damaged = deepcopy(inputs)
    damaged["terminal"]["arms"]["candidate"]["cash_rounding_adjustment"] = "1"
    assert promotion.assess_local_snapshot(content, **damaged)["status"] == "waiting"
    duplicate = deepcopy(inputs)
    duplicate["cases_by_arm"]["candidate"][1].update(
        fund_code=duplicate["cases_by_arm"]["candidate"][0]["fund_code"],
        target_nav_date=duplicate["cases_by_arm"]["candidate"][0]["target_nav_date"],
    )
    assert promotion.assess_local_snapshot(content, **duplicate)["status"] == "waiting"
    demanding = deepcopy(content)
    demanding["thresholds"]["min_dates"] = 100
    assert promotion.assess_local_snapshot(demanding, **inputs)["reasons"] == [
        "completed_case_date_threshold_unmet"
    ]
    missing = deepcopy(inputs)
    missing["opportunities"][0]["status"] = "skipped"
    content["thresholds"]["max_unknown_fraction"] = "1"
    assert promotion.assess_local_snapshot(content, **missing)["status"] == "waiting"


def test_v2_runtime_requires_precommitted_evaluator_and_checked_case_links(fixed, monkeypatch):
    from fund_research import fixed_horizon_promotion_evaluator_binding as bindings

    live, clock, initialized, _ = fixed
    content = _registered(fixed)["event"]["identity"]["promotion"]
    inputs = _synthetic_inputs(content)
    old = content["carrier_policy"]
    content["carrier_policy"] = GenericPairedCarrierPolicy.model_validate(
        {
            **{
                key: old[key]
                for key in (
                    "nav_method_id",
                    "frozen_at",
                    "start_at",
                    "end_date",
                    "funds",
                    "buy_threshold",
                    "sell_threshold",
                    "evaluation",
                )
            },
            "fixed_template_sha256": "a" * 64,
        }
    ).model_dump(mode="json")
    content["end_date"] = content["fixed_policy"]["end_date"]
    clock[0] = inputs["now"] + timedelta(seconds=1)
    policy_id, carrier_id = content["fixed_policy_id"], content["carrier_protocol_id"]
    promotion_id, binding_id = "p" * 64, "b" * 64
    policy_proof = {"status": "registered", "event": {"identity": {"promotion": content}}}
    evaluator_proof = {
        "status": "registered",
        "binding": {"promotion_id": promotion_id, "implementation": {"fixture": "evaluator"}},
    }
    monkeypatch.setattr(runtime.policies, "read_promotion", lambda *_: policy_proof)
    monkeypatch.setattr(bindings, "read_binding", lambda *_: {"status": "unknown"})
    assert (
        runtime.evaluate_promotion(
            live, initialized["paired_path"], promotion_id=promotion_id, binding_id=binding_id
        )["reason"]
        == "precommitted_evaluation_unavailable"
    )
    monkeypatch.setattr(bindings, "read_binding", lambda *_: evaluator_proof)
    activity = {
        "result_verification": "verified",
        "skips": [],
        "actions": [
            {
                "fund_code": row["fund_code"],
                "target_date": row["target_nav_date"],
                "action_id": f"action-{index}",
                "status": "applied",
                "observation_status": "observed",
            }
            for index, row in enumerate(inputs["opportunities"])
        ],
    }
    listing = {
        "registry_status": "verified",
        "carriers": [
            {
                "carrier_protocol_id": carrier_id,
                "policy_id": policy_id,
                "state": "active",
                "binding_status": "ready",
                "executor_identity_status": "matching",
                "activity": activity,
            }
        ],
    }
    accounts, arms = {}, {}
    for arm, items in inputs["cases_by_arm"].items():
        orders, batches = [], []
        for index, item in enumerate(items):
            row = activity["actions"][index]
            orders.append(
                {
                    "order_id": item["case_id"],
                    "side": "buy",
                    "fund_code": row["fund_code"],
                    "execution_date": row["target_date"],
                    "amount": item["buy_amount"],
                }
            )
            batches.append(
                {
                    "buy_order_id": item["case_id"],
                    "fund_code": row["fund_code"],
                    "status": "completed",
                    "ledger_profit_exact": item["net_profit"],
                    "buy_proof": {
                        "kind": "fixed_daily",
                        "order_id": item["case_id"],
                        "action_id": row["action_id"],
                    },
                }
            )
        accounts[arm] = {"policy": {"arm": arm}, "orders": orders}
        arms[arm] = {"batches": batches}
        t = inputs["terminal"]["arms"][arm]
        t.update(
            ledger_batch_profit=t["net_profit"],
            cash_rounding_adjustment="0",
            cash_context_assumption="decimal28_half_even",
            historical_decimal_context_authentication="unknown",
        )
    audit = {"policy_id": policy_id, "protocol_id": carrier_id, "arms": arms}
    snapshot = {"identity": {}, "identity_sha256": "fixture", "accounts": accounts}
    monkeypatch.setattr(runtime.paired, "inspect", lambda *_a, **_k: deepcopy(snapshot))
    monkeypatch.setattr(runtime.discovery, "discover_fixed_paired", lambda *_: deepcopy(listing))
    monkeypatch.setattr(runtime.cases, "audit_fixed_paired_cases", lambda *_: deepcopy(audit))
    monkeypatch.setattr(
        runtime.valuations, "evaluate_saved_paired", lambda *_a, **_k: inputs["points"]
    )
    monkeypatch.setattr(runtime.terminal, "evaluate_paired_terminal", lambda *_: inputs["terminal"])
    result = runtime.evaluate_promotion(
        live, initialized["paired_path"], promotion_id=promotion_id, binding_id=binding_id
    )
    assert result["status"] == "eligible", result
    assert result["lot_terms_completion_durability_authentication"] == "unknown"
    assert result["lot_terms_prior_failure_resolution"] == "unknown"
    assert result["input_authentication"] == "local_controlled_records"
    assert result["execution_authorized"] is False
    assert result["transitive_dependency_authentication"] == "unknown"
    assert result["runtime_source_equivalence"] == "unknown"
    audit["arms"]["candidate"]["batches"][0]["buy_proof"]["action_id"] = "changed"
    changed = runtime.evaluate_promotion(
        live, initialized["paired_path"], promotion_id=promotion_id, binding_id=binding_id
    )
    assert changed["status"] == "unknown" and "opportunity unavailable" in changed["detail"]
