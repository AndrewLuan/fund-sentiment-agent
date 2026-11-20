"""主策略配对证据适配器的禁网、只读与门槛回归。"""

import socket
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

from fund_research import main_strategy_promotion_adapter as adapter
from fund_research.generic_paired_carrier_policy import (
    GenericPairedCarrierPolicy,
    GenericPairedCarrierPolicyV3,
)
from fund_research.paper import _instant


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic adapter attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


@pytest.fixture
def configured(fixed, monkeypatch):
    live, clock, initialized, _ = fixed
    promotion = _registered(fixed)["event"]["identity"]["promotion"]
    inputs = _synthetic_inputs(promotion)
    old = promotion["carrier_policy"]
    promotion["carrier_policy"] = GenericPairedCarrierPolicy.model_validate(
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
    promotion["evaluation"] = {"model_completion_sha256": "d" * 64}
    promotion["end_date"] = promotion["fixed_policy"]["end_date"]
    fixed_policy = promotion["fixed_policy"]
    initial_cash = inputs["terminal"]["arms"]["baseline"]["initial_cash"]
    sleeve = Decimal(initial_cash) / len(fixed_policy["funds"])
    for fund in fixed_policy["funds"].values():
        fund["initial_budget"] = str(sleeve)
    promotion["carrier_policy"] = GenericPairedCarrierPolicyV3.model_validate(
        {
            **promotion["carrier_policy"],
            "schema_version": "generic_paired_carrier_v3",
            "funds": fixed_policy["funds"],
            "initial_cash": initial_cash,
            "cash_reserve": "0",
            "equal_sleeve_cap": str(sleeve),
        }
    ).model_dump(mode="json")
    clock[0] = inputs["now"] + timedelta(seconds=1)
    main_start = (clock[0] + timedelta(days=2)).isoformat()
    promotion_id = "e" * 64
    main = {
        "start_at": main_start,
        "sizing_rule": adapter.sizing.RULE,
        "evaluation_binding_id": "2" * 64,
        "promotion_id": promotion_id,
        "carrier_protocol_id": promotion["carrier_protocol_id"],
        "fixed_policy_id": promotion["fixed_policy_id"],
        "baseline_mapping": "nav_threshold_v1",
        "candidate": {
            "nav_method_id": fixed_policy["nav_method_id"],
            "model_id": fixed_policy["model_id"],
            "model_sha256": fixed_policy["model_sha256"],
            "model_completion_sha256": "d" * 64,
            "holding_sessions": fixed_policy["holding_sessions"],
            "minimum_probability": fixed_policy["min_fixed_horizon_probability"],
            "unavailable_signal": fixed_policy["unavailable_buy_fallback"],
            "probability_target": fixed_policy["probability_target"],
            "mapping": "fixed_horizon_probability_buy_gate_v1",
            "other_actions": "nav_thresholds_unchanged",
        },
        "evaluation": {
            "min_completed_per_arm": 1,
            "min_completed_dates_per_arm": 1,
            "min_opportunities": 1,
            "min_opportunity_dates": 1,
            "min_excess_net_return": "0",
            "max_drawdown": "0.2",
            "max_single_loss": "0.1",
            "max_unknown_fraction": "0",
        },
    }
    account = {
        "initial_cash": initial_cash,
        "policy": {
            "allocation": "initial_cash_equal_sleeves",
            "funds": list(fixed_policy["funds"]),
            "rules": {code: value["rules"] for code, value in fixed_policy["funds"].items()},
            "buy_threshold": fixed_policy["buy_threshold"],
            "sell_threshold": fixed_policy["sell_threshold"],
        },
    }
    frozen_at = (_instant(fixed_policy["start_at"]) - timedelta(minutes=1)).isoformat()
    plan_proof = {
        "status": "waiting",
        "event": {"record_id": "1" * 64, "identity": {"plan": main, "account": account}},
        "final_sync_observation": {"observed_at": frozen_at},
    }
    proof = {"status": "registered", "promotion": promotion}
    binding = {
        "status": "registered",
        "binding": {
            "promotion_id": promotion_id,
            "promotion_final_sync_observed_at": frozen_at,
            "implementation": {"fixture": "v2"},
        },
        "final_sync_observation": {"observed_at": frozen_at},
    }
    actions = [
        {
            "fund_code": row["fund_code"],
            "target_date": row["target_nav_date"],
            "action_id": f"action-{index}",
            "status": "applied",
            "observation_status": "observed",
        }
        for index, row in enumerate(inputs["opportunities"])
    ]
    activity = {"actions": actions, "skips": [], "result_verification": "verified"}
    grid = adapter.opportunities.project_opportunities(
        fixed_policy, actions=actions, skips=[], result_verification="verified"
    )
    accounts, arms = {}, {}
    for arm, rows in inputs["cases_by_arm"].items():
        orders, batches = [], []
        for index, row in enumerate(rows):
            action = actions[index]
            orders.append(
                {
                    "order_id": row["case_id"],
                    "side": "buy",
                    "fund_code": action["fund_code"],
                    "execution_date": action["target_date"],
                    "amount": row["buy_amount"],
                }
            )
            batches.append(
                {
                    "buy_order_id": row["case_id"],
                    "fund_code": action["fund_code"],
                    "status": "completed",
                    "ledger_profit_exact": row["net_profit"],
                    "buy_proof": {
                        "kind": "fixed_daily",
                        "order_id": row["case_id"],
                        "action_id": action["action_id"],
                    },
                }
            )
        accounts[arm] = {"policy": {"arm": arm}, "orders": orders, "initial_cash": initial_cash}
        arms[arm] = {"batches": batches}
        terminal_arm = inputs["terminal"]["arms"][arm]
        terminal_arm.update(
            ledger_batch_profit=terminal_arm["net_profit"],
            cash_rounding_adjustment="0",
            cash_context_assumption="decimal28_half_even",
            historical_decimal_context_authentication="unknown",
        )
    audit = {
        "policy_id": main["fixed_policy_id"],
        "protocol_id": main["carrier_protocol_id"],
        "arms": arms,
    }
    listing = {
        "registry_status": "verified",
        "carriers": [
            {
                "carrier_protocol_id": main["carrier_protocol_id"],
                "policy_id": main["fixed_policy_id"],
                "state": "active",
                "binding_status": "ready",
                "executor_identity_status": "matching",
                "activity": activity,
            }
        ],
    }
    snapshot = {"identity": {}, "identity_sha256": "fixture", "accounts": accounts}
    evaluator_result = {
        "status": "eligible",
        "input_authentication": "local_controlled_records",
        "opportunity_coverage": grid,
        "terminal": inputs["terminal"],
    }
    monkeypatch.setattr(adapter.plans, "_records", lambda *_: ({}, {}, {}))
    monkeypatch.setattr(
        adapter.plans_v2, "_records", lambda *_: ({"fixture": plan_proof["event"]}, {}, {})
    )
    monkeypatch.setattr(
        adapter.plans_v2, "read_main_strategy_plan", lambda *_: deepcopy(plan_proof)
    )
    monkeypatch.setattr(adapter.policies, "read_promotion", lambda *_: deepcopy(proof))
    monkeypatch.setattr(adapter.bindings, "read_binding", lambda *_: deepcopy(binding))
    monkeypatch.setattr(
        adapter.runtime, "evaluate_promotion", lambda *_a, **_k: deepcopy(evaluator_result)
    )
    monkeypatch.setattr(adapter.paired, "inspect", lambda *_a, **_k: deepcopy(snapshot))
    monkeypatch.setattr(adapter.discovery, "discover_fixed_paired", lambda *_: deepcopy(listing))
    monkeypatch.setattr(adapter.cases, "audit_fixed_paired_cases", lambda *_: deepcopy(audit))
    monkeypatch.setattr(
        adapter.valuations, "evaluate_saved_paired", lambda *_a, **_k: deepcopy(inputs["points"])
    )
    monkeypatch.setattr(
        adapter.terminal, "evaluate_paired_terminal", lambda *_: deepcopy(inputs["terminal"])
    )
    return {
        "live": live,
        "clock": clock,
        "path": initialized["paired_path"],
        "main": main,
        "account": account,
        "promotion": promotion,
        "binding": binding,
        "proof": plan_proof,
        "grid": grid,
        "listing": listing,
        "audit": audit,
        "inputs": inputs,
        "evaluator": evaluator_result,
        "snapshot": snapshot,
    }


def evaluate(case):
    return adapter.evaluate_main_strategy(
        case["live"], case["path"], plan_id="1" * 64, binding_id="2" * 64
    )


def test_revalidated_inputs_and_strict_thresholds_are_read_only(configured):
    live = configured["live"]
    before = live.paper.report("sentiment", [])
    result = evaluate(configured)
    assert result["status"] == "eligible", result
    assert result["execution_authorized"] is False
    assert result["input_authentication"] == "local_controlled_records"
    assert len(result["input_snapshot_sha256"]) == 64
    assert result["calculation_input_authentication"] == "caller_supplied"
    assert result["opportunity_projection_input_authentication"] == "caller_supplied"
    assert result["source_authentication"] == "unknown"
    assert live.paper.report("sentiment", []) == before
    configured["main"]["evaluation"]["min_excess_net_return"] = "0.5"
    assert evaluate(configured)["status"] == "threshold_unmet"


@pytest.mark.parametrize(
    "key,value",
    [
        ("nav_method_id", "changed"),
        ("model_id", "changed"),
        ("model_sha256", "changed"),
        ("model_completion_sha256", "changed"),
        ("holding_sessions", 99),
        ("minimum_probability", 0.99),
        ("unavailable_signal", "hold"),
    ],
)
def test_candidate_identity_changes_remain_waiting(configured, key, value):
    configured["main"]["candidate"][key] = value
    assert evaluate(configured)["status"] == "waiting"


def test_baseline_identity_and_risk_are_checked(configured):
    configured["account"]["policy"]["buy_threshold"] = 0.99
    assert evaluate(configured)["status"] == "waiting"
    configured["account"]["policy"]["buy_threshold"] = configured["promotion"]["fixed_policy"][
        "buy_threshold"
    ]
    configured["inputs"]["points"]["max_drawdown"]["baseline"] = "0.19"
    configured["main"]["evaluation"]["max_drawdown"] = "0.1"
    assert evaluate(configured)["status"] == "threshold_unmet"


def test_untrusted_or_missing_evidence_stays_waiting(configured):
    configured["evaluator"]["input_authentication"] = "caller_supplied"
    assert evaluate(configured)["status"] == "waiting"
    configured["evaluator"]["input_authentication"] = "local_controlled_records"
    configured["listing"]["carriers"][0]["activity"]["result_verification"] = "unknown"
    assert evaluate(configured)["status"] == "waiting"


def test_late_plan_or_model_binding_stays_waiting(configured):
    start = configured["promotion"]["fixed_policy"]["start_at"]
    configured["proof"]["final_sync_observation"]["observed_at"] = start
    assert evaluate(configured)["status"] == "waiting"


def test_decimal_loss_boundary_preserves_full_product_precision():
    cases = [
        {
            "net_profit": "-0.010000000000000000000000000000000000000000000000000000000001",
            "buy_amount": "0.1",
        }
    ]
    exceeded, _ = adapter._baseline_loss(cases, Decimal("0.1"))
    assert exceeded
    cases[0]["net_profit"] = "-0.01"
    assert not adapter._baseline_loss(cases, Decimal("0.1"))[0]


def test_equal_sleeve_funding_and_cent_rounding():
    funds = {
        code: {"initial_budget": amount}
        for code, amount in zip(("000001", "000002", "000003"), ("90000", "5000", "5000"))
    }
    with pytest.raises(ValueError, match="equal sleeves"):
        adapter._equal_sleeve_budget("100000", funds)
    for fund in funds.values():
        fund["initial_budget"] = "33333.33"
    assert adapter._equal_sleeve_budget("99999.99", funds) == Decimal("99999.99")
    funds["000001"]["initial_budget"] = "33333.34"
    with pytest.raises(ValueError, match="equal sleeves"):
        adapter._equal_sleeve_budget("100000", funds)
    funds["000001"]["initial_budget"] = "33333.33"
    assert adapter._equal_sleeve_budget("100000", funds, "0.01") == Decimal("100000")
    with pytest.raises(ValueError, match="initial cash"):
        adapter._equal_sleeve_budget("100000", funds, "0.02")
    for code, value in zip(sorted(funds), ("33333.34", "33333.34", "33333.33")):
        funds[code]["initial_budget"] = value
    assert adapter._equal_sleeve_budget("100000.01", funds) == Decimal("100000.01")


def test_paired_initial_cash_must_equal_main_cash(configured):
    configured["snapshot"]["accounts"]["candidate"]["initial_cash"] = "1"
    result = evaluate(configured)
    assert result["status"] == "waiting"
    assert "initial cash differs" in result["detail"]


def test_main_fund_iteration_order_must_match_paired_execution(configured):
    live = configured["live"]
    live.funds = dict(reversed(list(live.funds.items())))
    result = evaluate(configured)
    assert result["status"] == "waiting"
    assert "iteration order differs" in result["detail"]


def test_changed_rules_and_unsettled_terminal_remain_waiting(configured):
    code = next(iter(configured["account"]["policy"]["rules"]))
    configured["account"]["policy"]["rules"][code] = {"changed": True}
    assert evaluate(configured)["status"] == "waiting"
    configured["account"]["policy"]["rules"][code] = deepcopy(
        configured["promotion"]["fixed_policy"]["funds"][code]["rules"]
    )
    configured["inputs"]["terminal"]["status"] = "pending"
    assert evaluate(configured)["status"] == "waiting"


def test_missing_opportunity_cannot_be_promoted(configured):
    configured["listing"]["carriers"][0]["activity"]["actions"].pop()
    assert evaluate(configured)["status"] == "waiting"


def test_evidence_change_between_observations_remains_waiting(configured, monkeypatch):
    original = adapter.cases.audit_fixed_paired_cases
    count = 0

    def changed(*args):
        nonlocal count
        count += 1
        result = original(*args)
        if count == 2:
            result["arms"]["candidate"]["batches"][0]["ledger_profit_exact"] = "99"
        return result

    monkeypatch.setattr(adapter.cases, "audit_fixed_paired_cases", changed)
    result = evaluate(configured)
    assert result["status"] == "waiting"
    assert "case evidence changed" in result["detail"]


def test_input_digest_ignores_valuation_query_time_only(configured):
    configured["inputs"]["points"]["observed_at"] = "2026-01-01T00:00:00+00:00"
    first = evaluate(configured)
    assert first["status"] == "eligible", first
    configured["inputs"]["points"]["observed_at"] = "2026-01-01T00:00:01+00:00"
    second = evaluate(configured)
    assert second["status"] == "eligible", second
    assert second["input_snapshot_sha256"] == first["input_snapshot_sha256"]


def test_started_strategy_only_allows_private_reverification(configured):
    first = evaluate(configured)
    assert first["status"] == "eligible"
    configured["clock"][0] = _instant(configured["main"]["start_at"]) + timedelta(seconds=1)
    assert evaluate(configured)["reason"] == "strategy_window_started"
    result = adapter._verify_existing_evaluation(
        configured["live"], configured["path"], plan_id="1" * 64, binding_id="2" * 64
    )
    assert result["status"] == "eligible"
    assert result["input_snapshot_sha256"] == first["input_snapshot_sha256"]
    assert result["execution_authorized"] is False
