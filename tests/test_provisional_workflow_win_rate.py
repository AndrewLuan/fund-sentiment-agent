"""以合成 workflow 审计批次核验暂定胜率、排除项和输入完整性。"""

from copy import deepcopy

import pytest
from test_workflow_proof_audit import frozen_trades as frozen_trades

from fund_research.provisional_workflow_win_rate import decide_provisional_win_rate
from fund_research.workflow_proof_audit import audit_proven_workflow


def batch(index, profit="1"):
    bound = dict(
        prediction_id=f"buy-prediction-{index}",
        method_id="method",
        cycle_id=f"buy-cycle-{index}",
        proof_completed_at="2026-11-03T12:00:00+00:00",
        cycle_order_authentication="recorded_before",
    )
    sale = dict(
        order_id=f"sale-{index}",
        **{
            **bound,
            "prediction_id": f"sale-prediction-{index}",
            "cycle_id": f"sale-cycle-{index}",
        },
    )
    return dict(
        buy_order_id=f"buy-{index}",
        fund_code="000001",
        status="completed",
        reasons=[],
        ledger_profit_exact=profit,
        workflow_status="associated",
        workflow_reason=None,
        identity=dict(buy=bound, sales=[sale]),
    )


def audit(profits):
    batches = [batch(index, profit) for index, profit in enumerate(profits)]
    return dict(
        account_id="sentiment",
        observed_at="2026-11-03T12:00:00+00:00",
        cycle_authentication="local_frozen_evidence",
        association_authentication="local_frozen_evidence_current_account",
        account_view_scope="sqlite_snapshot_at_observed_at",
        application_authentication="current_content_only",
        order_persistence_timing="unknown",
        historical_initial_cash_authentication="unknown",
        source_authentication="unknown",
        inference_authentication="caller_declared",
        alert_authorized=False,
        ledger_scope="registered_simulated_ledger",
        corporate_action_coverage="unknown",
        price_source_authentication="unknown",
        payment_evidence="simulated_order_and_dividend_state",
        account_totals_consistency="not_verified",
        batches=batches,
        summary=dict(
            associated_completed=len(batches),
            profitable=sum(float(x) > 0 for x in profits),
            identity_unknown=0,
        ),
    )


@pytest.mark.parametrize(
    "profits,eligible",
    [
        (["1"] * 19, False),
        (["1"] * 10 + ["-1"] * 10, False),
        (["1"] * 11 + ["-1"] * 9, True),
        (["1"] * 10 + ["0"] + ["-1"] * 9, False),
        (["1"] * 11 + ["0"] * 9, True),
    ],
)
def test_count_threshold_and_zero_profit(profits, eligible):
    source = audit(profits)
    before = deepcopy(source)
    result = decide_provisional_win_rate(source)
    assert result["provisional_alert_eligible"] is eligible
    assert result["sample"]["completed_associated"] == len(profits)
    assert result["sample"]["profitable"] == profits.count("1")
    assert result["sample"]["zero_profit"] == profits.count("0")
    assert result["sample"]["negative_profit"] == profits.count("-1")
    assert result["alert_authorized"] is False
    assert result["audit_input_authentication"] == "caller_supplied"
    assert result["limits"]["corporate_action_coverage"] == "unknown"
    assert result["limits"]["independent_time_authentication"] == "unknown"
    assert result["limits"]["account_totals_consistency"] == "not_verified"
    assert source == before


@pytest.mark.parametrize(
    "profits,eligible",
    [
        (["1"] * 10 + ["0"] + ["-1"] * 9, False),
        (["1"] * 11 + ["-1"] * 9, True),
        (["1"] * 11 + ["0"] + ["-1"] * 8, True),
    ],
)
def test_v3_sources_keep_zero_profit_and_twenty_trade_threshold(profits, eligible):
    source = audit(profits)
    for index, case in enumerate(source["batches"]):
        if index % 2:
            case["identity"]["buy"]["decision_source"] = "fixed_horizon_signal"
            case["identity"]["sales"][0]["decision_source"] = "nav_baseline"
    source["application_authentication"] = "local_v3_and_legacy_sources"
    result = decide_provisional_win_rate(source)
    assert result["sample"]["completed_associated"] == 20
    assert result["sample"]["profitable"] == profits.count("1")
    assert result["sample"]["zero_profit"] == profits.count("0")
    assert result["provisional_alert_eligible"] is eligible


def test_mixed_v3_and_legacy_duplicate_batch_is_rejected():
    source = audit(["1"] * 20)
    duplicate = deepcopy(source["batches"][0])
    duplicate["identity"]["buy"]["decision_source"] = "fixed_horizon_signal"
    source["batches"].append(duplicate)
    source["application_authentication"] = "local_v3_and_legacy_sources"
    with pytest.raises(ValueError, match="duplicate buy order"):
        decide_provisional_win_rate(source)


def test_unrelated_unresolved_and_missing_association_are_individually_excluded():
    source = audit(["1"] * 11 + ["-1"] * 9)
    for index, status in enumerate(("holding", "pending_payment", "unresolved"), start=20):
        case = batch(index)
        case.update(
            status=status,
            reasons=["fixture problem"] if status == "unresolved" else [],
            ledger_profit_exact=None,
            workflow_status="not_completed",
            identity=None,
        )
        source["batches"].append(case)
    unknown = batch(23, "100")
    unknown.update(workflow_status="unknown", workflow_reason="missing proof", identity=None)
    source["batches"].append(unknown)
    source["summary"]["identity_unknown"] = 1
    result = decide_provisional_win_rate(source)
    assert result["provisional_alert_eligible"] is True
    assert result["sample"]["completed_associated"] == 20
    assert {x["category"] for x in result["excluded"]} == {
        "holding",
        "pending_payment",
        "unresolved",
        "completed_identity_unknown",
    }
    assert all(
        result["sample"][key] == 1
        for key in ("holding", "pending_payment", "unresolved", "completed_identity_unknown")
    )


def test_multiple_sales_still_count_one_buy_batch():
    source = audit(["1"])
    sale = deepcopy(source["batches"][0]["identity"]["sales"][0])
    sale["order_id"] = "second-sale"
    sale["prediction_id"] = "second-sale-prediction"
    sale["cycle_id"] = "second-sale-cycle"
    source["batches"][0]["identity"]["sales"].append(sale)
    assert decide_provisional_win_rate(source)["sample"]["completed_associated"] == 1
    source["batches"][0]["identity"]["sales"].append(sale)
    with pytest.raises(ValueError, match="duplicate sale"):
        decide_provisional_win_rate(source)


def test_cloned_buy_prediction_cannot_create_twenty_successes():
    source = audit(["1"])
    original = source["batches"][0]
    source["batches"] = [
        {**deepcopy(original), "buy_order_id": f"different-buy-{index}"} for index in range(20)
    ]
    source["summary"] = dict(associated_completed=20, profitable=20, identity_unknown=0)
    with pytest.raises(ValueError, match="duplicate buy prediction"):
        decide_provisional_win_rate(source)


def test_distinct_prediction_cannot_duplicate_buy_for_same_fund_cycle():
    source = audit(["1", "1"])
    source["batches"][1]["identity"]["buy"]["cycle_id"] = source["batches"][0]["identity"]["buy"][
        "cycle_id"
    ]
    with pytest.raises(ValueError, match="duplicate buy fund cycle"):
        decide_provisional_win_rate(source)


def test_same_cycle_allows_buy_orders_for_different_funds():
    source = audit(["1", "1"])
    source["batches"][1]["fund_code"] = "000002"
    source["batches"][1]["identity"]["buy"]["cycle_id"] = source["batches"][0]["identity"]["buy"][
        "cycle_id"
    ]
    assert decide_provisional_win_rate(source)["sample"]["completed_associated"] == 2


def test_shared_fifo_sale_allows_multiple_distinct_buy_batches():
    source = audit(["1", "0"])
    source["batches"][1]["identity"]["sales"][0] = deepcopy(
        source["batches"][0]["identity"]["sales"][0]
    )
    result = decide_provisional_win_rate(source)
    assert result["sample"]["completed_associated"] == 2
    assert result["sample"]["zero_profit"] == 1


def test_same_fund_cycle_cannot_contain_both_buy_and_sell():
    source = audit(["1"] * 20)
    identity = source["batches"][0]["identity"]
    identity["sales"][0]["cycle_id"] = identity["buy"]["cycle_id"]
    with pytest.raises(ValueError, match="fund cycle action identity conflict"):
        decide_provisional_win_rate(source)


@pytest.mark.parametrize("second_order_status", ["recorded_before", "unknown"])
def test_same_fund_cycle_cannot_contain_distinct_sell_orders(second_order_status):
    source = audit(["1"] * 20)
    sales = source["batches"][0]["identity"]["sales"]
    second = deepcopy(sales[0])
    second["order_id"] = "other-sale"
    second["prediction_id"] = "other-prediction"
    second["cycle_order_authentication"] = second_order_status
    sales.append(second)
    with pytest.raises(ValueError, match="fund cycle action identity conflict"):
        decide_provisional_win_rate(source)


@pytest.mark.parametrize(
    "field",
    [
        "fund",
        "prediction_id",
        "method_id",
        "cycle_id",
        "proof_completed_at",
        "cycle_order_authentication",
    ],
)
def test_shared_sale_conflicting_identity_fails_closed(field):
    source = audit(["1", "1"])
    source["batches"][1]["identity"]["sales"][0] = deepcopy(
        source["batches"][0]["identity"]["sales"][0]
    )
    if field == "fund":
        source["batches"][1]["fund_code"] = "000002"
    elif field == "proof_completed_at":
        source["batches"][1]["identity"]["sales"][0][field] = "2026-11-03T11:00:00+00:00"
    elif field == "cycle_order_authentication":
        source["batches"][1]["identity"]["sales"][0][field] = "unknown"
    else:
        source["batches"][1]["identity"]["sales"][0][field] = "different"
    with pytest.raises(ValueError):
        decide_provisional_win_rate(source)


@pytest.mark.parametrize("side", ["buy", "sale"])
def test_proof_after_audit_observation_is_invalid(side):
    source = audit(["1"])
    identity = source["batches"][0]["identity"]
    item = identity["buy"] if side == "buy" else identity["sales"][0]
    item["proof_completed_at"] = "2026-11-03T12:00:01+00:00"
    with pytest.raises(ValueError, match="proof after audit"):
        decide_provisional_win_rate(source)


def test_sale_order_id_cannot_overlap_any_buy_even_excluded():
    source = audit(["1", "1"])
    excluded = source["batches"][1]
    excluded.update(
        status="holding", ledger_profit_exact=None, workflow_status="not_completed", identity=None
    )
    source["summary"] = dict(associated_completed=1, profitable=1, identity_unknown=0)
    source["batches"][0]["identity"]["sales"][0]["order_id"] = excluded["buy_order_id"]
    with pytest.raises(ValueError, match="order identities overlap"):
        decide_provisional_win_rate(source)


def test_same_prediction_cannot_control_a_buy_and_a_sale():
    source = audit(["1"])
    identity = source["batches"][0]["identity"]
    identity["sales"][0]["prediction_id"] = identity["buy"]["prediction_id"]
    with pytest.raises(ValueError, match="prediction order identity conflict"):
        decide_provisional_win_rate(source)


def test_one_sell_prediction_cannot_create_two_distinct_sell_orders():
    source = audit(["1", "1"])
    source["batches"][1]["identity"]["sales"][0]["prediction_id"] = source["batches"][0][
        "identity"
    ]["sales"][0]["prediction_id"]
    with pytest.raises(ValueError, match="prediction order identity conflict"):
        decide_provisional_win_rate(source)


def test_unknown_cycle_order_excludes_only_affected_batch():
    source = audit(["1"] * 12 + ["-1"] * 9)
    source["batches"][0]["identity"]["sales"][0]["cycle_order_authentication"] = "unknown"
    result = decide_provisional_win_rate(source)
    assert result["sample"]["completed_associated"] == 20
    assert result["sample"]["completed_cycle_order_unknown"] == 1
    assert result["provisional_alert_eligible"] is True
    assert result["excluded"][0]["category"] == "completed_cycle_order_unknown"


@pytest.mark.parametrize("field", ["missing", "unexpected"])
def test_cycle_order_authentication_is_explicit_and_bounded(field):
    source = audit(["1"])
    identity = source["batches"][0]["identity"]["buy"]
    if field == "missing":
        del identity["cycle_order_authentication"]
    else:
        identity["cycle_order_authentication"] = "verified"
    with pytest.raises(ValueError):
        decide_provisional_win_rate(source)


@pytest.mark.parametrize("profit", ["NaN", "Infinity", "", "1_000", " 1", 1.0, None])
def test_invalid_exact_profit_fails_closed(profit):
    source = audit(["1"])
    source["batches"][0]["ledger_profit_exact"] = profit
    with pytest.raises(ValueError):
        decide_provisional_win_rate(source)


@pytest.mark.parametrize(
    "mutation",
    [
        "duplicate",
        "summary",
        "summary_type",
        "account",
        "authenticated",
        "authorized",
        "no_identity",
        "bad_status",
        "unknown_without_reason",
        "invalid_timestamp",
        "numeric_timestamp",
        "bool_summary",
        "false_integer",
    ],
)
def test_tampered_audit_fails_closed(mutation):
    source = audit(["1"])
    if mutation == "duplicate":
        source["batches"].append(deepcopy(source["batches"][0]))
    elif mutation == "summary":
        source["summary"]["profitable"] = 0
    elif mutation == "summary_type":
        source["summary"]["profitable"] = "1"
    elif mutation == "account":
        source["account_id"] = "frequency"
    elif mutation == "authenticated":
        source["source_authentication"] = "verified"
    elif mutation == "authorized":
        source["alert_authorized"] = True
    elif mutation == "no_identity":
        source["batches"][0]["identity"] = None
    elif mutation == "bad_status":
        source["batches"][0]["status"] = "holding"
    elif mutation == "unknown_without_reason":
        source["batches"][0].update(workflow_status="unknown", identity=None)
    elif mutation == "invalid_timestamp":
        source["observed_at"] = 0
    elif mutation == "numeric_timestamp":
        source["observed_at"] = "1234567890"
    elif mutation == "bool_summary":
        source["summary"]["profitable"] = True
    else:
        source["alert_authorized"] = 0
    with pytest.raises(ValueError):
        decide_provisional_win_rate(source)


def test_consumes_real_proven_workflow_audit_from_synthetic_trades(frozen_trades):
    live, _ = frozen_trades
    source = audit_proven_workflow(live)
    result = decide_provisional_win_rate(source)
    assert result["sample"]["completed_associated"] == 1
    assert result["provisional_alert_eligible"] is False
    assert result["alert_authorized"] is False
