"""以合成逐建议视图验证影子买卖日度研究标签及身份、时序边界。"""

from copy import deepcopy

import pytest

from fund_research.shadow import scenario_identity
from fund_research.shadow_learning_cases import build_shadow_daily_cases


def fixture(action="buy", *, status="blocked"):
    account, request = "sentiment", f"sentiment:000001:2026-01-05:{action}"
    scenario_id = scenario_identity(account, request, "1")
    prediction = {
        "prediction_id": f"p-{action}",
        "fund_code": "000001",
        "base_nav_date": "2026-01-02",
        "target_nav_date": "2026-01-05",
        "information_cutoff": "2026-01-02T20:35:00+08:00",
        "deadline": "2026-01-02T20:45:00+08:00",
        "issued_at": "2026-01-02T20:40:00+08:00",
        "late": False,
        "p_up": 0.8 if action == "buy" else 0.2,
        "method_id": "method",
        "evidence_ids": ["duplicate-expression-1", "duplicate-expression-2"],
        "sentiment_snapshot_ids": [],
        "data_snapshot_sha256": "a" * 64,
        "rationale": "synthetic",
        "mode": "forward",
    }
    intent = {
        "request_id": request,
        "fund_code": "000001",
        "prediction_id": prediction["prediction_id"],
        "execution_date": "2026-01-05",
        "deadline": prediction["deadline"],
        "probability": prediction["p_up"],
        "action": action,
    }
    result = {
        "account_id": scenario_id,
        "valuation_date": "2026-01-05",
        "snapshot_at": "2026-01-05T16:30:00+08:00",
        "nav": {
            "fund_code": "000001",
            "nav_date": "2026-01-05",
            "observed_at": "2026-01-05T16:00:00+08:00",
        },
        "reasons": ["event_coverage_unknown"],
    }
    if action == "buy":
        result.update(
            buy_order_id="order-buy",
            buy_status="confirmed",
            remaining_units_exact="100",
            provisional_price_profit_before_distributions_conversions_future_exit_fees_exact="2",
            provisional_price_direction="positive",
        )
    else:
        result.update(
            initial_holding_id=scenario_id,
            price_reasons=[],
            sales=[
                {
                    "order_id": "order-sell",
                    "status": "paid",
                    "executed_recorded_at": "2026-01-05T16:00:00+08:00",
                    "confirmed_recorded_at": "2026-01-05T16:05:00+08:00",
                    "paid_recorded_at": "2026-01-05T16:10:00+08:00",
                }
            ],
            continue_holding_price_difference_before_distributions_conversions_exit_fees_exact="-3",
            provisional_price_direction="positive",
        )
    observation = {
        "account_id": scenario_id,
        "verified": True,
        "version": 1,
        "source_status": "verified",
        "captured_at": result["snapshot_at"],
        "source": {"path": "fixture.csv", "sha256": "b" * 64},
        "result": result,
    }
    strategy = {
        "account_id": account,
        "request_id": request,
        "fund_code": intent["fund_code"],
        "prediction_id": intent["prediction_id"],
        "action": action,
        "advice_status": status,
    }
    shadow = {
        "scenario_id": scenario_id,
        "account_id": account,
        "request_id": request,
        "action": action,
        "fund_code": "000001",
        "status": "submitted",
        "order_status": "confirmed" if action == "buy" else "paid",
        "detail": f"order-{action}",
        "assumptions": {
            "intent": intent,
            "scenario_version": "1",
            "strategy_account": account,
            "method_id": "method",
            "snapshot_sha256": "a" * 64,
        },
        "observations": [observation],
    }
    return {"strategy": [strategy], "shadow": [shadow], "errors": []}, [prediction]


def project(view, predictions, observed_at="2026-01-05T17:00:00+08:00"):
    return build_shadow_daily_cases(view, predictions, observed_at=observed_at)


def test_blocked_buy_is_a_separate_provisional_shadow_observation():
    view, predictions = fixture()
    before = deepcopy((view, predictions))
    result = project(view, predictions)
    case = result["cases"][0]
    assert case["label"] == "positive"
    assert case["strategy_advice_status"] == "blocked"
    assert case["label_available_at"] == "2026-01-05T09:00:00+00:00"
    assert case["snapshot_captured_at"] == "2026-01-05T08:30:00+00:00"
    assert case["included_in_account_win_rate"] is False
    assert case["label_quality"] == "provisional_shadow_price"
    assert case["prediction"]["evidence_ids"] == predictions[0]["evidence_ids"]
    assert result["input_authentication"] == "caller_supplied"
    assert (view, predictions) == before


def test_sell_uses_counterfactual_difference_instead_of_total_profit():
    view, predictions = fixture("sell")
    case = project(view, predictions)["cases"][0]
    assert case["label"] == "negative"
    assert case["metric"].startswith("continue_holding_price_difference")
    assert case["metric_exact"] == "-3"
    assert case["included_in_account_win_rate"] is False


@pytest.mark.parametrize(
    "mutation",
    ["unverified", "source", "wrong_scenario", "wrong_order", "future", "cutoff", "direction"],
)
def test_invalid_shadow_evidence_is_unknown(mutation):
    view, predictions = fixture()
    shadow = view["shadow"][0]
    observation = shadow["observations"][0]
    if mutation == "unverified":
        observation["verified"] = False
    elif mutation == "source":
        observation["source_status"] = "missing"
    elif mutation == "wrong_scenario":
        shadow["scenario_id"] = "other"
    elif mutation == "wrong_order":
        observation["result"]["buy_order_id"] = "other"
    elif mutation == "future":
        observation["captured_at"] = "2026-01-05T18:00:00+08:00"
    elif mutation == "cutoff":
        predictions[0]["issued_at"] = "2026-01-02T20:50:00+08:00"
    else:
        observation["result"]["provisional_price_direction"] = "negative"
    case = project(view, predictions)["cases"][0]
    assert case["status"] == "unknown"
    assert case["label"] == "unknown"
    assert case["label_available_at"] is None


def test_pending_sale_cannot_use_assumed_sale_effect():
    view, predictions = fixture("sell")
    view["shadow"][0]["observations"][0]["result"]["sales"][0]["status"] = "pending"
    case = project(view, predictions)["cases"][0]
    assert case["label"] == "unknown"
    assert case["reasons"] == ["shadow_sell_order_not_executed"]


def test_fully_sold_buy_can_use_verified_sale_values_without_a_nav():
    view, predictions = fixture()
    result = view["shadow"][0]["observations"][0]["result"]
    result["nav"] = None
    result["remaining_units_exact"] = "0"
    result["sales"] = [
        {
            "order_id": "sale-buy",
            "status": "executed",
            "executed_recorded_at": "2026-01-05T16:00:00+08:00",
        }
    ]
    assert project(view, predictions)["cases"][0]["label"] == "positive"


@pytest.mark.parametrize("fully_sold", [False, True])
def test_future_valuation_date_is_unknown_for_all_buy_holdings(fully_sold):
    view, predictions = fixture()
    result = view["shadow"][0]["observations"][0]["result"]
    result["valuation_date"] = "2026-12-30"
    result["nav"]["nav_date"] = "2026-12-30"
    if fully_sold:
        result["nav"] = None
        result["remaining_units_exact"] = "0"
    case = project(view, predictions)["cases"][0]
    assert case["status"] == "unknown"
    assert case["reasons"] == ["daily_feedback_time_unknown"]


def test_nav_must_be_observed_after_valuation_close():
    view, predictions = fixture()
    view["shadow"][0]["observations"][0]["result"]["nav"]["observed_at"] = (
        "2026-01-05T14:00:00+08:00"
    )
    case = project(view, predictions)["cases"][0]
    assert case["status"] == "unknown"
    assert case["reasons"] == ["daily_nav_identity_or_time_mismatch"]


def test_fully_sold_buy_requires_executed_sale_known_by_snapshot():
    view, predictions = fixture()
    result = view["shadow"][0]["observations"][0]["result"]
    result.update(nav=None, remaining_units_exact="0", sales=[])
    assert project(view, predictions)["cases"][0]["reasons"] == ["shadow_sale_records_unavailable"]
    result["sales"] = [
        {
            "order_id": "sale-buy",
            "status": "executed",
            "executed_recorded_at": "2026-01-05T16:45:00+08:00",
        }
    ]
    assert project(view, predictions)["cases"][0]["reasons"] == ["shadow_sale_time_unknown"]


def test_sell_observation_rejects_sale_recorded_after_snapshot():
    view, predictions = fixture("sell")
    view["shadow"][0]["observations"][0]["result"]["sales"][0]["paid_recorded_at"] = (
        "2026-01-05T16:45:00+08:00"
    )
    assert project(view, predictions)["cases"][0]["reasons"] == ["shadow_sale_time_unknown"]


def test_no_feedback_and_missing_scenario_remain_unknown():
    view, predictions = fixture()
    view["shadow"][0]["observations"] = []
    case = project(view, predictions)["cases"][0]
    assert case["reasons"] == ["daily_feedback_unavailable"]
    view["shadow"][0]["assumptions"] = {}
    case = project(view, predictions)["cases"][0]
    assert case["label"] == "unknown"


def test_duplicate_scenario_or_prediction_rejects_ambiguous_identity():
    view, predictions = fixture()
    view["shadow"].append(deepcopy(view["shadow"][0]))
    with pytest.raises(ValueError, match="duplicate shadow"):
        project(view, predictions)
    view["shadow"].pop()
    with pytest.raises(ValueError, match="duplicate prediction"):
        project(view, predictions + predictions)


def test_duplicate_valuation_dates_yield_only_one_unknown_case():
    view, predictions = fixture()
    observation = view["shadow"][0]["observations"][0]
    view["shadow"][0]["observations"].append(deepcopy(observation))
    cases = project(view, predictions)["cases"]
    assert len(cases) == 1
    assert cases[0]["label"] == "unknown"
    assert cases[0]["reasons"] == ["duplicate_valuation_date"]


@pytest.mark.parametrize("action", ["buy", "sell"])
def test_projection_accepts_real_synthetic_live_shadow_views(tmp_path, action):
    from datetime import date, timedelta

    import test_live

    live, clock, market = test_live.rig.__wrapped__(tmp_path)
    codes = list(live.funds)
    updates = {
        "daily_supervision_enabled": True,
        "shadow_enabled": True,
        "shadow_buy_amounts": {code: "100" for code in codes},
        "shadow_buy_sources": {code: "fixture" for code in codes},
    }
    if action == "sell":
        fetch = live.fetcher

        def falling(code):
            frame = fetch(code)
            frame["unit_nav"] = list(reversed(frame["unit_nav"].tolist()))
            return frame

        live.fetcher = falling
        updates["shadow_sell_policies"] = {
            code: {
                "units": "10",
                "holding_days": 10,
                "cost_basis": "units_times_latest_nav",
                "assumption_source": "fixture",
                "nav_source": "fixture",
            }
            for code in codes
        }
    live.settings = live.settings.model_copy(update=updates)
    live.cycle()
    clock[0] += timedelta(days=2)
    market["last"] = date(2025, 3, 5)
    report = live.refresh()
    result = project(report["advice_view"], live.ledger.records("predictions"), clock[0])
    cases = [case for case in result["cases"] if case["action"] == action]
    assert len(cases) == len(codes)
    assert all(case["status"] == "observed" for case in cases), cases
    assert all(case["included_in_account_win_rate"] is False for case in cases)
