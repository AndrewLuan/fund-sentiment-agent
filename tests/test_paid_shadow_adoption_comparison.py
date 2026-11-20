"""验证买卖建议在相同到账案例上的净收益差与日期权重。"""

from decimal import Decimal

import pytest

from fund_research.paid_shadow_adoption_comparison import compare_paid_actions


def case(identity, day, action, probability, value):
    target = {
        "buy": "paid_buy_net_profit",
        "sell": "paid_sell_minus_holding_control_net_profit",
    }[action]
    return {
        "binding_id": identity,
        "target_date": day,
        "action": action,
        "target": target,
        "model_probability": probability,
        "net_value_exact": value,
        "source_overlap": "unknown",
    }


@pytest.mark.parametrize("action", ["buy", "sell"])
def test_candidate_changes_only_rejected_advice_and_weights_dates(action):
    rows = [
        case("a", "2026-01-01", action, 0.4, "-4.00"),
        case("b", "2026-01-01", action, 0.5, "9.00"),
        case("c", "2026-01-02", action, 0.2, "2.00"),
    ]
    rows[0]["account_advice_status"] = "blocked"
    result = compare_paid_actions(rows, action=action, threshold="0.5")
    assert [row["candidate_action"] for row in result["cases"]] == ["wait", "follow_advice", "wait"]
    assert Decimal(result["date_net_differences_decimal"]["2026-01-01"]) == 2
    assert Decimal(result["date_net_differences_decimal"]["2026-01-02"]) == -2
    assert Decimal(result["net_difference_equal_date_decimal"]) == 0
    assert result["cases"][0]["account_advice_status"] == "blocked"
    assert result["main_strategy_authorized"] is False


def test_case_identity_target_and_probability_are_checked():
    original = case("a", "2026-01-01", "buy", 0.4, "-4")
    with pytest.raises(ValueError, match="duplicate"):
        compare_paid_actions([original, original], action="buy", threshold=0.5)
    with pytest.raises(ValueError, match="mismatch"):
        compare_paid_actions([original], action="sell", threshold=0.5)
    for value in (True, float("nan"), 1.1):
        with pytest.raises(ValueError):
            compare_paid_actions(
                [{**original, "model_probability": value}], action="buy", threshold=0.5
            )
    assert compare_paid_actions([], action="buy", threshold=0.5)["status"] == "waiting"
