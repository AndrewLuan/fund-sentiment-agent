"""离线验证 NAV 方向和净盈利门控。"""

import pytest

from fund_research.paired_action_rules import nav_intent, paired_candidate_intent


@pytest.mark.parametrize(
    "p,expected", [(0.55, "buy"), (0.45, "sell"), (0.5, "hold"), (0, "sell"), (1, "buy")]
)
def test_nav_thresholds(p, expected):
    assert nav_intent(p, buy_threshold=0.55, sell_threshold=0.45) == expected


@pytest.mark.parametrize(
    "q,expected",
    [
        (0.6, "buy"),
        (0.599, "hold"),
        (None, "unknown"),
        (float("nan"), "unknown"),
        (True, "unknown"),
        (1.1, "unknown"),
    ],
)
def test_buy_gate(q, expected):
    result = paired_candidate_intent(
        0.8, q, buy_threshold=0.55, sell_threshold=0.45, min_net_profit_probability=0.6
    )
    assert result["nav_action"] == "buy" and result["action"] == expected


@pytest.mark.parametrize("p,expected", [(0.4, "sell"), (0.5, "hold")])
def test_sell_and_hold_do_not_use_net_probability(p, expected):
    assert (
        paired_candidate_intent(
            p, None, buy_threshold=0.55, sell_threshold=0.45, min_net_profit_probability=0.6
        )["action"]
        == expected
    )


def test_invalid_threshold_or_nav_rejected():
    with pytest.raises(ValueError):
        nav_intent(float("nan"), buy_threshold=0.55, sell_threshold=0.45)
    with pytest.raises(ValueError):
        nav_intent(0.5, buy_threshold=0.45, sell_threshold=0.55)
