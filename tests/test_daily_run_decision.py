"""合成审计批次验证提醒门槛及覆盖未知。"""

import pytest

from fund_research.daily_run_decision import decide


def audit(n, wins, unresolved=0):
    batches = [
        dict(
            buy_order_id=f"b{i}",
            status="completed",
            reasons=[],
            verified_snapshot={"coverage": {"complete": True}},
            final_profit_exact="1" if i < wins else "0",
        )
        for i in range(n)
    ]
    batches += [dict(buy_order_id=f"u{i}", status="unresolved") for i in range(unresolved)]
    return dict(
        batches=batches,
        summary=dict(
            account_id="frequency",
            completed=n,
            profitable=wins,
            unresolved=unresolved,
            holding_count=0,
            pending_payment_count=0,
            threshold_met=unresolved == 0 and n >= 20 and wins * 2 > n,
        ),
    )


@pytest.mark.parametrize(
    "n,wins,unknown,candidate",
    [(19, 19, 0, False), (20, 10, 0, False), (20, 11, 0, True), (20, 20, 1, False)],
)
def test_threshold_stays_blocked_by_unverified_coverage(n, wins, unknown, candidate):
    result = decide("frequency", audit(n, wins, unknown))
    assert result["candidate_threshold_met"] is candidate
    assert not result["notify"] and result["status"] == "coverage_unknown"
    assert result == decide("frequency", audit(n, wins, unknown))


def test_invalid_accounts_and_forged_summaries_rejected():
    with pytest.raises(ValueError):
        decide("shadow", audit(20, 20))
    data = audit(20, 20)
    data["summary"]["profitable"] = 21
    with pytest.raises(ValueError, match="summary"):
        decide("frequency", data)
    data = audit(20, 20)
    data["batches"][0]["final_profit_exact"] = "NaN"
    with pytest.raises(ValueError, match="profit"):
        decide("frequency", data)


def test_equal_decimal_forms_and_negative_zero_share_event_identity():
    from copy import deepcopy
    from decimal import localcontext

    original = audit(20, 11)
    variant = deepcopy(original)
    variant["batches"][0]["final_profit_exact"] = "1.000000000000"
    variant["batches"][11]["final_profit_exact"] = "-0.000"
    with localcontext() as context:
        context.prec = 1
        assert decide("frequency", original)["event_id"] == decide("frequency", variant)["event_id"]
    assert variant["batches"][0]["final_profit_exact"] == "1.000000000000"
    assert variant["batches"][11]["final_profit_exact"] == "-0.000"
