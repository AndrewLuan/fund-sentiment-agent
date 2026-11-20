"""精确可用现金的版本化等权额度离线测试。"""

from decimal import Decimal

import pytest

from fund_research import main_strategy_sizing_v2 as sizing


def test_exact_sizing_uses_frozen_half_even_cap_and_floor_cash():
    cap = sizing.equal_sleeve_cap("100000.01", 3)
    assert cap == Decimal("33333.34")
    remaining = Decimal("100000.01")
    amounts = []
    for _ in range(3):
        amount = sizing.exact_order_amount(cap, remaining)
        amounts.append(amount)
        remaining -= amount
    assert amounts == [Decimal("33333.34"), Decimal("33333.34"), Decimal("33333.33")]
    assert remaining == 0
    assert sizing.exact_order_amount(cap, "100000.01") == Decimal("33333.34")


def test_fractional_cash_never_rounds_up_above_balance():
    assert sizing.exact_order_amount("20.00", "10.00500000000000001") == Decimal("10.00")
    assert sizing.exact_order_amount("20.00", "10.006") == Decimal("10.00")
    assert sizing.exact_order_amount("20.00", "10.01") == Decimal("10.01")


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-0.01"])
def test_invalid_cash_fails_closed(value):
    with pytest.raises(ValueError):
        sizing.exact_order_amount("20", value)


def test_v3_execution_uses_dynamic_cap_when_earlier_fund_skips():
    from datetime import datetime, timezone

    from fund_research import provisional_paired_daily as daily

    class Store:
        amounts = []

        def clock(self):
            return datetime(2026, 11, 3, 12, tzinfo=timezone.utc)

        def _record_advice_batch_tx(self, _db, _account, intents):
            return {intents[0].request_id: {"status": "pending"}}

        def _report_state(self, *_args):
            return {"orders": [], "positions": []}

        def _submit_order_tx(self, *_args, **kwargs):
            self.amounts.append(kwargs["amount"])
            return {"order_id": "synthetic"}

        def _resolve_advice_tx(self, *_args, **kwargs):
            return kwargs

    store = Store()
    decision = {
        "fund_code": "000003",
        "target_nav_date": "2026-11-04",
        "prediction_id": "prediction",
        "deadline": "2026-11-03T14:00:00+00:00",
        "nav_p_up": 0.8,
        "baseline_action": "buy",
    }
    policy = {
        "schema_version": "generic_paired_carrier_v3",
        "sizing_rule": sizing.RULE,
        "equal_sleeve_cap": "33333.34",
        "funds": {"000003": {"initial_budget": "33333.33", "rules": {}}},
    }
    daily._execute_arm(
        store,
        None,
        "account",
        "baseline",
        {"decision": {"comparison": decision}},
        {"cash": "100000.01"},
        policy,
    )
    daily._execute_arm(
        store,
        None,
        "account",
        "baseline",
        {"decision": {"comparison": decision}},
        {"cash": "33333.33"},
        policy,
    )
    daily._execute_arm(
        store,
        None,
        "account",
        "baseline",
        {"decision": {"comparison": decision}},
        {"cash": "10.00500000000000001"},
        policy,
    )
    assert store.amounts == ["33333.34", "33333.33", "10.00"]
