"""以隔离影子账户测试卖出价格观察与未知边界。"""

import copy
from datetime import datetime, timezone
from decimal import Decimal

from fund_research.shadow import ShadowStore, scenario_identity
from fund_research.shadow_sell_feedback import sell_feedback


def test_sale_lifecycle_and_late_nav(tmp_path):
    now = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]
    store = ShadowStore(tmp_path / "shadow.db", lambda: now[0])
    identity = scenario_identity("frequency", "r", "1")
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0",
        redemption_fee_bands=[dict(max_days=30, fee_rate="0.02"), dict(fee_rate="0.01")],
        confirmation_sessions=1,
        redemption_payment_sessions=1,
    )
    store.create_sell(
        identity,
        advice_id="p",
        strategy_account="frequency",
        advice_request_id="r",
        scenario_version="1",
        snapshot_sha256="a" * 64,
        method_id="m",
        fund_code="f",
        execution_date="2026-11-04",
        cutoff="2026-11-03T13:00:00+00:00",
        units="100",
        cost="100",
        confirm_date="2026-10-01",
        available_date="2026-10-02",
        nav_observation=dict(
            fund_code="f", nav_date="2026-11-02", nav="1", observed_at="2026-11-02T12:00:00+00:00"
        ),
        nav_source="synthetic",
        rules=rules,
        probability=0.4,
    )

    def state():
        with store.paper._connect() as db:
            return store.paper._load(db, identity)

    nav = dict(fund_code="f", nav_date="2026-11-03", nav="1", observed_at=now[0].isoformat())
    pending = sell_feedback(state(), identity, now[0], "2026-11-03", nav, None)
    assert pending["sales"][0]["status"] == "pending"
    assert pending["provisional_price_direction"] == "zero"
    for change in (
        {"observed_at": "2026-11-03T12:01:00+00:00"},
        {"nav_date": "2026-11-03", "observed_at": "2026-11-02T12:00:00+00:00"},
        {"fund_code": "wrong"},
        {"observed_at": "2026-11-02T06:59:00+00:00"},
    ):
        corrupted = copy.deepcopy(state())
        corrupted["initial_holding"].update(change)
        assert (
            sell_feedback(corrupted, identity, now[0], "2026-11-03", nav, None)[
                "provisional_price_direction"
            ]
            == "unknown"
        )
    delayed = copy.deepcopy(state())
    delayed["initial_holding"]["observed_at"] = "2026-11-03T02:00:00+00:00"
    assert (
        sell_feedback(delayed, identity, now[0], "2026-11-03", nav, None)[
            "provisional_price_direction"
        ]
        == "zero"
    )
    future_pending = copy.deepcopy(state())
    future_pending["orders"][0]["submitted_at"] = "2026-11-03T13:00:00+00:00"
    unknown = sell_feedback(future_pending, identity, now[0], "2026-11-03", nav, None)
    assert (
        unknown["sales"][0]["status"] == "unknown"
        and unknown["provisional_price_direction"] == "unknown"
    )
    assert (
        sell_feedback(state(), identity, now[0], "2026-11-03", dict(nav, nav="1.1"), None)[
            "provisional_price_direction"
        ]
        == "positive"
    )
    assert (
        sell_feedback(state(), identity, now[0], "2026-11-03", dict(nav, nav="0.9"), None)[
            "provisional_price_direction"
        ]
        == "negative"
    )
    assert pending["final_profit_exact"] is None and "event_coverage_unknown" in pending["reasons"]
    now[0] = datetime(2026, 11, 4, 12, tzinfo=timezone.utc)
    execution = dict(
        fund_code="f", nav_date="2026-11-04", nav="1.1", observed_at=now[0].isoformat()
    )
    store.advance([execution])
    executed = sell_feedback(state(), identity, now[0], "2026-11-04", execution, None)
    assert Decimal(executed["sale_receivable_exact"]) == Decimal("108.9")
    assert executed["sales"][0]["allocations"][0]["fee_rate"] == "0.01"
    wrong_date = copy.deepcopy(state())
    wrong_date["orders"][0]["confirm_date"] = "2026-11-06"
    assert (
        sell_feedback(wrong_date, identity, now[0], "2026-11-04", execution, None)[
            "provisional_price_direction"
        ]
        == "unknown"
    )
    bad_order = copy.deepcopy(state())
    bad_order["orders"][0]["executed_recorded_at"] = "2026-11-04T11:00:00+00:00"
    bad = sell_feedback(bad_order, identity, now[0], "2026-11-04", execution, None)
    assert (
        bad["sales"][0]["status"] == "unknown" and bad["provisional_price_direction"] == "unknown"
    )
    assert Decimal(
        executed[
            "continue_holding_price_difference_before_distributions_conversions_exit_fees_exact"
        ]
    ) == Decimal("-1.1")
    now[0] = datetime(2026, 11, 5, 12, tzinfo=timezone.utc)
    store.advance([execution])
    later = dict(fund_code="f", nav_date="2026-11-05", nav="1.2", observed_at=now[0].isoformat())
    result = sell_feedback(state(), identity, now[0], "2026-11-05", later, dict(complete=True))
    assert Decimal(result["sale_paid_exact"]) == Decimal("108.9")
    bad_paid = copy.deepcopy(state())
    bad_paid["orders"][0]["paid_recorded_at"] = "2026-11-04T11:00:00+00:00"
    assert (
        sell_feedback(bad_paid, identity, now[0], "2026-11-05", later, None)[
            "provisional_price_direction"
        ]
        == "unknown"
    )
    assert Decimal(
        result["continue_holding_price_difference_before_distributions_conversions_exit_fees_exact"]
    ) == Decimal("-11.1")
    assert (
        result["final_profit_exact"] is None
        and "pre_creation_dividend_entitlement_unknown" in result["reasons"]
    )
    future = dict(later, observed_at="2026-11-06T12:00:00+00:00")
    assert (
        "nav_unknown_or_invalid"
        in sell_feedback(state(), identity, now[0], "2026-11-05", future, None)["reasons"]
    )
    # 保留历史状态的分批分配形状，验证已到账与未到账分开累计。
    split = copy.deepcopy(state())
    order = split["orders"][0]
    first = copy.deepcopy(order)
    second = copy.deepcopy(order)
    for item, n in ((first, Decimal("40")), (second, Decimal("60"))):
        a = item["allocations"][0]
        a.update(
            units_exact=str(n),
            allocated_cost_exact=str(n),
            gross_exact=str(n * Decimal("1.1")),
            fee_exact=str(n * Decimal("1.1") * Decimal("0.01")),
            net_exact=str(n * Decimal("1.1") * Decimal("0.99")),
        )
        item.update(units=str(n), fee=a["fee_exact"], proceeds=a["net_exact"])
    first["order_id"] = "first"
    second.update(
        order_id="second", status="executed", confirmed_recorded_at=None, paid_recorded_at=None
    )
    split["orders"] = [first, second]
    mixed = sell_feedback(split, identity, now[0], "2026-11-05", later, None)
    assert Decimal(mixed["sale_paid_exact"]) == Decimal("43.56")
    assert Decimal(mixed["sale_receivable_exact"]) == Decimal("65.34")
