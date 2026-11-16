"""用合成账本验证逐批次反馈、未知状态和重复计算。"""

from fund_research.lot_feedback import lot_feedback

NOW = "2026-11-10T12:00:00+00:00"
NAV = {"fund_code": "f", "nav_date": "2026-11-10", "nav": "1.2", "observed_at": NOW}
COVER = {
    "fund_code": "f",
    "from_date": "2026-11-04",
    "through_date": "2026-11-10",
    "observed_at": NOW,
    "source": "synthetic",
    "complete": True,
    "event_types": ["cash_dividend", "share_conversion"],
    "share_conversion_verified": True,
    "share_conversion_unhandled": False,
}


def ledger():
    allocation = dict(
        buy_order_id="b",
        units_exact="40",
        allocated_cost_exact="40.4",
        gross_exact="48",
        fee_exact="0.48",
        net_exact="47.52",
    )
    return dict(
        account_id="a",
        orders=[
            dict(
                order_id="b",
                side="buy",
                status="confirmed",
                fund_code="f",
                units="100",
                execution_date="2026-11-04",
                executed_recorded_at=NOW,
                confirmed_recorded_at=NOW,
            ),
            dict(
                order_id="s",
                side="sell",
                status="executed",
                fund_code="f",
                units="40",
                execution_date="2026-11-06",
                executed_recorded_at=NOW,
                fee="0.48",
                proceeds="47.52",
                allocations=[allocation],
            ),
        ],
        lots=[
            dict(
                buy_order_id="b", units="60", initial_cost_exact="101", cost_remaining_exact="60.6"
            )
        ],
        cash_dividends=[],
    )


def test_partial_sale_and_payment_idempotent():
    state = ledger()
    result = lot_feedback(state, "b", NOW, "2026-11-10", NAV, COVER)
    assert result["estimated_profit_before_exit_fee_exact"] == "18.52"
    assert result["sales"][0]["status"] == "executed"
    assert lot_feedback(state, "b", NOW, "2026-11-10", NAV, COVER) == result
    state["orders"][1].update(status="paid", confirmed_recorded_at=NOW, paid_recorded_at=NOW)
    paid = lot_feedback(state, "b", NOW, "2026-11-10", NAV, COVER)
    assert (
        paid["estimated_profit_before_exit_fee_exact"]
        == result["estimated_profit_before_exit_fee_exact"]
    )
    assert paid["sales"][0]["status"] == "paid"


def test_unknown_and_late_data():
    state = ledger()
    assert (
        "event_coverage_unknown"
        in lot_feedback(state, "b", NOW, "2026-11-10", NAV, None)["reasons"]
    )
    late = dict(NAV, observed_at="2026-11-11T12:00:00+00:00")
    assert "nav_invalid" in lot_feedback(state, "b", NOW, "2026-11-10", late, COVER)["reasons"]
    state["lots"][0].pop("initial_cost_exact")
    assert "cost_unknown" in lot_feedback(state, "b", NOW, "2026-11-10", NAV, COVER)["reasons"]
    state = ledger()
    state["orders"][1].pop("allocations")
    assert (
        "sale_allocation_unknown"
        in lot_feedback(state, "b", NOW, "2026-11-10", NAV, COVER)["reasons"]
    )
    state = ledger()
    state["orders"][1]["allocations"][0]["fee_exact"] = "1"
    assert (
        "sale_allocation_mismatch"
        in lot_feedback(state, "b", NOW, "2026-11-10", NAV, COVER)["reasons"]
    )


def test_dividends_and_unconfirmed():
    state = ledger()
    state["cash_dividends"] = [
        dict(
            event=dict(event_id="e", fund_code="f", amount_per_unit="0.1", ex_date="2026-11-10"),
            lot_entitlement=dict(status="known", lots=[dict(buy_order_id="b", units_exact="80")]),
            status="receivable",
            registered_at=NOW,
            recognized_at=NOW,
        )
    ]
    assert (
        lot_feedback(state, "b", NOW, "2026-11-10", NAV, COVER)[
            "estimated_profit_before_exit_fee_exact"
        ]
        == "26.52"
    )
    state["cash_dividends"][0]["lot_entitlement"] = {"status": "unknown"}
    assert (
        "dividend_entitlement_unknown"
        in lot_feedback(state, "b", NOW, "2026-11-10", NAV, COVER)["reasons"]
    )
    state["orders"][0]["status"] = "executed"
    assert lot_feedback(state, "b", NOW, "2026-11-10", NAV, COVER)["reasons"] == [
        "buy_not_confirmed"
    ]


def test_valuation_coverage_and_invalid_allocations():
    state = ledger()
    old = dict(NAV, nav_date="2026-11-09")
    assert "nav_invalid" in lot_feedback(state, "b", NOW, "2026-11-10", old, COVER)["reasons"]
    gap = dict(COVER, from_date="2026-11-05")
    assert (
        "event_coverage_incomplete"
        in lot_feedback(state, "b", NOW, "2026-11-10", NAV, gap)["reasons"]
    )
    result = lot_feedback(state, "b", NOW, "2026-11-10", NAV, COVER)
    assert result["sale_receivable_exact"] == "47.52"
    assert result["sale_paid_exact"] == "0"
    for field, value in [("units_exact", "-1"), ("allocated_cost_exact", "NaN")]:
        state = ledger()
        state["orders"][1]["allocations"][0][field] = value
        assert (
            "sale_allocation_invalid"
            in lot_feedback(state, "b", NOW, "2026-11-10", NAV, COVER)["reasons"]
        )
    state = ledger()
    del state["orders"][1]["executed_recorded_at"]
    assert "sale_time_unknown" in lot_feedback(state, "b", NOW, "2026-11-10", NAV, COVER)["reasons"]


def test_valuation_boundaries_and_pending_dividend():
    state = ledger()
    old_nav = dict(NAV, nav_date="2026-11-05")
    assert (
        "sale_after_valuation_date"
        in lot_feedback(state, "b", NOW, "2026-11-05", old_nav, COVER)["reasons"]
    )
    assert (
        "valuation_date_future"
        in lot_feedback(state, "b", NOW, "2026-11-11", NAV, COVER)["reasons"]
    )
    event = dict(event_id="e", fund_code="f", amount_per_unit="0.1", ex_date="2026-11-10")
    state["cash_dividends"] = [
        dict(
            event=event,
            status="receivable",
            registered_at=NOW,
            recognized_at=NOW,
            lot_entitlement=dict(
                status="known",
                lots=[
                    dict(initial_holding_id="old", units_exact="10"),
                    dict(buy_order_id="b", units_exact="20"),
                ],
            ),
        )
    ]
    result = lot_feedback(state, "b", NOW, "2026-11-09", dict(NAV, nav_date="2026-11-09"), COVER)
    assert "dividend_after_valuation_date" in result["reasons"]
    assert result["final_profit_exact"] is None
    # 晚登记的事件已确认该批次权益；全部赎回也需等待除息及到账。
    state["lots"][0].update(units="0", cost_remaining_exact="0")
    sale = state["orders"][1]
    sale.update(
        units="100",
        fee="1.2",
        proceeds="118.8",
        status="paid",
        confirmed_recorded_at=NOW,
        paid_recorded_at=NOW,
    )
    sale["allocations"][0].update(
        units_exact="100",
        allocated_cost_exact="101",
        gross_exact="120",
        fee_exact="1.2",
        net_exact="118.8",
    )
    state["cash_dividends"][0].update(status="registered", recognized_at=None)
    event["ex_date"] = "2026-11-11"
    result = lot_feedback(state, "b", NOW, "2026-11-10", NAV, COVER)
    assert "dividend_recognition_pending" in result["reasons"]
    assert result["final_profit_exact"] is None
    # 其他持仓的未除息权益不阻断该批次。
    state["cash_dividends"][0]["lot_entitlement"]["lots"] = [
        dict(initial_holding_id="old", units_exact="10")
    ]
    result = lot_feedback(state, "b", NOW, "2026-11-10", NAV, COVER)
    assert "dividend_recognition_pending" not in result["reasons"]
    assert result["final_profit_exact"] == "17.8"


def test_share_conversion_coverage_required():
    state = ledger()
    state["lots"][0].update(units="0", cost_remaining_exact="0")
    sale = state["orders"][1]
    sale.update(
        units="100",
        fee="1.2",
        proceeds="118.8",
        status="paid",
        confirmed_recorded_at=NOW,
        paid_recorded_at=NOW,
    )
    sale["allocations"][0].update(
        units_exact="100",
        allocated_cost_exact="101",
        gross_exact="120",
        fee_exact="1.2",
        net_exact="118.8",
    )
    absent = dict(COVER, event_types=["cash_dividend"])
    result = lot_feedback(state, "b", NOW, "2026-11-10", NAV, absent)
    assert "event_types_coverage_incomplete" in result["reasons"]
    assert result["final_profit_exact"] is None
    pending = dict(COVER, share_conversion_unhandled=True)
    result = lot_feedback(state, "b", NOW, "2026-11-10", NAV, pending)
    assert "share_conversion_unhandled_or_unknown" in result["reasons"]
    assert result["final_profit_exact"] is None
    missing = dict(COVER)
    missing.pop("share_conversion_verified")
    assert (
        "share_conversion_unverified"
        in lot_feedback(state, "b", NOW, "2026-11-10", NAV, missing)["reasons"]
    )
    assert lot_feedback(state, "b", NOW, "2026-11-10", NAV, COVER)["final_profit_exact"] == "17.8"


def test_provisional_price_observation_without_event_coverage():
    key = "provisional_price_profit_before_distributions_conversions_future_exit_fees_exact"
    state = ledger()
    result = lot_feedback(state, "b", NOW, "2026-11-10", NAV, None)
    assert result[key] == "18.52"  # 60 * 1.2 + 47.52 - 101
    assert result["provisional_price_direction"] == "positive"
    assert result["final_profit_exact"] is None
    assert "event_coverage_unknown" in result["reasons"]
    assert lot_feedback(state, "b", NOW, "2026-11-10", None, None)[key] is None
    early = dict(NAV, observed_at="2026-11-10T06:00:00+00:00")
    assert lot_feedback(state, "b", NOW, "2026-11-10", early, None)[key] is None
    state["orders"][1]["allocations"][0]["fee_exact"] = "1"
    assert (
        lot_feedback(state, "b", NOW, "2026-11-10", NAV, None)["provisional_price_direction"]
        == "unknown"
    )
    state = ledger()
    state["lots"][0].pop("initial_cost_exact")
    assert lot_feedback(state, "b", NOW, "2026-11-10", NAV, None)[key] is None
    state = ledger()
    assert (
        lot_feedback(
            state, "b", NOW, "2026-11-10", dict(NAV, nav="0.8913333333333333333333333333"), None
        )["provisional_price_direction"]
        == "zero"
    )
    assert (
        lot_feedback(state, "b", NOW, "2026-11-10", dict(NAV, nav="0.5"), None)[
            "provisional_price_direction"
        ]
        == "negative"
    )
