"""使用合成账户与报告验证逐建议只读关联。"""

from copy import deepcopy

from fund_research.advice_daily_view import build_advice_view


def fixture():
    def intent(request, action):
        return dict(
            request_id=request,
            fund_code="000001",
            prediction_id="p" + request,
            action=action,
            execution_date="2026-01-04" if action == "sell" else "2026-01-02",
        )

    buy = dict(
        order_id="b",
        fund_code="000001",
        side="buy",
        prediction_id="p1",
        execution_date="2026-01-02",
        rules={},
        amount="100",
        status="confirmed",
    )
    sell = dict(
        order_id="s",
        fund_code="000001",
        side="sell",
        prediction_id="p2",
        execution_date="2026-01-04",
        rules={},
        amount=None,
        status="paid",
        units="5",
        allocations=[
            dict(
                buy_order_id="b",
                units_exact="5",
                gross_exact="6",
                fee_exact="0",
                net_exact="6",
                allocated_cost_exact="5",
            )
        ],
    )

    def req(name, order):
        return dict(
            request=name,
            order_id=order["order_id"],
            payload={
                k: order.get(k)
                for k in (
                    "fund_code",
                    "side",
                    "prediction_id",
                    "execution_date",
                    "rules",
                    "amount",
                    "units",
                )
            },
        )

    view = dict(
        state=dict(
            account_id="frequency",
            policy={},
            advices=[
                dict(
                    intent=intent("1", "buy"),
                    status="submitted",
                    result=dict(status="submitted", order_id="b"),
                ),
                dict(
                    intent=intent("2", "sell"),
                    status="submitted",
                    result=dict(status="submitted", order_id="s"),
                ),
                dict(intent=intent("3", "hold"), status="skipped"),
                dict(intent=intent("4", "buy"), status="blocked", reason="closed"),
            ],
            orders=[buy, sell],
        ),
        requests=[req("1", buy), req("2", sell)],
    )
    obs = dict(
        account_id="frequency",
        verified=True,
        captured_at="2026-01-05T00:00:00Z",
        result=dict(
            account_id="frequency",
            buy_order_id="b",
            valuation_date="2026-01-04",
            nav=dict(nav_date="2026-01-04", observed_at="2026-01-04T16:00:00+08:00"),
            provisional_price_direction="positive",
            final_profit_exact=None,
            reasons=["coverage_unknown"],
        ),
    )
    shadow = dict(
        id="scenario",
        account_id="frequency",
        fund_code="000001",
        status="submitted",
        assumptions=dict(intent=intent("2", "sell"), sell_assumption={"units": "5", "cost": "5"}),
    )
    sell_obs = dict(
        account_id="scenario",
        verified=True,
        result=dict(
            initial_holding_id="i",
            valuation_date="2026-01-04",
            initial_assumption={"cost": "5"},
            price_reasons=["coverage_unknown"],
        ),
    )
    return {"frequency": view}, dict(
        daily_supervision=dict(
            enabled=True, strategy=[obs], shadow=[], shadow_sell=[sell_obs], errors=[]
        ),
        shadow=dict(scenarios=[shadow]),
    )


def test_buy_sell_hold_blocked_and_shadow_remain_distinct():
    views, report = fixture()
    before = deepcopy((views, report))
    result = build_advice_view(views, report)
    buy, sell, hold, blocked = result["strategy"]
    assert (
        buy["order"]["order_id"] == "b"
        and buy["observations"][0]["result"]["nav"]["nav_date"] == "2026-01-04"
    )
    assert (
        sell["buy_lot_allocations"][0]["allocated_cost_exact"] == "5"
        and sell["observations"][0]["result"]["final_profit_exact"] is None
    )
    assert hold["action"] == "hold" and hold["status"] == "skipped" and not hold["reasons"]
    assert blocked["advice_status"] == "blocked" and blocked["order"] is None
    assert result["shadow"][0]["assumptions"]["sell_assumption"]["units"] == "5"
    assert result["shadow"][0]["observations"][0]["result"]["price_reasons"] == ["coverage_unknown"]
    assert (views, report) == before


def test_mismatch_is_unknown_and_duplicate_advice_preserved():
    views, report = fixture()
    views["frequency"]["requests"][0]["payload"]["amount"] = "999"
    views["frequency"]["state"]["advices"].append(
        deepcopy(views["frequency"]["state"]["advices"][0])
    )
    result = build_advice_view(views, report)
    assert len(result["strategy"]) == 5
    assert (
        result["strategy"][0]["order"] is None
        and "order_identity_mismatch" in result["strategy"][0]["reasons"]
    )


def test_sell_identity_and_allocation_errors_are_unknown():
    for kind in ("request_units", "nan_units", "units_total", "money", "date"):
        views, report = fixture()
        sell = views["frequency"]["state"]["orders"][1]
        if kind == "request_units":
            views["frequency"]["requests"][1]["payload"]["units"] = "999"
        elif kind == "nan_units":
            sell["allocations"][0]["units_exact"] = "NaN"
        elif kind == "units_total":
            sell["allocations"][0]["units_exact"] = "4"
        elif kind == "money":
            sell["allocations"][0]["net_exact"] = "7"
        else:
            views["frequency"]["state"]["advices"][1]["intent"]["execution_date"] = "2026-01-05"
        item = build_advice_view(views, report)["strategy"][1]
        assert item["status"] == "unknown" and item["order"] is None
        assert not item["observations"]


def test_missing_database_diagnostic_links_each_advice_and_overrides_scenario():
    from fund_research.shadow import scenario_identity

    views, report = fixture()
    intent = views["frequency"]["state"]["advices"][0]["intent"]
    identity = scenario_identity("frequency", intent["request_id"], "v1")
    report["shadow"]["missing_database_diagnostics"] = [
        {
            "cycle_sha256": "a" * 64,
            "frozen_config": {"version": "v1"},
            "intents": [{"account_id": "frequency", "intent": intent, "status": "unknown"}],
            "reason": "shadow_database_unavailable",
        }
    ]
    report["shadow"]["scenarios"].append({"id": identity, "status": "submitted"})
    result = build_advice_view(views, report)
    row = next(x for x in result["shadow"] if x["scenario_id"] == identity)
    assert row["status"] == "unknown" and row["cycle_sha256"] == "a" * 64
    assert result["strategy"][0]["shadow_statuses"][0]["detail"] == "shadow_database_unavailable"
    report["shadow"]["missing_database_diagnostics"].append(
        deepcopy(report["shadow"]["missing_database_diagnostics"][0])
    )
    import pytest

    with pytest.raises(ValueError, match="duplicate"):
        build_advice_view(views, report)


def test_missing_diagnostic_rejects_tampering():
    import pytest

    views, report = fixture()
    intent = views["frequency"]["state"]["advices"][0]["intent"]
    base = {
        "cycle_sha256": "a" * 64,
        "frozen_config": {"version": "v1"},
        "intents": [{"account_id": "frequency", "intent": deepcopy(intent), "status": "unknown"}],
        "reason": "shadow_database_unavailable",
    }
    for mutation in ("hash", "reason", "status", "date"):
        item = deepcopy(base)
        if mutation == "hash":
            item["cycle_sha256"] = "bad"
        elif mutation == "reason":
            item["reason"] = "other"
        elif mutation == "status":
            item["intents"][0]["status"] = "submitted"
        else:
            item["intents"][0]["intent"]["execution_date"] = "2026-01-09"
        report["shadow"]["missing_database_diagnostics"] = [item]
        with pytest.raises(ValueError):
            build_advice_view(views, report)


def test_shadow_reverse_lookup_is_account_scoped_and_ambiguous_is_unknown():
    from fund_research.shadow import scenario_identity

    views, report = fixture()
    second = deepcopy(views["frequency"])
    second["state"]["account_id"] = "sentiment"
    views["sentiment"] = second
    scenario = {
        "id": scenario_identity("sentiment", "1", "v1"),
        "account_id": "sentiment",
        "fund_code": "000001",
        "status": "expired_unsubmitted",
        "frozen_config": {"version": "v1"},
        "assumptions": {},
    }
    report["shadow"] = {"scenarios": [scenario]}
    result = build_advice_view(views, report)
    frequency = next(
        x for x in result["strategy"] if x["account_id"] == "frequency" and x["request_id"] == "1"
    )
    sentiment = next(
        x for x in result["strategy"] if x["account_id"] == "sentiment" and x["request_id"] == "1"
    )
    assert frequency["shadow_statuses"] == []
    assert sentiment["shadow_statuses"][0]["status"] == "expired_unsubmitted"
    assert "missing_database_diagnostics" not in report["shadow"]
    second["state"]["advices"].append(deepcopy(second["state"]["advices"][0]))
    row = build_advice_view(views, report)["shadow"][0]
    assert row["status"] == "unknown" and row["request_id"] is None
    second["state"]["advices"] = []
    row = build_advice_view(views, report)["shadow"][0]
    assert row["status"] == "unknown" and row["request_id"] is None
