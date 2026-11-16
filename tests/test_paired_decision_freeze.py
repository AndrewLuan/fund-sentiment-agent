"""以纯合成账户与预测验证配对建议草案。"""

from copy import deepcopy

import pytest
from test_paired_portfolio_protocol import protocol

from fund_research import paired_action_registry
from fund_research.paired_decision_freeze import build_cohort_draft
from fund_research.paired_portfolio_protocol import _digest


def inputs():
    config = protocol()
    observations = {}
    for code in config["funds"]:
        observations[code] = dict(
            fund_code=code,
            prediction_id="p" + code,
            target_nav_date="2027-01-04",
            information_cutoff="2027-01-02T12:40:00Z",
            issued_at="2027-01-02T12:41:00Z",
            deadline="2027-01-02T12:45:00Z",
            mode="forward",
            late=False,
            p_up=0.55,
            net_profit_probability=0.6,
            net_profit_prediction_id="p" + code,
            net_profit_model_id="declared",
            net_profit_observed_at="2027-01-02T12:42:00Z",
            source="synthetic",
        )
    states = {
        arm: dict(
            account_id=arm, captured_at="2027-01-02T12:43:00Z", cash="3000", orders=[], lots=[]
        )
        for arm in ("baseline", "candidate")
    }
    rules = {}
    for arm in states:
        params = paired_action_registry._parameters(
            arm, 0.55, 0.45, 0.6 if arm == "candidate" else None
        )
        identity = dict(parameters=params, source_sha256=paired_action_registry._LOADED_SOURCE)
        event = dict(
            event_id="synthetic-" + arm,
            rule_id=_digest(identity),
            identity=identity,
            recorded_at="2027-01-01T00:00:00Z",
            status="committed",
        )
        event["event_sha256"] = _digest(event)
        rules[arm] = event
        config[f"{arm}_action_rule"] = dict(identity=event["rule_id"], sha256=event["event_sha256"])
    return config, observations, states, rules


def draft(data):
    return build_cohort_draft(*data, as_of="2027-01-02T12:44:00Z")


def test_deterministic_complete_scope_and_separate_arms():
    data = inputs()
    before = deepcopy(data)
    result = draft(data)
    assert result == draft(data) and data == before
    assert (
        not result["execution_authorized"]
        and result["identity_status"] == "caller_declared_unverified"
    )
    assert len(result["funds"]) == 3
    assert all(
        f["arms"]["baseline"]["action"] == f["arms"]["candidate"]["action"] == "buy"
        for f in result["funds"]
    )
    assert result["funds"][0]["observation"]["source"] == "synthetic"


def test_unknown_q_does_not_affect_sell_or_hold():
    data = inputs()
    codes = sorted(data[0]["funds"])
    data[1][codes[0]]["net_profit_probability"] = None
    data[1][codes[1]].update(p_up=0.45)
    del data[1][codes[1]]["net_profit_observed_at"]
    data[1][codes[2]].update(p_up=0.5)
    result = draft(data)
    rows = {r["fund_code"]: r for r in result["funds"]}
    assert rows[codes[0]]["arms"]["candidate"]["action"] == "unknown"
    assert rows[codes[0]]["arms"]["baseline"]["action"] == "buy"
    assert rows[codes[1]]["arms"]["candidate"]["action"] == "sell"
    assert rows[codes[2]]["arms"]["candidate"]["action"] == "hold"


def test_independent_cash_holdings_and_pending():
    data = inputs()
    codes = sorted(data[0]["funds"])
    data[2]["baseline"]["cash"] = "1"
    data[2]["candidate"]["lots"] = [
        dict(
            fund_code=codes[0],
            units="2",
            confirm_date="2027-01-01",
            available_date="2027-01-01",
            buy_order_id="old",
            initial_units_exact="2",
        )
    ]
    data[2]["candidate"]["orders"] = [
        dict(fund_code=codes[1], status="pending", submitted_at="2027-01-02T12:42:00Z"),
        dict(
            order_id="old",
            fund_code=codes[0],
            side="buy",
            status="confirmed",
            units="2",
            execution_date="2026-12-31",
            confirm_date="2027-01-01",
            submitted_at="2026-12-30T00:00:00Z",
            nav_observed_at="2026-12-31T00:00:00Z",
            executed_recorded_at="2026-12-31T01:00:00Z",
            confirmed_recorded_at="2027-01-01T01:00:00Z",
        ),
    ]
    rows = {r["fund_code"]: r for r in draft(data)["funds"]}
    assert rows[codes[0]]["arms"]["baseline"]["reason"] == "insufficient_cash"
    assert rows[codes[0]]["arms"]["candidate"]["reason"] == "already_holding"
    assert rows[codes[1]]["arms"]["candidate"]["action"] == "unknown"


def test_missing_late_future_and_scope():
    data = inputs()
    codes = sorted(data[0]["funds"])
    del data[1][codes[0]]
    data[1][codes[1]]["deadline"] = "2027-01-02T12:43:59Z"
    data[2]["candidate"]["captured_at"] = "2027-01-02T12:46:00Z"
    rows = {r["fund_code"]: r for r in draft(data)["funds"]}
    assert all(x["action"] == "unknown" for x in rows[codes[0]]["arms"].values())
    assert all(x["action"] == "unknown" for x in rows[codes[1]]["arms"].values())
    assert rows[codes[2]]["arms"]["candidate"]["action"] == "unknown"
    data[2]["candidate"]["account_id"] = "baseline"
    with pytest.raises(ValueError, match="distinct"):
        draft(data)


def test_shared_cash_reserved_in_fixed_fund_order():
    data = inputs()
    data[2]["baseline"]["cash"] = "1000"
    decisions = [row["arms"]["baseline"] for row in draft(data)["funds"]]
    assert [row["status"] for row in decisions] == ["draft", "blocked", "blocked"]
    assert [row["reason"] for row in decisions[1:]] == ["insufficient_cash", "insufficient_cash"]


def test_cutoff_and_target_session_are_enforced():
    data = inputs()
    data[0]["observation_cutoff"] = "08:00:00"
    assert all(r["arms"]["baseline"]["action"] == "unknown" for r in draft(data)["funds"])
    data = inputs()
    for row in data[1].values():
        row["target_nav_date"] = "2027-01-05"
    assert all("next open session" in r["arms"]["baseline"]["reason"] for r in draft(data)["funds"])


@pytest.mark.parametrize("status", ["awaiting_payment", "cancelled", "future_status"])
def test_nonfinal_orders_block(status):
    data = inputs()
    code = sorted(data[0]["funds"])[0]
    data[2]["candidate"]["orders"] = [
        dict(fund_code=code, status=status, submitted_at="2027-01-01T00:00:00Z")
    ]
    row = draft(data)["funds"][0]["arms"]["candidate"]
    assert row["action"] == "unknown" and "pending" in row["reason"]


def test_rule_parameters_tamper_and_future_state_rejected():
    data = inputs()
    data[3]["baseline"]["identity"]["parameters"]["buy_threshold"] = 0.99
    assert all(r["arms"]["baseline"]["action"] == "unknown" for r in draft(data)["funds"])
    data = inputs()
    code = sorted(data[0]["funds"])[0]
    data[2]["candidate"]["orders"] = [
        dict(
            fund_code=code,
            status="confirmed",
            submitted_at="2027-01-01T00:00:00Z",
            nav_observed_at="2027-01-01T01:00:00Z",
            executed_recorded_at="2027-01-01T02:00:00Z",
            confirmed_recorded_at="2099-01-01T00:00:00Z",
        )
    ]
    assert "future" in draft(data)["funds"][0]["arms"]["candidate"]["reason"]


def test_closed_fund_blocks_intent():
    data = inputs()
    code = sorted(data[0]["funds"])[0]
    data[0]["funds"][code]["rules"]["subscription_allowed"] = False
    item = draft(data)["funds"][0]["arms"]["baseline"]
    assert item["status"] == "blocked" and item["reason"] == "transaction_closed"


def test_same_day_confirmed_order_and_future_lot_rejected():
    data = inputs()
    code = sorted(data[0]["funds"])[0]
    order = dict(
        order_id="old",
        fund_code=code,
        side="buy",
        status="confirmed",
        units="2",
        execution_date="2026-12-31",
        confirm_date="2027-01-02",
        submitted_at="2027-01-02T00:00:00Z",
        nav_observed_at="2027-01-02T01:00:00Z",
        executed_recorded_at="2027-01-02T02:00:00Z",
        confirmed_recorded_at="2027-01-02T03:00:00Z",
    )
    data[2]["candidate"]["orders"] = [order]
    assert draft(data)["funds"][0]["arms"]["candidate"]["action"] == "unknown"
    order["submitted_at"] = "2027-01-01T00:00:00Z"
    data[2]["candidate"]["lots"] = [
        dict(
            fund_code=code,
            units="2",
            confirm_date="2027-01-02",
            available_date="2027-01-02",
            buy_order_id="old",
            initial_units_exact="2",
            created_at="2099-01-01T00:00:00Z",
        )
    ]
    assert "future lot" in draft(data)["funds"][0]["arms"]["candidate"]["reason"]


def history_with_partial_sale():
    data = inputs()
    code = sorted(data[0]["funds"])[0]
    buy = dict(
        order_id="b1",
        fund_code=code,
        side="buy",
        status="confirmed",
        units="10",
        execution_date="2026-12-29",
        confirm_date="2026-12-30",
        submitted_at="2026-12-28T00:00:00Z",
        nav_observed_at="2026-12-29T08:00:00Z",
        executed_recorded_at="2026-12-29T09:00:00Z",
        confirmed_recorded_at="2026-12-30T09:00:00Z",
    )
    sale = dict(
        order_id="s1",
        fund_code=code,
        side="sell",
        status="paid",
        units="3",
        execution_date="2026-12-31",
        submitted_at="2026-12-30T10:00:00Z",
        nav_observed_at="2026-12-31T08:00:00Z",
        executed_recorded_at="2026-12-31T09:00:00Z",
        confirmed_recorded_at="2027-01-01T09:00:00Z",
        paid_recorded_at="2027-01-01T10:00:00Z",
        allocation_policy="fifo_decimal28_half_even_v1",
        allocations=[dict(buy_order_id="b1", units_exact="3")],
    )
    lot = dict(
        lot_id="l1",
        buy_order_id="b1",
        fund_code=code,
        units="7",
        initial_units_exact="10",
        confirm_date="2026-12-30",
        available_date="2026-12-30",
    )
    data[2]["candidate"]["orders"] = [buy, sale]
    data[2]["candidate"]["lots"] = [lot]
    return data


def test_partial_sale_lot_conservation():
    row = draft(history_with_partial_sale())["funds"][0]["arms"]["candidate"]
    assert row["status"] == "blocked" and row["reason"] == "already_holding"
    assert row["units_exact"] == "7"


@pytest.mark.parametrize(
    "damage",
    [
        "duplicate_source",
        "duplicate_lot_id",
        "early_available",
        "excess_units",
        "missing_allocation",
        "bad_allocation",
        "target_execution",
    ],
)
def test_invalid_lot_or_sale_is_unknown(damage):
    data = history_with_partial_sale()
    state = data[2]["candidate"]
    if damage == "duplicate_source":
        state["lots"].append(deepcopy(state["lots"][0]))
        state["lots"][-1]["lot_id"] = "l2"
    elif damage == "duplicate_lot_id":
        other = deepcopy(state["lots"][0])
        other.update(fund_code=sorted(data[0]["funds"])[1], buy_order_id="other")
        state["lots"].append(other)
    elif damage == "early_available":
        state["lots"][0]["available_date"] = "2026-12-29"
    elif damage == "excess_units":
        state["lots"][0]["units"] = "11"
    elif damage == "missing_allocation":
        del state["orders"][1]["allocations"]
    elif damage == "bad_allocation":
        state["orders"][1]["allocations"][0]["units_exact"] = "2"
    else:
        state["orders"][1]["execution_date"] = "2027-01-04"
    row = draft(data)["funds"][0]["arms"]["candidate"]
    assert row["status"] == "unknown" and row["action"] == "unknown"


def two_lot_sale():
    data = history_with_partial_sale()
    state = data[2]["candidate"]
    buy = deepcopy(state["orders"][0])
    buy.update(order_id="b2", units="10")
    second = deepcopy(state["lots"][0])
    second.update(
        lot_id="l2",
        buy_order_id="b2",
        units="10",
        initial_units_exact="10",
        available_date="2026-12-30",
    )
    state["lots"][0]["available_date"] = "2026-12-30"
    state["orders"].insert(1, buy)
    state["lots"].append(second)
    return data


def test_fifo_uses_first_eligible_lot():
    data = two_lot_sale()
    result = draft(data)["funds"][0]["arms"]["candidate"]
    assert result["status"] == "blocked" and result["units_exact"] == "17"
    state = data[2]["candidate"]
    state["orders"][2]["allocations"][0]["buy_order_id"] = "b2"
    state["lots"][0]["units"] = "10"
    state["lots"][1]["units"] = "7"
    result = draft(data)["funds"][0]["arms"]["candidate"]
    assert result["status"] == "unknown" and "FIFO" in result["reason"]


def test_unavailable_older_lot_is_skipped():
    data = two_lot_sale()
    state = data[2]["candidate"]
    state["lots"][0]["available_date"] = "2026-12-31"
    state["orders"][2]["allocations"][0]["buy_order_id"] = "b2"
    state["lots"][0]["units"] = "10"
    state["lots"][1]["units"] = "7"
    result = draft(data)["funds"][0]["arms"]["candidate"]
    assert result["status"] == "blocked" and result["units_exact"] == "17"


def test_real_rule_registration_projection_builds_same_draft(tmp_path):
    from datetime import datetime, timezone

    from fund_research.ledger import Ledger

    ledger = Ledger(tmp_path, clock=lambda: datetime(2027, 1, 1, tzinfo=timezone.utc))
    data = inputs()
    for arm in ("baseline", "candidate"):
        kwargs = dict(role=arm, buy_threshold=0.55, sell_threshold=0.45)
        if arm == "candidate":
            kwargs["min_net_profit_probability"] = 0.6
        event = paired_action_registry.register(ledger, **kwargs)
        assert event["created"] and event["durability_receipt"]
        data[3][arm] = event
        data[0][f"{arm}_action_rule"] = dict(
            identity=event["rule_id"], sha256=event["event_sha256"]
        )
    first = draft(data)
    assert all(
        f["arms"]["baseline"]["action"] == f["arms"]["candidate"]["action"] == "buy"
        for f in first["funds"]
    )
    assert (
        first["identity_status"] == "caller_declared_unverified"
        and not first["execution_authorized"]
    )
    for arm in ("baseline", "candidate"):
        kwargs = dict(role=arm, buy_threshold=0.55, sell_threshold=0.45)
        if arm == "candidate":
            kwargs["min_net_profit_probability"] = 0.6
        data[3][arm] = paired_action_registry.register(ledger, **kwargs)
        assert not data[3][arm]["created"]
    assert draft(data) == first
