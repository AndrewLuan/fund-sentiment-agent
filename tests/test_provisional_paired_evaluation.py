"""以合成账户核验双臂共同净值估值与缺失日期下的回撤边界。"""

from copy import deepcopy
from decimal import Decimal

import pytest
from test_provisional_comparison_policy import policy

from fund_research import paired_store, provisional_paired_store
from fund_research.provisional_paired_evaluation import evaluate_paired_snapshots


def identity(config=None):
    return provisional_paired_store._identity(config or policy(), "event", "a" * 64)


def accounts(ident):
    return {state["policy"]["arm"]: state for state in paired_store._states(ident)}


def observation(day, states, *, nav="1.0", fund="003096", nav_date=None):
    nav_date = nav_date or day
    return {
        "valuation_date": day,
        "observed_at": f"{day}T20:30:00+08:00",
        "coverage": {
            fund: {
                "status": "available",
                "nav_date": nav_date,
                "nav": nav,
                "observed_at": f"{day}T19:00:00+08:00",
                "source_sha256": "b" * 64,
            }
        },
        "accounts": deepcopy(states),
    }


def evaluate(ident, days, observations):
    return evaluate_paired_snapshots(
        identity=ident,
        expected_dates=days,
        observations=observations,
        as_of="2026-01-08T22:30:00+08:00",
    )


def test_shared_price_values_both_arms_and_drawdown_includes_initial_capital():
    ident = identity()
    states = accounts(ident)
    states["baseline"]["cash"] = "900"
    states["baseline"]["orders"] = [
        {
            "order_id": "buy-1",
            "fund_code": "003096",
            "side": "buy",
            "status": "confirmed",
            "execution_date": "2026-01-05",
            "submitted_at": "2026-01-02T20:30:00+08:00",
        }
    ]
    states["baseline"]["lots"] = [
        {
            "fund_code": "003096",
            "buy_order_id": "buy-1",
            "units": "100",
            "confirm_date": "2026-01-05",
            "available_date": "2026-01-05",
        }
    ]
    days = ["2026-01-05", "2026-01-06", "2026-01-07"]
    observations = [
        observation(days[0], states, nav="0.9"),
        observation(days[1], states, nav="1.1"),
        observation(days[2], states, nav="0.99"),
    ]
    result = evaluate(ident, days, observations)
    assert result["scope"] == "provisional_paired_simulation"
    assert result["input_authentication"] == "caller_supplied"
    assert result["corporate_action_coverage"] == "unknown"
    assert result["included_in_account_win_rate"] is False
    assert result["comparable_dates"] == 3
    assert Decimal(result["points"][0]["accounts"]["baseline"]["equity"]) == 990
    assert Decimal(result["latest"]["accounts"]["baseline"]["total_return"]) == Decimal("-0.001")
    assert Decimal(result["latest"]["excess_return"]) == Decimal("0.001")
    # 最高点 1010，随后回落到 999；起始本金 1000 也参与峰值计算。
    assert float(result["max_drawdown"]["baseline"]) == pytest.approx(11 / 1010)
    assert Decimal(result["max_drawdown"]["candidate"]) == 0
    assert result["completed_batch_verification"] == "unavailable"


def test_missing_fund_or_day_prevents_comparable_value_and_certified_drawdown():
    ident = identity()
    states = accounts(ident)
    days = ["2026-01-05", "2026-01-06", "2026-01-07"]
    first = observation(days[0], states)
    missing_price = observation(days[1], states)
    missing_price["coverage"]["003096"] = {"status": "missing"}
    result = evaluate(ident, days, [first, missing_price])
    assert [point["status"] for point in result["points"]] == ["comparable", "unknown", "unknown"]
    assert result["points"][1]["fund_reasons"] == {"003096": "fund_nav_unavailable"}
    assert result["latest"] is None
    assert result["max_drawdown"] is None
    assert Decimal(result["observed_drawdown_lower_bound"]["baseline"]) == 0
    assert result["unknown_dates"] == 2
    assert result["comparable_dates"] == 1


def test_fund_calendars_may_have_different_nav_dates_under_one_shared_snapshot():
    config = deepcopy(policy())
    config["funds"]["000002"] = deepcopy(config["funds"]["003096"])
    config["funds"]["000002"]["initial_budget"] = "500"
    config["funds"]["000002"]["rules"]["closed_dates"] = ["2026-01-07"]
    ident = identity(config)
    states = accounts(ident)
    row = observation("2026-01-07", states)
    second = observation("2026-01-07", states, fund="000002", nav_date="2026-01-06")
    row["coverage"].update(second["coverage"])
    result = evaluate(ident, ["2026-01-07"], [row])
    assert result["latest"]["status"] == "comparable"
    assert result["latest"]["nav_versions"]["000002"]["nav_date"] == "2026-01-06"
    assert Decimal(result["latest"]["accounts"]["candidate"]["equity"]) == 1500


def test_open_day_stale_nav_is_pending_and_intraday_previous_close_is_valid():
    ident = identity()
    states = accounts(ident)
    after_close = observation("2026-01-07", states, nav_date="2026-01-06")
    result = evaluate(ident, ["2026-01-07"], [after_close])
    assert result["points"][0]["status"] == "unknown"
    assert result["points"][0]["fund_reasons"] == {"003096": "fund_nav_pending"}
    assert result["max_drawdown"] is None
    before_close = deepcopy(after_close)
    before_close["observed_at"] = "2026-01-07T14:00:00+08:00"
    before_close["coverage"]["003096"]["observed_at"] = "2026-01-07T13:00:00+08:00"
    assert evaluate(ident, ["2026-01-07"], [before_close])["latest"]["status"] == "comparable"


@pytest.mark.parametrize(
    "lots, pending_units, expected_status",
    [
        ("100", "100", "comparable"),
        ("100", "1000", "unknown"),
        ("0", "1", "unknown"),
    ],
)
def test_pending_sells_must_fit_currently_available_shares(lots, pending_units, expected_status):
    ident = identity()
    states = accounts(ident)
    states["baseline"]["cash"] = "900"
    states["baseline"]["orders"] = [
        {
            "order_id": "buy-1",
            "fund_code": "003096",
            "side": "buy",
            "status": "confirmed",
            "execution_date": "2026-01-05",
            "submitted_at": "2026-01-02T20:30:00+08:00",
        },
        {
            "order_id": "sell-1",
            "fund_code": "003096",
            "side": "sell",
            "status": "pending",
            "execution_date": "2026-01-07",
            "submitted_at": "2026-01-06T20:00:00+08:00",
            "units": pending_units,
        },
    ]
    states["baseline"]["lots"] = [
        {
            "fund_code": "003096",
            "buy_order_id": "buy-1",
            "units": lots,
            "confirm_date": "2026-01-05",
            "available_date": "2026-01-05",
        }
    ]
    result = evaluate(ident, ["2026-01-06"], [observation("2026-01-06", states)])
    assert result["points"][0]["status"] == expected_status
    if expected_status == "unknown":
        assert "pending sell" in result["points"][0]["reasons"][0]


def test_pending_sell_cannot_use_shares_available_after_observation():
    ident = identity()
    states = accounts(ident)
    states["baseline"]["orders"] = [
        {
            "order_id": "buy-1",
            "fund_code": "003096",
            "side": "buy",
            "status": "confirmed",
            "execution_date": "2026-01-05",
            "submitted_at": "2026-01-02T20:30:00+08:00",
        },
        {
            "order_id": "sell-1",
            "fund_code": "003096",
            "side": "sell",
            "status": "pending",
            "execution_date": "2026-01-07",
            "submitted_at": "2026-01-06T20:00:00+08:00",
            "units": "1",
        },
    ]
    states["baseline"]["lots"] = [
        {
            "fund_code": "003096",
            "buy_order_id": "buy-1",
            "units": "100",
            "confirm_date": "2026-01-05",
            "available_date": "2026-01-07",
        }
    ]
    result = evaluate(ident, ["2026-01-06"], [observation("2026-01-06", states)])
    assert result["points"][0]["status"] == "unknown"
    assert "pending sell" in result["points"][0]["reasons"][0]


def test_pending_sell_must_have_available_shares_at_submission():
    ident = identity()
    states = accounts(ident)
    states["baseline"]["orders"] = [
        {
            "order_id": "buy-1",
            "fund_code": "003096",
            "side": "buy",
            "status": "confirmed",
            "execution_date": "2026-01-05",
            "submitted_at": "2026-01-02T20:30:00+08:00",
        },
        {
            "order_id": "sell-1",
            "fund_code": "003096",
            "side": "sell",
            "status": "pending",
            "execution_date": "2026-01-07",
            "submitted_at": "2026-01-05T20:00:00+08:00",
            "units": "1",
        },
    ]
    states["baseline"]["lots"] = [
        {
            "fund_code": "003096",
            "buy_order_id": "buy-1",
            "units": "100",
            "confirm_date": "2026-01-05",
            "available_date": "2026-01-06",
        }
    ]
    result = evaluate(ident, ["2026-01-06"], [observation("2026-01-06", states)])
    assert result["points"][0]["status"] == "unknown"
    assert "units available at submission" in result["points"][0]["reasons"][0]


@pytest.mark.parametrize("invalid", ["cash", "fees", "pending_buy", "pending_sale", "dividend"])
def test_negative_balances_and_unsettled_amounts_are_unknown(invalid):
    ident = identity()
    states = accounts(ident)
    state = states["baseline"]
    if invalid == "cash":
        state["cash"] = "-1"
    elif invalid == "fees":
        state["fees_paid"] = "NaN"
    elif invalid == "pending_buy":
        state["orders"] = [
            {
                "order_id": "buy-1",
                "fund_code": "003096",
                "side": "buy",
                "status": "pending",
                "execution_date": "2026-01-07",
                "submitted_at": "2026-01-06T20:00:00+08:00",
                "amount": "-100",
            }
        ]
    elif invalid == "pending_sale":
        state["orders"] = [
            {
                "order_id": "sell-1",
                "fund_code": "003096",
                "side": "sell",
                "status": "awaiting_payment",
                "execution_date": "2026-01-05",
                "submitted_at": "2026-01-02T20:00:00+08:00",
                "proceeds": "-100",
            }
        ]
    else:
        state["cash_dividends"] = [
            {
                "status": "receivable",
                "amount_exact": "-100",
                "event": {"fund_code": "003096", "ex_date": "2026-01-05"},
                "recognized_at": "2026-01-05T20:00:00+08:00",
            }
        ]
    result = evaluate(ident, ["2026-01-06"], [observation("2026-01-06", states)])
    assert result["points"][0]["status"] == "unknown"


def test_nav_observed_after_valuation_observation_is_unknown():
    ident = identity()
    row = observation("2026-01-06", accounts(ident))
    row["coverage"]["003096"]["observed_at"] = "2026-01-06T21:00:00+08:00"
    result = evaluate(ident, ["2026-01-06"], [row])
    assert result["points"][0]["status"] == "unknown"
    assert result["points"][0]["fund_reasons"] == {"003096": "fund_nav_invalid"}


@pytest.mark.parametrize("kind", ["duplicate", "more_than_bought"])
def test_buy_lot_identity_and_original_units_are_consistent(kind):
    ident = identity()
    states = accounts(ident)
    states["baseline"]["orders"] = [
        {
            "order_id": "buy-1",
            "fund_code": "003096",
            "side": "buy",
            "status": "confirmed",
            "execution_date": "2026-01-05",
            "submitted_at": "2026-01-02T20:30:00+08:00",
            "units": "100",
        }
    ]
    lot = {
        "fund_code": "003096",
        "buy_order_id": "buy-1",
        "units": "100" if kind == "duplicate" else "101",
        "confirm_date": "2026-01-05",
        "available_date": "2026-01-05",
    }
    states["baseline"]["lots"] = [lot, deepcopy(lot)] if kind == "duplicate" else [lot]
    result = evaluate(ident, ["2026-01-06"], [observation("2026-01-06", states)])
    assert result["points"][0]["status"] == "unknown"


@pytest.mark.parametrize(
    "kind",
    ["future_nav", "before_close", "foreign_account", "future_order", "stale_after_sell"],
)
def test_invalid_source_or_account_produces_unknown_point(kind):
    ident = identity()
    states = accounts(ident)
    row = observation("2026-01-06", states)
    if kind == "future_nav":
        row["coverage"]["003096"]["nav_date"] = "2026-01-07"
    elif kind == "before_close":
        row["coverage"]["003096"]["observed_at"] = "2026-01-06T14:59:00+08:00"
    elif kind == "foreign_account":
        row["accounts"]["candidate"]["account_id"] = "sentiment"
    elif kind == "future_order":
        row["accounts"]["baseline"]["orders"] = [
            {
                "order_id": "order",
                "fund_code": "003096",
                "side": "buy",
                "submitted_at": "2026-01-07T20:00:00+08:00",
                "status": "pending",
            }
        ]
    else:
        row["coverage"]["003096"]["nav_date"] = "2026-01-05"
        row["accounts"]["baseline"]["orders"] = [
            {
                "order_id": "sell",
                "fund_code": "003096",
                "side": "sell",
                "status": "paid",
                "execution_date": "2026-01-06",
                "submitted_at": "2026-01-05T20:00:00+08:00",
            }
        ]
    result = evaluate(ident, ["2026-01-06"], [row])
    assert result["points"][0]["status"] == "unknown"
    assert result["latest"] is None
    assert result["max_drawdown"] is None


def test_duplicate_dates_are_rejected_and_empty_data_are_not_success():
    ident = identity()
    row = observation("2026-01-06", accounts(ident))
    with pytest.raises(ValueError, match="duplicate"):
        evaluate(ident, ["2026-01-06"], [row, deepcopy(row)])
    empty = evaluate(ident, [], [])
    assert empty["latest"] is None
    assert empty["unknown_fraction"] is None
    assert empty["max_drawdown"] is None
