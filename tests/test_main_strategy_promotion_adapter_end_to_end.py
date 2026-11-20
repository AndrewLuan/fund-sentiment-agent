"""从真实形状合成账本验证主策略和配对终点的只读适配。"""

import socket
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pytest
from test_fixed_horizon_paired_executor import real_prepared_pair
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_paired_control import ticking_prepared as ticking_prepared

from fund_research import fixed_horizon_promotion_evaluator_binding as bindings
from fund_research import fixed_horizon_promotion_v2 as promotion
from fund_research import main_strategy_eligibility_v2 as eligibility
from fund_research import main_strategy_policy_v2 as plans
from fund_research import main_strategy_promotion_adapter as adapter
from fund_research import provisional_paired_lot_liquidation as liquidation
from fund_research import provisional_paired_refresh as refresh
from fund_research.paper import _offset


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic adapter attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


def test_main_plan_revalidates_actual_synthetic_paired_settlement(completed_run, monkeypatch):
    original = bindings.register_binding
    stored = {}

    def bind_and_freeze_main(live, path, *, promotion_id):
        result = original(live, path, promotion_id=promotion_id)
        assert result["status"] == "observed", result
        monkeypatch.setattr(bindings, "register_binding", original)
        paired = promotion.read_promotion(live, path, promotion_id)
        assert paired["status"] == "registered", paired
        content = paired["promotion"]
        fixed = content["fixed_policy"]
        rules = next(iter(live.funds.values())).rules
        start_day = _offset(date.fromisoformat(fixed["end_date"]), 15, rules)
        start = datetime.combine(
            start_day, time.fromisoformat(live.settings.forecast_time), ZoneInfo("Asia/Shanghai")
        )
        request = {
            "start_at": start.isoformat(),
            "end_at": (start + timedelta(days=30)).isoformat(),
            "promotion_id": promotion_id,
            "carrier_protocol_id": content["carrier_protocol_id"],
            "fixed_policy_id": content["fixed_policy_id"],
            "evaluation_binding_id": result["event"]["record_id"],
            "candidate": {
                "nav_method_id": fixed["nav_method_id"],
                "model_id": fixed["model_id"],
                "model_sha256": fixed["model_sha256"],
                "model_completion_sha256": content["evaluation"]["model_completion_sha256"],
                "holding_sessions": fixed["holding_sessions"],
                "minimum_probability": fixed["min_fixed_horizon_probability"],
                "unavailable_signal": fixed["unavailable_buy_fallback"],
            },
            "evaluation": {
                "min_opportunities": 2,
                "min_opportunity_dates": 1,
                "min_completed_per_arm": 1,
                "min_completed_dates_per_arm": 1,
                "min_excess_net_return": "0",
                "max_drawdown": "1",
                "max_single_loss": "1",
                "max_unknown_fraction": "0",
            },
            "risk": {
                "max_drawdown": "1",
                "max_single_loss": "1",
                "max_unknown_fraction": "0",
                "unavailable_evidence": "future_pause",
                "breach_action": "future_pause",
            },
        }
        main = plans.register_main_strategy_plan(live, request)
        assert main["registration_status"] == "observed", main
        stored["plan_id"] = main["event"]["record_id"]
        return result

    monkeypatch.setattr(bindings, "register_binding", bind_and_freeze_main)
    live, clock, initialized, _, _, rules = real_prepared_pair(
        completed_run,
        monkeypatch,
        generic_carrier=True,
        with_promotion=True,
        short_window=True,
        generic_version="v3",
    )
    path = initialized["paired_path"]
    assert (
        liquidation.liquidate_lots(live, path, protocol_id=initialized["protocol"]["protocol_id"])[
            "created_orders"
        ]
        == 3
    )
    target = _offset(clock[0].date(), 1, rules)
    for day in (
        target,
        _offset(target, 1, rules),
        _offset(target, rules.redemption_payment_sessions, rules),
    ):
        clock[0] = datetime.combine(day, time(20, 30), ZoneInfo("Asia/Shanghai"))
        refresh.refresh_paired(live, path, live._capture_refresh_history()[3])
    account = live.paper.report("sentiment", [])
    ledger_before = {path.name: path.read_bytes() for path in live.ledger.root.glob("*.jsonl")}
    _, binding_id = live._synthetic_v2_promotion
    result = adapter.evaluate_main_strategy(
        live, path, plan_id=stored["plan_id"], binding_id=binding_id
    )
    assert result["status"] == "eligible", result
    assert result["metrics"]["expected_opportunities"] == 2
    assert result["metrics"]["completed_by_arm"] == {"baseline": 2, "candidate": 1}
    assert all(row["status"] == "completed" for row in result["terminal"]["arms"].values())
    assert result["input_authentication"] == "local_controlled_records"
    assert result["opportunity_projection_input_authentication"] == "caller_supplied"
    assert result["adapter_frozen_before_comparison_authentication"] == "unknown"
    assert result["execution_authorized"] is False
    assert live.paper.report("sentiment", []) == account
    assert {
        path.name: path.read_bytes() for path in live.ledger.root.glob("*.jsonl")
    } == ledger_before
    recorded = eligibility.record_main_strategy_eligibility(
        live, path, plan_id=stored["plan_id"], binding_id=binding_id
    )
    assert recorded["status"] == "eligible", recorded
    assert recorded["execution_authorized"] is False
    assert (
        recorded["event"]["identity"]["evaluation"]["input_snapshot_sha256"]
        == result["input_snapshot_sha256"]
    )
    again = eligibility.read_main_strategy_eligibility(live, path, recorded["event"]["record_id"])
    assert again["status"] == "eligible", again
    assert live.paper.report("sentiment", []) == account
