"""用真实形状的临时账本测试 V3；仅执行器 READY/身份为显式合成替代。"""

import hashlib
import json
import socket
from contextlib import contextmanager
from datetime import date, datetime, time, timedelta
from time import perf_counter
from zoneinfo import ZoneInfo

import pytest
from test_fixed_horizon_paired_executor import real_prepared_pair
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_paired_control import ticking_prepared as ticking_prepared

from fund_research import fixed_horizon_promotion_evaluator_binding as bindings
from fund_research import fixed_horizon_promotion_v2 as promotion
from fund_research import main_strategy_eligibility_v3 as eligibility
from fund_research import main_strategy_policy_v3 as plans
from fund_research import main_strategy_promotion_adapter_v3 as adapter
from fund_research import provisional_paired_lot_liquidation as liquidation
from fund_research import provisional_paired_refresh as refresh
from fund_research.paper import _offset


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic v3 chain attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


@contextmanager
def synthetic_phase(name):
    started = perf_counter()
    try:
        yield
    finally:
        print(
            f"synthetic_phase name={name} elapsed_seconds={perf_counter() - started:.3f}",
            flush=True,
        )


@pytest.fixture
def prepared_v3_qualified(completed_run, monkeypatch):
    """真实账本和源码契约；仅以测试替身放行尚未完成的 READY 门槛。"""
    from fund_research import main_strategy_atomic_executor as executor
    from fund_research import main_strategy_atomic_guard as guard
    from fund_research import main_strategy_rolling_action as rolling

    source_identity = plans._source()
    monkeypatch.setattr(plans, "_LEGACY_INTERLOCK_READY", True)
    monkeypatch.setattr(plans, "_source", lambda: source_identity)
    monkeypatch.setattr(
        plans, "_ready_source", lambda path, *_: hashlib.sha256(path.read_bytes()).hexdigest()
    )
    monkeypatch.setattr(executor, "MAIN_STRATEGY_EXECUTOR_READY", True)
    monkeypatch.setattr(guard, "MAIN_STRATEGY_GUARD_READY", True)
    monkeypatch.setattr(rolling, "MAIN_STRATEGY_ROLLING_READY", True)
    original_binding = bindings.register_binding
    stored = {}

    def bind_and_freeze_main(live, path, *, promotion_id):
        result = original_binding(live, path, promotion_id=promotion_id)
        assert result["status"] == "observed", result
        monkeypatch.setattr(bindings, "register_binding", original_binding)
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
            "minimum_buy_amount": "1.00",
            "signal_rule": {"mode": "disabled_baseline"},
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
        with synthetic_phase("v3_plan_registration"):
            main = plans.register_main_strategy_plan(live, request)
        assert main["registration_status"] == "observed", main
        assert (
            main["event"]["identity"]["implementation_identity"]["history_contract"]["schema"]
            == "main_strategy_v3_history_contract_v1"
        )
        assert main["execution_authorized"] is False
        stored["plan_id"] = main["event"]["record_id"]
        return result

    monkeypatch.setattr(bindings, "register_binding", bind_and_freeze_main)
    with synthetic_phase("pair_setup_and_actions"):
        live, clock, initialized, _, _, rules = real_prepared_pair(
            completed_run,
            monkeypatch,
            generic_carrier=True,
            with_promotion=True,
            short_window=True,
            generic_version="v3",
        )
    path = initialized["paired_path"]
    with synthetic_phase("liquidation_orders"):
        assert (
            liquidation.liquidate_lots(
                live, path, protocol_id=initialized["protocol"]["protocol_id"]
            )["created_orders"]
            == 3
        )
    target = _offset(clock[0].date(), 1, rules)
    for day in (
        target,
        _offset(target, 1, rules),
        _offset(target, rules.redemption_payment_sessions, rules),
    ):
        clock[0] = datetime.combine(day, time(20, 30), ZoneInfo("Asia/Shanghai"))
        with synthetic_phase(f"refresh_{day.isoformat()}"):
            refresh.refresh_paired(live, path, live._capture_refresh_history()[3])
    before = live.paper.report("sentiment", [])
    _, binding_id = live._synthetic_v2_promotion
    with synthetic_phase("v3_adapter_evaluation"):
        result = adapter.evaluate_main_strategy(
            live, path, plan_id=stored["plan_id"], binding_id=binding_id
        )
    assert result["status"] == "eligible", result
    assert result["metrics"]["expected_opportunities"] == 2
    assert result["metrics"]["completed_by_arm"] == {"baseline": 2, "candidate": 1}
    assert result["candidate_signal_activation"] == "disabled_baseline"
    assert result["execution_authorized"] is False
    with synthetic_phase("v3_eligibility_record"):
        recorded = eligibility.record_main_strategy_eligibility(
            live, path, plan_id=stored["plan_id"], binding_id=binding_id
        )
    evidence_paths = [
        live.ledger.root / f"{name}.jsonl"
        for name in (
            eligibility._EVENTS,
            eligibility._OBSERVATIONS,
            eligibility._FINALS,
            eligibility._FINALS + "_sync_observations",
        )
    ]
    if all(path.exists() for path in evidence_paths):
        instants = [path.stat().st_mtime_ns for path in evidence_paths]
        for label, left, right in zip(
            ("event_to_observation", "observation_to_final", "final_to_sync"),
            instants[:-1],
            instants[1:],
            strict=True,
        ):
            print(
                f"synthetic_ledger_interval name={label} seconds={(right - left) / 1e9:.3f}",
                flush=True,
            )
    assert recorded["status"] == "eligible", recorded
    assert recorded["execution_authorized"] is False
    assert (
        recorded["event"]["identity"]["evaluation"]["input_snapshot_sha256"]
        == result["input_snapshot_sha256"]
    )
    recovery_path = live.root.parents[1] / "synthetic-v3-recovery.json"
    recovery_path.write_text(
        json.dumps(
            {
                "scope": "offline_synthetic_only",
                "project_root": str(live.root.parents[1]),
                "settings": live.settings.model_dump(mode="json"),
                "funds": {code: fund.model_dump(mode="json") for code, fund in live.funds.items()},
                "clock": clock[0].isoformat(),
                "plan_id": stored["plan_id"],
                "plan_source": source_identity,
                "eligibility_id": recorded["event"]["record_id"],
                "paired_path": str(path),
            },
            ensure_ascii=False,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(f"synthetic_recovery_manifest={recovery_path}", flush=True)
    with synthetic_phase("v3_eligibility_read"):
        again = eligibility.read_main_strategy_eligibility(
            live, path, recorded["event"]["record_id"]
        )
    assert again["status"] == "eligible", again
    assert live.paper.report("sentiment", []) == before
    return live, clock, initialized, stored["plan_id"], recorded, path


def test_v3_synthetic_registration_paired_settlement_and_eligibility(prepared_v3_qualified):
    live, _, _, _, recorded, _ = prepared_v3_qualified
    assert recorded["status"] == "eligible"
    assert live.paper.report("sentiment", []) is not None
