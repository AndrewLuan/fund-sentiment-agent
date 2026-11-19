"""固定期限案例审计的禁网合成边界。"""

import socket
from datetime import timedelta

import pytest
from test_fixed_horizon_paired_evidence import fixed as fixed
from test_fixed_horizon_paired_executor import execution as execution
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_liquidation_terms import controlled as controlled
from test_provisional_paired_control import ticking_prepared as ticking_prepared

from fund_research import fixed_horizon_paired_cases as fixed_cases
from fund_research import fixed_horizon_paired_executor as executor
from fund_research.paper import _instant


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic test attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


@pytest.fixture
def completed(execution, monkeypatch):
    live, _, path = execution
    executor.apply_fixed_action(live, path, policy_id="policy", action_id="action")
    original = fixed_cases.evidence._records
    carrier_id = __import__("pathlib").Path(path).stem
    now = _instant(live.clock())
    policies = original(live.ledger, now, fixed_cases.evidence._POLICIES, "", "")
    actions = original(live.ledger, now, fixed_cases.evidence._ACTIONS, "", "")
    policies[0]["policy-event"]["identity"]["carrier_protocol_id"] = carrier_id
    action = actions[0]["action-event"]
    action["recorded_at"] = action["identity"]["decision"]["observed_at"]
    actions[2]["action-event"]["observed_at"] = action["recorded_at"]
    actions[2]["action-event"]["final_sha256"] = "action-final"
    sync = {
        "event_id": "action-event",
        "final_sha256": "action-final",
        "observed_at": action["recorded_at"],
    }
    sync["sync_observation_sha256"] = fixed_cases.directories._digest(sync)
    read = live.ledger._read
    monkeypatch.setattr(
        live.ledger,
        "_read",
        lambda name: (
            [sync]
            if name == fixed_cases.evidence._ACTION_FINALS + "_sync_observations"
            else read(name)
        ),
    )
    monkeypatch.setattr(
        fixed_cases.evidence,
        "_records",
        lambda _l, _n, name, *_a: policies if name == fixed_cases.evidence._POLICIES else actions,
    )
    existing = fixed_cases.forecasts.verify_forecast_prediction(None, None)
    existing["persistence_observation"]["observed_at"] = (
        _instant(action["recorded_at"]) - timedelta(seconds=1)
    ).isoformat()
    monkeypatch.setattr(
        fixed_cases.forecasts, "verify_forecast_prediction", lambda *_a, **_k: existing
    )
    binding = {
        "status": "ready",
        "binding": {"sha256": "binding"},
        "plan": {},
        "plan_observation": {},
        "protocol": {"protocol_id": carrier_id},
    }
    monkeypatch.setattr(
        fixed_cases.guard.control, "verify_controlled_binding", lambda *_a, **_k: binding
    )
    return live, path


def test_audit_pending_fixed_order_and_unknown_boundaries(completed):
    live, path = completed
    result = fixed_cases.audit_fixed_paired_cases(live, path)
    assert result["lot_terms_completion_durability_authentication"] == "unknown"
    assert result["lot_terms_prior_failure_resolution"] == "unknown"
    assert set(result["arms"]) == {"baseline", "candidate"}
    assert (
        result["independent_time_authentication"]
        == result["price_source_authentication"]
        == "unknown"
    )
    for arm in result["arms"].values():
        assert arm["batches"][0]["status"] == "holding"
        assert arm["batches"][0]["buy_proof"]["kind"] == "fixed_daily"
        assert arm["cash_conservation"]["historical_decimal_context_authentication"] == "unknown"


def test_missing_fixed_completion_refuses_audit(completed):
    import sqlite3

    live, path = completed
    with sqlite3.connect(path) as db:
        db.execute(f"DELETE FROM {executor._COMPLETIONS}")
    with pytest.raises(ValueError, match="action proof unavailable"):
        fixed_cases.audit_fixed_paired_cases(live, path)


def test_action_sync_observed_after_advice_is_rejected(completed):
    live, path = completed
    sync = live.ledger._read(fixed_cases.evidence._ACTION_FINALS + "_sync_observations")[0]
    sync["observed_at"] = "2026-04-27T20:12:00+08:00"
    sync["sync_observation_sha256"] = fixed_cases.directories._digest(
        {k: v for k, v in sync.items() if k != "sync_observation_sha256"}
    )
    with pytest.raises(ValueError, match="advice predates action sync observation"):
        fixed_cases.audit_fixed_paired_cases(live, path)


def test_action_sync_change_between_capture_and_locked_check_is_rejected(completed):
    live, path = completed
    with live.lock, live.ledger.lock, fixed_cases.directories._pinned_root(live.ledger) as check:
        capture = fixed_cases.capture_fixed_paired(live, path)
        original = live.ledger._read
        altered = [
            dict(capture["action_sync_observations"][0], sync_observation_sha256="different")
        ]
        live.ledger._read = lambda name: (
            altered
            if name == fixed_cases.evidence._ACTION_FINALS + "_sync_observations"
            else original(name)
        )
        try:
            with (
                fixed_cases.evidence._reserve(live, capture["model_event"]) as (reserved, _),
                fixed_cases.daily._paired_database(path, live.clock) as (db, view, _),
            ):
                binding = fixed_cases.guard.control.verify_controlled_binding(
                    live, path, capture["carrier_id"], reserved_account=reserved, db=db
                )
                with pytest.raises(ValueError, match="sync observations changed"):
                    fixed_cases.verify_fixed_paired_locked(
                        live, db, view, binding, capture, live.clock(), check
                    )
        finally:
            live.ledger._read = original


@pytest.mark.parametrize(
    "generic_carrier", [False, True], ids=["legacy-carrier", "generic-carrier"]
)
def test_real_v2_liquidation_and_terminal(completed_run, monkeypatch, generic_carrier):
    """实际同一合成会话，只有 READY AST 判定按 fixture 假设。"""
    from datetime import date, datetime, timedelta
    from zoneinfo import ZoneInfo

    from test_fixed_horizon_paired_executor import real_prepared_pair

    from fund_research import provisional_paired_lot_liquidation as liquidation
    from fund_research import provisional_paired_refresh as refresh
    from fund_research import provisional_paired_terminal_evaluation as terminal
    from fund_research.paper import _offset

    live, clock, initialized, plan, fetch, rules = real_prepared_pair(
        completed_run, monkeypatch, generic_carrier=generic_carrier, with_promotion=generic_carrier
    )
    if generic_carrier:
        assert initialized["protocol"]["protocol"]["schema_version"] == "generic_paired_carrier_v2"
        assert initialized["protocol"]["current_model_status"] == "not_applicable"
    path = initialized["paired_path"]
    initial = fixed_cases.audit_fixed_paired_cases(live, path)
    assert initial["scope"] == "fixed_horizon_paired_simulation"
    assert any(
        batch["status"] == "holding" for arm in initial["arms"].values() for batch in arm["batches"]
    )

    def capped_fetch(code):
        frame = fetch(code).copy()
        frame["unit_nav"] = frame["unit_nav"].clip(lower=0.1)
        return frame

    live.fetcher = capped_fetch
    clock[0] = datetime.combine(
        date.fromisoformat(plan["protocol"]["end_date"]) + timedelta(days=1),
        datetime.min.time(),
        ZoneInfo("Asia/Shanghai"),
    ) + timedelta(hours=20, minutes=30)
    result = liquidation.liquidate_lots(
        live, path, protocol_id=initialized["protocol"]["protocol_id"]
    )
    assert result["created_orders"] >= 1
    target = _offset(clock[0].date(), 1, rules)
    payment = _offset(target, rules.redemption_payment_sessions, rules)
    for day in (target, _offset(target, 1, rules), payment):
        clock[0] = datetime.combine(
            day, datetime.min.time(), ZoneInfo("Asia/Shanghai")
        ) + timedelta(hours=20, minutes=30)
        refresh.refresh_paired(live, path, live._capture_refresh_history()[3])
    result = fixed_cases.audit_fixed_paired_cases(live, path)
    assert all(
        batch["status"] == "completed"
        for arm in result["arms"].values()
        for batch in arm["batches"]
    )
    assert any(
        proof["kind"] == "liquidation_v2"
        for arm in result["arms"].values()
        for batch in arm["batches"]
        for proof in batch["order_proofs"]
    )
    outcome = terminal.evaluate_paired_terminal(live, path)
    assert outcome["status"] == "observed", outcome
    assert all(arm["status"] == "completed" for arm in outcome["arms"].values())
    assert outcome["liquidation_version"] == "v2"
    assert outcome["independent_time_authentication"] == "unknown"
    from decimal import Decimal

    from fund_research import provisional_paired_store as paired

    assert Decimal(outcome["candidate_minus_baseline_net_profit"]) == 0
    assert Decimal(outcome["candidate_minus_baseline_net_return"]) == 0
    factor = Decimal(50 if generic_carrier else 1)
    for arm in outcome["arms"].values():
        expected_profit = (
            "26069.5187165775347593582888" if generic_carrier else "521.390374331550695187165775"
        )
        assert Decimal(arm["net_profit"]) == Decimal(expected_profit)
        if generic_carrier:
            assert Decimal(arm["ledger_batch_profit"]) == Decimal("26069.51871657753475935828876")
            assert Decimal(arm["cash_rounding_adjustment"]) == Decimal("4e-23")
            assert arm["historical_decimal_context_authentication"] == "unknown"
        assert Decimal(arm["fees_paid"]) == 0
        assert arm["completed_buy_batches"] == 1
    states = paired.inspect(path, clock=live.clock)["accounts"]
    for state in states.values():
        assert Decimal(state["initial_cash"]) == Decimal("2000") * factor
        sells = [order for order in state["orders"] if order["side"] == "sell"]
        assert len(sells) == 1 and sells[0]["status"] == "paid"
        assert Decimal(sells[0]["nav"]) == Decimal("2.8449999999999998")
        expected_proceeds = (
            "76069.51871657753475935828876" if generic_carrier else "1521.390374331550695187165775"
        )
        assert Decimal(sells[0]["proceeds"]) == Decimal(expected_proceeds)
    if generic_carrier:
        from fund_research import fixed_horizon_promotion_v2_evaluation as promotion

        promotion_id, binding_id = live._synthetic_v2_promotion
        report = promotion.evaluate_promotion(
            live, path, promotion_id=promotion_id, binding_id=binding_id
        )
        assert report["status"] == "waiting", report
        assert report["reasons"] == ["valuation_coverage_threshold_unmet"]
        assert report["opportunity_coverage"]["expected_opportunities"] > 2
        assert (
            sum(
                row["status"] == "verified"
                for row in report["opportunity_coverage"]["opportunities"]
            )
            == 2
        )
        assert any(
            row["status"] == "missing" for row in report["opportunity_coverage"]["opportunities"]
        )
        assert report["execution_authorized"] is False


@pytest.mark.parametrize(("minimum", "expected"), [("0", "eligible"), ("0.9", "threshold_unmet")])
def test_complete_v2_window_evaluates_frozen_return_threshold(
    completed_run, monkeypatch, minimum, expected
):
    import json
    from datetime import datetime, timedelta
    from decimal import Decimal
    from zoneinfo import ZoneInfo

    from test_fixed_horizon_paired_executor import real_prepared_pair

    from fund_research import fixed_horizon_promotion_v2_evaluation as evaluation
    from fund_research import provisional_paired_lot_liquidation as liquidation
    from fund_research import provisional_paired_refresh as refresh
    from fund_research.paper import _offset

    live, clock, initialized, _, _, rules = real_prepared_pair(
        completed_run,
        monkeypatch,
        generic_carrier=True,
        with_promotion=True,
        short_window=True,
        min_excess=minimum,
    )
    path = initialized["paired_path"]
    liquidation_result = liquidation.liquidate_lots(
        live, path, protocol_id=initialized["protocol"]["protocol_id"]
    )
    assert liquidation_result["created_orders"] == 3
    target = _offset(clock[0].date(), 1, rules)
    for day in (
        target,
        _offset(target, 1, rules),
        _offset(target, rules.redemption_payment_sessions, rules),
    ):
        clock[0] = datetime.combine(
            day, datetime.min.time(), ZoneInfo("Asia/Shanghai")
        ) + timedelta(hours=20, minutes=30)
        refresh.refresh_paired(live, path, live._capture_refresh_history()[3])
    promotion_id, binding_id = live._synthetic_v2_promotion
    result = evaluation.evaluate_promotion(
        live, path, promotion_id=promotion_id, binding_id=binding_id
    )
    assert result["status"] == expected, json.dumps(result, ensure_ascii=False, indent=2)
    assert result["input_authentication"] == "local_controlled_records"
    assert result["metrics"]["expected_opportunities"] == 2
    assert result["metrics"]["valid_opportunities"] == 2
    assert Decimal(result["metrics"]["opportunity_unknown_fraction"]) == 0
    assert result["metrics"]["completed_by_arm"] == {"baseline": 2, "candidate": 1}
    assert Decimal(result["metrics"]["excess_net_return"]) > 0
    assert all(Decimal(arm["fees_paid"]) == 0 for arm in result["terminal"]["arms"].values())
    assert all(arm["status"] == "completed" for arm in result["terminal"]["arms"].values())
    assert result["execution_authorized"] is False
