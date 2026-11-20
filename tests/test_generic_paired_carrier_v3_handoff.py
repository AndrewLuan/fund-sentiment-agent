"""验证 v3 前置计划、受控账户与清算条款的离线交接。"""

import socket
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace

import pytest
from test_fixed_horizon_paired_auto_plan import setup_plan as setup_plan
from test_generic_paired_carrier_plan import generic_values
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_paired_control import ticking_prepared as ticking_prepared

from fund_research import fixed_horizon_paired_auto_plan as plans
from fund_research import fixed_horizon_paired_guard as guard
from fund_research import generic_paired_carrier_policy as models
from fund_research import paired_portfolio_protocol as directories
from fund_research import provisional_paired_control as control
from fund_research import provisional_paired_daily as daily
from fund_research import provisional_paired_evaluation as evaluation
from fund_research import provisional_paired_lot_liquidation as lots
from fund_research import provisional_trade_cases as cases


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic carrier test attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


def _exercise_handoff(setup_plan):
    live, previous, fixed = generic_values(setup_plan)
    initial = Decimal(str(live.settings.initial_cash))
    count = len(previous["funds"])
    amount = (initial / count).quantize(Decimal("0.01"))
    funds = deepcopy(previous["funds"])
    for item in funds.values():
        item["initial_budget"] = str(amount)
    fixed["funds"] = funds
    carrier = models.GenericPairedCarrierPolicyV3.model_validate(
        {
            **previous,
            "schema_version": "generic_paired_carrier_v3",
            "funds": funds,
            "fixed_template_sha256": directories._digest(fixed),
            "initial_cash": str(initial),
            "cash_reserve": str(initial - amount * count),
            "equal_sleeve_cap": str(amount),
        }
    ).model_dump(mode="json")
    if count == 3:
        assert Decimal(carrier["initial_cash"]) == Decimal("100000")
        assert Decimal(carrier["cash_reserve"]) == Decimal("0.01")
        assert {Decimal(fund["initial_budget"]) for fund in carrier["funds"].values()} == {
            Decimal("33333.33")
        }
    planned = plans.reserve_plan(
        live,
        carrier_policy=carrier,
        fixed_policy_template=fixed,
        executor_identity=guard.executor_identity(),
    )
    assert planned["status"] == "ready", planned
    initialized = control.initialize_comparison(live, carrier, preplan_id=planned["plan_id"])
    assert initialized["status"] == "ready"
    assert initialized["protocol"]["protocol"]["schema_version"] == "generic_paired_carrier_v3"
    assert {Decimal(row["initial_cash"]) for row in initialized["store"]["accounts"].values()} == {
        initial
    }
    protocol_id = initialized["protocol"]["protocol_id"]
    result = lots.register_lot_terms(live, protocol_id)
    assert result["status"] == "ready"
    assert lots.read_lot_terms(live, protocol_id)["status"] == "ready"
    assert evaluation._parse_policy(carrier).schema_version == "generic_paired_carrier_v3"
    with (
        live.lock,
        live.ledger.lock,
        cases._reserve_account(live) as reserved,
        daily._paired_database(initialized["paired_path"], live.clock) as (db, _, _),
    ):
        binding = control.verify_controlled_binding(
            live, initialized["paired_path"], protocol_id, reserved_account=reserved, db=db
        )
        assert binding["status"] == "ready"
        with pytest.raises(ValueError):
            guard.require_legacy_carrier(live, db, protocol_id)


def test_v3_preplan_control_terms_and_legacy_guard(setup_plan):
    _exercise_handoff(setup_plan)


def test_v3_three_fund_cash_reserve_end_to_end(tmp_path, monkeypatch):
    import test_fixed_horizon_paired_auto_plan as plan_fixtures
    import test_live
    import test_provisional_candidate_selection as candidate_fixtures
    import test_provisional_comparison_registry as registry_fixtures
    import test_provisional_paired_control as control_fixtures

    original = test_live.rig.__wrapped__

    def three_funds(path):
        live, clock, state = original(path)
        first = next(iter(live.funds.values()))
        third = first.model_copy(update={"code": "000003", "name": "000003", "user_code": "000003"})
        live.funds[third.code] = third
        live.settings = live.settings.model_copy(
            update={"fund_codes": [*live.settings.fund_codes, third]}
        )
        return live, clock, state

    with monkeypatch.context() as context:
        context.setattr(test_live, "rig", SimpleNamespace(__wrapped__=three_funds))
        completed = candidate_fixtures.completed_run.__wrapped__(tmp_path, monkeypatch)
    prior = registry_fixtures.prepared.__wrapped__(completed)
    ticking = control_fixtures.ticking_prepared.__wrapped__(prior)
    fixture = plan_fixtures.setup_plan.__wrapped__(ticking, monkeypatch)
    _exercise_handoff(fixture)


def test_three_equal_buy_debits_leave_one_cent(tmp_path):
    from test_generic_paired_carrier_v3_foundation import v3

    from fund_research.paper import PaperStore

    policy = v3()
    policy["initial_cash"] = "100000.00"
    policy["equal_sleeve_cap"] = "33333.33"
    for fund in policy["funds"].values():
        fund["initial_budget"] = "33333.33"
    policy = models.parse_generic_policy(policy).model_dump(mode="json")
    store = PaperStore(
        tmp_path / "standalone-sim.sqlite3",
        clock=lambda: datetime(2026, 11, 3, 12, tzinfo=timezone.utc),
    )
    store.create_account("synthetic", "Synthetic", policy["initial_cash"])
    for code, fund in policy["funds"].items():
        order = store.submit_order(
            "synthetic",
            f"buy-{code}",
            code,
            "buy",
            "2026-11-04",
            fund["rules"],
            amount=fund["initial_budget"],
        )
        assert Decimal(order["amount"]) == Decimal("33333.33")
    with store._connect() as db:
        state = store._load(db, "synthetic")
    assert Decimal(state["cash"]) == Decimal("0.01")
    assert len(state["orders"]) == 3
