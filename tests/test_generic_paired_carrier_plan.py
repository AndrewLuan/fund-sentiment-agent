"""验证无需旧模型的通用载体与真实前置计划交接。"""

import shutil
import socket

import pytest
from test_fixed_horizon_paired_auto_plan import setup_plan as setup_plan
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_paired_control import ticking_prepared as ticking_prepared

from fund_research import fixed_horizon_paired_auto_plan as plans
from fund_research import fixed_horizon_paired_guard as guard
from fund_research import fixed_horizon_paired_policy as fixed_policy
from fund_research import generic_paired_carrier_registry as generic
from fund_research import paired_portfolio_protocol as directories
from fund_research import provisional_comparison_registry as registry
from fund_research import provisional_model_registry as old_models
from fund_research import provisional_paired_control as control
from fund_research import provisional_paired_daily as daily
from fund_research import provisional_paired_store as store
from fund_research import provisional_trade_cases as trade_cases
from fund_research.generic_paired_carrier_policy import GenericPairedCarrierPolicy


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic carrier test attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


def generic_values(setup_plan):
    live, _, old, template, _ = setup_plan
    fixed = fixed_policy.FixedHorizonPairedPolicy.model_validate(
        {**template, "frozen_at": old["frozen_at"]}
    ).model_dump(mode="json", exclude={"frozen_at"})
    carrier = GenericPairedCarrierPolicy.model_validate(
        {
            "fixed_template_sha256": directories._digest(fixed),
            **{
                key: old[key]
                for key in (
                    "nav_method_id",
                    "frozen_at",
                    "start_at",
                    "end_date",
                    "funds",
                    "buy_threshold",
                    "sell_threshold",
                    "evaluation",
                )
            },
        }
    ).model_dump(mode="json")
    return live, carrier, fixed


def test_true_v2_preplan_registry_and_store_need_no_old_model(setup_plan):
    live, carrier, fixed = generic_values(setup_plan)
    for name in (old_models._NAME, old_models._RECEIPTS):
        (live.ledger.root / f"{name}.jsonl").unlink(missing_ok=True)
    shutil.rmtree(live.root / "provisional-trade-models", ignore_errors=True)
    assert not live.ledger._read(old_models._NAME)
    planned = plans.reserve_plan(
        live,
        carrier_policy=carrier,
        fixed_policy_template=fixed,
        executor_identity=guard.executor_identity(),
    )
    assert planned["status"] == "ready" and planned["event"]["schema"] == plans._SCHEMA_V2
    registered = generic.register_carrier(live, carrier, preplan_id=planned["plan_id"])
    assert registered["status"] == "ready", registered
    assert registered["current_model_status"] == "not_applicable"
    assert registered["preplan"]["plan_id"] == planned["plan_id"]
    assert "candidate_model_id" not in registered["protocol"]
    again = generic.register_carrier(live, carrier, preplan_id=planned["plan_id"])
    assert not again["created"] and again["protocol_id"] == registered["protocol_id"]
    initialized = control.initialize_comparison(live, carrier, preplan_id=planned["plan_id"])
    assert initialized["status"] == "ready"
    assert initialized["protocol"]["current_model_status"] == "not_applicable"
    with (
        live.lock,
        live.ledger.lock,
        trade_cases._reserve_account(live) as reserved,
        daily._paired_database(initialized["paired_path"], live.clock) as (db, _, _),
    ):
        binding = control.verify_controlled_binding(
            live,
            initialized["paired_path"],
            registered["protocol_id"],
            reserved_account=reserved,
            db=db,
        )
        assert binding["status"] == "ready"
        with pytest.raises(ValueError):
            guard.require_legacy_carrier(live, db, registered["protocol_id"])
    folder = live.root / "generic-store-test"
    folder.mkdir()
    account = store.initialize(
        folder / "carrier.sqlite3",
        protocol=registered["protocol"],
        protocol_event_id=registered["event_id"],
        protocol_event_sha256=registered["event_sha256"],
        clock=live.clock,
    )
    assert {state["policy"]["arm"] for state in account["accounts"].values()} == {
        "baseline",
        "candidate",
    }
    assert not live.ledger._read(old_models._NAME)


def test_v2_preplan_rejects_existing_v1_carrier_overlap(setup_plan):
    live, carrier, fixed = generic_values(setup_plan)
    old = registry.register(live, setup_plan[2])
    result = plans.reserve_plan(
        live,
        carrier_policy=carrier,
        fixed_policy_template=fixed,
        executor_identity=guard.executor_identity(),
    )
    assert result["status"] == "waiting"
    assert result["reason"] == "overlapping_carrier"
    assert result["protocol_id"] == old["protocol_id"]
