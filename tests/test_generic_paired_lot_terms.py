"""泛型载体逐批条款的离线写后观察与故障回归。"""

import shutil
import socket

import pytest
from test_fixed_horizon_paired_auto_plan import setup_plan as setup_plan
from test_generic_paired_carrier_plan import generic_values
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_paired_control import ticking_prepared as ticking_prepared

from fund_research import fixed_horizon_paired_auto_plan as plans
from fund_research import fixed_horizon_paired_guard as guard
from fund_research import generic_paired_carrier_registry as generic
from fund_research import provisional_model_registry as old_models
from fund_research import provisional_paired_control as control
from fund_research import provisional_paired_lot_liquidation as lot


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("network disabled")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


def carrier(setup_plan):
    live, policy, fixed = generic_values(setup_plan)
    for name in (old_models._NAME, old_models._RECEIPTS):
        (live.ledger.root / f"{name}.jsonl").unlink(missing_ok=True)
    shutil.rmtree(live.root / "provisional-trade-models", ignore_errors=True)
    plan = plans.reserve_plan(
        live,
        carrier_policy=policy,
        fixed_policy_template=fixed,
        executor_identity=guard.executor_identity(),
    )
    result = generic.register_carrier(live, policy, preplan_id=plan["plan_id"])
    control.initialize_comparison(live, policy, preplan_id=plan["plan_id"])
    return live, policy, result["protocol_id"]


def test_generic_lot_completion_and_repeat(setup_plan):
    live, _, protocol_id = carrier(setup_plan)
    result = lot.register_lot_terms(live, protocol_id)
    assert result["status"] == "ready"
    assert lot.read_lot_terms(live, protocol_id)["status"] == "ready"
    assert not lot.register_lot_terms(live, protocol_id)["created"]


@pytest.mark.parametrize("failure", ["receipt_append", "receipt_sync", "double_failure"])
def test_receipt_failure_never_recovers_as_ready(setup_plan, monkeypatch, failure):
    live, _, protocol_id = carrier(setup_plan)
    append, sync = live.ledger._append, control._sync

    def failing_append(name, row):
        if name == lot._RECEIPTS and failure == "receipt_append":
            append(name, row)
            raise OSError("after append")
        if name == lot._V2_UNCERTAIN and failure == "double_failure":
            raise OSError("uncertainty failure")
        return append(name, row)

    def failing_sync(ledger, name, check):
        if name == lot._RECEIPTS and failure in {"receipt_sync", "double_failure"}:
            raise OSError("receipt sync failure")
        return sync(ledger, name, check)

    with monkeypatch.context() as patch:
        patch.setattr(live.ledger, "_append", failing_append)
        patch.setattr(control, "_sync", failing_sync)
        with pytest.raises(OSError):
            lot.register_lot_terms(live, protocol_id)
    assert lot.read_lot_terms(live, protocol_id)["status"] == "unknown"
    assert lot.register_lot_terms(live, protocol_id)["status"] == "unknown"


def test_final_observation_append_and_uncertainty_both_fail_preserve_unknown_boundary(
    setup_plan, monkeypatch
):
    live, _, protocol_id = carrier(setup_plan)
    append = live.ledger._append

    def failing_append(name, row):
        if name == lot._V2_UNCERTAIN:
            raise OSError("uncertainty append failed")
        result = append(name, row)
        if name == lot._V2_OBS:
            raise OSError("observation already appended")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(live.ledger, "_append", failing_append)
        with pytest.raises(OSError, match="observation already appended"):
            lot.register_lot_terms(live, protocol_id)
    assert len(live.ledger._read(lot._V2_OBS)) == 1
    assert not live.ledger._read(lot._V2_UNCERTAIN)
    for result in (
        lot.read_lot_terms(live, protocol_id),
        lot.register_lot_terms(live, protocol_id),
    ):
        assert result["status"] == "ready"
        assert result["lot_terms_completion_durability_authentication"] == "unknown"
        assert result["lot_terms_prior_failure_resolution"] == "unknown"


def test_sync_crosses_start_is_unknown(setup_plan, monkeypatch):
    live, policy, protocol_id = carrier(setup_plan)
    clock = setup_plan[1]
    sync = control._sync

    def crossing(ledger, name, check):
        result = sync(ledger, name, check)
        if name == lot._RECEIPTS:
            from fund_research.paper import _instant

            clock[0] = _instant(policy["start_at"])
        return result

    with monkeypatch.context() as patch:
        patch.setattr(control, "_sync", crossing)
        with pytest.raises(ValueError, match="deadline"):
            lot.register_lot_terms(live, protocol_id)
    assert lot.read_lot_terms(live, protocol_id)["status"] == "unknown"


def test_missing_completion_observation_never_recreated(setup_plan):
    live, _, protocol_id = carrier(setup_plan)
    lot.register_lot_terms(live, protocol_id)
    (live.ledger.root / f"{lot._V2_OBS}.jsonl").unlink()
    assert lot.read_lot_terms(live, protocol_id)["status"] == "unknown"
    assert lot.register_lot_terms(live, protocol_id)["status"] == "unknown"
    assert not live.ledger._read(lot._V2_OBS)


def test_generic_two_lots_settle_when_disabled(setup_plan):
    from decimal import Decimal
    from pathlib import Path

    from test_provisional_paired_lot_liquidation import _two_buys
    from test_provisional_paired_refresh import _capture

    from fund_research import provisional_paired_refresh as refresh
    from fund_research import provisional_paired_store as paired

    live, _, protocol_id = carrier(setup_plan)
    lot.register_lot_terms(live, protocol_id)
    path = Path(live.root / "provisional-paired" / f"{protocol_id}.sqlite3")
    configured = (live, setup_plan[1], path, protocol_id)
    code = _two_buys(configured)
    first = lot.liquidate_lots(live, path, protocol_id=protocol_id)
    assert first["created_orders"] == 2
    assert first["lot_terms_completion_durability_authentication"] == "unknown"
    assert first["lot_terms_prior_failure_resolution"] == "unknown"
    live.settings = live.settings.model_copy(update={"enabled": False})
    for day in ("2026-05-26", "2026-05-27", "2026-05-28"):
        refresh.refresh_paired(live, path, _capture(configured, day))
    second = lot.liquidate_lots(live, path, protocol_id=protocol_id)
    assert second["created_orders"] == 2
    for day in ("2026-05-29", "2026-06-01", "2026-06-02"):
        refresh.refresh_paired(live, path, _capture(configured, day))
    final = lot.liquidate_lots(live, path, protocol_id=protocol_id)
    assert all(item["status"] == "completed" for item in final["funds"][code].values())
    assert all(
        all(Decimal(item["units"]) == 0 for item in state["lots"])
        for state in paired.inspect(path, clock=live.clock)["accounts"].values()
    )
