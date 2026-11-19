"""验证固定策略前置占用在 guard 建立前阻止旧配对动作。"""

import socket

import pytest
from test_fixed_horizon_paired_auto_plan import setup_plan as setup_plan
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_paired_control import ticking_prepared as ticking_prepared

from fund_research import fixed_horizon_paired_guard as guard
from fund_research import provisional_comparison_registry as registry
from fund_research import provisional_paired_control as control
from fund_research import provisional_paired_daily as daily


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic test attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


def test_preplan_blocks_legacy_before_guard_is_created(setup_plan):
    live, _, carrier, _, reserve = setup_plan
    assert reserve()["status"] == "ready"
    registered = registry.register(live, carrier)
    initialized = control.initialize_comparison(live, carrier)
    path, protocol_id = initialized["paired_path"], registered["protocol_id"]
    assert not live.ledger._read(guard._CLAIMS)
    with daily._paired_database(path, live.clock) as (db, _, _):
        with pytest.raises(ValueError, match="blocks legacy"):
            guard.require_legacy_carrier(live, db, protocol_id)
    with pytest.raises(ValueError, match="blocks legacy"):
        daily.freeze_action(live, path, protocol_id=protocol_id, intent_id="i", prediction_id="p")
    assert not live.ledger._read(daily._EVENTS)
