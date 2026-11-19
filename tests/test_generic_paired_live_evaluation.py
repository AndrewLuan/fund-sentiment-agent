"""禁网验证通用 v2 载体的共同净值评价及身份边界。"""

import socket
from datetime import timedelta

import pytest
from test_fixed_horizon_paired_auto_plan import setup_plan as setup_plan
from test_generic_paired_carrier_refresh import initialized_v2 as initialized_v2
from test_generic_paired_carrier_refresh import prepared_v2 as prepared_v2
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_paired_control import ticking_prepared as ticking_prepared

from fund_research import provisional_paired_evaluation as evaluation
from fund_research import provisional_paired_live_evaluation as live_evaluation
from fund_research import provisional_paired_refresh as refresh
from fund_research import provisional_paired_store as store


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic paired evaluation attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


def test_generic_v2_evaluation_uses_bound_shared_batch(prepared_v2, setup_plan):
    live, initialized, batch = prepared_v2
    path = initialized["paired_path"]
    saved = refresh.refresh_paired(live, path, batch)
    before = store.inspect(path, clock=live.clock)["accounts"]
    setup_plan[1][0] += timedelta(days=1)
    result = live_evaluation.evaluate_saved_paired(live, path)
    assert result["protocol_id"] == initialized["protocol"]["protocol_id"]
    assert result["input_authentication"] == "local_controlled_records"
    point = next(row for row in result["points"] if row["valuation_date"] == "2026-05-19")
    assert point["saved_batch_id"] == saved["batch_id"]
    assert point["status"] == "comparable"
    assert set(point["nav_provenance"]) == set(live.funds)
    assert store.inspect(path, clock=live.clock)["accounts"] == before


def test_generic_v2_evaluation_rejects_changed_identity(initialized_v2):
    live, initialized = initialized_v2
    view = store.inspect(initialized["paired_path"], clock=live.clock)
    identity = view["identity"]
    parsed, states = evaluation._identity(identity)
    assert parsed.schema_version == "generic_paired_carrier_v2"
    assert {state["policy"]["arm"] for state in states} == {"baseline", "candidate"}
    damaged = {**identity, "protocol": {**identity["protocol"], "extra": "changed"}}
    with pytest.raises(ValueError):
        evaluation._identity(damaged)
