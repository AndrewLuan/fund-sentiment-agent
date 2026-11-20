"""离线验证通用 v2 载体使用共同净值批次推进。"""

import socket
import sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from test_fixed_horizon_paired_auto_plan import setup_plan as setup_plan
from test_generic_paired_carrier_plan import generic_values
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_paired_control import ticking_prepared as ticking_prepared
from test_provisional_paired_liquidation import _buy
from test_provisional_paired_refresh import _capture

from fund_research import fixed_horizon_paired_auto_plan as plans
from fund_research import fixed_horizon_paired_guard as guard
from fund_research import generic_paired_carrier_registry as generic
from fund_research import provisional_paired_control as control
from fund_research import provisional_paired_refresh as refresh
from fund_research import provisional_paired_store as paired


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic v2 refresh attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


@pytest.fixture
def initialized_v2(setup_plan):
    live, carrier, fixed = generic_values(setup_plan)
    preplan = plans.reserve_plan(
        live,
        carrier_policy=carrier,
        fixed_policy_template=fixed,
        executor_identity=guard.executor_identity(),
    )
    assert preplan["status"] == "ready"
    initialized = control.initialize_comparison(live, carrier, preplan_id=preplan["plan_id"])
    return live, initialized


@pytest.fixture
def prepared_v2(initialized_v2, setup_plan):
    live, initialized = initialized_v2
    clock = setup_plan[1]
    clock[0] = datetime(2026, 5, 19, 20, 30, tzinfo=ZoneInfo("Asia/Shanghai"))

    def fetch(code):
        dates = pd.bdate_range(end=clock[0].date(), periods=25)
        return pd.DataFrame(
            {
                "fund_code": code,
                "nav_date": dates,
                "unit_nav": [1 + i * 0.01 for i in range(len(dates))],
                "observed_at": clock[0].isoformat(),
                "source": "synthetic",
            }
        )

    live.fetcher = fetch
    batch = live._capture_refresh_history()[3]
    return live, initialized, batch


def test_v2_shared_refresh_reuses_batch_when_disabled(initialized_v2, setup_plan):
    live, initialized = initialized_v2
    # 同一个净值批次推进事前已提交的两臂模拟买单。
    clock = setup_plan[1]
    configured = (live, clock, initialized["paired_path"], initialized["protocol"]["protocol_id"])
    _buy(configured)
    batch = _capture(configured, "2026-05-19")
    live.settings = live.settings.model_copy(update={"enabled": False})
    first = refresh.refresh_paired(live, initialized["paired_path"], batch)
    assert first["created"]
    assert first["coverage_complete"], first["coverage_reasons"]
    assert set(first["accounts"]) == {"baseline", "candidate"}
    assert first["protocol_id"] == initialized["protocol"]["protocol_id"]
    assert all(state["orders"][0]["status"] == "executed" for state in first["accounts"].values())
    assert refresh.refresh_paired(live, initialized["paired_path"], batch) == {
        **first,
        "created": False,
    }
    confirmed = refresh.refresh_paired(
        live, initialized["paired_path"], _capture(configured, "2026-05-20")
    )
    assert all(
        state["orders"][0]["status"] == "confirmed" for state in confirmed["accounts"].values()
    )


@pytest.mark.parametrize("status", ["changed", "unknown", None])
def test_v2_refresh_requires_verified_source_status(status):
    binding = {
        "protocol": {
            "protocol": {"schema_version": "generic_paired_carrier_v2"},
            "status": "ready",
            "preplan_status": "verified",
            "current_method_status": "matching",
        }
    }
    if status is not None:
        binding["protocol"]["current_source_status"] = status
    with pytest.raises(ValueError, match="historical proof unavailable"):
        refresh._require_historical_binding(binding)


@pytest.mark.parametrize("stage", ["before_refresh", "before_commit"])
def test_v2_source_change_refuses_writes_and_rolls_back(prepared_v2, monkeypatch, stage):
    live, initialized, batch = prepared_v2
    path = initialized["paired_path"]
    before = paired.inspect(path, clock=live.clock)["accounts"]
    original = control.verify_controlled_binding
    calls = []

    def verify(*args, **kwargs):
        calls.append(1)
        if stage == "before_commit" and len(calls) == 2:
            monkeypatch.setattr(generic, "_source", lambda: "f" * 64)
        return original(*args, **kwargs)

    if stage == "before_refresh":
        monkeypatch.setattr(generic, "_source", lambda: "f" * 64)
    monkeypatch.setattr(control, "verify_controlled_binding", verify)
    with pytest.raises(ValueError, match="historical proof unavailable"):
        refresh.refresh_paired(live, path, batch)
    assert len(calls) == (1 if stage == "before_refresh" else 2)
    assert paired.inspect(path, clock=live.clock)["accounts"] == before
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM paired_valuation_batches").fetchone()[0] == 0


def test_v2_refresh_rejects_missing_completion_observation(prepared_v2):
    live, initialized, batch = prepared_v2
    (live.ledger.root / f"{generic._ACKS}.jsonl").unlink()
    with pytest.raises(ValueError, match="protocol proof invalid"):
        refresh.refresh_paired(live, initialized["paired_path"], batch)


@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_v2_refresh_rejects_unverifiable_preplan(prepared_v2, damage):
    live, initialized, batch = prepared_v2
    path = live.ledger.root / f"{plans._EVENTS}.jsonl"
    if damage == "missing":
        path.unlink()
    else:
        path.write_text("{broken json\n")
    with pytest.raises(ValueError):
        refresh.refresh_paired(live, initialized["paired_path"], batch)
    with sqlite3.connect(initialized["paired_path"]) as db:
        assert db.execute("SELECT COUNT(*) FROM paired_valuation_batches").fetchone()[0] == 0


def _adoption_binding_standin(monkeypatch, live, initialized):
    """以显式替身模拟上层绑定，净值批次和双账户事务使用实际临时库。"""
    from fund_research import paid_shadow_adoption_carrier as adoption

    path = initialized["paired_path"]
    identity = paired.inspect(path, clock=live.clock)["identity_sha256"]
    protocol_id = initialized["protocol"]["protocol_id"]
    binding = {
        "status": "locally_recorded",
        "account_path": path,
        "carrier_identity_sha256": identity,
        "carrier_protocol_id": protocol_id,
        "event": {"identity": {"plan_id": "plan"}},
    }
    monkeypatch.setattr(adoption, "read_carrier_for_settlement", lambda *_: binding)
    return adoption, binding


def test_adoption_binding_refreshes_and_confirms_existing_orders(
    initialized_v2, setup_plan, monkeypatch
):
    live, initialized = initialized_v2
    clock = setup_plan[1]
    configured = (live, clock, initialized["paired_path"], initialized["protocol"]["protocol_id"])
    _buy(configured)
    _adoption_binding_standin(monkeypatch, live, initialized)
    batch = _capture(configured, "2026-05-19")
    first = refresh.refresh_adoption_paired(live, "binding", batch)
    assert first["created"]
    assert all(state["orders"][0]["status"] == "executed" for state in first["accounts"].values())
    assert refresh.refresh_adoption_paired(live, "binding", batch) == {**first, "created": False}
    confirmed = refresh.refresh_adoption_paired(live, "binding", _capture(configured, "2026-05-20"))
    assert all(
        state["orders"][0]["status"] == "confirmed" for state in confirmed["accounts"].values()
    )


def test_adoption_binding_change_before_commit_rolls_back(initialized_v2, setup_plan, monkeypatch):
    live, initialized = initialized_v2
    clock = setup_plan[1]
    path = initialized["paired_path"]
    configured = (live, clock, path, initialized["protocol"]["protocol_id"])
    _buy(configured)
    adoption, binding = _adoption_binding_standin(monkeypatch, live, initialized)
    batch = _capture(configured, "2026-05-19")
    before = paired.inspect(path, clock=live.clock)["accounts"]
    calls = []

    def changing(*_):
        calls.append(1)
        return binding if len(calls) < 3 else {"status": "unknown"}

    monkeypatch.setattr(adoption, "read_carrier_for_settlement", changing)
    with pytest.raises(ValueError, match="adoption paired binding unavailable"):
        refresh.refresh_adoption_paired(live, "binding", batch)
    assert paired.inspect(path, clock=live.clock)["accounts"] == before
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM paired_valuation_batches").fetchone()[0] == 0


def test_real_adoption_binding_settles_after_disable_and_source_change(
    initialized_v2, setup_plan, monkeypatch
):
    """通用载体及采用绑定真实登记；仅历史研究评价采用合成替身。"""
    from datetime import timedelta

    from fund_research import paid_shadow_adoption_carrier as adoption
    from fund_research import paid_shadow_adoption_carrier_plan as adoption_plans

    live, initialized = initialized_v2
    clock = setup_plan[1]
    generic_carrier = initialized["protocol"]
    start = generic_carrier["protocol"]["start_at"]
    old = {
        "model_id": "d" * 64,
        "horizon_protocol_id": "e" * 64,
        "action": "buy",
        "target": "paid_buy_net_profit",
        "fund_codes": sorted(live.funds),
        "forecast_start_time": "20:30",
        "start_at": (clock[0] - timedelta(days=4)).isoformat(),
        "end_at": (clock[0] - timedelta(days=2)).isoformat(),
    }
    archived = {
        "status": "locally_recorded",
        "event": {
            "event_id": "synthetic-archive",
            "event_sha256": "c" * 64,
            "identity": {"fund_code": "buy", "target_date": start, "policy_id": "policy"},
        },
    }
    monkeypatch.setattr(adoption_plans.archives, "read_assessment", lambda *_: archived)
    monkeypatch.setattr(
        adoption_plans.policies,
        "read_policy",
        lambda *_: {"status": "locally_recorded", "event": {"identity": {"plan": old}}},
    )
    live.ledger._append(
        adoption_plans.archives._EVENTS[2] + "_sync_observations",
        {"event_id": "synthetic-archive", "observed_at": live.clock().isoformat()},
    )
    plan = adoption_plans.register_plan(
        live, generic_carrier["protocol_id"], {"buy": "archive", "sell": None}
    )
    assert plan["status"] == "locally_recorded", plan
    bound = adoption.initialize(live, plan["plan_id"])
    assert bound["status"] == "locally_recorded", bound
    configured = (live, clock, bound["account_path"], generic_carrier["protocol_id"])
    _buy(configured)
    live.settings = live.settings.model_copy(update={"enabled": False})
    monkeypatch.setattr(adoption, "_source", lambda: {"changed": "source"})
    assert adoption.read_carrier(live, bound["binding_id"])["status"] == "unknown"
    batch = _capture(configured, "2026-05-19")
    executed = refresh.refresh_adoption_paired(live, bound["binding_id"], batch)
    assert all(
        state["orders"][0]["status"] == "executed" for state in executed["accounts"].values()
    )
    assert (
        executed["settlement_binding"]["research_archive_proofs"]
        == "not_revalidated_for_settlement"
    )
    confirmed = refresh.refresh_adoption_paired(
        live, bound["binding_id"], _capture(configured, "2026-05-20")
    )
    assert all(
        state["orders"][0]["status"] == "confirmed" for state in confirmed["accounts"].values()
    )
