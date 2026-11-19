# 功能概述：用合成账户和净值验证只读协议发现、时段分类及待结算状态。
# 主要职责：检查库缺失、依赖变化、损坏、禁用配置及读取过程的查询锁和无写入属性。
# 代码库关系：复用受控协议、候选模型、逐日动作和共同净值测试 fixture，调用
# provisional_paired_discovery；所有账本、数据库和模型均位于 pytest 临时目录。

import json
import socket
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_paired_control import ticking_prepared as ticking_prepared
from test_provisional_paired_daily import setup as setup
from test_provisional_paired_refresh import _capture, _order

from fund_research import provisional_comparison_registry as registry
from fund_research import provisional_paired_control as control
from fund_research import provisional_paired_discovery as discovery
from fund_research import provisional_paired_refresh as refresh


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic discovery attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


def _files(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_registered_without_database_is_discovered_without_creating_it(ticking_prepared):
    live, clock, _, _, policy = ticking_prepared
    registered = registry.register(live, policy)
    before = _files(live.root)
    result = discovery.discover_paired_comparisons(live)
    assert result["registry_status"] == "valid"
    assert len(result["protocols"]) == 1
    entry = result["protocols"][0]
    assert entry["protocol_id"] == registered["protocol_id"]
    assert entry["nav_method_id"] == policy["nav_method_id"]
    assert entry["candidate_model_id"] == policy["candidate_model_id"]
    assert entry["window_status"] == "before_start"
    assert entry["store_status"] == "missing"
    assert entry["settlement_status"] == "unknown"
    assert entry["dependencies"]["records"] == "verified"
    assert not Path(entry["paired_path"]).exists()
    assert _files(live.root) == before
    clock[0] = datetime.fromisoformat(policy["start_at"])
    assert discovery.discover_paired_comparisons(live)["protocols"][0]["window_status"] == "active"


def test_disabled_existing_account_and_window_boundaries(ticking_prepared):
    live, clock, _, _, policy = ticking_prepared
    initialized = control.initialize_comparison(live, policy)
    live.settings = live.settings.model_copy(update={"enabled": False})
    before = _files(live.root)
    result = discovery.discover_paired_comparisons(live)
    entry = result["protocols"][0]
    assert result["forward_enabled"] is False
    assert entry["protocol_id"] == initialized["protocol"]["protocol_id"]
    assert entry["store_status"] == "verified"
    assert entry["binding_status"] == "ready"
    assert entry["settlement_status"] == "clear"
    assert set(entry["accounts"]) == {"baseline", "candidate"}
    assert _files(live.root) == before
    clock[0] = datetime.fromisoformat(policy["start_at"])
    assert discovery.discover_paired_comparisons(live)["protocols"][0]["window_status"] == "active"
    clock[0] = datetime.fromisoformat(policy["end_date"] + "T23:59:59+08:00")
    assert discovery.discover_paired_comparisons(live)["protocols"][0]["window_status"] == "active"
    clock[0] += timedelta(seconds=1)
    assert discovery.discover_paired_comparisons(live)["protocols"][0]["window_status"] == "ended"


def test_ended_protocol_still_reports_existing_pending_orders(setup):
    live, clock, _, protocol, *_ = setup
    _order(setup)
    clock[0] = datetime.fromisoformat(protocol["protocol"]["end_date"] + "T00:00:00+08:00")
    clock[0] += timedelta(days=1)
    entry = discovery.discover_paired_comparisons(live)["protocols"][0]
    assert entry["window_status"] == "ended"
    assert entry["store_status"] == "verified"
    assert entry["settlement_status"] == "pending"
    assert entry["accounts"]["baseline"]["pending_orders"] == 1
    assert entry["accounts"]["candidate"]["pending_orders"] == 1


def test_open_positions_remain_outstanding_after_buy_confirmation(setup):
    live, clock, path, protocol, *_ = setup
    _order(setup)
    refresh.refresh_paired(live, path, _capture(setup, "2026-05-19"))
    refresh.refresh_paired(live, path, _capture(setup, "2026-05-20"))
    clock[0] = datetime.fromisoformat(protocol["protocol"]["end_date"] + "T00:00:00+08:00")
    clock[0] += timedelta(days=1)
    entry = discovery.discover_paired_comparisons(live)["protocols"][0]
    assert entry["window_status"] == "ended"
    assert entry["settlement_status"] == "pending"
    assert all(value["pending_orders"] == 0 for value in entry["accounts"].values())
    assert all(value["open_lots"] == 1 for value in entry["accounts"].values())


def test_multiple_protocols_keep_individual_store_states(ticking_prepared):
    live, _, _, _, policy = ticking_prepared
    initialized = control.initialize_comparison(live, policy)
    second = registry.register(live, {**policy, "policy_name": "second_synthetic_protocol"})
    result = discovery.discover_paired_comparisons(live)
    entries = {item["protocol_id"]: item for item in result["protocols"]}
    assert set(entries) == {initialized["protocol"]["protocol_id"], second["protocol_id"]}
    assert entries[initialized["protocol"]["protocol_id"]]["store_status"] == "verified"
    assert entries[second["protocol_id"]]["store_status"] == "missing"


def test_changed_dependencies_and_damaged_store_are_visible(ticking_prepared):
    live, _, _, model, policy = ticking_prepared
    initialized = control.initialize_comparison(live, policy)
    (live.root / "provisional-trade-models" / f"{model['model_sha256']}.bin").unlink()
    live.funds.pop(next(iter(live.funds)))
    entry = discovery.discover_paired_comparisons(live)["protocols"][0]
    assert entry["dependencies"]["configuration"] == "changed"
    assert entry["dependencies"]["model"] == "unavailable"
    assert entry["store_status"] == "verified"
    assert entry["binding_status"] == "unavailable"
    Path(initialized["paired_path"]).write_bytes(b"invalid sqlite")
    entry = discovery.discover_paired_comparisons(live)["protocols"][0]
    assert entry["store_status"] == "unavailable"
    assert entry["store_error"]
    assert entry["settlement_status"] == "unknown"


def test_broken_binding_and_corrupt_registry_have_errors(ticking_prepared):
    live, _, _, _, policy = ticking_prepared
    control.initialize_comparison(live, policy)
    (live.ledger.root / f"{control._BINDINGS}.jsonl").unlink()
    entry = discovery.discover_paired_comparisons(live)["protocols"][0]
    assert entry["store_status"] == "unavailable"
    assert "binding unavailable" in entry["store_error"]
    path = live.ledger.root / f"{registry._EVENTS}.jsonl"
    event = json.loads(path.read_text())
    event["event_sha256"] = "0" * 64
    path.write_text(json.dumps(event) + "\n")
    result = discovery.discover_paired_comparisons(live)
    assert result["registry_status"] == "invalid"
    assert "invalid provisional comparison registry" in result["registry_error"]
    assert result["protocols"] == []


def test_paired_queries_are_read_only_and_hold_write_reservation(ticking_prepared, monkeypatch):
    live, _, _, _, policy = ticking_prepared
    control.initialize_comparison(live, policy)
    original = control.verify_controlled_binding

    def inspect(*args, db, **kwargs):
        assert db.in_transaction
        assert db.execute("PRAGMA query_only").fetchone() == (1,)
        with pytest.raises(Exception, match="readonly"):
            db.execute("DELETE FROM paired_valuation_batches")
        return original(*args, db=db, **kwargs)

    monkeypatch.setattr(control, "verify_controlled_binding", inspect)
    assert discovery.discover_paired_comparisons(live)["protocols"][0]["store_status"] == "verified"
