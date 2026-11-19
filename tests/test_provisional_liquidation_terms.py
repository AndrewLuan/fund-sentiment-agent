# 功能概述：用临时账本和合成配对账户验证到期清算条款的事前登记与实际回执。
# 主要职责：覆盖旧协议、绑定身份、重复登记、中断恢复、截止时间和损坏记录。
# 代码库关系：复用现有候选模型和受控配对账户 fixture，调用独立条款模块；
# 禁止网络连接，所有文件位于 pytest 临时目录，不提交任何模拟订单。

import json
import socket
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_paired_control import ticking_prepared as ticking_prepared

from fund_research import provisional_comparison_registry as registry
from fund_research import provisional_liquidation_terms as liquidation
from fund_research import provisional_paired_control as control
from fund_research import provisional_paired_store as paired


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic liquidation terms attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


@pytest.fixture
def controlled(ticking_prepared):
    live, clock, _, _, policy = ticking_prepared
    initialized = control.initialize_comparison(live, policy)
    return live, clock, initialized


def test_legacy_read_has_no_new_record(controlled):
    live, _, initialized = controlled
    protocol_id = initialized["protocol"]["protocol_id"]
    before = paired.inspect(initialized["paired_path"], clock=live.clock)["accounts"]
    assert liquidation.read_liquidation_terms(live, protocol_id) == {
        "status": "legacy",
        "protocol_id": protocol_id,
        "terms": None,
    }
    assert not (live.ledger.root / f"{liquidation._EVENTS}.jsonl").exists()
    assert not (live.ledger.root / f"{liquidation._RECEIPTS}.jsonl").exists()
    assert paired.inspect(initialized["paired_path"], clock=live.clock)["accounts"] == before


def test_register_and_read_use_real_binding_and_observation(controlled):
    live, clock, initialized = controlled
    protocol_id = initialized["protocol"]["protocol_id"]
    before = paired.inspect(initialized["paired_path"], clock=live.clock)["accounts"]
    first = liquidation.register_liquidation_terms(live, protocol_id, {})
    assert first["status"] == "ready" and first["created"]
    event, receipt = first["event"], first["durability_receipt"]
    assert event["identity"]["protocol_event_sha256"] == initialized["protocol"]["event_sha256"]
    assert event["identity"]["binding_sha256"] == initialized["binding"]["sha256"]
    assert (
        datetime.fromisoformat(initialized["binding"]["recorded_at"])
        <= datetime.fromisoformat(event["recorded_at"])
        <= datetime.fromisoformat(receipt["observed_at"])
        < datetime.fromisoformat(initialized["protocol"]["protocol"]["start_at"])
    )
    second = liquidation.register_liquidation_terms(live, protocol_id, {})
    assert not second["created"] and second["durability_receipt"] == receipt
    assert liquidation.read_liquidation_terms(live, protocol_id)["terms_id"] == first["terms_id"]
    assert paired.inspect(initialized["paired_path"], clock=live.clock)["accounts"] == before
    clock[0] = datetime.fromisoformat(initialized["protocol"]["protocol"]["start_at"]) + timedelta(
        days=1
    )
    assert liquidation.read_liquidation_terms(live, protocol_id)["status"] == "ready"
    assert not liquidation.register_liquidation_terms(live, protocol_id, {})["created"]
    assert len(live.ledger._read(liquidation._EVENTS)) == 1
    assert len(live.ledger._read(liquidation._RECEIPTS)) == 1


def test_first_registration_after_start_is_rejected(controlled):
    live, clock, initialized = controlled
    protocol_id = initialized["protocol"]["protocol_id"]
    clock[0] = datetime.fromisoformat(initialized["protocol"]["protocol"]["start_at"])
    with pytest.raises(ValueError, match="before comparison start"):
        liquidation.register_liquidation_terms(live, protocol_id, {})
    assert liquidation.read_liquidation_terms(live, protocol_id)["status"] == "legacy"
    assert not (live.ledger.root / f"{liquidation._EVENTS}.jsonl").exists()


def test_interrupted_event_recovers_only_before_start(controlled, monkeypatch):
    live, clock, initialized = controlled
    protocol_id = initialized["protocol"]["protocol_id"]
    original = control._sync
    calls = []

    def interrupted(ledger, name, check):
        if name == liquidation._EVENTS and not calls:
            calls.append(name)
            raise OSError("synthetic interruption")
        return original(ledger, name, check)

    monkeypatch.setattr(control, "_sync", interrupted)
    with pytest.raises(OSError, match="synthetic interruption"):
        liquidation.register_liquidation_terms(live, protocol_id, {})
    assert liquidation.read_liquidation_terms(live, protocol_id)["status"] == "receipt_missing"
    recovered = liquidation.register_liquidation_terms(live, protocol_id, {})
    assert recovered["status"] == "ready" and not recovered["created"]
    assert len(live.ledger._read(liquidation._EVENTS)) == 1
    assert len(live.ledger._read(liquidation._RECEIPTS)) == 1
    clock[0] = datetime.fromisoformat(initialized["protocol"]["protocol"]["start_at"])
    assert liquidation.read_liquidation_terms(live, protocol_id)["status"] == "ready"


def test_interrupted_event_never_backdates_receipt(controlled, monkeypatch):
    live, clock, initialized = controlled
    protocol_id = initialized["protocol"]["protocol_id"]
    original = control._sync

    def interrupted(ledger, name, check):
        if name == liquidation._EVENTS:
            raise OSError("synthetic interruption")
        return original(ledger, name, check)

    monkeypatch.setattr(control, "_sync", interrupted)
    with pytest.raises(OSError, match="synthetic interruption"):
        liquidation.register_liquidation_terms(live, protocol_id, {})
    monkeypatch.setattr(control, "_sync", original)
    clock[0] = datetime.fromisoformat(initialized["protocol"]["protocol"]["start_at"])
    with pytest.raises(ValueError, match="before comparison start"):
        liquidation.register_liquidation_terms(live, protocol_id, {})
    assert liquidation.read_liquidation_terms(live, protocol_id)["status"] == "receipt_missing"
    assert not (live.ledger.root / f"{liquidation._RECEIPTS}.jsonl").exists()


def test_invalid_receipt_and_replaced_store_do_not_authorize(controlled, tmp_path):
    live, _, initialized = controlled
    protocol_id = initialized["protocol"]["protocol_id"]
    liquidation.register_liquidation_terms(live, protocol_id, {})
    path = live.ledger.root / f"{liquidation._RECEIPTS}.jsonl"
    receipt = json.loads(path.read_text())
    receipt["observed_at"] = initialized["protocol"]["protocol"]["start_at"]
    receipt["sha256"] = liquidation._digest({k: v for k, v in receipt.items() if k != "sha256"})
    original = path.read_bytes()
    path.write_text(json.dumps(receipt) + "\n")
    with pytest.raises(ValueError, match="invalid liquidation terms receipt"):
        liquidation.read_liquidation_terms(live, protocol_id)
    path.write_bytes(original)
    store = Path(initialized["paired_path"])
    replacement = tmp_path / "replacement.sqlite3"
    replacement.write_bytes(store.read_bytes())
    replacement.replace(store)
    with pytest.raises(ValueError, match="file identity changed"):
        liquidation.read_liquidation_terms(live, protocol_id)


def test_registered_but_unbound_protocol_cannot_get_terms(ticking_prepared):
    live, _, _, _, policy = ticking_prepared
    protocol = registry.register(live, policy)
    assert liquidation.read_liquidation_terms(live, protocol["protocol_id"])["status"] == "legacy"
    with pytest.raises(FileNotFoundError):
        liquidation.register_liquidation_terms(live, protocol["protocol_id"], {})
    assert not (live.ledger.root / f"{liquidation._EVENTS}.jsonl").exists()
