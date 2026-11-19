# 功能概述：用合成净值和受控账户验证协议到期后的独立清算订单与结算。
# 主要职责：覆盖事前条款、旧协议、时钟、原子回滚、暂停及重复提交和到账。
# 代码库关系：复用候选模型、受控配对库和共同净值 fixture；使用 PaperStore 创建
# 合成买单，清算卖单由 provisional_paired_liquidation 创建并由现有刷新推进。

import socket
import sqlite3
from datetime import datetime
from decimal import localcontext
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_liquidation_terms import controlled as controlled
from test_provisional_paired_control import ticking_prepared as ticking_prepared
from test_provisional_paired_refresh import _capture

from fund_research import provisional_liquidation_terms as terms
from fund_research import provisional_paired_liquidation as liquidation
from fund_research import provisional_paired_refresh as refresh
from fund_research import provisional_paired_store as paired
from fund_research.paper import ALLOCATION_CONTEXT, PaperStore


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic liquidation attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


@pytest.fixture
def configured(controlled):
    live, clock, initialized = controlled
    protocol_id = initialized["protocol"]["protocol_id"]
    path = Path(initialized["paired_path"])
    terms.register_liquidation_terms(live, protocol_id, {})
    return live, clock, path, protocol_id


def _buy(configured):
    live, clock, path, _ = configured
    clock[0] = datetime(2026, 5, 18, 20, 30, tzinfo=ZoneInfo("Asia/Shanghai"))
    code = sorted(live.funds)[0]
    states = paired.inspect(path, clock=live.clock)["accounts"]
    store = PaperStore(path, clock=live.clock)
    for state in states.values():
        store.submit_order(
            state["account_id"],
            "synthetic-buy-" + state["policy"]["arm"],
            code,
            "buy",
            "2026-05-19",
            live.funds[code].rules,
            amount="1000",
        )
    return code


def _time(clock, day):
    clock[0] = datetime.fromisoformat(day + "T20:30:00+08:00")


def test_legacy_and_prewindow_refuse_orders(controlled):
    live, clock, initialized = controlled
    path = Path(initialized["paired_path"])
    protocol_id = initialized["protocol"]["protocol_id"]
    with pytest.raises(ValueError, match="legacy comparison"):
        liquidation.liquidate_paired(live, path, protocol_id=protocol_id)
    terms.register_liquidation_terms(live, protocol_id, {})
    clock[0] = datetime.fromisoformat(
        initialized["protocol"]["protocol"]["end_date"] + "T23:59:59+08:00"
    )
    with pytest.raises(ValueError, match="window has not started"):
        liquidation.liquidate_paired(live, path, protocol_id=protocol_id)
    assert all(
        not item["orders"] for item in paired.inspect(path, clock=live.clock)["accounts"].values()
    )


def test_pending_buy_waits_until_confirmed(configured):
    live, clock, path, protocol_id = configured
    code = _buy(configured)
    _time(clock, "2026-05-25")
    first = liquidation.liquidate_paired(live, path, protocol_id=protocol_id)
    assert first["created_orders"] == 0
    assert all(item["reason"] == "existing_order" for item in first["funds"][code].values())
    assert all(
        item["status"] == "no_position" for item in first["funds"][sorted(live.funds)[1]].values()
    )


@pytest.mark.parametrize("partial", [False, True])
def test_missing_explicit_fund_status_waits_and_existing_order_settles(configured, partial):
    live, clock, path, protocol_id = configured
    code = _buy(configured)
    refresh.refresh_paired(live, path, _capture(configured, "2026-05-19"))
    refresh.refresh_paired(live, path, _capture(configured, "2026-05-20"))
    _time(clock, "2026-05-25")
    other = next(fund for fund in sorted(live.funds) if fund != code)
    status = {other: "open"} if partial else {}
    blocked = liquidation.liquidate_paired(
        live, path, protocol_id=protocol_id, redemption_status=status
    )
    assert blocked["created_orders"] == 0
    assert all(
        item["reason"] == "redemption_unavailable" for item in blocked["funds"][code].values()
    )
    submitted = liquidation.liquidate_paired(
        live, path, protocol_id=protocol_id, redemption_status={code: "open"}
    )
    assert submitted["created_orders"] == 2
    for day in ("2026-05-26", "2026-05-27", "2026-05-28"):
        refresh.refresh_paired(live, path, _capture(configured, day))
    paid = liquidation.liquidate_paired(live, path, protocol_id=protocol_id, redemption_status={})
    assert paid["created_orders"] == 0
    assert all(item["status"] == "paid" for item in paid["funds"][code].values())


def test_buy_liquidation_missing_nav_and_payment_are_idempotent(configured):
    live, clock, path, protocol_id = configured
    code = _buy(configured)
    refresh.refresh_paired(live, path, _capture(configured, "2026-05-19"))
    refresh.refresh_paired(live, path, _capture(configured, "2026-05-20"))
    _time(clock, "2026-05-25")
    live.settings = live.settings.model_copy(update={"enabled": False})
    blocked = liquidation.liquidate_paired(
        live, path, protocol_id=protocol_id, redemption_status={code: "closed"}
    )
    assert blocked["created_orders"] == 0
    assert all(
        item["reason"] == "redemption_unavailable" for item in blocked["funds"][code].values()
    )
    first = liquidation.liquidate_paired(live, path, protocol_id=protocol_id)
    assert first["created_orders"] == 2
    retry = liquidation.liquidate_paired(live, path, protocol_id=protocol_id)
    assert retry["created_orders"] == 0
    for arm in ("baseline", "candidate"):
        assert retry["funds"][code][arm]["proof"] == first["funds"][code][arm]["proof"]
        assert first["funds"][code][arm]["order"]["prediction_id"] is None
        assert first["funds"][code][arm]["order"]["execution_date"] == "2026-05-26"
    missing = refresh.refresh_paired(
        live, path, _capture(configured, "2026-05-26", unavailable={code})
    )
    assert all(state["orders"][-1]["status"] == "pending" for state in missing["accounts"].values())
    refresh.refresh_paired(live, path, _capture(configured, "2026-05-27"))
    paid = refresh.refresh_paired(live, path, _capture(configured, "2026-05-28"))
    assert all(state["orders"][-1]["status"] == "paid" for state in paid["accounts"].values())
    last = liquidation.liquidate_paired(live, path, protocol_id=protocol_id)
    assert last["created_orders"] == 0
    assert all(item["status"] == "paid" for item in last["funds"][code].values())


def test_failure_during_second_arm_rolls_back_both(configured, monkeypatch):
    live, clock, path, protocol_id = configured
    _buy(configured)
    refresh.refresh_paired(live, path, _capture(configured, "2026-05-19"))
    refresh.refresh_paired(live, path, _capture(configured, "2026-05-20"))
    _time(clock, "2026-05-25")
    before = paired.inspect(path, clock=live.clock)["accounts"]
    original = PaperStore._submit_order_tx
    calls = []

    def interrupted(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise OSError("synthetic interruption")
        return original(*args, **kwargs)

    monkeypatch.setattr(PaperStore, "_submit_order_tx", interrupted)
    with pytest.raises(OSError, match="synthetic interruption"):
        liquidation.liquidate_paired(live, path, protocol_id=protocol_id)
    assert paired.inspect(path, clock=live.clock)["accounts"] == before
    monkeypatch.setattr(PaperStore, "_submit_order_tx", original)
    assert liquidation.liquidate_paired(live, path, protocol_id=protocol_id)["created_orders"] == 2


def test_missing_proof_cannot_be_recreated(configured):
    live, clock, path, protocol_id = configured
    _buy(configured)
    refresh.refresh_paired(live, path, _capture(configured, "2026-05-19"))
    refresh.refresh_paired(live, path, _capture(configured, "2026-05-20"))
    _time(clock, "2026-05-25")
    liquidation.liquidate_paired(live, path, protocol_id=protocol_id)
    before = paired.inspect(path, clock=live.clock)["accounts"]
    with sqlite3.connect(path) as db:
        db.execute(f"DELETE FROM {liquidation._TABLE}")
    with pytest.raises(ValueError, match="proof missing"):
        liquidation.liquidate_paired(live, path, protocol_id=protocol_id)
    assert paired.inspect(path, clock=live.clock)["accounts"] == before


def test_multiple_lots_with_unrepresentable_total_wait_safely(configured, monkeypatch):
    live, clock, path, protocol_id = configured
    code = _buy(configured)
    refresh.refresh_paired(live, path, _capture(configured, "2026-05-19"))
    refresh.refresh_paired(live, path, _capture(configured, "2026-05-20"))
    for state in paired.inspect(path, clock=live.clock)["accounts"].values():
        PaperStore(path, clock=live.clock).submit_order(
            state["account_id"],
            "second-" + state["policy"]["arm"],
            code,
            "buy",
            "2026-05-21",
            live.funds[code].rules,
            amount="1000",
        )
    refresh.refresh_paired(live, path, _capture(configured, "2026-05-21"))
    refresh.refresh_paired(live, path, _capture(configured, "2026-05-22"))
    _time(clock, "2026-05-25")
    before = paired.inspect(path, clock=live.clock)["accounts"]
    result = liquidation.liquidate_paired(live, path, protocol_id=protocol_id)
    assert result["created_orders"] == 0
    assert all(item["reason"] == "precision_unavailable" for item in result["funds"][code].values())
    assert all(
        item["remaining_units"] == "1612.9032258064516129032258064"
        for item in result["funds"][code].values()
    )
    assert paired.inspect(path, clock=live.clock)["accounts"] == before

    # Reproduce an order created by the earlier 28-digit implementation.
    original = liquidation._units

    def legacy_units(*args):
        units, available, _ = original(*args)
        with localcontext(ALLOCATION_CONTEXT):
            return +units, +available, True

    with monkeypatch.context() as patch:
        patch.setattr(liquidation, "_units", legacy_units)
        assert (
            liquidation.liquidate_paired(live, path, protocol_id=protocol_id)["created_orders"] == 2
        )
    refresh.refresh_paired(live, path, _capture(configured, "2026-05-26"))
    refresh.refresh_paired(live, path, _capture(configured, "2026-05-27"))
    refresh.refresh_paired(live, path, _capture(configured, "2026-05-28"))
    result = liquidation.liquidate_paired(live, path, protocol_id=protocol_id)
    assert result["created_orders"] == 0
    for item in result["funds"][code].values():
        assert item["status"] == "pending" and item["reason"] == "residual_position"
        assert item["remaining_units"] == "4E-25"
        assert item["order"]["status"] == "paid"
