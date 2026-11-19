# 功能概述：以临时受控模拟账户验证独立 FIFO 逐批到期清算条款和执行。
# 主要职责：覆盖条款事前登记、旧条款冲突、不同成交日、顺序到账、幂等及事务回滚。
# 代码库关系：复用配对控制、合成净值及 PaperStore 的现有测试 fixture；禁止网络。

import json
import socket
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime
from decimal import Decimal, localcontext
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from filelock import Timeout
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_liquidation_terms import controlled as controlled
from test_provisional_paired_control import ticking_prepared as ticking_prepared
from test_provisional_paired_liquidation import _buy
from test_provisional_paired_refresh import _capture

from fund_research import provisional_liquidation_terms as legacy
from fund_research import provisional_paired_control as control
from fund_research import provisional_paired_liquidation as old_liquidation
from fund_research import provisional_paired_lot_liquidation as lot_liquidation
from fund_research import provisional_paired_refresh as refresh
from fund_research import provisional_paired_store as paired
from fund_research.paper import ALLOCATION_CONTEXT, FeeBand, PaperStore


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic lot liquidation attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


@pytest.fixture
def configured(controlled):
    live, clock, initialized = controlled
    pid = initialized["protocol"]["protocol_id"]
    path = Path(initialized["paired_path"])
    lot_liquidation.register_lot_terms(live, pid)
    return live, clock, path, pid


def _two_buys(configured):
    live, clock, path, _ = configured
    code = _buy(configured)
    for day in ("2026-05-19", "2026-05-20"):
        refresh.refresh_paired(live, path, _capture(configured, day))
    store = PaperStore(path, clock=live.clock)
    for state in paired.inspect(path, clock=live.clock)["accounts"].values():
        store.submit_order(
            state["account_id"],
            "second-" + state["policy"]["arm"],
            code,
            "buy",
            "2026-05-21",
            live.funds[code].rules,
            amount="1000",
        )
    for day in ("2026-05-21", "2026-05-22"):
        refresh.refresh_paired(live, path, _capture(configured, day))
    clock[0] = datetime(2026, 5, 25, 20, 30, tzinfo=ZoneInfo("Asia/Shanghai"))
    return code


def test_prestart_terms_idempotency_and_legacy_conflict(controlled):
    live, clock, initialized = controlled
    pid = initialized["protocol"]["protocol_id"]
    first = lot_liquidation.register_lot_terms(live, pid)
    assert first["created"] and first["status"] == "ready"
    assert first["event"]["identity"]["terms"]["next_order"] == "after_previous_order_paid"
    assert not lot_liquidation.register_lot_terms(live, pid)["created"]
    assert lot_liquidation.read_lot_terms(live, pid)["receipt"] == first["receipt"]
    with pytest.raises(ValueError, match="lot liquidation terms already exist"):
        legacy.register_liquidation_terms(live, pid, {})
    with pytest.raises(ValueError, match="lot liquidation terms already exist"):
        old_liquidation.liquidate_paired(live, initialized["paired_path"], protocol_id=pid)


def test_two_lots_are_separate_and_exactly_cleared(configured):
    live, _, path, pid = configured
    code = _two_buys(configured)
    first = lot_liquidation.liquidate_lots(live, path, protocol_id=pid)
    assert first["created_orders"] == 2
    repeated = lot_liquidation.liquidate_lots(live, path, protocol_id=pid)
    assert repeated["created_orders"] == 0
    assert all(item["reason"] == "previous_lot_unpaid" for item in repeated["funds"][code].values())
    for day in ("2026-05-26", "2026-05-27", "2026-05-28"):
        refresh.refresh_paired(live, path, _capture(configured, day))
    second = lot_liquidation.liquidate_lots(live, path, protocol_id=pid)
    assert second["created_orders"] == 2
    for arm in ("baseline", "candidate"):
        first_proof = first["funds"][code][arm]["proof"]
        second_proof = second["funds"][code][arm]["proof"]
        assert (
            second_proof["identity"]["previous_request_id"] == first_proof["identity"]["request_id"]
        )
        assert first_proof["identity"]["execution_date"] == "2026-05-26"
        assert second_proof["identity"]["execution_date"] == "2026-05-29"
    for day in ("2026-05-29", "2026-06-01", "2026-06-02"):
        refresh.refresh_paired(live, path, _capture(configured, day))
    final = lot_liquidation.liquidate_lots(live, path, protocol_id=pid)
    assert final["created_orders"] == 0
    assert all(item["status"] == "completed" for item in final["funds"][code].values())
    assert all(
        all(Decimal(lot["units"]) == 0 for lot in state["lots"])
        for state in paired.inspect(path, clock=live.clock)["accounts"].values()
    )


def test_second_arm_failure_rolls_back_both(configured, monkeypatch):
    live, _, path, pid = configured
    _two_buys(configured)
    before = paired.inspect(path, clock=live.clock)["accounts"]
    original = PaperStore._submit_order_tx
    calls = []

    def fail(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise OSError("synthetic second arm failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(PaperStore, "_submit_order_tx", fail)
    with pytest.raises(OSError, match="second arm"):
        lot_liquidation.liquidate_lots(live, path, protocol_id=pid)
    assert paired.inspect(path, clock=live.clock)["accounts"] == before


def test_terms_interruption_recovers_only_before_start(controlled, monkeypatch):
    live, _, initialized = controlled
    pid = initialized["protocol"]["protocol_id"]
    original = control._sync
    calls = []

    def fail_once(ledger, name, check):
        if name == lot_liquidation._EVENTS and not calls:
            calls.append(1)
            raise OSError("synthetic terms interruption")
        return original(ledger, name, check)

    monkeypatch.setattr(control, "_sync", fail_once)
    with pytest.raises(OSError, match="terms interruption"):
        lot_liquidation.register_lot_terms(live, pid)
    assert lot_liquidation.read_lot_terms(live, pid)["status"] == "receipt_missing"
    with pytest.raises(ValueError, match="lot liquidation terms already exist"):
        legacy.register_liquidation_terms(live, pid, {})
    result = lot_liquidation.register_lot_terms(live, pid)
    assert result["status"] == "ready" and not result["created"]


def test_prestart_only_and_legacy_terms_cannot_convert(controlled):
    live, clock, initialized = controlled
    pid = initialized["protocol"]["protocol_id"]
    legacy.register_liquidation_terms(live, pid, {})
    with pytest.raises(ValueError, match="legacy liquidation terms already exist"):
        lot_liquidation.register_lot_terms(live, pid)
    clock[0] = datetime.fromisoformat(initialized["protocol"]["protocol"]["start_at"])
    assert lot_liquidation.read_lot_terms(live, pid)["status"] == "unregistered"


def test_unregistered_lot_terms_cannot_be_added_after_start(controlled):
    live, clock, initialized = controlled
    pid = initialized["protocol"]["protocol_id"]
    clock[0] = datetime.fromisoformat(initialized["protocol"]["protocol"]["start_at"])
    with pytest.raises(ValueError, match="before comparison start"):
        lot_liquidation.register_lot_terms(live, pid)
    assert live.ledger._read(lot_liquidation._EVENTS) == []


def test_concurrent_term_versions_leave_only_one(controlled):
    live, _, initialized = controlled
    pid = initialized["protocol"]["protocol_id"]

    def register(kind):
        try:
            if kind == "legacy":
                legacy.register_liquidation_terms(live, pid, {})
            else:
                lot_liquidation.register_lot_terms(live, pid)
            return "ready"
        except Timeout:
            return "busy"
        except ValueError as exc:
            assert "terms already exist" in str(exc)
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(register, ("legacy", "lot")))
    assert outcomes.count("ready") == 1
    if "busy" in outcomes:
        assert register(("legacy", "lot")[outcomes.index("busy")]) == "conflict"
    else:
        assert outcomes.count("conflict") == 1
    assert (
        len(live.ledger._read(legacy._EVENTS)) + len(live.ledger._read(lot_liquidation._EVENTS))
    ) == 1


def test_concurrent_lot_submissions_are_idempotent(configured):
    live, _, path, pid = configured
    _two_buys(configured)

    def submit(_):
        try:
            return lot_liquidation.liquidate_lots(live, path, protocol_id=pid)["created_orders"]
        except Timeout:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(submit, range(2)))
    assert sum(item for item in outcomes if item is not None) == 2
    assert lot_liquidation.liquidate_lots(live, path, protocol_id=pid)["created_orders"] == 0


def test_incomplete_legacy_terms_block_new_version(controlled, monkeypatch):
    live, _, initialized = controlled
    pid = initialized["protocol"]["protocol_id"]
    original = control._sync
    calls = []

    def interrupted(ledger, name, check):
        if name == legacy._EVENTS and not calls:
            calls.append(1)
            raise OSError("synthetic legacy interruption")
        return original(ledger, name, check)

    monkeypatch.setattr(control, "_sync", interrupted)
    with pytest.raises(OSError, match="legacy interruption"):
        legacy.register_liquidation_terms(live, pid, {})
    with pytest.raises(ValueError, match="legacy liquidation terms already exist"):
        lot_liquidation.register_lot_terms(live, pid)
    recovered = legacy.register_liquidation_terms(live, pid, {})
    assert recovered["status"] == "ready"


def test_binding_loss_before_commit_rolls_back_both(configured, monkeypatch):
    live, _, path, pid = configured
    _two_buys(configured)
    before = paired.inspect(path, clock=live.clock)["accounts"]
    original = legacy._binding
    calls = []

    def interrupted(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("synthetic binding loss")
        return original(*args, **kwargs)

    monkeypatch.setattr(legacy, "_binding", interrupted)
    with pytest.raises(ValueError, match="synthetic binding loss"):
        lot_liquidation.liquidate_lots(live, path, protocol_id=pid)
    assert paired.inspect(path, clock=live.clock)["accounts"] == before


def test_postcommit_sync_failure_recovers_without_duplicate(configured, monkeypatch):
    live, _, path, pid = configured
    code = _two_buys(configured)
    original = paired._sync_file_and_directory
    calls = []

    def fail_once(*args):
        if not calls:
            calls.append(1)
            raise OSError("synthetic after commit")
        return original(*args)

    monkeypatch.setattr(paired, "_sync_file_and_directory", fail_once)
    with pytest.raises(OSError, match="after commit"):
        lot_liquidation.liquidate_lots(live, path, protocol_id=pid)
    retry = lot_liquidation.liquidate_lots(live, path, protocol_id=pid)
    assert retry["created_orders"] == 0
    assert all(item["reason"] == "previous_lot_unpaid" for item in retry["funds"][code].values())
    with sqlite3.connect(path) as db:
        assert db.execute(f"SELECT COUNT(*) FROM {lot_liquidation._TABLE}").fetchone()[0] == 2


def test_paused_fund_and_missing_proof_are_not_recreated(configured):
    live, _, path, pid = configured
    code = _two_buys(configured)
    paused = lot_liquidation.liquidate_lots(
        live, path, protocol_id=pid, redemption_status={code: "unknown"}
    )
    assert paused["created_orders"] == 0
    assert all(
        item["reason"] == "redemption_unavailable" for item in paused["funds"][code].values()
    )
    lot_liquidation.liquidate_lots(live, path, protocol_id=pid)
    with sqlite3.connect(path) as db:
        db.execute(f"DELETE FROM {lot_liquidation._TABLE}")
    with pytest.raises(ValueError, match="proof missing"):
        lot_liquidation.liquidate_lots(live, path, protocol_id=pid)


@pytest.mark.parametrize("partial", [False, True])
def test_missing_explicit_fund_status_waits_after_prior_payment(configured, partial):
    live, _, path, pid = configured
    code = _two_buys(configured)
    other = next(fund for fund in sorted(live.funds) if fund != code)
    status = {other: "open"} if partial else {}
    blocked = lot_liquidation.liquidate_lots(live, path, protocol_id=pid, redemption_status=status)
    assert blocked["created_orders"] == 0
    assert all(
        item["reason"] == "redemption_unavailable" for item in blocked["funds"][code].values()
    )
    submitted = lot_liquidation.liquidate_lots(
        live, path, protocol_id=pid, redemption_status={code: "open"}
    )
    assert submitted["created_orders"] == 2
    for day in ("2026-05-26", "2026-05-27", "2026-05-28"):
        refresh.refresh_paired(live, path, _capture(configured, day))
    held = lot_liquidation.liquidate_lots(live, path, protocol_id=pid, redemption_status=status)
    assert held["created_orders"] == 0
    assert all(item["reason"] == "redemption_unavailable" for item in held["funds"][code].values())
    for state in paired.inspect(path, clock=live.clock)["accounts"].values():
        sales = [order for order in state["orders"] if order["side"] == "sell"]
        assert len(sales) == 1 and sales[0]["status"] == "paid"


def _capture_price(configured, day, last_nav):
    live, clock, *_ = configured
    clock[0] = datetime.fromisoformat(day + "T20:30:00+08:00")

    def fetch(code):
        dates = pd.bdate_range(end=clock[0].date(), periods=25)
        prices = [1 + i * 0.01 for i in range(len(dates))]
        prices[-1] = last_nav
        return pd.DataFrame(
            dict(
                fund_code=code,
                nav_date=dates,
                unit_nav=prices,
                observed_at=clock[0].isoformat(),
                source="synthetic",
            )
        )

    live.fetcher = fetch
    return live._capture_refresh_history()[3]


def test_each_lot_uses_its_own_sale_nav_and_fee_band(ticking_prepared):
    live, _, _, _, original_policy = ticking_prepared
    policy = deepcopy(original_policy)
    code = sorted(live.funds)[0]
    rules = live.funds[code].rules.model_copy(
        update={
            "redemption_fee_bands": [
                FeeBand(max_days=9, fee_rate=Decimal("0.10")),
                FeeBand(max_days=None, fee_rate=Decimal("0.02")),
            ]
        }
    )
    live.funds[code] = live.funds[code].model_copy(update={"rules": rules})
    policy["funds"][code]["rules"] = rules.model_dump(mode="json")
    initialized = control.initialize_comparison(live, policy)
    pid, path = initialized["protocol"]["protocol_id"], Path(initialized["paired_path"])
    lot_liquidation.register_lot_terms(live, pid)
    configured = (live, ticking_prepared[1], path, pid)
    _two_buys(configured)
    lot_liquidation.liquidate_lots(live, path, protocol_id=pid)
    refresh.refresh_paired(live, path, _capture_price(configured, "2026-05-26", 1.50))
    for day in ("2026-05-27", "2026-05-28"):
        refresh.refresh_paired(live, path, _capture(configured, day))
    lot_liquidation.liquidate_lots(live, path, protocol_id=pid)
    refresh.refresh_paired(live, path, _capture_price(configured, "2026-05-29", 2.00))
    for day in ("2026-06-01", "2026-06-02"):
        refresh.refresh_paired(live, path, _capture(configured, day))
    for state in paired.inspect(path, clock=live.clock)["accounts"].values():
        sales = [order for order in state["orders"] if order["side"] == "sell"]
        assert [Decimal(order["nav"]) for order in sales] == [Decimal("1.5"), Decimal("2.0")]
        assert [order["allocations"][0]["fee_rate"] for order in sales] == ["0.10", "0.02"]
        with localcontext(ALLOCATION_CONTEXT):
            assert Decimal(sales[0]["fee"]) == Decimal(sales[0]["units"]) * Decimal(
                "1.5"
            ) * Decimal("0.10")
            assert Decimal(sales[1]["fee"]) == Decimal(sales[1]["units"]) * Decimal(
                "2.0"
            ) * Decimal("0.02")


def test_reordered_lots_cannot_sell_newer_buy_first(configured):
    live, _, path, pid = configured
    _two_buys(configured)
    with sqlite3.connect(path) as db:
        for account, raw in db.execute("SELECT id,state FROM accounts").fetchall():
            state = json.loads(raw)
            state["lots"].reverse()
            db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), account))
    before = paired.inspect(path, clock=live.clock)["accounts"]
    with pytest.raises(ValueError, match="lot order does not match"):
        lot_liquidation.liquidate_lots(live, path, protocol_id=pid)
    assert paired.inspect(path, clock=live.clock)["accounts"] == before


def test_historical_buy_rules_must_match_frozen_protocol(configured):
    live, clock, path, pid = configured
    clock[0] = datetime(2026, 5, 18, 20, 30, tzinfo=ZoneInfo("Asia/Shanghai"))
    code = sorted(live.funds)[0]
    changed = live.funds[code].rules.model_copy(update={"purchase_fee_rate": Decimal("0.10")})
    store = PaperStore(path, clock=live.clock)
    for state in paired.inspect(path, clock=live.clock)["accounts"].values():
        store.submit_order(
            state["account_id"],
            "different-fee-" + state["policy"]["arm"],
            code,
            "buy",
            "2026-05-19",
            changed,
            amount="1000",
        )
    for day in ("2026-05-19", "2026-05-20"):
        refresh.refresh_paired(live, path, _capture(configured, day))
    clock[0] = datetime(2026, 5, 25, 20, 30, tzinfo=ZoneInfo("Asia/Shanghai"))
    before = paired.inspect(path, clock=live.clock)["accounts"]
    with pytest.raises(ValueError, match="historical order rules differ"):
        lot_liquidation.liquidate_lots(live, path, protocol_id=pid)
    assert paired.inspect(path, clock=live.clock)["accounts"] == before


def test_equal_prior_payment_and_next_submission_is_rejected(configured):
    live, _, path, pid = configured
    _two_buys(configured)
    lot_liquidation.liquidate_lots(live, path, protocol_id=pid)
    for day in ("2026-05-26", "2026-05-27", "2026-05-28"):
        refresh.refresh_paired(live, path, _capture(configured, day))
    lot_liquidation.liquidate_lots(live, path, protocol_id=pid)
    with sqlite3.connect(path) as db:
        for account, raw in db.execute("SELECT id,state FROM accounts").fetchall():
            state = json.loads(raw)
            sales = [order for order in state["orders"] if order["side"] == "sell"]
            sales[0]["paid_recorded_at"] = sales[1]["submitted_at"]
            db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), account))
    before = paired.inspect(path, clock=live.clock)["accounts"]
    with pytest.raises(ValueError, match="previous lot payment not observed"):
        lot_liquidation.liquidate_lots(live, path, protocol_id=pid)
    assert paired.inspect(path, clock=live.clock)["accounts"] == before
