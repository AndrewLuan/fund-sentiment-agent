"""使用合成行情检查外部写事务内的账户推进与批次原子性。

同一 SQLite 事务推进两个账户和调用方批次标记；测试覆盖中途回滚、相同行情
执行、重复推进和部分行情暂停权益曲线。所有账户和净值均由临时 fixture 提供。
"""

import sqlite3
from contextlib import closing
from datetime import datetime, timezone

import pytest

from fund_research.paper import PaperStore


@pytest.fixture
def two_accounts(tmp_path):
    now = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "paper.sqlite3", clock=lambda: now[0])
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0.01",
        redemption_fee_bands=[dict(fee_rate="0")],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=1,
    )
    for account in ("baseline", "candidate"):
        store.create_account(account, account, 200)
        store.submit_order(account, "first", "000001", "buy", "2026-11-04", rules, amount=100)
        store.submit_order(account, "second", "000002", "buy", "2026-11-04", rules, amount=50)
    with closing(store._connect()) as db:
        db.execute("CREATE TABLE synthetic_batches (batch_id TEXT PRIMARY KEY)")
        db.commit()
    now[0] = datetime(2026, 11, 4, 13, tzinfo=timezone.utc)
    history = [
        dict(fund_code="000001", nav_date="2026-11-04", nav="1.2", observed_at=now[0].isoformat()),
        dict(fund_code="000002", nav_date="2026-11-04", nav="2.4", observed_at=now[0].isoformat()),
    ]
    return store, now, history


def test_requires_caller_transaction(two_accounts):
    store, _, history = two_accounts
    with closing(store._connect()) as db:
        with pytest.raises(ValueError, match="active transaction"):
            store._advance_tx(db, history)
    assert all(
        store.report(account, [])["orders"][0]["status"] == "pending"
        for account in ("baseline", "candidate")
    )


def test_shared_batch_and_both_accounts_rollback_together(two_accounts):
    store, _, history = two_accounts
    with closing(store._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("INSERT INTO synthetic_batches VALUES (?)", ("batch-1",))
        store._advance_tx(db, history)
        inside = [store._load(db, account)["orders"] for account in ("baseline", "candidate")]
        assert all(
            [order["status"] for order in orders] == ["executed", "executed"] for orders in inside
        )
        assert [order["nav"] for order in inside[0]] == [order["nav"] for order in inside[1]]
        assert [order["nav_observed_at"] for order in inside[0]] == [
            order["nav_observed_at"] for order in inside[1]
        ]
        with sqlite3.connect(store.path) as external:
            assert external.execute("SELECT COUNT(*) FROM synthetic_batches").fetchone()[0] == 0
        db.rollback()
    for account in ("baseline", "candidate"):
        assert [o["status"] for o in store.report(account, [])["orders"]] == ["pending", "pending"]
    with closing(store._connect()) as db:
        assert db.execute("SELECT COUNT(*) FROM synthetic_batches").fetchone()[0] == 0


def test_partial_batch_commits_one_fund_and_retries_without_duplicate_effects(two_accounts):
    store, now, history = two_accounts
    with closing(store._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("INSERT INTO synthetic_batches VALUES (?)", ("partial-1",))
        store._advance_tx(db, history[:1], record_equity=False)
        db.commit()
    for account in ("baseline", "candidate"):
        report = store.report(account, history[:1], unavailable_funds={"000002"})
        assert [o["status"] for o in report["orders"]] == ["executed", "pending"]
        assert report["equity_curve"] == []
    now[0] = datetime(2026, 11, 5, 13, tzinfo=timezone.utc)
    with closing(store._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        store._advance_tx(db, history[:1], record_equity=False)
        db.commit()
    with closing(store._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        store._advance_tx(db, history[:1], record_equity=False)
        db.commit()
    for account in ("baseline", "candidate"):
        report = store.report(account, history[:1], unavailable_funds={"000002"})
        assert [o["status"] for o in report["orders"]] == ["confirmed", "pending"]
        assert len(report["positions"]) == 1
        assert report["equity_curve"] == []
        with closing(store._connect()) as db:
            state = store._load(db, account)
        assert len(state["lots"]) == 1
