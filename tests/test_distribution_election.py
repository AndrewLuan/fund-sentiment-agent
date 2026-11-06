"""离线核对 PaperStore 分红方式选择与跨账户登记。

临时 SQLite 与可控时钟模拟旧账户、持有份额和公司行为；不访问真实账户或网络。
测试选择幂等、截止时刻、原政策不变、事务回滚、登记日与现金到账的边界。
"""

import sqlite3
from datetime import datetime, timezone

import pytest

from fund_research.paper import PaperStore


@pytest.fixture
def group(tmp_path):
    now = [datetime(2026, 11, 3, 6, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "paper.db", clock=lambda: now[0])
    for key in ("a", "b"):
        store.create_account(key, key, 100, {"strategy": "fixture"})
    hashes = {
        k: v["initial_policy_sha256"] for k, v in store.distribution_policies(["a", "b"]).items()
    }
    req = dict(
        election_id="e1",
        distribution_mode="cash",
        effective_from="2026-11-04",
        reason="fixture",
        expected_initial_policy_sha256=hashes,
    )
    return store, now, req


def states(store):
    with sqlite3.connect(store.path) as db:
        return db.execute("SELECT id,state FROM accounts ORDER BY id").fetchall()


def test_election_is_immutable_and_retries_after_deadline(group):
    store, now, req = group
    before = {k: store.report(k, []) for k in ("a", "b")}
    saved = store.elect_cash_distribution(req)
    assert set(saved) == {"a", "b"}
    for k in saved:
        assert saved[k]["request"]["distribution_mode"] == "cash"
        assert saved[k]["recorded_at"]
        assert store.report(k, [])["equity_curve"] == before[k]["equity_curve"]
    store.create_account("a", "a", 100, {"strategy": "fixture"})
    reopened = PaperStore(store.path, clock=lambda: now[0])
    now[0] = datetime(2026, 11, 5, 8, tzinfo=timezone.utc)
    assert reopened.elect_cash_distribution(req) == saved
    snapshot = states(store)
    with pytest.raises(ValueError):
        reopened.elect_cash_distribution(dict(req, election_id="other"))
    assert states(store) == snapshot


@pytest.mark.parametrize(
    "instant",
    [
        datetime(2026, 11, 4, 7, tzinfo=timezone.utc),
        datetime(2026, 11, 4, 7, 0, 1, tzinfo=timezone.utc),
    ],
)
def test_deadline_rejects_new_selection_atomically(group, instant):
    store, now, req = group
    before = states(store)
    now[0] = instant
    with pytest.raises(ValueError):
        store.elect_cash_distribution(req)
    assert states(store) == before


def test_bad_hash_missing_account_and_mixed_existing_are_atomic(group):
    store, _, req = group
    original = states(store)
    for hashes in (
        {"a": "0" * 64, "b": req["expected_initial_policy_sha256"]["b"]},
        {"a": req["expected_initial_policy_sha256"]["a"], "missing": "0" * 64},
    ):
        with pytest.raises(ValueError):
            store.elect_cash_distribution(dict(req, expected_initial_policy_sha256=hashes))
        assert states(store) == original
    store.elect_cash_distribution(
        dict(req, expected_initial_policy_sha256={"a": req["expected_initial_policy_sha256"]["a"]})
    )
    before = states(store)
    with pytest.raises(ValueError):
        store.elect_cash_distribution(req)
    assert states(store) == before


def test_second_account_write_failure_rolls_back(group):
    store, _, req = group
    before = states(store)
    with sqlite3.connect(store.path) as db:
        db.execute(
            "CREATE TRIGGER fail_b BEFORE UPDATE ON accounts WHEN NEW.id='b' BEGIN SELECT RAISE(ABORT, 'injected'); END"
        )
    with pytest.raises(Exception, match="injected"):
        store.elect_cash_distribution(req)
    assert states(store) == before


def test_explicit_existing_policies_do_not_accept_election(group):
    store, _, req = group
    store.create_account("cash", "cash", 100, {"distribution_mode": "cash"})
    store.create_account("other", "other", 100, {"distribution_mode": "reinvest"})
    for key in ("cash", "other"):
        policy = store.distribution_policies([key])[key]
        before = states(store)
        with pytest.raises(ValueError):
            store.elect_cash_distribution(
                dict(req, expected_initial_policy_sha256={key: policy["initial_policy_sha256"]})
            )
        assert states(store) == before


def test_event_boundary_batch_retry_completion_and_cash_conservation(group):
    store, now, req = group
    store.elect_cash_distribution(req)
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0",
        redemption_fee_bands=[dict(fee_rate="0")],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=2,
    )
    store.submit_order("a", "buy", "f", "buy", "2026-11-04", rules, amount=100)
    now[0] = datetime(2026, 11, 5, 13, tzinfo=timezone.utc)
    hist = [dict(fund_code="f", nav_date="2026-11-04", nav="1", observed_at=now[0].isoformat())]
    store.advance(hist)
    event = dict(
        event_id="div1",
        fund_code="f",
        source_url="https://example.org/a",
        source_sha256="a" * 64,
        observed_at=now[0].isoformat(),
        record_date="2026-11-05",
        ex_date="2026-11-06",
        payment_date="2026-11-10",
        amount_per_unit="0.1",
        entitlement_basis="confirmation_date_no_share_conversions",
        payment_basis="simulated_payment_date_close",
        rounding_basis="exact_decimal_no_channel_rounding",
    )
    before = states(store)
    with pytest.raises(ValueError):
        store.register_cash_dividend_batch(["a", "b"], dict(event, record_date="2026-11-03"))
    assert states(store) == before
    first = store.register_cash_dividend("a", event)
    batch = store.register_cash_dividend_batch(["a", "b"], event)
    assert batch["a"] == first
    assert batch["a"]["entitlement"]["units_exact"] == "100"
    assert float(batch["b"]["amount_exact"]) == 0
    assert store.register_cash_dividend_batch(["a", "b"], event) == batch
    now[0] = datetime(2026, 11, 10, 13, tzinfo=timezone.utc)
    hist.append(
        dict(fund_code="f", nav_date="2026-11-06", nav="0.9", observed_at=now[0].isoformat())
    )
    store.advance(hist)
    assert store.report("a", hist)["equity"] == 100
    assert store.report("a", hist)["cash"] == 10
    assert store.report("b", hist)["cash"] == 100


def test_batch_second_account_write_failure_rolls_back(group):
    store, now, req = group
    store.elect_cash_distribution(req)
    now[0] = datetime(2026, 11, 5, 13, tzinfo=timezone.utc)
    event = dict(
        event_id="rollback",
        fund_code="f",
        source_url="https://example.org/a",
        source_sha256="a" * 64,
        observed_at=now[0].isoformat(),
        record_date="2026-11-04",
        ex_date="2026-11-05",
        payment_date="2026-11-06",
        amount_per_unit="0.1",
        entitlement_basis="confirmation_date_no_share_conversions",
        payment_basis="simulated_payment_date_close",
        rounding_basis="exact_decimal_no_channel_rounding",
    )
    before = states(store)
    with sqlite3.connect(store.path) as db:
        db.execute(
            "CREATE TRIGGER fail_b BEFORE UPDATE ON accounts WHEN NEW.id='b' BEGIN SELECT RAISE(ABORT, 'injected'); END"
        )
    with pytest.raises(Exception, match="injected"):
        store.register_cash_dividend_batch(["a", "b"], event)
    assert states(store) == before


def test_deadline_checked_after_write_lock_acquired(group, monkeypatch):
    store, now, req = group
    before = states(store)
    original = store._connect

    class LockBoundaryConnection:
        def __init__(self, connection):
            self.connection = connection

        def execute(self, sql, *args):
            result = self.connection.execute(sql, *args)
            if sql == "BEGIN IMMEDIATE":
                now[0] = datetime(2026, 11, 4, 7, tzinfo=timezone.utc)
            return result

        def __getattr__(self, name):
            return getattr(self.connection, name)

    monkeypatch.setattr(store, "_connect", lambda: LockBoundaryConnection(original()))
    with pytest.raises(ValueError):
        store.elect_cash_distribution(req)
    assert states(store) == before
