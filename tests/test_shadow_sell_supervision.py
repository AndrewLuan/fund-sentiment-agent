"""以临时影子账户验证卖出反馈快照的冻结、回滚与只读查询。"""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest

from fund_research.shadow import ShadowStore, scenario_identity
from fund_research.shadow_sell_supervision import read_account_snapshots, refresh


@pytest.fixture
def scenario(tmp_path):
    now = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]
    shadow = ShadowStore(tmp_path / "shadow.db", lambda: now[0])
    identity = scenario_identity("strategy", "request", "1")
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0",
        redemption_fee_bands=[dict(fee_rate="0.01")],
        confirmation_sessions=1,
        redemption_payment_sessions=1,
    )
    shadow.create_sell(
        identity,
        advice_id="prediction",
        strategy_account="strategy",
        advice_request_id="request",
        scenario_version="1",
        snapshot_sha256="a" * 64,
        method_id="m",
        fund_code="f",
        execution_date="2026-11-04",
        cutoff="2026-11-03T13:00:00+00:00",
        units="100",
        cost="100",
        confirm_date="2026-10-01",
        available_date="2026-10-02",
        nav_observation=dict(
            fund_code="f", nav_date="2026-11-02", nav="1", observed_at="2026-11-02T12:00:00+00:00"
        ),
        nav_source="synthetic",
        rules=rules,
        probability=0.4,
    )
    return shadow, identity, now


def test_versions_and_read_only(scenario):
    shadow, identity, now = scenario
    source = {"path": "synthetic.csv", "sha256": "a" * 64}
    first = refresh(shadow.paper, identity, identity, "2026-11-03", None, None, source)
    assert first["inputs"]["source"] == source and first["inputs"]["nav"] is None
    assert first["result"]["final_profit_exact"] is None
    assert all(o["side"] != "buy" for o in first["inputs"]["state"]["orders"])
    assert not refresh(shadow.paper, identity, identity, "2026-11-03", None, None, source)[
        "created"
    ]
    now[0] = datetime(2026, 11, 3, 13, tzinfo=timezone.utc)
    nav = dict(fund_code="f", nav_date="2026-11-03", nav="1.2", observed_at=now[0].isoformat())
    second = refresh(shadow.paper, identity, identity, "2026-11-03", nav, None, source)
    assert second["version"] == 2 and second["result"]["provisional_price_direction"] == "positive"
    third = refresh(
        shadow.paper, identity, identity, "2026-11-03", nav, None, dict(source, sha256="b" * 64)
    )
    assert third["version"] == 3
    with sqlite3.connect(shadow.path) as db:
        before = list(db.iterdump())
    view = read_account_snapshots(shadow.path, identity)
    assert [x["version"] for x in view["snapshots"]] == [1, 2, 3]
    assert view["snapshots"][0]["inputs"] == first["inputs"]
    with sqlite3.connect(shadow.path) as db:
        assert list(db.iterdump()) == before


def test_invalid_source_and_method_change_roll_back(scenario, monkeypatch):
    import fund_research.shadow_sell_supervision as module

    shadow, identity, _ = scenario
    with pytest.raises(TypeError):
        refresh(shadow.paper, identity, identity, "2026-11-03", None, None, {"bad": object()})
    with sqlite3.connect(shadow.path) as db:
        before = list(db.iterdump())
    original = Path.read_bytes

    def changed(path):
        data = original(path)
        return data + b"changed" if path == Path(module.__file__) else data

    monkeypatch.setattr(Path, "read_bytes", changed)
    with pytest.raises(RuntimeError, match="source changed"):
        refresh(shadow.paper, identity, identity, "2026-11-03", None, None)
    with sqlite3.connect(shadow.path) as db:
        assert list(db.iterdump()) == before


def test_missing_database_does_not_create(tmp_path):
    missing = tmp_path / "missing.db"
    with pytest.raises(ValueError):
        read_account_snapshots(missing, "a")
    assert not missing.exists()


def test_clock_is_read_after_write_lock(scenario):
    import threading

    shadow, identity, now = scenario
    store = shadow.paper
    attempted, called = threading.Event(), threading.Event()
    original = store._connect

    def traced():
        db = original()
        db.set_trace_callback(lambda sql: attempted.set() if sql == "BEGIN IMMEDIATE" else None)
        return db

    def clock():
        called.set()
        return now[0]

    store.clock = clock
    blocker = original()
    blocker.execute("BEGIN IMMEDIATE")
    store._connect = traced
    result, errors = [], []

    def worker():
        try:
            result.append(refresh(store, identity, identity, "2026-11-03", None, None))
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=worker)
    thread.start()
    try:
        assert attempted.wait(2) and not called.is_set()
        now[0] = datetime(2026, 11, 3, 13, tzinfo=timezone.utc)
    finally:
        blocker.rollback()
        blocker.close()
        thread.join(5)
    assert not thread.is_alive() and not errors
    assert result[0]["captured_at"] == now[0].isoformat()


def test_common_helper_change_rejected(scenario, monkeypatch):
    from fund_research import daily_supervision

    shadow, identity, _ = scenario
    original = Path.read_bytes

    def changed(path):
        payload = original(path)
        return payload + b"changed" if path == Path(daily_supervision.__file__) else payload

    monkeypatch.setattr(Path, "read_bytes", changed)
    with pytest.raises(RuntimeError, match="source changed"):
        refresh(shadow.paper, identity, identity, "2026-11-03", None, None)


def test_buy_and_sell_tables_remain_separate(scenario):
    from fund_research.daily_supervision import read_account_snapshots as read_buys

    shadow, identity, _ = scenario
    refresh(shadow.paper, identity, identity, "2026-11-03", None, None)
    assert len(read_account_snapshots(shadow.path, identity)["snapshots"]) == 1
    assert read_buys(shadow.path, identity)["snapshots"] == []


def test_plain_paper_shadow_policy_cannot_create_sell_snapshots(tmp_path):
    from fund_research.paper import PaperStore

    path = tmp_path / "ordinary.db"
    store = PaperStore(path, lambda: datetime(2026, 11, 3, 12, tzinfo=timezone.utc))
    store.create_account("a", "a", 100, policy={"kind": "shadow"})
    with sqlite3.connect(path) as db:
        before = list(db.iterdump())
    with pytest.raises(ValueError, match="dedicated shadow database"):
        refresh(store, "a", "a", "2026-11-03", None, None)
    with sqlite3.connect(path) as db:
        assert list(db.iterdump()) == before
