"""使用临时 SQLite 和合成数据检查影子账户的身份、时间及主账户隔离。"""

from datetime import datetime, timezone
from decimal import Decimal, localcontext

import pytest

from fund_research.paper import PaperStore
from fund_research.shadow import ShadowStore as BaseShadowStore
from fund_research.shadow import scenario_identity


def sid(alias):
    return scenario_identity("strategy", alias, "v1")


class ShadowStore(BaseShadowStore):
    def create_buy(self, scenario_id, **kwargs):
        return super().create_buy(
            sid(scenario_id),
            strategy_account="strategy",
            advice_request_id=scenario_id,
            scenario_version="v1",
            snapshot_sha256="a" * 64,
            method_id=None,
            **kwargs,
        )

    def create_sell(self, scenario_id, **kwargs):
        return super().create_sell(
            sid(scenario_id),
            strategy_account="strategy",
            advice_request_id=scenario_id,
            scenario_version="v1",
            snapshot_sha256="a" * 64,
            method_id=None,
            **kwargs,
        )

    def report(self, scenario_id, history):
        return super().report(sid(scenario_id), history)


def test_buy_retries_and_separate_database(tmp_path):
    now = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]

    def clock():
        return now[0]

    main = PaperStore(tmp_path / "main.db", clock=clock)
    main.create_account("main", "main", 100)
    with pytest.raises(ValueError, match="dedicated"):
        ShadowStore(tmp_path / "main.db", clock)
    shadow = ShadowStore(tmp_path / "shadow.db", clock)
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0.01",
        redemption_fee_bands=[dict(fee_rate="0")],
        confirmation_sessions=1,
        redemption_payment_sessions=1,
    )
    args = dict(
        advice_id="advice",
        fund_code="f",
        execution_date="2026-11-04",
        cutoff="2026-11-03T13:00:00+00:00",
        amount="101",
        rules=rules,
        probability=0.6,
    )
    first = shadow.create_buy("s", **args)
    assert shadow.create_buy("s", **args)["order_id"] == first["order_id"]
    with pytest.raises(ValueError, match="assumptions"):
        shadow.create_buy("s", **dict(args, amount="102"))
    with pytest.raises(ValueError):
        shadow.create_buy("s2", **dict(args, cutoff="2026-11-03T11:00:00+00:00"))
    with pytest.raises(ValueError):
        shadow.create_buy("s2", **dict(args, cutoff="2026-11-03T13:00:00"))
    now[0] = datetime(2026, 11, 4, 13, tzinfo=timezone.utc)
    rows = [dict(fund_code="f", nav_date="2026-11-04", nav="1", observed_at=now[0].isoformat())]
    shadow.advance(iter(rows))
    report = shadow.report("s", iter(rows))
    assert Decimal(report["orders"][0]["units"]) == 100
    assert report["pending_units_value"] == 100
    assert main.report("main", [])["orders"] == []
    with pytest.raises(ValueError, match="future"):
        shadow.report("s", [dict(rows[0], observed_at="2026-11-05T13:00:00+00:00")])
    for invalid in ("-1", "0", "NaN"):
        with pytest.raises(ValueError, match="invalid NAV"):
            shadow.report("s", [dict(rows[0], nav=invalid)])
    with pytest.raises(ValueError, match="invalid NAV"):
        shadow.report("s", [dict(rows[0], nav_date="2026-11-05")])


def test_deadline_and_recovery(tmp_path, monkeypatch):
    now = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]
    shadow = ShadowStore(tmp_path / "shadow.db", lambda: now[0])
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0",
        redemption_fee_bands=[dict(fee_rate="0")],
        confirmation_sessions=1,
        redemption_payment_sessions=1,
    )
    args = dict(
        advice_id="a",
        fund_code="f",
        execution_date="2026-11-04",
        cutoff="2026-11-03T13:00:00+00:00",
        amount="100",
        rules=rules,
        probability=0.6,
    )
    with pytest.raises(ValueError, match="execution date"):
        shadow.create_buy("bad", **dict(args, execution_date="2026-11-05"))
    import sqlite3

    with sqlite3.connect(shadow.path) as db:
        assert (
            db.execute("SELECT count(*) FROM scenarios WHERE id=?", (sid("bad"),)).fetchone()[0]
            == 0
        )
    order = shadow.create_buy("done", **args)
    original = shadow.paper.submit_order

    def cross(*pos, **kw):
        now[0] = datetime(2026, 11, 3, 14, tzinfo=timezone.utc)
        return original(*pos, **kw)

    monkeypatch.setattr(shadow.paper, "submit_order", cross)
    with pytest.raises(ValueError, match="deadline"):
        shadow.create_buy("late", **args)
    assert shadow.paper.find_order_by_request(sid("late"), sid("late")) is None
    assert shadow.create_buy("done", **args)["order_id"] == order["order_id"]
    with pytest.raises(ValueError):
        shadow.create_buy("late", **args)


def test_sell_initial_holding_and_dividend_reconstruction(tmp_path):
    now = [datetime(2026, 11, 3, 6, tzinfo=timezone.utc)]
    store = ShadowStore(tmp_path / "shadow.db", lambda: now[0])
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0",
        redemption_fee_bands=[dict(fee_rate="0.01")],
        confirmation_sessions=1,
        redemption_payment_sessions=1,
    )
    args = dict(
        advice_id="sell-advice",
        fund_code="f",
        execution_date="2026-11-04",
        cutoff="2026-11-03T13:00:00+00:00",
        units="10",
        cost="9",
        confirm_date="2026-10-01",
        available_date="2026-10-02",
        nav_observation=dict(
            fund_code="f", nav_date="2026-11-02", nav="1", observed_at="2026-11-02T10:00:00+00:00"
        ),
        nav_source="synthetic-source",
        rules=rules,
        probability=0.4,
        distribution_mode="cash",
    )
    order = store.create_sell("sell", **args)
    assert store.create_sell("sell", **args)["order_id"] == order["order_id"]
    with pytest.raises(ValueError, match="assumptions"):
        store.create_sell("sell", **dict(args, cost="10"))
    now[0] = datetime(2026, 11, 3, 8, tzinfo=timezone.utc)
    assert store.paper.confirmed_units_at(sid("sell"), "f", "2026-11-03")["units_exact"] == "10"
    event = dict(
        event_id="synthetic",
        fund_code="f",
        source_url="https://example.org/dividend",
        source_sha256="a" * 64,
        observed_at=now[0].isoformat(),
        record_date="2026-11-03",
        ex_date="2026-11-04",
        payment_date="2026-11-05",
        amount_per_unit="0.1",
        entitlement_basis="confirmation_date_no_share_conversions",
        payment_basis="simulated_payment_date_close",
        rounding_basis="exact_decimal_no_channel_rounding",
    )
    dividend = store.paper.register_cash_dividend(sid("sell"), event)
    assert dividend["lot_entitlement"]["lots"] == [
        {"source_type": "initial_holding", "initial_holding_id": sid("sell"), "units_exact": "10"}
    ]
    with pytest.raises(ValueError, match="earlier dividend"):
        store.paper.confirmed_units_at(sid("sell"), "f", "2026-11-02")
    now[0] = datetime(2026, 11, 4, 13, tzinfo=timezone.utc)
    rows = [dict(fund_code="f", nav_date="2026-11-04", nav="2", observed_at=now[0].isoformat())]
    with localcontext() as context:
        context.prec = 3
        store.advance(rows)
    executed = store.report("sell", rows)["orders"][0]
    assert Decimal(executed["proceeds"]) == Decimal("19.8")
    allocation = executed["allocations"][0]
    assert allocation["buy_order_id"] is None and allocation["initial_holding_id"] == sid("sell")
    assert Decimal(allocation["allocated_cost_exact"]) == Decimal("9")
    assert Decimal(allocation["price_pnl_before_distributions_exact"]) == Decimal("10.8")
    now[0] = datetime(2026, 11, 5, 13, tzinfo=timezone.utc)
    store.advance(rows)
    assert store.report("sell", rows)["orders"][0]["status"] == "paid"
    assert store.create_sell("sell", **args)["order_id"] == order["order_id"]


def test_sell_rejects_future_nav_and_late_submission(tmp_path, monkeypatch):
    now = [datetime(2026, 11, 3, 6, tzinfo=timezone.utc)]
    store = ShadowStore(tmp_path / "shadow.db", lambda: now[0])
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0",
        redemption_fee_bands=[dict(fee_rate="0")],
        confirmation_sessions=1,
        redemption_payment_sessions=1,
    )
    args = dict(
        advice_id="a",
        fund_code="f",
        execution_date="2026-11-04",
        cutoff="2026-11-03T07:00:00+00:00",
        units="10",
        cost="9",
        confirm_date="2026-10-01",
        available_date="2026-10-02",
        nav_observation=dict(
            fund_code="f", nav_date="2026-11-03", nav="1", observed_at="2026-11-03T06:30:00+00:00"
        ),
        nav_source="synthetic",
        rules=rules,
        probability=0.4,
    )
    with pytest.raises(ValueError, match="observation"):
        store.create_sell("future", **args)
    args["nav_observation"]["observed_at"] = "2026-11-03T05:00:00+00:00"
    original = store.paper.submit_order

    def delayed(*pos, **kw):
        now[0] = datetime(2026, 11, 3, 8, tzinfo=timezone.utc)
        return original(*pos, **kw)

    monkeypatch.setattr(store.paper, "submit_order", delayed)
    with pytest.raises(ValueError, match="deadline"):
        store.create_sell("late", **args)
    assert store.paper.find_order_by_request(sid("late"), sid("late")) is None


def test_initial_holding_entitlement_uses_fixed_precision(tmp_path):
    now = [datetime(2026, 11, 3, 6, tzinfo=timezone.utc)]
    store = ShadowStore(tmp_path / "shadow.db", lambda: now[0])
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0",
        redemption_fee_bands=[dict(fee_rate="0")],
        confirmation_sessions=1,
        redemption_payment_sessions=1,
    )
    store.create_sell(
        "sell",
        advice_id="a",
        fund_code="f",
        execution_date="2026-11-04",
        cutoff="2026-11-03T13:00:00+00:00",
        units="1.2345",
        cost="2",
        confirm_date="2026-10-01",
        available_date="2026-10-02",
        nav_observation=dict(
            fund_code="f", nav_date="2026-11-02", nav="1", observed_at="2026-11-02T10:00:00+00:00"
        ),
        nav_source="synthetic",
        rules=rules,
        probability=0.4,
    )
    now[0] = datetime(2026, 11, 3, 8, tzinfo=timezone.utc)
    with localcontext() as context:
        context.prec = 3
        entitlement = store.paper.confirmed_units_at(sid("sell"), "f", "2026-11-03")
    assert Decimal(entitlement["units_exact"]) == Decimal("1.2345")


def test_frozen_advice_identity_and_snapshot(tmp_path):
    now = datetime(2026, 11, 3, 12, tzinfo=timezone.utc)
    store = BaseShadowStore(tmp_path / "shadow.db", lambda: now)
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0",
        redemption_fee_bands=[dict(fee_rate="0")],
        confirmation_sessions=1,
        redemption_payment_sessions=1,
    )
    args = dict(
        advice_id="prediction",
        strategy_account="frequency",
        advice_request_id="request",
        scenario_version="v1",
        snapshot_sha256="a" * 64,
        method_id="method",
        fund_code="f",
        execution_date="2026-11-04",
        cutoff="2026-11-03T13:00:00+00:00",
        amount="100",
        rules=rules,
        probability=0.6,
    )
    scenario = scenario_identity("frequency", "request", "v1")
    first = store.create_buy(scenario, **args)
    assert store.create_buy(scenario, **args)["order_id"] == first["order_id"]
    for changed in (
        dict(snapshot_sha256="b" * 64),
        dict(advice_id="other"),
        dict(method_id="other"),
        dict(rules=dict(rules, purchase_fee_rate="0.01")),
    ):
        with pytest.raises(ValueError, match="assumptions"):
            store.create_buy(scenario, **dict(args, **changed))
    with pytest.raises(ValueError, match="identity mismatch"):
        store.create_buy(scenario, **dict(args, advice_request_id="other"))
    with pytest.raises(ValueError, match="sha256"):
        store.create_buy(scenario, **dict(args, snapshot_sha256="bad"))
    other = scenario_identity("sentiment", "request", "v1")
    second = store.create_buy(other, **dict(args, strategy_account="sentiment"))
    assert second["order_id"] != first["order_id"]
    assert set(store.paper.accounts()) == {scenario, other}


def test_list_shadow_advice_old_missing_and_nonshadow(tmp_path):
    import sqlite3

    from fund_research.shadow import list_shadow_advice

    missing = tmp_path / "missing.db"
    with pytest.raises(ValueError, match="existing shadow"):
        list_shadow_advice(missing)
    assert not missing.exists()
    ordinary = tmp_path / "paper.db"
    PaperStore(ordinary)
    with pytest.raises(ValueError, match="shadow database"):
        list_shadow_advice(ordinary)
    shadow = BaseShadowStore(tmp_path / "shadow.db", lambda: datetime.now(timezone.utc))
    assert list_shadow_advice(shadow.path) == []
    with sqlite3.connect(shadow.path) as db:
        db.execute(
            "CREATE TABLE shadow_advice (id TEXT PRIMARY KEY, payload TEXT, status TEXT, detail TEXT, updated_at TEXT)"
        )
        db.executemany(
            "INSERT INTO shadow_advice VALUES (?, ?, ?, ?, ?)",
            [
                (
                    "a",
                    '{"strategy_account":"frequency","intent":{"request_id":"r"}}',
                    "submitted",
                    "order",
                    "t1",
                ),
                (
                    "b",
                    '{"strategy_account":"sentiment","intent":{"request_id":"s"}}',
                    "expired",
                    None,
                    "t2",
                ),
            ],
        )
    rows = list_shadow_advice(shadow.path)
    assert [
        (r["scenario_id"], r["payload"]["strategy_account"], r["status"], r["detail"]) for r in rows
    ] == [("a", "frequency", "submitted", "order"), ("b", "sentiment", "expired", None)]
    assert all("proof" not in r for r in rows)


def test_list_shadow_advice_single_read_view(tmp_path, monkeypatch):
    import sqlite3

    from fund_research.shadow import list_shadow_advice

    store = BaseShadowStore(tmp_path / "shadow.db", lambda: datetime.now(timezone.utc))
    with sqlite3.connect(store.path) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute(
            "CREATE TABLE shadow_advice (id TEXT PRIMARY KEY, payload TEXT, status TEXT, detail TEXT, updated_at TEXT)"
        )
        db.execute("INSERT INTO shadow_advice VALUES ('a', '{}', 'prepared', NULL, 't1')")
    original = sqlite3.connect
    changed = []

    def connect(*args, **kwargs):
        db = original(*args, **kwargs)

        def trace(sql):
            if "FROM sqlite_master" in sql and not changed:
                changed.append(True)
                with original(store.path) as writer:
                    writer.execute(
                        "UPDATE shadow_advice SET status='submitted', detail='o', updated_at='t2' WHERE id='a'"
                    )

        db.set_trace_callback(trace)
        return db

    monkeypatch.setattr(sqlite3, "connect", connect)
    first = list_shadow_advice(store.path)
    second = list_shadow_advice(store.path)
    assert changed and first[0]["status"] == "prepared" and first[0]["updated_at"] == "t1"
    assert second[0]["status"] == "submitted" and second[0]["updated_at"] == "t2"
