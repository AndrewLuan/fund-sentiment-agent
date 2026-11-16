"""使用临时 SQLite 和合成数据检查影子账户的身份、时间及主账户隔离。"""

from datetime import datetime, timezone
from decimal import Decimal

import pytest

from fund_research.paper import PaperStore
from fund_research.shadow import ShadowStore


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
    with pytest.raises(NotImplementedError):
        shadow.create_sell()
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
        assert db.execute("SELECT count(*) FROM scenarios WHERE id='bad'").fetchone()[0] == 0
    order = shadow.create_buy("done", **args)
    original = shadow.paper.submit_order

    def cross(*pos, **kw):
        now[0] = datetime(2026, 11, 3, 14, tzinfo=timezone.utc)
        return original(*pos, **kw)

    monkeypatch.setattr(shadow.paper, "submit_order", cross)
    with pytest.raises(ValueError, match="deadline"):
        shadow.create_buy("late", **args)
    assert shadow.paper.find_order_by_request("late", "late") is None
    assert shadow.create_buy("done", **args)["order_id"] == order["order_id"]
    with pytest.raises(ValueError):
        shadow.create_buy("late", **args)
