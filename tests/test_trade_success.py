"""用临时 PaperStore 订单和日度快照验证统计、篡改及到账边界。"""

import copy
from datetime import datetime, timezone

import pytest

from fund_research.daily_supervision import read_account_snapshots, refresh
from fund_research.paper import PaperStore
from fund_research.trade_success import summarize


@pytest.mark.parametrize("winners", [10, 11, 20])
def test_record_validation_and_threshold(tmp_path, winners):
    now = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "test.db", lambda: now[0])
    store.create_account("a", "a", 2100)
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0",
        redemption_fee_bands=[dict(fee_rate="0")],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=1,
    )
    ids = []
    for i in range(20):
        order = store.submit_order("a", f"b{i}", f"f{i}", "buy", "2026-11-04", rules, amount="100")
        ids.append(order["order_id"])
    now[0] = datetime(2026, 11, 5, 12, tzinfo=timezone.utc)
    buys = [
        dict(fund_code=f"f{i}", nav_date="2026-11-04", nav="1", observed_at=now[0].isoformat())
        for i in range(20)
    ]
    store.advance(buys)
    for i in range(20):
        store.submit_order("a", f"s{i}", f"f{i}", "sell", "2026-11-06", rules, units="100")
    now[0] = datetime(2026, 11, 6, 12, tzinfo=timezone.utc)
    sales = [
        dict(
            fund_code=f"f{i}",
            nav_date="2026-11-06",
            nav="1.1" if i < winners else "1",
            observed_at=now[0].isoformat(),
        )
        for i in range(20)
    ]
    store.advance(buys + sales)

    def snapshots():
        rows = []
        for i in range(20):
            nav = dict(
                fund_code=f"f{i}", nav_date="2026-11-06", nav="1", observed_at=now[0].isoformat()
            )
            coverage = dict(
                fund_code=f"f{i}",
                from_date="2026-11-04",
                through_date=now[0].date().isoformat(),
                observed_at=now[0].isoformat(),
                source="synthetic",
                complete=True,
                event_types=["cash_dividend", "share_conversion"],
                share_conversion_verified=True,
                share_conversion_unhandled=False,
            )
            rows.append(refresh(store, "a", ids[i], "2026-11-06", nav, coverage))
        return rows

    def current():
        with store._connect() as db:
            return store._load(db, "a")

    pending = snapshots()
    assert summarize("a", pending, current())["completed"] == 0
    now[0] = datetime(2026, 11, 9, 12, tzinfo=timezone.utc)
    store.advance(buys + sales)
    assert summarize("a", pending, current())["stale_snapshot_count"] == 20
    records = snapshots()
    assert summarize("a", records, current())["completed"] == 20
    assert summarize("a", records, current())["threshold_met"] is (winners > 10)
    view = read_account_snapshots(store.path, "a")
    assert summarize("a", view["snapshots"], view["state"])["threshold_met"] is (winners > 10)
    omitted = summarize("a", records[:19], current())
    assert omitted["missing_snapshot_count"] == 1
    assert not omitted["threshold_met"]
    assert not summarize("a", records[:10] + records[11:], current())["threshold_met"]
    assert summarize("a", records + [records[0]], current())["completed"] == 20
    tampered = copy.deepcopy(records[0])
    tampered["result"]["final_profit_exact"] = "100"
    assert summarize("a", [tampered], current())["unresolved"] == 20
    changed = copy.deepcopy(records[0])
    changed["method_sha256"] = "0" * 64
    assert summarize("a", [changed], current())["unresolved"] == 20
    forged = copy.deepcopy(records[0])
    forged["inputs"]["state"]["orders"] = [
        o for o in forged["inputs"]["state"]["orders"] if o["side"] != "sell"
    ]
    assert summarize("a", [forged], current())["unresolved"] == 20
    shadow = copy.deepcopy(records[0])
    shadow["inputs"]["state"]["policy"] = {"kind": "shadow"}
    with pytest.raises(ValueError):
        summarize("a", [shadow], current())
    with pytest.raises(ValueError):
        summarize("wrong", records, current())
    with pytest.raises(ValueError):
        summarize("a", [records[0], tampered], current())

    store.submit_order("a", "new-buy", "new-fund", "buy", "2026-11-10", rules, amount="100")
    after_new = summarize("a", records, current())
    assert after_new["missing_snapshot_count"] == 1
    assert after_new["stale_snapshot_count"] == 0
    assert after_new["holding_count"] == 1
    assert after_new["threshold_met"] is (winners > 10)

    now[0] = datetime(2026, 11, 11, 12, tzinfo=timezone.utc)
    extra_buy = dict(
        fund_code="new-fund", nav_date="2026-11-10", nav="1", observed_at=now[0].isoformat()
    )
    store.advance(buys + sales + [extra_buy])
    store.submit_order("a", "new-sell", "new-fund", "sell", "2026-11-12", rules, units="100")
    now[0] = datetime(2026, 11, 13, 12, tzinfo=timezone.utc)
    extra_sale = dict(
        fund_code="new-fund", nav_date="2026-11-12", nav="0.9", observed_at=now[0].isoformat()
    )
    store.advance(buys + sales + [extra_buy, extra_sale])
    unverified_loss = summarize("a", records, current())
    assert unverified_loss["unresolved"] == 1
    assert not unverified_loss["threshold_met"]
