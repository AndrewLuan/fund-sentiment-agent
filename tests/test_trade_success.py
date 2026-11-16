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
    import hashlib

    from fund_research.daily_supervision import _json

    legacy = copy.deepcopy(records[0])
    legacy["inputs"].pop("source")
    comparable = dict(legacy["result"])
    comparable.pop("snapshot_at")
    content = dict(**legacy["inputs"], method_sha256=legacy["method_sha256"], result=comparable)
    legacy["fingerprint"] = hashlib.sha256(_json(content).encode()).hexdigest()
    assert summarize("a", [legacy], current())["completed"] == 1
    sourced = refresh(
        store,
        "a",
        ids[0],
        "2026-11-06",
        records[0]["inputs"]["nav"],
        records[0]["inputs"]["coverage"],
        source={"path": "synthetic", "sha256": "a" * 64},
    )
    assert summarize("a", [sourced], current())["completed"] == 1
    tampered_source = copy.deepcopy(sourced)
    tampered_source["inputs"]["source"]["path"] = "altered"
    assert summarize("a", [tampered_source], current())["completed"] == 0
    later_day = refresh(store, "a", ids[0], "2026-11-09", None, records[0]["inputs"]["coverage"])
    assert later_day["captured_at"] == sourced["captured_at"]
    assert summarize("a", [later_day, sourced], current())["completed"] == 1
    invalid_latest = copy.deepcopy(later_day)
    invalid_latest["fingerprint"] = "0" * 64
    assert summarize("a", [invalid_latest, sourced], current())["completed"] == 0
    duplicate_conflict = copy.deepcopy(later_day)
    duplicate_conflict["fingerprint"] = "f" * 64
    with pytest.raises(ValueError, match="conflicting"):
        summarize("a", [later_day, duplicate_conflict], current())
    bad_date = copy.deepcopy(later_day)
    bad_date["result"]["valuation_date"] = "20261109"
    with pytest.raises(ValueError, match="valuation date"):
        summarize("a", [bad_date], current())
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
    now[0] = datetime(2026, 11, 12, 12, tzinfo=timezone.utc)
    pending_sale = dict(
        fund_code="new-fund", nav_date="2026-11-12", nav="0.9", observed_at=now[0].isoformat()
    )
    store.advance(buys + sales + [extra_buy, pending_sale])
    unpaid = summarize("a", records, current())
    assert unpaid["pending_payment_count"] == 1
    assert unpaid["unresolved"] == 0
    assert unpaid["completed"] == 20
    assert unpaid["threshold_met"] is (winners > 10)
    malformed = copy.deepcopy(current())
    sale_order = next(
        o for o in malformed["orders"] if o["fund_code"] == "new-fund" and o["side"] == "sell"
    )
    sale_order["allocations"][0]["units_exact"] = "NaN"
    bad = summarize("a", records, malformed)
    assert bad["pending_payment_count"] == 0 and bad["unresolved"] == 1 and not bad["threshold_met"]
    now[0] = datetime(2026, 11, 13, 12, tzinfo=timezone.utc)
    extra_sale = dict(
        fund_code="new-fund", nav_date="2026-11-12", nav="0.9", observed_at=now[0].isoformat()
    )
    store.advance(buys + sales + [extra_buy, extra_sale])
    unverified_loss = summarize("a", records, current())
    assert unverified_loss["unresolved"] == 1
    assert not unverified_loss["threshold_met"]


def test_partially_paid_sales_remain_pending(tmp_path):
    now = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "split.db", lambda: now[0])
    store.create_account("a", "a", 100)
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0",
        redemption_fee_bands=[dict(fee_rate="0")],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=1,
    )
    store.submit_order("a", "b", "f", "buy", "2026-11-04", rules, amount="100")
    now[0] = datetime(2026, 11, 5, 12, tzinfo=timezone.utc)
    history = [dict(fund_code="f", nav_date="2026-11-04", nav="1", observed_at=now[0].isoformat())]
    store.advance(history)
    store.submit_order("a", "s1", "f", "sell", "2026-11-06", rules, units="40")
    now[0] = datetime(2026, 11, 9, 12, tzinfo=timezone.utc)
    history.append(
        dict(fund_code="f", nav_date="2026-11-06", nav="1", observed_at=now[0].isoformat())
    )
    store.advance(history)
    store.submit_order("a", "s2", "f", "sell", "2026-11-10", rules, units="60")
    now[0] = datetime(2026, 11, 10, 12, tzinfo=timezone.utc)
    history.append(
        dict(fund_code="f", nav_date="2026-11-10", nav="1", observed_at=now[0].isoformat())
    )
    store.advance(history)
    with store._connect() as db:
        state = store._load(db, "a")
    assert [o["status"] for o in state["orders"] if o["side"] == "sell"] == ["paid", "executed"]
    result = summarize("a", [], state)
    assert result["pending_payment_count"] == 1 and result["unresolved"] == 0
    state["orders"][1]["allocations"] = []
    result = summarize("a", [], state)
    assert result["pending_payment_count"] == 0 and result["unresolved"] == 1


def test_high_precision_multilot_rounding_uses_allocation_policy(tmp_path):
    from decimal import Decimal, localcontext
    from fractions import Fraction

    now = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "precision.db", lambda: now[0])
    store.create_account("a", "a", 200)
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0",
        redemption_fee_bands=[dict(fee_rate="0.674669964654198225387435748")],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=1,
    )
    store.submit_order("a", "b1", "f", "buy", "2026-11-04", rules, amount="100")
    now[0] = datetime(2026, 11, 5, 12, tzinfo=timezone.utc)
    history = [dict(fund_code="f", nav_date="2026-11-04", nav="1", observed_at=now[0].isoformat())]
    store.advance(history)
    store.submit_order("a", "b2", "f", "buy", "2026-11-06", rules, amount="100")
    now[0] = datetime(2026, 11, 9, 12, tzinfo=timezone.utc)
    history.append(
        dict(fund_code="f", nav_date="2026-11-06", nav="1", observed_at=now[0].isoformat())
    )
    store.advance(history)
    store.submit_order("a", "s1", "f", "sell", "2026-11-10", rules, units="150")
    now[0] = datetime(2026, 11, 10, 12, tzinfo=timezone.utc)
    history.append(
        dict(
            fund_code="f",
            nav_date="2026-11-10",
            nav="0.02113462439689580391357369575",
            observed_at=now[0].isoformat(),
        )
    )
    store.advance(history)
    with store._connect() as db:
        state = store._load(db, "a")
    sell = next(o for o in state["orders"] if o["side"] == "sell")
    assert len(sell["allocations"]) == 2
    assert sum(
        (Fraction(Decimal(a["fee_exact"])) for a in sell["allocations"]), Fraction(0)
    ) != Fraction(Decimal(sell["fee"]))
    with localcontext() as ctx:
        ctx.prec = 4
        result = summarize("a", [], state)
    assert (
        result["pending_payment_count"] == 1
        and result["holding_count"] == 1
        and result["unresolved"] == 0
    )
    invalid = copy.deepcopy(state)
    bad = next(o for o in invalid["orders"] if o["side"] == "sell")
    bad["allocation_policy"] = "unknown"
    assert summarize("a", [], invalid)["unresolved"] == 1
