"""通过临时账本、模拟账户和净值测试只读交易案例构建。"""

from datetime import date, timedelta
from hashlib import sha256

import pytest
from test_live import rig as rig

from fund_research.daily_supervision import refresh
from fund_research.trade_cases import build_trade_cases


@pytest.mark.parametrize(
    "sale_price,label", [("2", "positive"), ("0.5", "negative"), ("1.24", "zero")]
)
def test_completed_case_and_pending(rig, sale_price, label, monkeypatch):
    live, clock, market = rig
    live.cycle()
    clock[0] += timedelta(days=1)
    market["last"] = date(2025, 3, 4)
    live.refresh()
    clock[0] += timedelta(days=1)
    market["last"] = date(2025, 3, 5)
    live.refresh()
    with live.paper._connect() as db:
        state = live.paper._load(db, "frequency")
    buy = next(o for o in state["orders"] if o["fund_code"] == "000001")
    actual_buy = buy["nav"]
    if label == "zero":
        sale_price = actual_buy
    live.paper.submit_order(
        "frequency",
        "synthetic-sell",
        "000001",
        "sell",
        "2025-03-06",
        live.funds["000001"].rules,
        units=buy["units"],
    )
    clock[0] += timedelta(days=1)
    sale_nav = dict(
        fund_code="000001", nav_date="2025-03-06", nav=sale_price, observed_at=clock[0].isoformat()
    )
    live.paper.advance([sale_nav])
    pending = build_trade_cases(live.ledger, live.paper.path, ["frequency"])
    row = next(x for x in pending["cases"] if x["buy_order_id"] == buy["order_id"])
    assert row["status"] == "pending_payment" and row["label"] == "unknown"
    clock[0] += timedelta(days=4)
    live.paper.advance([sale_nav])
    nav = dict(
        fund_code="000001", nav_date="2025-03-10", nav=sale_price, observed_at=clock[0].isoformat()
    )
    coverage = dict(
        fund_code="000001",
        from_date="2025-03-04",
        through_date="2025-03-10",
        observed_at=clock[0].isoformat(),
        source="synthetic",
        complete=True,
        event_types=["cash_dividend", "share_conversion"],
        share_conversion_verified=True,
        share_conversion_unhandled=False,
    )
    path = live.root / "synthetic-case-nav.csv"
    path.write_text(
        f"fund_code,nav_date,unit_nav,observed_at,source\n000001,2025-03-10,{sale_price},{clock[0].isoformat()},synthetic\n"
    )
    source = dict(path=str(path), sha256=sha256(path.read_bytes()).hexdigest())
    snapshot = refresh(
        live.paper, "frequency", buy["order_id"], "2025-03-10", nav, coverage, source=source
    )
    result = build_trade_cases(live.ledger, live.paper.path, ["frequency"])
    row = next(x for x in result["cases"] if x["buy_order_id"] == buy["order_id"])
    assert row["status"] == "unresolved" and row["label"] == "unknown"
    assert row["reasons"] == ["coverage_verification_unavailable"]
    assert row["verified_snapshot"] is None
    assert snapshot["inputs"]["coverage"] == coverage
    profit = float(snapshot["result"]["final_profit_exact"])
    assert ("positive" if profit > 0 else "negative" if profit < 0 else "zero") == label
    # 后续身份测试使用明确标注的离线合成审计结果，不代表可信覆盖。
    from fund_research import trade_cases

    original_audit = trade_cases.audit_batches

    def synthetic_completed(*args):
        audit = original_audit(*args)
        for case in audit["batches"]:
            if case["buy_order_id"] == buy["order_id"] and case["reasons"] == [
                "coverage_verification_unavailable"
            ]:
                case.update(
                    status="completed",
                    reasons=[],
                    verified_snapshot=snapshot,
                    final_profit_exact=snapshot["result"]["final_profit_exact"],
                )
        return audit

    monkeypatch.setattr(trade_cases, "audit_batches", synthetic_completed)
    row = next(
        x
        for x in build_trade_cases(live.ledger, live.paper.path, ["frequency"])["cases"]
        if x["buy_order_id"] == buy["order_id"]
    )
    assert row["prediction"]["prediction_id"] == buy["prediction_id"]
    assert row["label_available_at"] <= result["generated_at"]
    with live.paper._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        request = db.execute(
            "SELECT account, request, payload, order_id FROM requests WHERE account=? AND order_id=?",
            ("frequency", buy["order_id"]),
        ).fetchone()
        db.execute(
            "DELETE FROM requests WHERE account=? AND order_id=?", ("frequency", buy["order_id"])
        )
        db.commit()
    missing_request = build_trade_cases(live.ledger, live.paper.path, ["frequency"])
    assert (
        next(x for x in missing_request["cases"] if x["buy_order_id"] == buy["order_id"])["label"]
        == "unknown"
    )
    with live.paper._connect() as db:
        db.execute("INSERT INTO requests VALUES (?, ?, ?, ?)", request)
    prior_source = path.read_bytes()
    path.write_text("changed")
    broken_source = build_trade_cases(live.ledger, live.paper.path, ["frequency"])
    assert (
        next(x for x in broken_source["cases"] if x["buy_order_id"] == buy["order_id"])["label"]
        == "unknown"
    )
    path.write_bytes(prior_source)

    assert row["grouping"]["fund_code"] == "000001"
    assert row["grouping"]["target_nav_date"] == buy["execution_date"]
    archive = live.ledger.root / "snapshots" / (row["prediction"]["data_snapshot_sha256"] + ".csv")
    original_archive = archive.read_bytes()
    archive.write_bytes(b"changed")
    damaged = build_trade_cases(live.ledger, live.paper.path, ["frequency"])
    assert (
        next(x for x in damaged["cases"] if x["buy_order_id"] == buy["order_id"])["label"]
        == "unknown"
    )
    archive.write_bytes(original_archive)
    original_records = live.ledger.records

    def duplicated_method(kind):
        rows = original_records(kind)
        return rows + [rows[0]] if kind == "methods" else rows

    monkeypatch.setattr(live.ledger, "records", duplicated_method)
    duplicate = build_trade_cases(live.ledger, live.paper.path, ["frequency"])
    assert (
        next(x for x in duplicate["cases"] if x["buy_order_id"] == buy["order_id"])["label"]
        == "unknown"
    )

    def late_prediction(kind):
        rows = original_records(kind)
        if kind == "predictions":
            rows = [
                dict(item, issued_at="2099-01-01T00:00:00Z")
                if item["prediction_id"] == buy["prediction_id"]
                else item
                for item in rows
            ]
        return rows

    monkeypatch.setattr(live.ledger, "records", late_prediction)
    bad = build_trade_cases(live.ledger, live.paper.path, ["frequency"])
    row = next(x for x in bad["cases"] if x["buy_order_id"] == buy["order_id"])
    assert row["status"] == "unresolved" and row["label"] == "unknown"
    live.paper.create_account("shadow-test", "shadow", 1, {"kind": "shadow"})
    with pytest.raises(ValueError, match="shadow"):
        build_trade_cases(live.ledger, live.paper.path, ["shadow-test"])


def test_live_wrapper_readonly_reentrant_and_configuration(rig):
    from hashlib import sha256

    from fund_research.trade_cases import build_live_trade_cases

    live, _, _ = rig
    live.cycle()
    before = sha256(open(live.paper.path, "rb").read()).hexdigest()
    with live.lock:
        result = build_live_trade_cases(live, ["frequency", "sentiment"])
    assert result["cases"]
    assert sha256(open(live.paper.path, "rb").read()).hexdigest() == before
    with pytest.raises(ValueError, match="only"):
        build_live_trade_cases(live, ["buy_hold"])
    live.settings = live.settings.model_copy(
        update={"initial_cash": live.settings.initial_cash + 1}
    )
    with pytest.raises(ValueError, match="configuration"):
        build_live_trade_cases(live, ["frequency"])


def test_live_wrapper_missing_database_and_lock(rig):
    import threading

    from filelock import Timeout

    from fund_research.trade_cases import build_live_trade_cases

    live, _, _ = rig
    path = live.paper.path
    import os

    os.unlink(path)
    with pytest.raises(ValueError, match="existing"):
        build_live_trade_cases(live, ["frequency"])
    assert not os.path.exists(path)
    entered, release = threading.Event(), threading.Event()

    def hold():
        with live.lock:
            entered.set()
            assert release.wait(5)

    worker = threading.Thread(target=hold)
    worker.start()
    try:
        assert entered.wait(5)
        with pytest.raises(Timeout):
            build_live_trade_cases(live, ["frequency"])
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive() and not os.path.exists(path)
