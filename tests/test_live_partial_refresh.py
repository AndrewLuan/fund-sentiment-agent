"""合成批次验证逐基金行情刷新、监督来源和模拟账户隔离。

使用临时数据库、可控时钟与注入行情，覆盖部分/全部失败、版本证据、订单推进、
预测结算和中断报告；绝不访问真实行情或账户。
"""

import json
from datetime import date, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from fund_research.daily_supervision import read_account_snapshots
from fund_research.live import LiveFund, LiveSession, LiveSettings
from fund_research.paper import FundRules


@pytest.fixture
def rig(tmp_path):
    now = [datetime(2025, 3, 3, 20, 31, tzinfo=ZoneInfo("Asia/Shanghai"))]
    state = {"last": date(2025, 3, 3), "failed": set()}
    rules = FundRules(
        calendar="XSHG",
        purchase_fee_rate=0,
        redemption_fee_bands=[{"max_days": None, "fee_rate": 0}],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=2,
    )
    codes = ["000001", "000002"]
    settings = LiveSettings(
        enabled=True,
        fund_codes=[
            LiveFund(
                code=c, name=c, user_code=c, rules=rules, rule_sources=["fixture"], assumptions=[]
            )
            for c in codes
        ],
        lookback_dates=3,
        daily_supervision_enabled=True,
        shadow_enabled=True,
        shadow_buy_amounts={c: "100" for c in codes},
        shadow_buy_sources={c: "fixture" for c in codes},
    )

    def fetch(code):
        if code in state["failed"]:
            raise TimeoutError(f"synthetic {code} failure")
        days = pd.bdate_range(end=state["last"], periods=25)
        return pd.DataFrame(
            dict(
                fund_code=code,
                nav_date=days,
                unit_nav=[1 + i * 0.01 for i in range(25)],
                observed_at=now[0].isoformat(),
                source="fixture",
            )
        )

    live = LiveSession(settings, tmp_path, clock=lambda: now[0], fetcher=fetch)
    live.cycle()
    return live, now, state


def test_partial_settles_available_fund_and_preserves_latest(rig):
    live, now, state = rig
    previous_latest = (live.root / "market-latest.json").read_bytes()
    previous_predictions = live.ledger.records("predictions")
    before = live.paper.report("frequency", [])
    state.update(last=date(2025, 3, 4), failed={"000002"})
    now[0] += timedelta(days=1)
    report = live.refresh()
    assert report["status"] == "data_error"
    assert (live.root / "market-latest.json").read_bytes() == previous_latest
    assert live.ledger.records("predictions") == previous_predictions
    market = {m["fund_code"]: m for m in report["market_data"]}
    assert market["000001"]["status"] == "available"
    assert market["000001"]["latest_nav_date"] == "2025-03-04"
    assert market["000002"]["status"] == "failed"
    assert market["000002"]["latest_nav_date"] is None
    forecasts = {x["fund_code"]: x for x in report["forecasts"]}
    assert forecasts["000001"]["status"] == "settled"
    assert forecasts["000002"]["status"] == "pending"
    account = next(a for a in report["accounts"] if a["account_id"] == "frequency")
    orders = {o["fund_code"]: o for o in account["orders"]}
    assert {o["order_id"] for o in account["orders"]} == {o["order_id"] for o in before["orders"]}
    assert orders["000001"]["status"] == "executed"
    assert orders["000002"]["status"] == "pending"
    assert account["equity_curve"] == before["equity_curve"]
    manifest = report["refresh_batch"]["manifest"]
    assert sha256(Path(manifest["path"]).read_bytes()).hexdigest() == manifest["sha256"]
    assert any(
        e.get("fund_code") == "000002" and "collection failed" in e["error"]
        for e in report["daily_supervision"]["errors"]
    )


def test_partial_supervision_uses_fund_snapshot_and_hides_shadow_values(rig):
    live, now, state = rig
    state["last"] = date(2025, 3, 4)
    now[0] += timedelta(days=1)
    first = live.refresh()
    assert first["status"] == "provisional"
    old_latest = (live.root / "market-latest.json").read_bytes()
    old_curve = next(a for a in first["accounts"] if a["account_id"] == "frequency")["equity_curve"]
    state.update(last=date(2025, 3, 5), failed={"000002"})
    now[0] += timedelta(days=1)
    partial = live.refresh()
    assert partial["status"] == "data_error"
    assert (live.root / "market-latest.json").read_bytes() == old_latest
    account = next(a for a in partial["accounts"] if a["account_id"] == "frequency")
    pos = {p["fund_code"]: p for p in account["positions"]}
    assert all(o["status"] == "confirmed" for o in account["orders"])
    assert pos["000001"]["market_value"] is not None
    assert pos["000002"]["market_value"] is None
    assert account["equity"] is None and account["equity_curve"] == old_curve
    assert any("最大回撤" in w for w in partial["warnings"])
    shadow = {s["fund_code"]: s for s in partial["shadow"]["scenarios"]}
    shadow_accounts = {a["account_id"]: a for a in partial["shadow"]["accounts"]}
    assert shadow_accounts[shadow["000002"]["id"]]["equity"] is None
    snapshots = read_account_snapshots(live.paper.path, "frequency")["snapshots"]
    today = [s for s in snapshots if s["result"]["valuation_date"] == "2025-03-05"]
    assert len(today) == 1
    source = today[0]["inputs"]["source"]
    captured = next(r for r in partial["refresh_batch"]["results"] if r["fund_code"] == "000001")
    assert source == {k: captured["snapshot"][k] for k in ("path", "sha256")}
    assert any(e.get("fund_code") == "000002" for e in partial["daily_supervision"]["errors"])
    views = {
        item["fund_code"]: item
        for item in partial["advice_view"]["strategy"]
        if item["account_id"] == "frequency"
    }
    assert partial["advice_view"]["supervision_status"] == "partial"
    assert views["000001"]["observation_update_status"] == "updated"
    assert views["000002"]["observation_update_status"] == "unknown"


def test_zero_success_raises_and_reports_current_failures(rig):
    live, now, state = rig
    latest = (live.root / "market-latest.json").read_bytes()
    now[0] += timedelta(days=1)
    state.update(last=date(2025, 3, 4), failed=set(live.funds))
    with pytest.raises(ValueError, match="不完整"):
        live.refresh()
    report = json.loads((live.root / "report.json").read_bytes())
    assert report["status"] == "data_error"
    assert all(
        m["status"] == "failed" and m["latest_nav_date"] is None for m in report["market_data"]
    )
    assert (live.root / "market-latest.json").read_bytes() == latest
    manifest = report["refresh_batch"]["manifest"]
    assert sha256(Path(manifest["path"]).read_bytes()).hexdigest() == manifest["sha256"]
    assert {e.get("fund_code") for e in report["daily_supervision"]["errors"]} >= set(live.funds)


def test_interruption_preserves_actual_batch_and_does_not_settle(rig, monkeypatch):
    live, now, state = rig
    state.update(last=date(2025, 3, 4), failed={"000002"})
    now[0] += timedelta(days=1)
    latest = (live.root / "market-latest.json").read_bytes()

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic advance failure")

    monkeypatch.setattr(live.paper, "advance", fail)
    with pytest.raises(RuntimeError, match="advance failure"):
        live.refresh()
    report = json.loads((live.root / "report.json").read_bytes())
    assert report["status"] == "data_error" and report["refresh_batch"]["manifest"]
    assert (live.root / "market-latest.json").read_bytes() == latest
    assert all(p["status"] == "pending" for p in report["forecasts"])


def test_fund_source_and_high_precision_nav_preserved_in_settlement_and_supervision(rig):
    live, now, state = rig
    original = live.fetcher

    def fetch(code):
        frame = original(code)
        if code == "000001":
            frame["source"] = "NA"
            frame.loc[frame.nav_date.dt.date == state["last"], "unit_nav"] = 0.10000000000000002
        return frame

    live.fetcher = fetch
    state["last"] = date(2025, 3, 4)
    now[0] += timedelta(days=1)
    report = live.refresh()
    assert report["status"] == "provisional"
    entry = next(x for x in report["refresh_batch"]["results"] if x["fund_code"] == "000001")
    data = pd.read_csv(entry["snapshot"]["path"], dtype=str, keep_default_na=False)
    nav = data.loc[data.nav_date == "2025-03-04", "unit_nav"].iloc[0]
    assert nav == "0.10000000000000002" and set(data.source) == {"NA"}
    frequency = next(a for a in report["accounts"] if a["account_id"] == "frequency")
    order = next(o for o in frequency["orders"] if o["fund_code"] == "000001")
    assert order["nav"] == nav
    snapshots = read_account_snapshots(live.paper.path, "frequency")["snapshots"]
    today = [
        s
        for s in snapshots
        if s["result"]["valuation_date"] == "2025-03-04"
        and (s["inputs"]["nav"] or {}).get("fund_code") == "000001"
    ]
    assert len(today) == 1
    assert today[0]["inputs"]["nav"]["nav"] == nav
    assert today[0]["inputs"]["nav"]["source"] == "NA"
    _, restored = live._history()
    actual = restored[
        (restored.fund_code == "000001") & (restored.nav_date == date(2025, 3, 4))
    ].iloc[0]
    assert str(actual.unit_nav) == nav and actual.source == "NA"


def test_scoped_supervision_failure_preserves_other_updates(rig, monkeypatch):
    from fund_research import daily_supervision

    live, now, state = rig
    now[0] += timedelta(days=1)
    state["last"] = date(2025, 3, 4)
    live.refresh()
    now[0] += timedelta(days=1)
    state["last"] = date(2025, 3, 5)
    original = daily_supervision.refresh

    def fail_one(store, account_id, buy_id, valuation_date, nav, coverage, **kwargs):
        if account_id == "frequency" and nav and nav["fund_code"] == "000001":
            raise ValueError("synthetic one-order supervision failure")
        return original(store, account_id, buy_id, valuation_date, nav, coverage, **kwargs)

    monkeypatch.setattr(daily_supervision, "refresh", fail_one)
    report = live.refresh()
    assert report["advice_view"]["supervision_status"] == "partial"
    items = {
        x["fund_code"]: x
        for x in report["advice_view"]["strategy"]
        if x["account_id"] == "frequency"
    }
    assert items["000001"]["observation_update_status"] == "unknown"
    assert items["000002"]["observation_update_status"] == "updated"
    shadow = {
        x["fund_code"]: x for x in report["advice_view"]["shadow"] if x["account_id"] == "frequency"
    }
    assert shadow["000001"]["observation_update_status"] == "updated"


def test_zero_nav_progresses_existing_lifecycle_without_new_execution(rig):
    live, now, state = rig
    now[0] += timedelta(days=1)
    state["last"] = date(2025, 3, 4)
    first = live.refresh()
    live.paper.submit_order(
        "sentiment",
        "waiting",
        "000001",
        "buy",
        date(2025, 3, 5),
        live.funds["000001"].rules,
        amount="1",
    )
    frequency = next(a for a in first["accounts"] if a["account_id"] == "frequency")
    curve = frequency["equity_curve"]
    now[0] += timedelta(days=1)
    state.update(last=date(2025, 3, 5), failed=set(live.funds))
    with pytest.raises(ValueError, match="不完整"):
        live.refresh()
    report = json.loads((live.root / "report.json").read_bytes())
    frequency = next(a for a in report["accounts"] if a["account_id"] == "frequency")
    assert all(o["status"] == "confirmed" for o in frequency["orders"])
    assert frequency["equity_curve"] == curve
    pending = next(a for a in report["accounts"] if a["account_id"] == "sentiment")
    assert pending["orders"][0]["status"] == "pending"
    assert all(a["orders"][0]["status"] == "confirmed" for a in report["shadow"]["accounts"])

    live.paper.create_account("dividend", "Dividend fixture", 100, {"distribution_mode": "cash"})
    fund_rules = live.funds["000001"].rules
    live.paper.submit_order(
        "dividend", "buy", "000001", "buy", date(2025, 3, 6), fund_rules, amount=100
    )
    now[0] += timedelta(days=1)
    state.update(last=date(2025, 3, 6), failed=set())
    live.refresh()
    now[0] += timedelta(days=1)
    state.update(last=date(2025, 3, 7), failed=set(live.funds))
    with pytest.raises(ValueError):
        live.refresh()
    buy = live.paper.report("dividend", [])["orders"][0]
    assert buy["status"] == "confirmed"
    event = dict(
        event_id="fixture",
        fund_code="000001",
        source_url="https://example.org/event",
        source_sha256="a" * 64,
        observed_at=now[0].isoformat(),
        record_date="2025-03-07",
        ex_date="2025-03-10",
        payment_date="2025-03-11",
        amount_per_unit="0.1",
        entitlement_basis="confirmation_date_no_share_conversions",
        payment_basis="simulated_payment_date_close",
        rounding_basis="exact_decimal_no_channel_rounding",
    )
    live.paper.register_cash_dividend("dividend", event)
    live.paper.submit_order(
        "dividend", "sell", "000001", "sell", date(2025, 3, 10), fund_rules, units=buy["units"]
    )
    now[0] += timedelta(days=3)
    state.update(last=date(2025, 3, 10), failed=set())
    live.refresh()
    saved = live.paper.report("dividend", [])
    assert saved["orders"][-1]["status"] == "executed"
    assert saved["cash_dividends"][0]["status"] == "receivable"
    now[0] += timedelta(days=1)
    state.update(last=date(2025, 3, 11), failed=set(live.funds))
    with pytest.raises(ValueError):
        live.refresh()
    result = live.paper.report("dividend", [])
    assert result["orders"][-1]["status"] == "awaiting_payment"
    assert result["cash_dividends"][0]["status"] == "paid"
    assert result["equity_curve"] == saved["equity_curve"]
    now[0] += timedelta(days=1)
    state["last"] = date(2025, 3, 12)
    with pytest.raises(ValueError):
        live.refresh()
    result = live.paper.report("dividend", [])
    assert result["orders"][-1]["status"] == "paid"
    assert result["equity_curve"] == saved["equity_curve"]
