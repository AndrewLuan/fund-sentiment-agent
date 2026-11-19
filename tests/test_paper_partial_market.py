"""用临时 SQLite 和受控时钟验证部分行情下的模拟账户和影子账户。

覆盖持仓及待确认买入估值、待成交申请、净值恢复、曲线暂停，以及订单和分红推进。
所有数据来自合成净值与显式基金规则，不访问真实账户或网络。
"""

from datetime import datetime, timezone

import pytest
import test_paper_dividends

from fund_research.paper import PaperStore
from fund_research.shadow import ShadowStore, scenario_identity

dividend_scenario = test_paper_dividends.scenario


def rules(confirmation_sessions=1):
    return dict(
        calendar="XSHG",
        purchase_fee_rate="0",
        redemption_fee_bands=[dict(fee_rate="0")],
        confirmation_sessions=confirmation_sessions,
        redemption_available_sessions=confirmation_sessions,
        redemption_payment_sessions=max(2, confirmation_sessions),
    )


def row(code, day, nav, now):
    return dict(fund_code=code, nav_date=day, nav=nav, observed_at=now.isoformat())


def test_partial_market_marks_affected_positions_and_executed_buys_unknown(tmp_path):
    now = [datetime(2026, 11, 3, 13, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "paper.db", clock=lambda: now[0])
    store.create_account("a", "A", 200)
    store.submit_order("a", "a1", "a", "buy", "2026-11-04", rules(), amount=100)
    store.submit_order("a", "b1", "b", "buy", "2026-11-04", rules(2), amount=50)
    now[0] = datetime(2026, 11, 4, 13, tzinfo=timezone.utc)
    history = [row("a", "2026-11-04", "1", now[0]), row("b", "2026-11-04", "2", now[0])]
    store.advance(history)
    curve = list(store.report("a", history)["equity_curve"])
    now[0] = datetime(2026, 11, 5, 13, tzinfo=timezone.utc)
    history.append(row("a", "2026-11-05", "1.1", now[0]))
    store.advance(history, record_equity=False)
    partial = store.report("a", history, unavailable_funds={"b"})
    assert [o["status"] for o in partial["orders"]] == ["confirmed", "executed"]
    assert partial["cash"] == 50
    assert partial["positions"][0]["fund_code"] == "a"
    assert partial["positions"][0]["market_value"] == 110
    assert partial["pending_units_value"] is None
    assert partial["equity"] is None and partial["total_return"] is None
    assert partial["valuation_unavailable_funds"] == {"b": ["executed_buy"]}
    assert "b" in partial["warnings"][-1]
    assert partial["equity_curve"] == curve
    # 同一份旧历史在未声明取数失败时沿用兼容估值。
    assert store.report("a", history)["equity"] == 210

    now[0] = datetime(2026, 11, 6, 13, tzinfo=timezone.utc)
    history.append(row("a", "2026-11-06", "1.1", now[0]))
    store.advance(history, record_equity=False)
    partial = store.report("a", history, unavailable_funds={"b"})
    positions = {p["fund_code"]: p for p in partial["positions"]}
    assert partial["orders"][1]["status"] == "confirmed"
    assert positions["a"]["market_value"] == 110
    assert positions["b"]["market_value"] is None
    assert positions["b"]["nav"] is None and positions["b"]["nav_date"] is None
    assert partial["valuation_unavailable_funds"] == {"b": ["position"]}
    assert partial["equity"] is None and partial["equity_curve"] == curve

    history.append(row("b", "2026-11-06", "2.2", now[0]))
    store.advance(history)
    recovered = store.report("a", history)
    assert recovered["valuation_unavailable_funds"] == {}
    assert recovered["equity"] == 215
    assert recovered["total_return"] == pytest.approx(0.075)
    assert len(recovered["equity_curve"]) == len(curve) + 1


def test_pending_buy_and_cash_account_retain_known_amounts(tmp_path):
    now = [datetime(2026, 11, 3, 13, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "paper.db", clock=lambda: now[0])
    store.create_account("cash", "Cash", 100)
    store.create_account("pending", "Pending", 100)
    store.submit_order("pending", "p", "b", "buy", "2026-11-04", rules(), amount=60)
    cash = store.report("cash", [], unavailable_funds={"b"})
    pending = store.report("pending", [], unavailable_funds={"b"})
    assert (cash["cash"], cash["equity"]) == (100, 100)
    assert (pending["cash"], pending["pending_cash"], pending["equity"]) == (40, 60, 100)
    assert pending["orders"][0]["status"] == "pending"
    assert pending["valuation_unavailable_funds"] == {}
    with pytest.raises(ValueError, match="collection"):
        store.report("cash", [], unavailable_funds="b")
    with pytest.raises(ValueError, match="boolean"):
        store.advance([], record_equity=None)


def test_curve_pause_preserves_sale_payment_and_dividend_progress(dividend_scenario):
    store, now, history, event, fund_rules = dividend_scenario
    store.register_cash_dividend("a", event)
    store.submit_order("a", "sell", "f", "sell", "2026-11-06", fund_rules, units=100)
    curve = list(store.report("a", history)["equity_curve"])
    now[0] = datetime(2026, 11, 6, 13, tzinfo=timezone.utc)
    history.append(row("f", "2026-11-06", "1", now[0]))
    store.advance(history, record_equity=False)
    partial = store.report("a", history)
    assert partial["orders"][-1]["status"] == "executed"
    assert partial["cash_dividends"][0]["status"] == "receivable"
    assert partial["equity_curve"] == curve
    now[0] = datetime(2026, 11, 10, 13, tzinfo=timezone.utc)
    store.advance(history, record_equity=False)
    paid = store.report("a", history)
    assert paid["orders"][-1]["status"] == "paid"
    assert paid["cash_dividends"][0]["status"] == "paid"
    assert paid["cash"] == 110
    assert paid["equity_curve"] == curve


def test_shadow_transmits_partial_market_and_curve_pause(tmp_path):
    now = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]
    store = ShadowStore(tmp_path / "shadow.db", clock=lambda: now[0])
    sid = scenario_identity("strategy", "request", "1")
    store.create_buy(
        sid,
        advice_id="forecast",
        strategy_account="strategy",
        advice_request_id="request",
        scenario_version="1",
        snapshot_sha256="a" * 64,
        method_id="fixture",
        fund_code="b",
        execution_date="2026-11-04",
        cutoff="2026-11-03T13:00:00+00:00",
        amount="100",
        rules=rules(),
        probability=0.8,
    )
    now[0] = datetime(2026, 11, 4, 13, tzinfo=timezone.utc)
    history = [row("b", "2026-11-04", "1", now[0])]
    store.advance(history)
    curve = list(store.report(sid, history)["equity_curve"])
    partial = store.report(sid, history, unavailable_funds={"b"})
    assert partial["pending_units_value"] is None and partial["equity"] is None
    now[0] = datetime(2026, 11, 5, 13, tzinfo=timezone.utc)
    store.advance(history, record_equity=False)
    partial = store.report(sid, history, unavailable_funds={"b"})
    assert partial["orders"][0]["status"] == "confirmed"
    assert partial["positions"][0]["market_value"] is None
    assert partial["equity_curve"] == curve
    history.append(row("b", "2026-11-05", "1.1", now[0]))
    store.advance(history)
    assert store.report(sid, history)["equity"] == 110
