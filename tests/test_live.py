"""用固定时钟和合成净值验证实时编排及模拟账户的离线行为。

覆盖预测、订单与错误恢复，核对报告保留账本评分及共同日期、待结算边界；
所有调用写入临时目录，不运行真实行情、账户或日程。
"""

import json
from datetime import date, datetime, timedelta
from hashlib import sha256
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from fund_research.live import LiveFund, LiveSession, LiveSettings
from fund_research.models import EvidenceInput, ForecastInput
from fund_research.paper import FundRules


@pytest.fixture
def rig(tmp_path):
    clock = [datetime(2025, 3, 3, 20, 31, tzinfo=ZoneInfo("Asia/Shanghai"))]
    rules = FundRules(
        calendar="XSHG",
        purchase_fee_rate=0,
        redemption_fee_bands=[{"max_days": None, "fee_rate": 0}],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=2,
    )
    funds = [
        LiveFund(
            code=code,
            name=code,
            user_code=code,
            rules=rules,
            rule_sources=["fixture"],
            assumptions=[],
        )
        for code in ["000001", "000002"]
    ]
    settings = LiveSettings(enabled=True, fund_codes=funds, lookback_dates=3)
    state = {"last": date(2025, 3, 3), "fail": False}

    def fetch(code):
        if state["fail"]:
            raise ValueError("fixture fetch failure")
        days = pd.bdate_range(end=state["last"], periods=25)
        return pd.DataFrame(
            {
                "fund_code": code,
                "nav_date": days,
                "unit_nav": [1 + i * 0.01 for i in range(len(days))],
                "observed_at": clock[0].isoformat(),
                "source": "fixture",
            }
        )

    return LiveSession(settings, tmp_path, clock=lambda: clock[0], fetcher=fetch), clock, state


def test_cycle_refresh_and_error_recovery(rig):
    live, clock, state = rig
    report = live.cycle()
    assert len(report["forecasts"]) == 2
    assert all(f["method"] == "pooled_recent_up_frequency" for f in report["forecasts"])
    first_score = next(iter(report["prediction_scores"]["groups"].values()))
    assert first_score["pending"] == 2 and first_score["settled"] == 0
    assert first_score["brier_score"] is None
    accounts = {a["account_id"]: a for a in report["accounts"]}
    assert len(accounts["frequency"]["orders"]) == len(accounts["buy_hold"]["orders"]) == 2
    assert not accounts["sentiment"]["orders"]
    repeated = live.cycle()
    assert (
        len(next(a for a in repeated["accounts"] if a["account_id"] == "frequency")["orders"]) == 2
    )
    clock[0] += timedelta(days=1)
    state["last"] = date(2025, 3, 4)
    updated = live.refresh()
    assert all(f["status"] == "settled" for f in updated["forecasts"])
    assert updated["generated_at"] == clock[0].isoformat()
    score = next(iter(updated["prediction_scores"]["groups"].values()))
    assert (score["settled"], score["target_dates"], score["pending"]) == (2, 1, 0)
    assert updated["prediction_scores"]["weighting"] == "equal_target_date"
    assert set(updated["prediction_scores"]["method_names"].values()) == {
        "pooled_recent_up_frequency"
    }
    assert all(
        o["status"] in ("executed", "confirmed")
        for a in updated["accounts"]
        if a["account_id"] == "buy_hold"
        for o in a["orders"]
    )
    clock[0] += timedelta(days=1)
    state["last"] = date(2025, 3, 5)
    confirmed = live.refresh()
    buy_hold = next(a for a in confirmed["accounts"] if a["account_id"] == "buy_hold")
    assert all(o["status"] == "confirmed" for o in buy_hold["orders"])
    position = buy_hold["positions"][0]
    live.paper.submit_order(
        account_id="buy_hold",
        request_id="sell-fixture",
        fund_code=position["fund_code"],
        side="sell",
        execution_date=date(2025, 3, 6),
        rules=live.funds[position["fund_code"]].rules,
        units=position["available_units_exact"],
    )
    clock[0] += timedelta(days=1)
    state["last"] = date(2025, 3, 6)
    executed = live.refresh()
    assert (
        next(
            o
            for a in executed["accounts"]
            if a["account_id"] == "buy_hold"
            for o in a["orders"]
            if o["side"] == "sell"
        )["status"]
        == "executed"
    )
    clock[0] += timedelta(days=1)
    state["last"] = date(2025, 3, 7)
    awaiting = live.refresh()
    assert (
        next(
            o
            for a in awaiting["accounts"]
            if a["account_id"] == "buy_hold"
            for o in a["orders"]
            if o["side"] == "sell"
        )["status"]
        == "awaiting_payment"
    )
    clock[0] += timedelta(days=3)
    state["last"] = date(2025, 3, 10)
    updated = live.refresh()
    assert (
        next(
            o
            for a in updated["accounts"]
            if a["account_id"] == "buy_hold"
            for o in a["orders"]
            if o["side"] == "sell"
        )["status"]
        == "paid"
    )
    state["fail"] = True
    with pytest.raises(ValueError, match="不完整"):
        live.refresh()
    saved = json.loads((live.root / "report.json").read_text())
    assert saved["status"] == "data_error"
    assert saved["market_data"] == updated["market_data"]
    assert any("fixture fetch failure" in x for x in saved["warnings"])
    assert saved["prediction_scores"] == updated["prediction_scores"]


def test_stale_and_windows(rig):
    live, clock, state = rig
    state["last"] = date(2025, 2, 28)
    with pytest.raises(ValueError, match="最新净值"):
        live.cycle()
    report = json.loads((live.root / "report.json").read_text())
    assert report["status"] == "data_error"
    assert not report["forecasts"]
    assert all(not a["orders"] for a in report["accounts"])
    clock[0] = clock[0].replace(hour=20, minute=29)
    with pytest.raises(ValueError, match="尚未"):
        live.cycle()
    clock[0] = clock[0].replace(hour=20, minute=46)
    with pytest.raises(ValueError, match="超过"):
        live.cycle()
    state["last"] = date(2025, 3, 3)
    live.cycle(bootstrap=True)
    clock[0] += timedelta(days=1)
    with pytest.raises(ValueError, match="超过"):
        live.cycle(bootstrap=True)


def test_sentiment_application_identity(rig):
    live, clock, _ = rig
    live.cycle()
    path, _ = live._history()
    deadline = datetime.fromisoformat(
        json.loads((live.root / "cycle-latest.json").read_text())["deadline"]
    )
    evidence = live.ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/fixture",
            content="合成测试观点",
            observed_at=clock[0],
            query="fixture",
            related_funds=list(live.funds),
        )
    )

    def create_method(name, snapshot=path):
        method = live.ledger.add_method(name=name, hypothesis="fixture", files={"method.txt": name})
        for code in live.funds:
            live.ledger.add_forecast(
                ForecastInput(
                    fund_code=code,
                    base_nav_date=date(2025, 3, 3),
                    target_nav_date=date(2025, 3, 4),
                    information_cutoff=clock[0],
                    deadline=deadline,
                    p_up=0.8,
                    method_id=method.method_id,
                    evidence_ids=[evidence.evidence_id],
                    data_snapshot_sha256=sha256(snapshot.read_bytes()).hexdigest(),
                    rationale="合成测试观点",
                ),
                snapshot=snapshot,
            )
        return method.method_id

    alternate = live.root / "alternate.csv"
    frame = pd.read_csv(path, dtype={"fund_code": str})
    frame["unit_nav"] *= 2
    frame.to_csv(alternate, index=False)
    mismatched = create_method("different market snapshot", alternate)
    with pytest.raises(ValueError, match="本轮基线冻结的行情快照"):
        live.apply_sentiment(mismatched)
    assert not (live.root / "applications" / "2025-03-04.json").exists()
    assert not live.paper.report("sentiment", [])["orders"]

    first = create_method("sentiment fixture")
    report = live.apply_sentiment(first)
    assert len(next(a for a in report["accounts"] if a["account_id"] == "sentiment")["orders"]) == 2
    assert (
        len(
            next(
                a for a in live.apply_sentiment(first)["accounts"] if a["account_id"] == "sentiment"
            )["orders"]
        )
        == 2
    )
    second = create_method("another fixture")
    with pytest.raises(ValueError, match="其它舆情方法"):
        live.apply_sentiment(second)


def test_closed_day_and_fetch_over_deadline_do_not_trade(rig):
    live, clock, state = rig
    clock[0] = clock[0].replace(day=8)
    state["last"] = date(2025, 3, 7)
    with pytest.raises(ValueError, match="非共同基金开放日"):
        live.cycle()
    assert not live.ledger.records("predictions")
    clock[0] = clock[0].replace(day=3)
    state["last"] = date(2025, 3, 3)
    original = live.fetcher

    def slow_fetch(code):
        clock[0] += timedelta(minutes=10)
        return original(code)

    live.fetcher = slow_fetch
    with pytest.raises(ValueError, match="取数完成时已超过"):
        live.cycle()
    report = json.loads((live.root / "report.json").read_text())
    assert report["status"] == "data_error"
    assert not live.ledger.records("predictions")
    assert all(not a["orders"] for a in report["accounts"])
