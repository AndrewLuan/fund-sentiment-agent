"""离线验证保存概率回放的成交时序、费用和输入边界。

fixture 生成五个开放日、一个基金的合成净值与显式规则；run 通过公开入口复用
LiveSession 与 PaperStore，检查下一日成交、可赎回与到账延迟、费用及现金对照。
异常测试验证面板与日期在创建目录前被拒绝；输入数据、观察时间及档案假设单独核验。
全部账户和 SQLite 文件位于 pytest 临时目录，不访问真实行情或账户。
"""

from copy import deepcopy
from datetime import date

import pandas as pd
import pytest

from fund_research.live import LiveFund, LiveSettings
from fund_research.paper import FundRules
from fund_research.paper_replay import ReplayProbability, replay_saved_probabilities

DAYS = pd.bdate_range("2025-03-03", periods=5).date.tolist()


@pytest.fixture
def case(tmp_path):
    rules = FundRules(
        calendar="XSHG",
        purchase_fee_rate=0,
        redemption_fee_bands=[{"max_days": 7, "fee_rate": 0.1}, {"max_days": None, "fee_rate": 0}],
        confirmation_sessions=1,
        redemption_available_sessions=2,
        redemption_payment_sessions=2,
    )
    settings = LiveSettings(
        enabled=True,
        initial_cash=1000,
        fund_codes=[
            LiveFund(
                code="000001",
                name="合成",
                user_code="000001",
                rules=rules,
                rule_sources=["fixture"],
                assumptions=[],
            )
        ],
    )
    history = pd.DataFrame(
        [
            {
                "fund_code": "000001",
                "nav_date": d.isoformat(),
                "unit_nav": p,
                "observed_at": "2026-10-01T00:00:00Z",
                "source": "fixture",
            }
            for d, p in zip(DAYS, [1, 2, 3, 1, 1], strict=True)
        ]
    )
    probs = [
        ReplayProbability(
            fund_code="000001",
            base_nav_date=DAYS[i],
            target_nav_date=DAYS[i + 1],
            probabilities={"signal": p, "flat": 0.5},
        )
        for i, p in enumerate([0.55, 0.45, 0.45, 0.45])
    ]

    def run(history=history, samples=probs, destination=None, settings=settings):
        return replay_saved_probabilities(
            history,
            samples,
            settings=settings,
            destination=destination or tmp_path / "out",
            development_target_before=date(2026, 10, 1),
        )

    return tmp_path, settings, history, probs, run


def test_purchase_sale_delay_fees_and_cash_controls(case):
    tmp, settings, history, probs, run = case
    before = history.copy(deep=True)
    result = run()
    pd.testing.assert_frame_equal(history, before)
    assert (
        result["evaluation_status"] == "development_reuse"
        and result["time_mode"] == "archive_assumption"
    )
    assert result["nav_accounting"] == "unit_nav_with_unaudited_corporate_actions"
    assert result["formal_forecasts_created"] is False and result["auto_adoption"] is False

    assert result["source_observed_at"] == {
        "min": "2026-10-01T00:00:00+00:00",
        "max": "2026-10-01T00:00:00+00:00",
    }
    accounts = {a["account_id"]: a for a in result["accounts"]}
    signal = accounts["signal"]
    buy, sell = signal["orders"]
    assert (
        buy["execution_date"] == "2025-03-04" and buy["nav"] == "2" and float(buy["units"]) == 500
    )
    assert buy["confirm_date"] == "2025-03-05" and buy["available_date"] == "2025-03-06"
    curve = {x["valuation_date"]: x["equity"] for x in signal["equity_curve"]}
    assert curve["2025-03-04"] == 1000 and curve["2025-03-05"] == 1500
    assert sell["submitted_at"].startswith("2025-03-06") and sell["execution_date"] == "2025-03-07"
    assert sell["status"] == "executed" and sell["payment_date"] == "2025-03-11"
    # 500份×1元赎回，短持费率10%，到账450元；截止期末款项仍待到账。
    assert float(sell["fee"]) == 50 and float(sell["proceeds"]) == 450
    assert signal["cash"] == 0 and signal["pending_cash"] == 450 and signal["equity"] == 450
    for name in ("cash", "flat"):
        assert accounts[name]["orders"] == [] and accounts[name]["equity"] == 1000
    assert (
        len(accounts["buy_hold"]["orders"]) == 1
        and accounts["buy_hold"]["orders"][0]["side"] == "buy"
    )


def test_last_day_buy_is_executed_and_pending_confirmation(case):
    _, _, _, probs, run = case
    rows = [
        row.model_copy(update={"probabilities": {"signal": p, "flat": 0.5}})
        for row, p in zip(probs, [0.5, 0.5, 0.5, 0.55], strict=True)
    ]
    account = next(a for a in run(samples=rows)["accounts"] if a["account_id"] == "signal")
    order = account["orders"][0]
    assert (
        order["submitted_at"].startswith("2025-03-06") and order["execution_date"] == "2025-03-07"
    )
    assert order["status"] == "executed" and order["confirm_date"] == "2025-03-10"
    assert account["pending_units_value"] == 1000 and account["equity"] == 1000


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_day",
        "missing_fund",
        "duplicate",
        "candidate_columns",
        "next_session",
        "unknown_fund",
        "missing_nav",
        "duplicate_nav",
    ],
)
def test_invalid_panel_rejected_before_directory(case, mutation):
    tmp, settings, history, probs, run = case
    rows = deepcopy(probs)
    frame = history.copy(deep=True)
    if mutation == "missing_day":
        rows.pop(1)
    elif mutation == "missing_fund":
        other = settings.fund_codes[0].model_copy(update={"code": "000002", "user_code": "000002"})
        settings = settings.model_copy(update={"fund_codes": [settings.fund_codes[0], other]})
    elif mutation == "duplicate":
        rows.append(rows[0])
    elif mutation == "candidate_columns":
        rows[1] = rows[1].model_copy(update={"probabilities": {"other": 0.5}})
    elif mutation == "next_session":
        rows[0] = rows[0].model_copy(update={"target_nav_date": DAYS[2]})
    elif mutation == "unknown_fund":
        rows[0] = rows[0].model_copy(update={"fund_code": "000002"})
    elif mutation == "missing_nav":
        frame = frame.iloc[:-1]
    elif mutation == "duplicate_nav":
        frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    dest = tmp / "reject"
    with pytest.raises(ValueError):
        run(history=frame, samples=rows, destination=dest, settings=settings)
    assert not dest.exists()


def test_existing_destination_rejected(case):
    tmp, _, _, _, run = case
    dest = tmp / "existing"
    dest.mkdir()
    (dest / "marker").write_text("keep")
    with pytest.raises(FileExistsError):
        run(destination=dest)
    assert (dest / "marker").read_text() == "keep" and list(dest.iterdir()) == [dest / "marker"]


def test_future_invalid_nav_ignored_and_history_unchanged(case):
    _, _, history, _, run = case
    frame = pd.concat(
        [
            history,
            pd.DataFrame(
                [
                    {
                        "fund_code": "000001",
                        "nav_date": "2025-03-10",
                        "unit_nav": "not-a-number",
                        "observed_at": "not-a-date",
                        "source": "fixture",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    original = frame.copy(deep=True)
    result = run(history=frame)
    pd.testing.assert_frame_equal(frame, original)
    assert result["source_observed_at"] == {
        "min": "2026-10-01T00:00:00+00:00",
        "max": "2026-10-01T00:00:00+00:00",
    }
    assert result["last_target"] == "2025-03-07"
