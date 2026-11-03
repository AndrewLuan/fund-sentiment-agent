# 功能概述：离线验证行情薄适配的时间、单位净值和来源契约，不访问真实基金数据源。
# 主要职责：验证净值所属日与采集时刻分离、空数据保留、无效数据显式失败，以及
# fetch_nav_history 只选择 AKShare 单位净值入口、不用估值或累计净值替代。
# 代码库关系：使用 pytest、pandas 和 monkeypatch 测试 fund_research.market；
# 所有基金代码和净值均为接口测试样例，不设置项目目标基金、不生成研究预测。
# 日期回归案例确认适配层复用实验日期约束，不把时区或日内时刻截断为净值所属日。
# 输入输出与副作用：固定样例传入 normalize_nav_history；网络入口替换为内存函数，
# 测试中不得写项目账本、缓存、配置或调用外部 LLM。

from datetime import UTC, date, datetime, timedelta, timezone

import pandas as pd
import pytest

from fund_research import market


def test_nav_dates_are_not_observation_dates_and_rows_are_sorted():
    raw = pd.DataFrame({"净值日期": ["2026-10-26", "2026-10-23"], "单位净值": ["1.2", "1.1"]})
    observed = datetime(2026, 10, 28, 21, tzinfo=timezone(timedelta(hours=8)))

    result = market.normalize_nav_history("000001", raw, observed_at=observed)

    assert list(result.columns) == market.NAV_COLUMNS
    assert result["nav_date"].tolist() == [date(2026, 10, 23), date(2026, 10, 26)]
    assert result["unit_nav"].tolist() == [1.1, 1.2]
    assert result["fund_code"].tolist() == ["000001", "000001"]
    assert result["observed_at"].tolist() == [observed.astimezone(UTC)] * 2
    assert all(
        "https://fund.eastmoney.com/pingzhongdata/000001.js" in item for item in result["source"]
    )
    assert raw["单位净值"].tolist() == ["1.2", "1.1"]


def test_empty_upstream_is_empty_standard_table():
    result = market.normalize_nav_history("000001", pd.DataFrame(), observed_at=datetime.now(UTC))
    assert result.empty
    assert list(result.columns) == market.NAV_COLUMNS
    assert str(result["observed_at"].dtype) == "datetime64[ns, UTC]"


@pytest.mark.parametrize("code", ["12345", "1234567", "１２３４５６", "000001 ", 1, None])
def test_invalid_fund_code_fails_before_network(code):
    with pytest.raises(ValueError, match="six-digit"):
        market.fetch_nav_history(code)


@pytest.mark.parametrize(
    "raw",
    [
        pd.DataFrame({"净值日期": ["2026-10-26"], "累计净值": [1.2]}),
        pd.DataFrame({"净值日期": ["invalid"], "单位净值": [1.2]}),
        pd.DataFrame({"净值日期": [None], "单位净值": [1.2]}),
        pd.DataFrame({"净值日期": ["2026-10-26"] * 2, "单位净值": [1.2, 1.3]}),
        pd.DataFrame({"净值日期": ["2026-10-26"], "单位净值": [None]}),
        pd.DataFrame({"净值日期": ["2026-10-26"], "单位净值": [float("inf")]}),
        pd.DataFrame({"净值日期": ["2026-10-26"], "单位净值": [0.0]}),
        pd.DataFrame({"净值日期": ["2026-10-26"], "单位净值": [-1.0]}),
    ],
)
def test_bad_source_data_is_not_silently_replaced_or_dropped(raw):
    with pytest.raises(market.MarketDataError):
        market.normalize_nav_history("000001", raw, observed_at=datetime.now(UTC))


def test_naive_observation_time_is_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        market.normalize_nav_history("000001", pd.DataFrame(), observed_at=datetime(2026, 10, 28))


@pytest.mark.parametrize("value", ["2025-01-02T23:30:00", "2025-01-02T00:00:00+08:00", "NaT"])
def test_nav_timestamp_is_rejected_before_date_truncation(value):
    raw = pd.DataFrame({"净值日期": [value], "单位净值": [1.0]})
    with pytest.raises(market.MarketDataError, match="invalid NAV date"):
        market.normalize_nav_history(
            "000001", raw, observed_at=datetime(2025, 1, 3, 12, tzinfo=UTC)
        )
    assert raw.loc[0, "净值日期"] == value


def test_fetch_selects_only_unit_nav_and_records_time_after_response(monkeypatch):
    import akshare

    received_at = None

    def fake_fetch(*, symbol, indicator):
        nonlocal received_at
        assert (symbol, indicator) == ("000001", "单位净值走势")
        received_at = datetime.now(UTC)
        return pd.DataFrame({"净值日期": [date(2026, 10, 26)], "单位净值": [1.2]})

    monkeypatch.setattr(akshare, "fund_open_fund_info_em", fake_fetch)
    result = market.fetch_nav_history("000001")
    assert received_at <= result.loc[0, "observed_at"] <= datetime.now(UTC)


def test_network_failure_propagates_without_fallback(monkeypatch):
    import akshare

    calls = []

    def fail(**kwargs):
        calls.append(kwargs)
        raise ConnectionError("source unavailable")

    monkeypatch.setattr(akshare, "fund_open_fund_info_em", fail)
    with pytest.raises(ConnectionError, match="source unavailable"):
        market.fetch_nav_history("000001")
    assert len(calls) == 1
