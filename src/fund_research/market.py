# 功能概述：以 AKShare 的公开数据接口获取已公布单位净值，作为项目的行情薄适配层。
# 主要职责：fetch_nav_history 接收六位基金代码，调用单位净值接口；
# normalize_nav_history 用 pandas 校验和整理上游表，返回 NAV_COLUMNS 规定的五列；
# MarketDataError 表示上游结构或净值内容不符合本项目的单位净值契约。
# 代码库关系：依赖 AKShare 与 pandas，供命令入口、预测输入和结果结算使用；
# 不复制上游 HTTP/JavaScript 解析，不启动任何 LLM，不读取或修改项目基金配置。
# 输入输出与副作用：fetch_nav_history 会访问东方财富，观察时间取请求完成后的 UTC；
# nav_date 是净值所属日，observed_at 只是本次获取时间，不能冒充历史发布时间。
# 空结果保留为空表；缺失或异常值、重复日期显式报错，不填值、不换累计净值或盘中估值；
# 网络异常保留原异常，不在此层增加隐藏重试、缓存、磁盘写入或预测行为。

from __future__ import annotations

import re
from datetime import UTC, datetime

import pandas as pd

NAV_COLUMNS = ["fund_code", "nav_date", "unit_nav", "observed_at", "source"]


class MarketDataError(ValueError):
    """上游数据不满足单位净值数据契约。"""


def _validate_fund_code(fund_code: str) -> None:
    if not isinstance(fund_code, str) or re.fullmatch(r"[0-9]{6}", fund_code) is None:
        raise ValueError("fund_code must be a six-digit string")


def normalize_nav_history(
    fund_code: str,
    raw: pd.DataFrame,
    *,
    observed_at: datetime,
) -> pd.DataFrame:
    """校验 AKShare 单位净值表，并附加本次观测时间和来源。"""
    _validate_fund_code(fund_code)
    if not isinstance(observed_at, datetime) or observed_at.utcoffset() is None:
        raise ValueError("observed_at must be a timezone-aware datetime")
    observation = observed_at.astimezone(UTC)
    if not isinstance(raw, pd.DataFrame):
        raise MarketDataError("AKShare must return a pandas DataFrame")
    if raw.empty:
        return pd.DataFrame(
            {
                "fund_code": pd.Series(dtype="str"),
                "nav_date": pd.Series(dtype="object"),
                "unit_nav": pd.Series(dtype="float64"),
                "observed_at": pd.Series(dtype="datetime64[ns, UTC]"),
                "source": pd.Series(dtype="str"),
            }
        )

    required = {"净值日期", "单位净值"}
    if not required.issubset(raw.columns) or not raw.columns.is_unique:
        raise MarketDataError("AKShare response requires unique 净值日期 and 单位净值 columns")
    data = raw.loc[:, ["净值日期", "单位净值"]].copy()
    data.columns = ["nav_date", "unit_nav"]
    try:
        data["nav_date"] = pd.to_datetime(data["nav_date"], errors="raise").dt.date
        data["unit_nav"] = pd.to_numeric(data["unit_nav"], errors="raise").astype(float)
    except (ValueError, TypeError) as exc:
        raise MarketDataError("AKShare contains an invalid NAV date or value") from exc
    if data["nav_date"].isna().any():
        raise MarketDataError("AKShare contains a missing NAV date")
    if data["nav_date"].duplicated().any():
        raise MarketDataError("AKShare contains duplicate NAV dates; resolve the source conflict")
    if not data["unit_nav"].between(0, float("inf"), inclusive="neither").all():
        raise MarketDataError("AKShare contains a missing, non-finite or non-positive unit NAV")

    data["fund_code"] = fund_code
    data["observed_at"] = observation
    data["source"] = (
        f"akshare.fund_open_fund_info_em; https://fund.eastmoney.com/pingzhongdata/{fund_code}.js"
    )
    return data.loc[:, NAV_COLUMNS].sort_values("nav_date", ignore_index=True)


def fetch_nav_history(fund_code: str) -> pd.DataFrame:
    """获取全部已公布单位净值；不推断下一估值日或源站首次发布时间。"""
    _validate_fund_code(fund_code)
    import akshare as ak

    raw = ak.fund_open_fund_info_em(symbol=fund_code, indicator="单位净值走势")
    return normalize_nav_history(fund_code, raw, observed_at=datetime.now(UTC))
