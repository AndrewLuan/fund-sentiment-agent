# 功能概述：以 AKShare 获取已公布单位净值，并用 requests 单次获取分红拆分原始事件页，
# 作为项目的行情与事件来源薄适配层；两个入口彼此独立，不借事件采集重新请求净值。
# 主要职责：fetch_nav_history 接收六位基金代码，调用单位净值接口；
# normalize_nav_history 用 pandas 校验和整理上游表，返回 NAV_COLUMNS 规定的五列；
# fetch_event_page 校验同一六位代码，仅流式 GET 固定东方财富 fhsp 页面一次，返回原始
# HTML 字节与完成/失败清单；不解析页面、NAV 或事件，不调用 AKShare，不写文件。
# _EVENT_PAGE_* 固定 1 MiB 保存上限、连接/读取 timeout=(10,20)、64 KiB 分块与45秒预算；
# 预算在收到响应、每个分块及结束时检查，不能硬中断正在阻塞的请求或读取。
# MarketDataError 表示上游结构、净值内容或事件页响应不满足相应入口的契约。
# 代码库关系：依赖 AKShare、pandas 与 requests，供命令入口、预测输入和结果结算使用；
# 不复制上游 HTTP/JavaScript 解析，不启动任何 LLM，不读取或修改项目基金配置。
# 输入输出与副作用：fetch_nav_history 会访问东方财富，观察时间取请求完成后的 UTC；
# nav_date 是净值所属日，observed_at 只是本次获取时间，不能冒充历史发布时间。
# 空结果保留为空表；缺失或异常值、重复日期显式报错，不填值、不换累计净值或盘中估值；
# normalize_nav_history 按需复用 experiment._date_column，拒绝带时区、日内时间及空日期，
# 不先截断再当作日频净值。该调用只校验日期，不训练模型或验证源站历史可用性。
# 网络异常保留原异常，不在此层增加隐藏重试、缓存、磁盘写入或预测行为。
# 事件页入口另行返回 failed 清单和已保存字节，最多保存前1MiB；调用方负责存证及非零退出。
# 仅接受200、text/html与非空响应体，下载成功仍为 downloaded_unparsed；不跟随重定向。
# retrieved_at 是下载完成或失败后的真实 UTC；declared_encoding 只记录 Content-Type
# 显式 charset，不猜测编码。SHA256 对应 requests 解压后实际返回/保存的字节，失败也计算。

from __future__ import annotations

import hashlib
import re
import time
from datetime import UTC, datetime
from email.message import Message
from typing import Any

import pandas as pd
import requests

NAV_COLUMNS = ["fund_code", "nav_date", "unit_nav", "observed_at", "source"]
_EVENT_PAGE_MAX_BYTES = 1024 * 1024
_EVENT_PAGE_TIMEOUT = (10, 20)
_EVENT_PAGE_CHUNK_BYTES = 64 * 1024
_EVENT_PAGE_BUDGET_SECONDS = 45


class MarketDataError(ValueError):
    """上游数据不满足对应行情或事件页入口的契约。"""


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
    from .experiment import _date_column

    try:
        data["nav_date"] = _date_column(data["nav_date"], "nav_date").dt.date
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


def fetch_event_page(fund_code: str) -> tuple[bytes, dict[str, Any]]:
    """单次下载事件页；失败也返回已保存字节与清单，调用方负责存证及退出状态。"""
    _validate_fund_code(fund_code)
    url = f"https://fundf10.eastmoney.com/fhsp_{fund_code}.html"
    started = time.monotonic()
    payload = bytearray()
    manifest: dict[str, Any] = {
        "fund_code": fund_code,
        "url": url,
        "status": "failed",
        "http_status": None,
        "content_type": None,
        "declared_encoding": None,
    }

    def check_budget() -> None:
        if time.monotonic() - started > _EVENT_PAGE_BUDGET_SECONDS:
            raise TimeoutError("event page exceeded the 45-second elapsed check budget")

    try:
        with requests.get(
            url, stream=True, timeout=_EVENT_PAGE_TIMEOUT, allow_redirects=False
        ) as response:
            manifest["http_status"] = response.status_code
            content_type = response.headers.get("Content-Type")
            manifest["content_type"] = content_type
            if content_type:
                header = Message()
                header["Content-Type"] = content_type
                manifest["declared_encoding"] = header.get_param("charset") or None
            check_budget()
            if response.status_code != 200:
                raise MarketDataError(f"event page requires HTTP 200, got {response.status_code}")
            if not content_type or content_type.split(";", 1)[0].strip().lower() != "text/html":
                raise MarketDataError("event page requires Content-Type text/html")
            for chunk in response.iter_content(chunk_size=_EVENT_PAGE_CHUNK_BYTES):
                if chunk:
                    remaining = _EVENT_PAGE_MAX_BYTES - len(payload)
                    payload.extend(chunk[:remaining])
                    if len(chunk) > remaining:
                        raise MarketDataError(
                            "event page exceeds 1 MiB; only the first 1 MiB retained"
                        )
                check_budget()
            if not payload:
                raise MarketDataError("event page response body is empty")
        check_budget()
        manifest["status"] = "downloaded_unparsed"
    except (requests.RequestException, MarketDataError, TimeoutError) as exc:
        manifest["error"] = {"type": type(exc).__name__, "message": str(exc)}
    body = bytes(payload)
    manifest.update(
        {
            "retrieved_at": datetime.now(UTC).isoformat(),
            "bytes": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
            "elapsed_seconds": time.monotonic() - started,
        }
    )
    return body, manifest
