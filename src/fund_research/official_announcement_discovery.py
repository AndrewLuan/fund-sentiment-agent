"""按显式预算发现单一基金管理人公告页面，保留原始响应及失败。

逐页复用有界采集与站点解析；可在解析前向调用者提供的 capture_sink 交接原件。
sink 的持久化由调用者实现并负责，缺省结果仅在内存中。total_seconds 与 page_seconds
限制发起采集时的预算，解析和 sink 执行不受硬截止保护，进程创建及调度可能增加耗时。
覆盖、公告正文和份额适用性保持待核验；华安目录的基金关联由后续逐条核验。
"""

import math
import time
from copy import deepcopy

from . import bosera_discovery, huaan_discovery, zofund_discovery
from .official_announcement_bounded import fetch_bounded


def _request(site, fund, page):
    if site == "huaan" and fund == "022653":
        return "GET", f"https://www.huaan.com.cn/list/624/{page}.shtml", {}
    if site == "bosera" and fund == "023520":
        return (
            "POST",
            "https://www.bosera.com/column/infoList.json",
            dict(pageNo=str(page), classid="0002000200030005", fundCode=fund),
        )
    if site == "zofund" and fund == "003096":
        return (
            "GET",
            "https://www.zofund.com/ws-business-server/fund/productAnn",
            dict(
                productId=391,
                pageNum=page,
                pageSize=10,
                isPreview="0",
                type="2",
                startDate="",
                endDate="",
                keyword="",
                selectTime="",
                siteno="main",
                merchantId="0",
            ),
        )
    raise ValueError("unsupported site and fund")


def discover(
    *,
    site,
    fund_code,
    pages,
    max_pages,
    total_seconds,
    page_seconds,
    max_bytes,
    timeout,
    user_agent=None,
    capture_sink=None,
):
    """按给定页码顺序采集，每页原始结果和错误单独保留。"""
    if (
        not isinstance(pages, list)
        or not pages
        or any(type(page) is not int or page < 1 for page in pages)
    ):
        raise ValueError("positive page list required")
    if type(max_pages) is not int or max_pages < 1 or len(pages) > max_pages:
        raise ValueError("page budget exceeded")
    for value in (total_seconds, page_seconds):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError("positive elapsed budget required")
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("positive byte limit required")
    if capture_sink is not None and not callable(capture_sink):
        raise ValueError("capture sink must be callable")
    requests = [_request(site, fund_code, page) for page in pages]
    start = time.monotonic()
    results = []
    for page, (method, endpoint, params) in zip(pages, requests, strict=True):
        remaining = total_seconds - (time.monotonic() - start)
        record = dict(
            page=page,
            method=method,
            endpoint=endpoint,
            parameters=params,
            coverage_status="unknown",
        )
        if remaining <= 0:
            record.update(status="not_requested", reason="total_budget_exhausted")
            results.append(record)
            continue
        try:
            fetched = fetch_bounded(
                method=method,
                url=endpoint,
                parameters=params,
                timeout=timeout,
                max_bytes=max_bytes,
                max_seconds=min(page_seconds, remaining),
                hard_timeout=min(page_seconds, remaining),
                user_agent=user_agent,
            )
            record["fetch"] = fetched
            if capture_sink is None:
                record["capture_status"] = "not_persisted"
            else:
                try:
                    capture_sink(deepcopy(record))
                except Exception as exc:
                    record.update(
                        capture_status="sink_failed",
                        status="sink_failed",
                        reason=f"{type(exc).__name__}: {exc}",
                    )
                    results.append(record)
                    continue
                record["capture_status"] = "handed_off_caller_managed"
            response = fetched.get("result")
            if (
                fetched.get("worker_status") != "completed"
                or not response
                or not response.get("complete")
            ):
                record.update(status="fetch_failed", reason="incomplete_response")
            else:
                common = dict(observed_at=response["observed_at"], sha256=response["sha256"])
                if site == "huaan":
                    parsed = huaan_discovery.parse_directory(
                        response["raw_bytes"], url=endpoint, **common
                    )
                elif site == "bosera":
                    parsed = bosera_discovery.parse_directory(
                        response["raw_bytes"],
                        fund_code=fund_code,
                        page=page,
                        endpoint=endpoint,
                        method=method,
                        form=params,
                        **common,
                    )
                else:
                    parsed = zofund_discovery.parse_directory(
                        response["raw_bytes"],
                        endpoint=endpoint,
                        method=method,
                        params=params,
                        **common,
                    )
                record.update(status="parsed", parsed=parsed)
        except Exception as exc:
            record.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        results.append(record)
    return dict(site=site, fund_code=fund_code, coverage_status="unknown", pages=results)
