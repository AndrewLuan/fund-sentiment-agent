"""受限采集基金管理人公告目录的单页原始 HTTP 响应。

fetch_page 接收明确的官方 URL、GET/POST 参数、超时和字节上限；默认无 transport，
调用者须显式提供 requests.Session 或兼容对象才执行网络请求。接口禁止重定向，
返回实际起止时刻、状态、原字节、哈希及错误，不解析公告、不写账本或账户。
调用者负责逐次持久化返回结果及限速；相同请求分别执行并保留。
max_seconds 是块边界检查预算，不能中断正在阻塞的读取；持续滴流可能不断刷新
读取超时，因而预算不构成总时长硬上限。需要硬期限时由有界进程编排。
"""

import hashlib
import json
import math
import re
import time
from datetime import datetime, timezone
from urllib.parse import urlsplit

import requests


def _permitted(method, url):
    if any(c.isspace() or ord(c) < 32 or 127 <= ord(c) <= 159 for c in url):
        return False
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.query or parts.fragment or parts.username or parts.password:
        return False
    return (
        (
            method == "GET"
            and parts.netloc == "www.huaan.com.cn"
            and re.fullmatch(r"/list/624/[1-9][0-9]*\.shtml", parts.path) is not None
        )
        or (
            method == "GET"
            and parts.netloc == "www.zofund.com"
            and parts.path == "/ws-business-server/fund/productAnn"
        )
        or (
            method == "POST"
            and parts.netloc == "www.bosera.com"
            and parts.path == "/column/infoList.json"
        )
    )


def fetch_page(*, method, url, parameters, timeout, max_bytes, max_seconds, transport=None):
    """执行一个允许的请求；响应过大或失败保留已读字节及错误。"""
    if not isinstance(url, str) or not _permitted(method, url):
        raise ValueError("request endpoint not allowed")
    if not isinstance(parameters, dict):
        raise ValueError("request parameters must be an object")
    parameters = json.loads(json.dumps(parameters, ensure_ascii=False, allow_nan=False))
    if (
        not isinstance(timeout, (tuple, list))
        or len(timeout) != 2
        or any(
            isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0
            for x in timeout
        )
    ):
        raise ValueError("positive connect and read timeout required")
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("positive byte limit required")
    if (
        isinstance(max_seconds, bool)
        or not isinstance(max_seconds, (int, float))
        or not math.isfinite(max_seconds)
        or max_seconds <= 0
    ):
        raise ValueError("positive elapsed budget required")
    if transport is None:
        raise ValueError("explicit transport required; network disabled by default")
    started = datetime.now(timezone.utc)
    monotonic_start = time.monotonic()

    def check_budget():
        if time.monotonic() - monotonic_start > max_seconds:
            raise TimeoutError("elapsed request budget exceeded")

    body = bytearray()
    status, content_type, error = None, None, None
    try:
        kwargs = dict(timeout=tuple(timeout), stream=True, allow_redirects=False)
        kwargs["params" if method == "GET" else "data"] = parameters
        with transport.request(method, url, **kwargs) as response:
            status = response.status_code
            content_type = response.headers.get("Content-Type")
            iterator = iter(response.iter_content(chunk_size=65536))
            while True:
                check_budget()
                try:
                    chunk = next(iterator)
                except StopIteration:
                    check_budget()
                    break
                if not chunk:
                    check_budget()
                    continue
                remaining = max_bytes - len(body)
                body.extend(chunk[:remaining])
                if len(chunk) > remaining:
                    raise ValueError("response exceeds byte limit")
                check_budget()
            if status != 200:
                raise ValueError(f"HTTP status {status}")
    except (requests.RequestException, OSError, ValueError) as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
    finished = datetime.now(timezone.utc)
    clock_error = finished < started
    if clock_error and error is None:
        error = dict(type="ClockError", message="wall clock moved backwards")
    raw = bytes(body)
    return dict(
        method=method,
        url=url,
        parameters=parameters,
        started_at=started.isoformat(),
        observed_at=finished.isoformat(),
        status_code=status,
        max_seconds=max_seconds,
        content_type=content_type,
        raw_bytes=raw,
        sha256=hashlib.sha256(raw).hexdigest(),
        error=error,
        clock_error=clock_error,
        complete=error is None and not clock_error,
    )
