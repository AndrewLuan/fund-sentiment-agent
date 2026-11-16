"""以有界 Python 子进程执行单页官方公告请求，返回可持久化的结果。

沿用 subprocess.run 的 timeout、杀死并等待子进程语义；进程创建本身及操作系统
调度可能增加耗时。超时后无法取得子进程内尚未返回的响应前缀，明确记录未知。
"""

import base64
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone

import requests

from .official_announcement_http import fetch_page

_WORKER = "fund_research.official_announcement_bounded"


def fetch_bounded(
    *, method, url, parameters, timeout, max_bytes, max_seconds, hard_timeout, user_agent=None
):
    """执行一次单页请求；超时或子进程故障返回失败记录。"""
    if (
        isinstance(hard_timeout, bool)
        or not isinstance(hard_timeout, (int, float))
        or not math.isfinite(hard_timeout)
        or hard_timeout <= 0
    ):
        raise ValueError("positive hard timeout required")
    if user_agent is not None and (
        not isinstance(user_agent, str)
        or not user_agent
        or any(ord(c) < 32 or ord(c) > 126 for c in user_agent)
    ):
        raise ValueError("invalid user agent")
    request = dict(
        user_agent=user_agent,
        method=method,
        url=url,
        parameters=parameters,
        timeout=timeout,
        max_bytes=max_bytes,
        max_seconds=max_seconds,
    )
    raw = json.dumps(request, ensure_ascii=False, allow_nan=False).encode()
    started = datetime.now(timezone.utc)
    try:
        completed = subprocess.run(
            [sys.executable, "-m", _WORKER],
            input=raw,
            capture_output=True,
            timeout=hard_timeout,
            check=True,
        )
        finished = datetime.now(timezone.utc)
        if finished < started:
            raise ValueError("parent wall clock moved backwards")
        result = json.loads(completed.stdout)
        body = base64.b64decode(result.pop("raw_base64"), validate=True)
        start_time = datetime.fromisoformat(result["started_at"])
        end_time = datetime.fromisoformat(result["observed_at"])
        clock_error = result["clock_error"]
        error = result["error"]
        if (
            start_time.utcoffset() != timezone.utc.utcoffset(start_time)
            or end_time.utcoffset() != timezone.utc.utcoffset(end_time)
            or not started <= start_time <= end_time <= finished
            or type(clock_error) is not bool
            or clock_error != (end_time < start_time)
            or (
                error is not None
                and (
                    not isinstance(error, dict)
                    or not isinstance(error.get("type"), str)
                    or not isinstance(error.get("message"), str)
                )
            )
            or type(result.get("status_code")) not in (int, type(None))
            or (
                result.get("content_type") is not None
                and not isinstance(result["content_type"], str)
            )
            or result.get("user_agent") != user_agent
            or (result.get("complete") is True)
            != (error is None and not clock_error and result.get("status_code") == 200)
            or (not result.get("complete") and error is None)
            or any(
                result.get(key) != request[key]
                for key in ("method", "url", "parameters", "max_seconds")
            )
            or type(max_bytes) is not int
            or len(body) > max_bytes
            or result.get("sha256") != hashlib.sha256(body).hexdigest()
            or type(result.get("complete")) is not bool
            or (
                result["complete"]
                and (result.get("error") is not None or result.get("status_code") != 200)
            )
        ):
            raise ValueError("worker response identity or content mismatch")
        result["raw_bytes"] = body
        return dict(
            request=request,
            started_at=started.isoformat(),
            finished_at=finished.isoformat(),
            hard_timeout=hard_timeout,
            worker_status="completed",
            result=result,
        )
    except subprocess.TimeoutExpired:
        status, error = "timeout", "hard subprocess timeout exceeded"
    except (subprocess.CalledProcessError, OSError, ValueError, KeyError, TypeError) as exc:
        status, error = "failed", f"{type(exc).__name__}: {exc}"
    finished = datetime.now(timezone.utc)
    return dict(
        request=request,
        started_at=started.isoformat(),
        finished_at=finished.isoformat(),
        clock_error=finished < started,
        hard_timeout=hard_timeout,
        worker_status=status,
        error=error,
        result=None,
        response_bytes_status="unknown",
    )


def _main():
    request = json.load(sys.stdin)
    user_agent = request.pop("user_agent")
    with requests.Session() as session:
        if user_agent is not None:
            session.headers["User-Agent"] = user_agent
        result = fetch_page(**request, transport=session)
    result["user_agent"] = user_agent
    result["raw_base64"] = base64.b64encode(result.pop("raw_bytes")).decode("ascii")
    json.dump(result, sys.stdout, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    _main()
