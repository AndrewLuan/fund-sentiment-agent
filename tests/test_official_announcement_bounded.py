"""使用隔离子进程和模拟响应验证公告采集的硬超时包装。"""

import base64
import hashlib
import json
import subprocess

import pytest

from fund_research import official_announcement_bounded as bounded


def invoke(**kwargs):
    data = dict(
        method="GET",
        url="https://www.zofund.com/ws-business-server/fund/productAnn",
        parameters={},
        timeout=(1, 1),
        max_bytes=20,
        max_seconds=3,
        hard_timeout=1,
    )
    data.update(kwargs)
    return bounded.fetch_bounded(**data)


def test_subprocess_timeout_failure_and_success(monkeypatch):
    def fake(*args, **kwargs):
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc).isoformat()
        assert kwargs["timeout"] == 1 and kwargs["check"]
        return subprocess.CompletedProcess(
            args[0],
            0,
            json.dumps(
                dict(
                    raw_base64=base64.b64encode(b"raw").decode(),
                    complete=True,
                    method="GET",
                    url="https://www.zofund.com/ws-business-server/fund/productAnn",
                    parameters={},
                    max_seconds=3,
                    sha256=hashlib.sha256(b"raw").hexdigest(),
                    status_code=200,
                    error=None,
                    started_at=now,
                    observed_at=now,
                    clock_error=False,
                    content_type="application/json",
                    user_agent=None,
                )
            ).encode(),
        )

    monkeypatch.setattr(bounded.subprocess, "run", fake)
    assert invoke()["result"]["raw_bytes"] == b"raw"

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr(bounded.subprocess, "run", timeout)
    result = invoke()
    assert result["worker_status"] == "timeout" and result["response_bytes_status"] == "unknown"

    def failed(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args[0])

    monkeypatch.setattr(bounded.subprocess, "run", failed)
    assert invoke()["worker_status"] == "failed"


def test_real_subprocess_terminates_on_timeout(tmp_path, monkeypatch):
    module = tmp_path / "bounded_test_worker.py"
    module.write_text("import threading\nthreading.Event().wait(30)\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setattr(bounded, "_WORKER", "bounded_test_worker")
    result = invoke(hard_timeout=0.5)
    assert result["worker_status"] == "timeout" and result["result"] is None


def test_bad_timeout_and_invalid_worker_request_no_network():
    for value in (0, -1, True, float("nan")):
        with pytest.raises(ValueError):
            invoke(hard_timeout=value)
    result = invoke(url="https://invalid.example/", hard_timeout=10)
    assert result["worker_status"] == "failed"


def test_worker_response_mismatch_is_failure(monkeypatch):
    def fake(*args, **kwargs):
        result = dict(
            raw_base64=base64.b64encode(b"raw").decode(),
            complete=True,
            method="GET",
            url="https://www.zofund.com/ws-business-server/fund/productAnn",
            parameters={},
            max_seconds=3,
            sha256="0" * 64,
            status_code=200,
            error=None,
        )
        return subprocess.CompletedProcess(args[0], 0, json.dumps(result).encode())

    monkeypatch.setattr(bounded.subprocess, "run", fake)
    result = invoke()
    assert result["worker_status"] == "failed" and result["result"] is None


@pytest.mark.parametrize(
    "damage",
    [
        "missing_time",
        "naive_time",
        "missing_clock",
        "false_without_error",
        "time_reverse",
        "future_time",
    ],
)
def test_invalid_worker_result_rejected(monkeypatch, damage):
    result = dict(
        raw_base64=base64.b64encode(b"raw").decode(),
        complete=True,
        method="GET",
        url="https://www.zofund.com/ws-business-server/fund/productAnn",
        parameters={},
        max_seconds=3,
        sha256=hashlib.sha256(b"raw").hexdigest(),
        status_code=200,
        error=None,
        started_at="2026-11-17T00:00:00+00:00",
        observed_at="2026-11-17T00:00:01+00:00",
        clock_error=False,
        content_type="application/json",
        user_agent=None,
    )
    if damage == "missing_time":
        del result["started_at"]
    if damage == "naive_time":
        result["started_at"] = "2026-11-17T00:00:00"
    if damage == "missing_clock":
        del result["clock_error"]
    if damage == "false_without_error":
        result["complete"] = False
    if damage == "time_reverse":
        result["observed_at"] = "2026-11-16T00:00:00+00:00"
    if damage == "future_time":
        result["started_at"] = "2099-01-01T00:00:00+00:00"
        result["observed_at"] = "2099-01-01T00:00:01+00:00"
    monkeypatch.setattr(
        bounded.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 0, json.dumps(result).encode()),
    )
    assert invoke()["worker_status"] == "failed"


def test_worker_applies_explicit_user_agent(monkeypatch):
    import io

    class Session:
        def __init__(self):
            self.headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    def fetch_page(*, transport, **kwargs):
        assert transport.headers["User-Agent"] == "Mozilla/5.0"
        return {"raw_bytes": b"response"}

    monkeypatch.setattr(bounded.requests, "Session", Session)
    monkeypatch.setattr(bounded, "fetch_page", fetch_page)
    monkeypatch.setattr(
        bounded.sys, "stdin", io.StringIO(json.dumps({"user_agent": "Mozilla/5.0"}))
    )
    out = io.StringIO()
    monkeypatch.setattr(bounded.sys, "stdout", out)
    bounded._main()
    assert json.loads(out.getvalue())["user_agent"] == "Mozilla/5.0"


def test_parent_clock_reversal_is_not_authenticated(monkeypatch):
    from datetime import datetime, timezone

    times = iter(
        [
            datetime(2026, 11, 17, 12, tzinfo=timezone.utc),
            datetime(2026, 11, 17, 11, tzinfo=timezone.utc),
            datetime(2026, 11, 17, 11, tzinfo=timezone.utc),
        ]
    )

    class Clock(datetime):
        @classmethod
        def now(cls, tz):
            return next(times)

    monkeypatch.setattr(bounded, "datetime", Clock)
    monkeypatch.setattr(
        bounded.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a[0], 0, b"{}")
    )
    result = invoke()
    assert result["worker_status"] == "failed" and result["clock_error"]
    assert result["response_bytes_status"] == "unknown" and result["result"] is None
