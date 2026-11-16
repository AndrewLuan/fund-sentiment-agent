"""以模拟 transport 测试单页采集约束、原件及失败状态。"""

import hashlib

import pytest
import requests

from fund_research.official_announcement_http import fetch_page

URL = "https://www.zofund.com/ws-business-server/fund/productAnn"


class Response:
    def __init__(self, status=200, chunks=(b"abc",)):
        self.status_code = status
        self.chunks = chunks
        self.headers = {"Content-Type": "application/json"}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def iter_content(self, chunk_size):
        return iter(self.chunks)


class Transport:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def request(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def call(transport=None, **updates):
    kwargs = dict(
        method="GET",
        url=URL,
        parameters={"pageNum": 1},
        timeout=(1, 2),
        max_bytes=10,
        max_seconds=5,
        transport=transport,
    )
    kwargs.update(updates)
    return fetch_page(**kwargs)


def test_default_offline_and_allowlist():
    with pytest.raises(ValueError, match="transport"):
        call()
    for update in (
        dict(url="https://evil.example/"),
        dict(method="POST"),
        dict(url=URL + "?x=1"),
        dict(url="https://www.zofund.com.evil.example/ws-business-server/fund/productAnn"),
    ):
        with pytest.raises(ValueError, match="allowed"):
            call(Transport(Response()), **update)


def test_bytes_repeated_and_post():
    t = Transport(Response(chunks=(b"ab", b"c")))
    one = call(t)
    two = call(t)
    assert len(t.calls) == 2 and one["raw_bytes"] == two["raw_bytes"] == b"abc"
    assert one["sha256"] == hashlib.sha256(b"abc").hexdigest() and one["complete"]
    assert t.calls[0][1]["allow_redirects"] is False and t.calls[0][1]["params"] == {"pageNum": 1}
    post = Transport(Response())
    result = call(
        post,
        method="POST",
        url="https://www.bosera.com/column/infoList.json",
        parameters={"pageNo": "1"},
    )
    assert result["complete"] and post.calls[0][1]["data"] == {"pageNo": "1"}


def test_failure_redirect_and_truncation():
    redirect = call(Transport(Response(status=302)))
    assert (
        not redirect["complete"]
        and redirect["status_code"] == 302
        and redirect["raw_bytes"] == b"abc"
    )
    truncated = call(Transport(Response(chunks=(b"123456", b"789012"))))
    assert not truncated["complete"] and truncated["raw_bytes"] == b"1234567890"
    failure = call(Transport(requests.Timeout("timed out")))
    assert (
        not failure["complete"]
        and failure["error"]["type"] == "Timeout"
        and failure["raw_bytes"] == b""
    )


def test_error_body_and_raw_url_characters():
    response = call(Transport(Response(status=503, chunks=(b"error ", b"detail"))))
    assert response["status_code"] == 503 and response["raw_bytes"] == b"error deta"
    assert not response["complete"] and response["error"]
    response = call(Transport(Response(status=503, chunks=(b"down",))))
    assert response["raw_bytes"] == b"down" and "HTTP status 503" in response["error"]["message"]
    for suffix in ("\n", "\t", " ", "\x00"):
        with pytest.raises(ValueError, match="allowed"):
            call(Transport(Response()), url=URL + suffix)


def test_clock_reversal_is_explicit(monkeypatch):
    from datetime import datetime, timezone

    from fund_research import official_announcement_http as module

    times = iter(
        [
            datetime(2026, 11, 17, 12, tzinfo=timezone.utc),
            datetime(2026, 11, 17, 11, tzinfo=timezone.utc),
        ]
    )

    class Clock:
        @staticmethod
        def now(tz):
            return next(times)

    monkeypatch.setattr(module, "datetime", Clock)
    result = call(Transport(Response()))
    assert (
        result["clock_error"] and not result["complete"] and result["error"]["type"] == "ClockError"
    )


def test_elapsed_budget_keeps_received_bytes(monkeypatch):
    from fund_research import official_announcement_http as module

    times = iter([0.0, 0.2, 1.1])
    monkeypatch.setattr(module.time, "monotonic", lambda: next(times))
    result = call(Transport(Response(chunks=(b"abc", b"def"))), max_seconds=1)
    assert result["raw_bytes"] == b"abc" and not result["complete"]
    assert result["error"]["type"] == "TimeoutError" and "budget" in result["error"]["message"]


def test_elapsed_budget_must_be_positive():
    for value in (0, -1, True, float("nan")):
        with pytest.raises(ValueError, match="elapsed budget"):
            call(Transport(Response()), max_seconds=value)


def test_budget_waits_for_blocking_chunk_boundary(monkeypatch):
    import threading

    from fund_research import official_announcement_http as module

    entered, release = threading.Event(), threading.Event()
    tick = [0.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: tick[0])

    class BlockingResponse(Response):
        def iter_content(self, chunk_size):
            entered.set()
            assert release.wait(5)
            yield b"late"

    results = []
    worker = threading.Thread(
        target=lambda: results.append(call(Transport(BlockingResponse()), max_seconds=1))
    )
    worker.start()
    try:
        assert entered.wait(5)
        tick[0] = 2.0
        assert worker.is_alive() and not results
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive() and results[0]["raw_bytes"] == b"late"
    assert not results[0]["complete"] and results[0]["error"]["type"] == "TimeoutError"
