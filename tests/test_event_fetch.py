# 功能概述：离线验证东方财富事件页的单次受限下载，不重复真实采集或接触净值接口。
# 主要职责：StreamResponse 模拟分块与中途异常；测试请求参数、完成时间、原始字节哈希、
# HTTP/媒体类型/空体失败、部分内容保留、1MiB上限及逐块预算，确认失败不会重试。
# 代码库关系：只调用 market.fetch_event_page，requests.get 与 Session.request 全部替换，
# AKShare、fetch_nav_history 与 normalize_nav_history 都设置为禁止入口。
# 输入输出与副作用：仅使用内存假响应和可控单调时钟；不联网、不写文件、不解析事件或NAV。

import hashlib
import sys
from datetime import UTC, datetime
from unittest.mock import Mock

import pytest
import requests

from fund_research import market


class StreamResponse:
    def __init__(self, chunks, *, status=200, content_type="text/html; charset=gb2312"):
        self.chunks = chunks
        self.status_code = status
        self.headers = {} if content_type is None else {"Content-Type": content_type}
        self.encoding = "ISO-8859-1"  # 模拟 requests 的猜测值，不能冒充显式 charset。
        self.chunk_size = None
        self.iterated = 0
        self.closed_at = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed_at = datetime.now(UTC)

    def iter_content(self, *, chunk_size):
        self.chunk_size = chunk_size
        for chunk in self.chunks:
            self.iterated += 1
            if callable(chunk):
                chunk = chunk()
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk


@pytest.fixture
def network(monkeypatch):
    forbidden = Mock(side_effect=AssertionError("unexpected NAV, AKShare or real request"))
    get = Mock(side_effect=AssertionError("test must provide one fake response"))
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(requests.sessions.Session, "request", forbidden)
    monkeypatch.setattr(market, "fetch_nav_history", forbidden)
    monkeypatch.setattr(market, "normalize_nav_history", forbidden)

    class ForbiddenAkshare:
        def __getattr__(self, name):
            raise AssertionError(f"AKShare entry is forbidden: {name}")

    monkeypatch.setitem(sys.modules, "akshare", ForbiddenAkshare())
    yield get
    forbidden.assert_not_called()


def _respond(network, response):
    network.reset_mock()
    network.side_effect = None
    network.return_value = response


def _assert_payload_manifest(body, manifest):
    assert manifest["bytes"] == len(body)
    assert manifest["sha256"] == hashlib.sha256(body).hexdigest()
    assert datetime.fromisoformat(manifest["retrieved_at"]).utcoffset().total_seconds() == 0
    assert manifest["elapsed_seconds"] >= 0


def test_single_streaming_request_preserves_raw_html_and_completion_time(network):
    response = StreamResponse([b"<html>", b"", b"raw event source", b"</html>"])
    _respond(network, response)
    before = datetime.now(UTC)
    body, manifest = market.fetch_event_page("000001")
    after = datetime.now(UTC)

    network.assert_called_once_with(
        "https://fundf10.eastmoney.com/fhsp_000001.html",
        stream=True,
        timeout=(10, 20),
        allow_redirects=False,
    )
    assert response.chunk_size == 64 * 1024
    assert body == b"<html>raw event source</html>"
    assert manifest["status"] == "downloaded_unparsed"
    assert manifest["http_status"] == 200
    assert manifest["content_type"] == "text/html; charset=gb2312"
    assert manifest["declared_encoding"] == "gb2312"
    assert before <= response.closed_at <= datetime.fromisoformat(manifest["retrieved_at"]) <= after
    assert "error" not in manifest
    _assert_payload_manifest(body, manifest)


def test_invalid_fund_codes_fail_before_any_request(network):
    for code in ("12345", "１２３４５６", "000001 ", 1, None):
        with pytest.raises(ValueError, match="six-digit"):
            market.fetch_event_page(code)
    network.assert_not_called()


def test_http_partial_redirect_and_error_responses_are_failed_without_body_or_retry(network):
    for status in (206, 302, 404):
        response = StreamResponse([b"must not consume this body"], status=status)
        _respond(network, response)
        body, manifest = market.fetch_event_page("000001")
        network.assert_called_once()
        assert manifest["status"] == "failed"
        assert manifest["http_status"] == status
        assert "HTTP 200" in manifest["error"]["message"]
        assert body == b"" and response.iterated == 0
        assert response.closed_at is not None
        _assert_payload_manifest(body, manifest)


def test_html_type_and_nonempty_body_are_required_and_encoding_is_not_guessed(network):
    for content_type, chunks, expected_error in (
        ("application/json", [b"{}"], "text/html"),
        (None, [b"<html/>"], "text/html"),
        ("text/html", [b"", b""], "empty"),
    ):
        response = StreamResponse(chunks, content_type=content_type)
        _respond(network, response)
        body, manifest = market.fetch_event_page("000001")
        network.assert_called_once()
        assert manifest["status"] == "failed"
        assert expected_error in manifest["error"]["message"]
        assert manifest["declared_encoding"] is None
        assert body == b""
        _assert_payload_manifest(body, manifest)


def test_connection_failure_has_a_finished_failed_manifest_and_no_retry(network):
    network.side_effect = requests.ConnectTimeout("connection timed out")
    before = datetime.now(UTC)
    body, manifest = market.fetch_event_page("000001")
    after = datetime.now(UTC)
    network.assert_called_once()
    assert body == b"" and manifest["status"] == "failed"
    assert manifest["http_status"] is None
    assert manifest["content_type"] is None
    assert manifest["error"] == {"type": "ConnectTimeout", "message": "connection timed out"}
    assert before <= datetime.fromisoformat(manifest["retrieved_at"]) <= after
    _assert_payload_manifest(body, manifest)


def test_midstream_failure_keeps_received_bytes_and_actual_failure_time(network):
    response = StreamResponse([b"<html>partial", requests.ReadTimeout("read timed out"), b"never"])
    _respond(network, response)
    body, manifest = market.fetch_event_page("000001")
    network.assert_called_once()
    assert body == b"<html>partial"
    assert manifest["status"] == "failed"
    assert manifest["http_status"] == 200
    assert manifest["error"]["type"] == "ReadTimeout"
    assert response.iterated == 2
    assert response.closed_at <= datetime.fromisoformat(manifest["retrieved_at"])
    _assert_payload_manifest(body, manifest)


def test_one_mib_boundary_is_accepted_but_overflow_is_failed_and_capped(network):
    limit = 1024 * 1024
    for extra, expected_status in ((b"", "downloaded_unparsed"), (b"overflow", "failed")):
        response = StreamResponse([b"x" * limit, extra, b""], content_type="Text/HTML")
        _respond(network, response)
        body, manifest = market.fetch_event_page("000001")
        network.assert_called_once()
        assert body == b"x" * limit
        assert manifest["status"] == expected_status
        assert manifest["declared_encoding"] is None
        if extra:
            assert "1 MiB" in manifest["error"]["message"]
            assert response.iterated == 2
        _assert_payload_manifest(body, manifest)


def test_elapsed_budget_is_checked_after_response_and_chunks_without_claiming_hard_interrupt(
    network, monkeypatch
):
    clock = {"elapsed": 0.0}
    monkeypatch.setattr(market.time, "monotonic", lambda: clock["elapsed"])

    def slow_chunk():
        clock["elapsed"] = 45.1
        return b"second"

    response = StreamResponse([b"first", slow_chunk, b"never"])
    _respond(network, response)
    body, manifest = market.fetch_event_page("000001")
    network.assert_called_once()
    assert body == b"firstsecond"
    assert manifest["status"] == "failed"
    assert manifest["error"]["type"] == "TimeoutError"
    assert manifest["elapsed_seconds"] == 45.1
    assert response.iterated == 2
    _assert_payload_manifest(body, manifest)

    clock["elapsed"] = 0.0
    response = StreamResponse([b"not consumed"])

    def slow_headers(*args, **kwargs):
        clock["elapsed"] = 46.0
        return response

    network.reset_mock()
    network.side_effect = slow_headers
    body, manifest = market.fetch_event_page("000001")
    network.assert_called_once()
    assert body == b"" and manifest["status"] == "failed"
    assert manifest["elapsed_seconds"] == 46.0
    assert response.iterated == 0
    _assert_payload_manifest(body, manifest)
