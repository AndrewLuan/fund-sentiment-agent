# 功能：用合成 HTTP 实体核验固定基金探针，实际复用已安装 AKShare 解析但不联网。
# FakeRaw/FakeSession 只提供 requests 的测试替身；测试覆盖双包调用、源顺序/重复/缺失
# 留存、请求限制、错误/超限/超时与父CLI状态。所有输出位于 pytest 临时目录。

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import requests

SPEC = importlib.util.spec_from_file_location(
    "fund_relevance_probe", Path(__file__).with_name("probe.py")
)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


class FakeRaw:
    def __init__(self, body, error=None):
        self.body, self.error = body, error

    def stream(self, size, decode_content=False):
        assert decode_content is False
        for offset in range(0, len(self.body), size):
            yield self.body[offset : offset + size]
        if self.error:
            raise self.error


class FakeResponse:
    def __init__(self, body, *, status=200, headers=None, error=None):
        self.status_code = status
        self.headers = requests.structures.CaseInsensitiveDict(
            {"Content-Type": "application/json; charset=utf-8", **(headers or {})}
        )
        self.raw = FakeRaw(body, error)
        self.encoding = "utf-8"

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def network(monkeypatch, responses):
    calls, mounts = [], []

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def mount(self, prefix, adapter):
            mounts.append((prefix, adapter.max_retries.total))

        def get(self, url, **kwargs):
            calls.append((url, kwargs))
            if not responses:
                raise AssertionError("unplanned HTTP call")
            response = responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response

    monkeypatch.setattr(probe.requests, "Session", FakeSession)
    return calls, mounts


@pytest.fixture
def package_bodies():
    table = (
        '<h4 class="t">基金\u00a0\u00a02018年1季度股票投资明细</h4>'
        "<table><thead><tr><th>序号</th><th>股票代码</th><th>股票名称</th>"
        "<th>相关资讯</th><th>占净值 比例</th><th>持股数（万股）</th>"
        "<th>持仓市值（万元）</th></tr></thead><tbody>"
        "<tr><td>1</td><td>000002</td><td>合成🙂公司</td><td>详情</td>"
        "<td>3.46%</td><td>2.00</td><td>--</td></tr>"
        "<tr><td>1</td><td>000002</td><td>合成🙂公司</td><td>详情</td>"
        "<td>3.46%</td><td>2.00</td><td>--</td></tr></tbody></table>"
    )
    holding = ("var apidata = " + json.dumps({"content": table}, ensure_ascii=False) + ";").encode()
    row = {
        "FCODE": "000001",
        "TITLE": "合成2018年第一季度报告",
        "SHORTNAME": "合成基金",
        "A": "",
        "B": None,
        "PDATE": "2018-04-23",
        "C": "",
        "ID": "synthetic-report",
    }
    announcement = json.dumps({"Data": [row, row]}, ensure_ascii=False).encode()
    return holding, announcement


def test_real_package_parsers_preserve_raw_and_all_returned_rows(
    tmp_path, monkeypatch, package_bodies
):
    holding, announcement = package_bodies
    calls, mounts = network(monkeypatch, [FakeResponse(holding), FakeResponse(announcement)])
    modules, _ = probe._verify_installation()
    previous = {name: module.requests for name, module in modules.items()}
    assert probe._worker(tmp_path)
    assert all(module.requests is previous[name] for name, module in modules.items())
    assert len(calls) == 2
    assert mounts == [("https://", 0), ("https://", 0)]
    for op, expected_body in zip(probe.OPERATIONS, package_bodies, strict=True):
        directory = tmp_path / op["name"]
        result = json.loads((directory / "result.json").read_text())
        response = json.loads((directory / "response.json").read_text())
        assert (directory / "response.bin").read_bytes() == expected_body
        assert response["body_complete"] is True
        assert response["status"] == "downloaded"
        assert result["status"] == "downloaded_and_package_parsed"
        assert result["table"]["rows"] == 2
        assert result["package_get_calls"] == 1
    table = json.loads((tmp_path / "holdings_2018/table.json").read_text())
    assert table["data"][0][1] == "000002"
    assert table["data"][0][3] == 3.46
    assert table["data"][0][5] is None
    assert table["data"][1][1:] == table["data"][0][1:]
    report = json.loads((tmp_path / "report_index/result.json").read_text())
    assert report["table"]["duplicate_rows_retained"] == 1
    assert report["table"]["dtypes"][-2] == "object"
    assert calls[1][0] == "https://api.fund.eastmoney.com/f10/JJGG"
    assert calls[1][1]["params"]["pageSize"] == "1000"
    for _, kwargs in calls:
        assert kwargs["allow_redirects"] is False
        assert kwargs["timeout"] == (10, 20)
        assert kwargs["stream"] is True
        assert kwargs["headers"]["Accept-Encoding"] == "identity"


def test_first_parse_failure_retained_and_second_fixed_operation_attempted_once(
    tmp_path, monkeypatch, package_bodies
):
    calls, _ = network(
        monkeypatch, [FakeResponse(b"not a JS object"), FakeResponse(package_bodies[1])]
    )
    assert probe._worker(tmp_path) is False
    assert len(calls) == 2
    first = json.loads((tmp_path / "holdings_2018/result.json").read_text())
    assert first["status"] == "failed"
    assert (tmp_path / "holdings_2018/response.bin").read_bytes() == b"not a JS object"
    assert not (tmp_path / "holdings_2018/table.json").exists()
    assert (
        json.loads((tmp_path / "report_index/result.json").read_text())["status"]
        == "downloaded_and_package_parsed"
    )


def test_parent_collects_both_successful_package_outputs(tmp_path, monkeypatch, package_bodies):
    calls, _ = network(monkeypatch, [FakeResponse(body) for body in package_bodies])

    def synthetic_worker(command, **kwargs):
        directory = Path(command[command.index("--output") + 1])
        return subprocess.CompletedProcess(command, 0 if probe._worker(directory) else 1)

    monkeypatch.setattr(probe.subprocess, "run", synthetic_worker)
    result = probe.run_probe(tmp_path / "new")
    assert result["status"] == "downloaded_and_package_parsed"
    assert result["point_in_time_status"] == "unverified"
    assert len(result["records"]) == len(calls) == 2
    assert all(row["response"]["body_complete"] for row in result["records"])


@pytest.mark.parametrize(
    "response, expected_saved, complete, message",
    [
        (FakeResponse(b"redirect body", status=302), b"redirect body", True, "HTTP 200"),
        (
            FakeResponse(b"encoded body", headers={"Content-Encoding": "gzip"}),
            b"encoded body",
            True,
            "non-identity",
        ),
        (
            FakeResponse(b"short", headers={"Content-Length": "8"}),
            b"short",
            False,
            "length differs",
        ),
        (FakeResponse(b"", headers={"Content-Length": "0"}), b"", True, "empty response"),
        (FakeResponse(b"unused", headers={"Content-Length": "bad"}), b"", False, "Content-Length"),
        (
            FakeResponse(b"prefix", error=OSError("synthetic interruption")),
            b"prefix",
            False,
            "interruption",
        ),
    ],
)
def test_bad_responses_keep_exact_saved_bytes(
    tmp_path, monkeypatch, response, expected_saved, complete, message
):
    calls, _ = network(monkeypatch, [response])
    op = probe.OPERATIONS[1]
    capture = probe.CaptureGet(op, tmp_path, float("inf"))
    with pytest.raises(Exception, match=message):
        capture.get(op["original_url"], params={**op["fixed_params"], "_": 1})
    record = json.loads((tmp_path / "response.json").read_text())
    assert (tmp_path / "response.bin").read_bytes() == expected_saved
    assert record["bytes"] == len(expected_saved)
    assert record["body_complete"] is complete
    assert record["status"] == "failed"
    assert len(calls) == 1


def test_stream_over_limit_saves_only_fixed_prefix_and_never_parses(tmp_path, monkeypatch):
    payload = b"a" * probe.MAX_BYTES + b"overflow"
    calls, _ = network(monkeypatch, [FakeResponse(payload)])
    op = probe.OPERATIONS[1]
    with pytest.raises(ValueError, match="4 MiB"):
        probe.CaptureGet(op, tmp_path, float("inf")).get(
            op["original_url"], params={**op["fixed_params"], "_": 1}
        )
    assert (tmp_path / "response.bin").read_bytes() == b"a" * probe.MAX_BYTES
    record = json.loads((tmp_path / "response.json").read_text())
    assert record["body_complete"] is False
    assert record["bytes"] == probe.MAX_BYTES
    assert len(calls) == 1


def test_unplanned_scope_and_second_request_rejected_before_network(tmp_path, monkeypatch):
    calls, _ = network(monkeypatch, [FakeResponse(b"{}")])
    op = probe.OPERATIONS[1]
    wrong = probe.CaptureGet(op, tmp_path, float("inf"))
    with pytest.raises(ValueError, match="parameter value"):
        wrong.get(op["original_url"], params={**op["fixed_params"], "_": 1, "pageIndex": "2"})
    assert calls == []
    with pytest.raises(ValueError, match="additional request"):
        wrong.get(op["original_url"], params={**op["fixed_params"], "_": 1})
    assert calls == []


def test_elapsed_budget_refuses_request(tmp_path, monkeypatch):
    calls, _ = network(monkeypatch, [])
    op = probe.OPERATIONS[1]
    with pytest.raises(TimeoutError):
        probe.CaptureGet(op, tmp_path, 0).get(
            op["original_url"], params={**op["fixed_params"], "_": 1}
        )
    assert calls == []


def test_protocol_source_mismatch_stops_before_request(tmp_path, monkeypatch):
    protocol = json.loads(probe.PROTOCOL.read_text())
    protocol["package_source_sha256"][probe.OPERATIONS[0]["module"]] = "0" * 64
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(protocol))
    monkeypatch.setattr(probe, "PROTOCOL", path)
    calls, _ = network(monkeypatch, [])
    with pytest.raises(ValueError, match="source hash"):
        probe._worker(tmp_path)
    assert calls == []


def test_parent_timeout_retains_interrupted_prefix_and_marks_partial(tmp_path, monkeypatch):
    def stopped(command, **kwargs):
        assert kwargs["timeout"] == 180
        directory = Path(command[command.index("--output") + 1]) / "holdings_2018"
        directory.mkdir()
        (directory / "response.bin").write_bytes(b"interrupted raw")
        (directory / "response.json").write_text(
            json.dumps({"status": "started", "completed_at": None})
        )
        raise subprocess.TimeoutExpired(command, 180)

    monkeypatch.setattr(probe.subprocess, "run", stopped)
    result = probe.run_probe(tmp_path / "new")
    assert result["status"] == "partial"
    assert result["error"]["type"] == "TimeoutExpired"
    assert result["records"][0]["response"]["bytes"] == len(b"interrupted raw")
    assert result["records"][0]["response"]["body_complete"] is False
    assert result["records"][0]["response"]["error"]["type"] == "InterruptedCapture"
    assert result["records"][1]["status"] == "failed"
    with pytest.raises(FileExistsError):
        probe.run_probe(tmp_path / "new")


@pytest.mark.parametrize(
    "status, expected", [("downloaded_and_package_parsed", 0), ("partial", 1), ("failed", 1)]
)
def test_cli_exit_tracks_final_status(monkeypatch, capsys, status, expected):
    monkeypatch.setattr(sys, "argv", ["probe.py", "--output", "unused"])
    monkeypatch.setattr(probe, "run_probe", lambda output: {"status": status})
    assert probe.main() == expected
    assert json.loads(capsys.readouterr().out)["status"] == status
