# 功能概述：用合成文件、伪 HTTP 响应和固定时钟验证 Zenodo 集合驱动，不联网或读真实 CSV。
# 主要职责：contract 构造 44 文件的微型固定清单；FakeSession/Raw 仅模拟 requests 接口；
# 测试覆盖前置校验、单次下载与失败保留、复用不覆盖、总时限及独立离线审计语义。
# 代码库关系：仅动态导入同目录 driver.py，所有数据写 pytest tmp_path，不调用产品/行情/训练。
# 输入输出与副作用：默认禁止 requests 真正发请求；仅一个同步管道测试验证 POSIX 信号能
# 中断阻塞读取，无 sleep 或网络。原协议、真实来源和旧审计均不改写。
# 合成 CLI 覆盖各子命令完成/partial 状态的退出码，并验证失败完整结果仍可读。

import csv
import hashlib
import importlib.util
import io
import json
import os
import signal
import sys
import time
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

import pytest
import requests

SPEC = importlib.util.spec_from_file_location(
    "zenodo_collection_driver", Path(__file__).with_name("driver.py")
)
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)


def encoded(rows):
    text = io.StringIO(newline="")
    writer = csv.writer(text, lineterminator="\r\n")
    writer.writerow(["Date", "Text"])
    writer.writerows(rows)
    return text.getvalue().encode("utf-8")


def complete_body():
    return encoded(
        [((driver.DATE_START + timedelta(days=i)).isoformat(), "原文😀") for i in range(1826)]
    )


def put_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def forbid_actual_network(monkeypatch):
    monkeypatch.setattr(
        requests.sessions.Session, "request", lambda *a, **k: pytest.fail("network forbidden")
    )


@pytest.fixture
def contract(tmp_path):
    body = complete_body()
    names = [f"600{i:03d}_合成{i}_complete.csv" for i in range(43)] + [driver.REUSE_NAME]
    rows = [
        {
            "filename": name,
            "file_id": f"fake-{i}",
            "url": f"https://zenodo.org/api/records/17769344/files/{quote(name)}/content",
            "declared_bytes": len(body),
            "declared_md5": hashlib.md5(body).hexdigest(),
        }
        for i, name in enumerate(names)
    ]
    meta = {
        "id": 17769344,
        "revision": 3,
        "doi": "10.5281/zenodo.17769344",
        "files": [
            {
                "key": row["filename"],
                "id": row["file_id"],
                "links": {"self": row["url"]},
                "size": row["declared_bytes"],
                "checksum": "md5:" + row["declared_md5"],
            }
            for row in rows
        ],
    }
    metadata = tmp_path / "metadata.json"
    metadata_hash = put_json(metadata, meta)
    inventory = tmp_path / "inventory.json"
    inventory_hash = put_json(
        inventory, {"record_id": 17769344, "raw_metadata_sha256": metadata_hash, "files": rows}
    )
    reused = tmp_path / driver.REUSE_NAME
    reused.write_bytes(body)
    protocol = {
        "kind": "zenodo-fixed-collection-acquisition-audit",
        "status": "frozen",
        "frozen_at": "2024-01-01T00:00:00Z",
        "record_id": 17769344,
        "record_revision": 3,
        "driver_sha256": driver.fingerprint(driver.__file__)["sha256"],
        "metadata_path": str(metadata),
        "metadata_sha256": metadata_hash,
        "file_inventory_path": str(inventory),
        "file_inventory_sha256": inventory_hash,
        "reuse_existing": {
            "filename": driver.REUSE_NAME,
            "path": str(reused),
            "expected_bytes": len(body),
            "expected_md5": hashlib.md5(body).hexdigest(),
            "expected_sha256": hashlib.sha256(body).hexdigest(),
        },
        "declared_total_bytes": len(body) * 44,
        "downloads": rows[:43],
        "limits": {
            "requests": 43,
            "network_body_bytes": len(body) * 43,
            "per_file_seconds": 120,
            "collection_seconds": 1800,
            "retries": 0,
            "redirects": 0,
            "resume": False,
            "overwrite": False,
        },
        "audit": {
            "schema": ["Date", "Text"],
            "start_date": "2019-01-01",
            "end_date": "2023-12-31",
            "first_rows": 3,
            "last_rows": 3,
            "first_invalid_rows": 20,
            "first_future_year_rows": 20,
            "future_year_pattern": driver.YEAR_PATTERN,
            "csv_field_size_limit": len(body),
        },
        "destination": str(tmp_path / "collection"),
    }
    path = tmp_path / "protocol.json"
    return path, protocol, put_json(path, protocol), body


class Raw:
    def __init__(self, body, on_read=None, block_limit=None):
        self.stream = io.BytesIO(body)
        self.on_read = on_read
        self.block_limit = block_limit

    def read(self, count, *, decode_content):
        assert decode_content is False
        if self.on_read:
            self.on_read()
        return self.stream.read(min(count, self.block_limit or count))


class FakeResponse:
    def __init__(self, body, status=200, headers=None, raw=None):
        self.status_code = status
        self.headers = {
            "Content-Length": str(len(body)),
            "Content-Type": "text/plain",
            **(headers or {}),
        }
        self.raw = raw or Raw(body)
        self.closed = False

    def close(self):
        self.closed = True


class FakeSession:
    def __init__(self, response_factory):
        self.response_factory = response_factory
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def mount(self, prefix, adapter):
        assert prefix == "https://" and adapter.max_retries.total == 0

    def get(self, url, **kwargs):
        assert kwargs["allow_redirects"] is False and kwargs["stream"] is True
        assert kwargs["headers"] == {"Accept-Encoding": "identity"}
        assert all(value > 0 for value in kwargs["timeout"])
        self.calls.append(url)
        return self.response_factory(len(self.calls))


def session_for(monkeypatch, body, factory=None):
    session = FakeSession(factory or (lambda _: FakeResponse(body)))
    monkeypatch.setattr(driver.requests, "Session", lambda: session)
    return session


def test_ready_protocol_validate_is_metadata_only_and_cannot_acquire(contract, monkeypatch):
    path, protocol, _, _ = contract
    protocol.update(status="ready_for_review", frozen_at=None)
    signature = put_json(path, protocol)
    Path(protocol["reuse_existing"]["path"]).unlink()
    _, files = driver.load_contract(path, signature, require_frozen=False)
    assert len(files) == 44
    with pytest.raises(ValueError, match="actually frozen"):
        driver.acquire(path, signature)
    assert not Path(protocol["destination"]).exists()


@pytest.mark.parametrize(
    "change",
    ["metadata_hash", "inventory_hash", "driver_hash", "quota", "download_subset", "future_freeze"],
)
def test_preflight_failure_before_output_or_requests(contract, change):
    path, protocol, signature, _ = contract
    if change == "metadata_hash":
        Path(protocol["metadata_path"]).write_bytes(b"changed")
    elif change == "inventory_hash":
        Path(protocol["file_inventory_path"]).write_bytes(b"changed")
    elif change == "driver_hash":
        protocol["driver_sha256"] = "0" * 64
    elif change == "quota":
        protocol["limits"]["network_body_bytes"] += 1
    elif change == "download_subset":
        protocol["downloads"].pop()
    else:
        protocol["frozen_at"] = "2099-01-01T00:00:00Z"
    signature = put_json(path, protocol)
    with pytest.raises(ValueError):
        driver.acquire(path, signature)
    assert not Path(protocol["destination"]).exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("filename", "../600001_bad_complete.csv"),
        ("filename", "600001_bad\\escape_complete.csv"),
        ("url", "https://evil.example/file.csv"),
        ("url", "https://zenodo.org:443/api/records/17769344/files/x/content"),
        ("declared_bytes", True),
        ("declared_md5", "0" * 31),
    ],
)
def test_unsafe_file_metadata_rejected(contract, field, value):
    _, protocol, _, _ = contract
    item = {**protocol["downloads"][0], field: value}
    with pytest.raises(ValueError):
        driver.check_file(item)


def test_success_reuses_without_copy_and_audit_is_separate(contract, monkeypatch):
    path, protocol, signature, body = contract
    session = session_for(monkeypatch, body)
    original = Path(protocol["reuse_existing"]["path"]).read_bytes()
    result = driver.acquire(path, signature)
    out = Path(protocol["destination"])
    assert result["status"] == "downloaded_unparsed" and len(session.calls) == 43
    assert result["network_body_bytes"] == len(body) * 43
    assert not (out / driver.REUSE_NAME).exists() and not (out / "audit").exists()
    assert Path(protocol["reuse_existing"]["path"]).read_bytes() == original
    assert not list(out.glob("*.part"))
    audited = driver.audit(path, signature)
    assert audited["status"] == "completed_structural_audit_only"
    assert audited["schema_version"] == 1 and len(audited["files"]) == 44
    assert audited["temporal_integrity"] == {"status": "unverified"}
    assert len(session.calls) == 43
    one = json.loads(Path(audited["files"][0]["audit_path"]).read_text())
    assert one["data_records"] == 1826 and one["source_unchanged"]
    assert one["source_before"]["sha256"] == hashlib.sha256(body).hexdigest()
    assert one["date_min"] == "2019-01-01" and one["date_max"] == "2023-12-31"
    assert one["missing_dates"] == [] and one["invalid_record_count"] == 0
    with pytest.raises(FileExistsError):
        driver.acquire(path, signature)
    with pytest.raises(FileExistsError):
        driver.audit(path, signature)
    assert len(session.calls) == 43


def test_failed_reuse_preserves_actual_hash_without_network(contract, monkeypatch):
    path, protocol, signature, body = contract
    session = session_for(monkeypatch, body)
    reused = Path(protocol["reuse_existing"]["path"])
    reused.write_bytes(b"changed")
    result = driver.acquire(path, signature)
    assert result["status"] == "partial" and result["request_attempts"] == 0
    assert result["records"][0]["sha256"] == hashlib.sha256(b"changed").hexdigest()
    assert result["records"][0]["status"] == "failed"
    assert not session.calls and reused.read_bytes() == b"changed"


@pytest.mark.parametrize(
    "failure",
    [
        "redirect",
        "status",
        "encoding",
        "chunked",
        "large_header",
        "missing_length",
        "short",
        "checksum",
        "read_error",
    ],
)
def test_failure_stops_at_first_request_and_keeps_part(contract, monkeypatch, failure):
    path, protocol, signature, body = contract
    response = FakeResponse(body)
    if failure == "redirect":
        response.status_code = 302
        response.headers["Location"] = "https://signed.invalid/?secret=do-not-save"
    elif failure == "status":
        response.status_code = 503
    elif failure == "encoding":
        response.headers["Content-Encoding"] = "gzip"
    elif failure == "chunked":
        response.headers["Transfer-Encoding"] = "chunked"
    elif failure == "large_header":
        response.headers["Content-Length"] = str(len(body) + 1)
    elif failure == "missing_length":
        response.headers.pop("Content-Length")
    elif failure == "short":
        response.raw = Raw(body[:17])
    elif failure == "checksum":
        response.raw = Raw(b"x" + body[1:])
    else:

        def fail_read():
            raise OSError("synthetic read failure")

        response.raw = Raw(body, on_read=fail_read)
    session = session_for(monkeypatch, body, lambda _: response)
    result = driver.acquire(path, signature)
    assert result["status"] == "partial" and len(session.calls) == 1
    record = result["records"][-1]
    part = Path(record["path"])
    assert part.suffix == ".part" and part.exists()
    assert record["bytes"] == part.stat().st_size
    assert record["sha256"] == hashlib.sha256(part.read_bytes()).hexdigest()
    assert result["network_body_bytes"] <= protocol["limits"]["network_body_bytes"]
    assert response.closed
    assert "secret" not in json.dumps(result)
    with pytest.raises(ValueError, match="completed frozen acquisition"):
        driver.audit(path, signature)


def test_no_clobber_when_final_file_appears_during_get(contract, monkeypatch):
    path, protocol, signature, body = contract
    final = Path(protocol["destination"]) / protocol["downloads"][0]["filename"]

    def during_get(_):
        final.write_bytes(b"unrelated")
        return FakeResponse(body)

    session = session_for(monkeypatch, body, during_get)
    result = driver.acquire(path, signature)
    assert result["status"] == "partial" and len(session.calls) == 1
    assert final.read_bytes() == b"unrelated"
    assert Path(result["records"][-1]["path"]).read_bytes() == body


@pytest.mark.parametrize("mode,expected_requests", [("per_file", 1), ("collection", 36)])
def test_monotonic_deadlines_stop_even_with_active_stream(
    contract, monkeypatch, mode, expected_requests
):
    path, protocol, signature, body = contract
    clock = SimpleNamespace(value=0.0)
    monkeypatch.setattr(driver, "time", SimpleNamespace(monotonic=lambda: clock.value))

    @contextmanager
    def simulated_guard(deadline):
        driver.check_time(deadline)
        yield
        driver.check_time(deadline)

    monkeypatch.setattr(driver, "hard_deadline", simulated_guard)

    def response(_):
        if mode == "collection":
            clock.value += 50
            return FakeResponse(body)

        def advance():
            clock.value += 60

        return FakeResponse(body, raw=Raw(body, on_read=advance, block_limit=8))

    session = session_for(monkeypatch, body, response)
    result = driver.acquire(path, signature)
    assert result["status"] == "partial" and len(session.calls) == expected_requests
    assert result["records"][-1]["error"]["type"] == "TimeoutError"
    assert result["records"][-1]["status"] in {"partial", "failed"}


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="POSIX hard-deadline test")
def test_hard_deadline_interrupts_real_blocked_read_and_restores_alarm():
    read_fd, write_fd = os.pipe()
    original = signal.getsignal(signal.SIGALRM)
    try:
        with pytest.raises(TimeoutError, match="hard deadline"):
            with driver.hard_deadline(time.monotonic() + 0.05):
                os.read(read_fd, 1)
    finally:
        os.close(read_fd)
        os.close(write_fd)
    assert signal.getsignal(signal.SIGALRM) == original
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)


def local_record(tmp_path, body):
    path = tmp_path / "600000_合成_complete.csv"
    path.write_bytes(body)
    return {"filename": path.name, "path": str(path), **driver.fingerprint(path)}


def test_future_years_duplicates_and_multiline_raw_text_are_not_auto_date_errors(tmp_path):
    rows = [
        (
            (driver.DATE_START + timedelta(days=i)).isoformat(),
            " 展望2030年\n原文😀 " if i < 25 else "重复内容",
        )
        for i in range(1826)
    ]
    body = encoded(rows)
    report = driver.audit_file(local_record(tmp_path, body), field_limit=len(body))
    assert report["status"] == "completed_structural_audit_only"
    assert report["future_year_candidate_count"] == 25 and len(report["future_year_examples"]) == 20
    assert report["data_records"] == 1826 and report["invalid_record_count"] == 0
    assert report["first_rows"][0]["fields"] == list(rows[0])
    assert report["first_rows"][0]["physical_start_1based"] == 2
    assert report["first_rows"][0]["physical_end_1based"] == 3
    assert report["temporal_integrity"] == {"status": "unverified"}


def test_all_bad_rows_counted_with_bounded_examples_and_no_repair(tmp_path):
    rows = [["2019", "text"]] * 25 + [
        ["2019-01-01", ""],
        ["2019-01-01", " "],
        ["2024-01-01", "text"],
        ["2019-01-02", "x", "extra"],
    ]
    body = encoded(rows)
    report = driver.audit_file(local_record(tmp_path, body), field_limit=len(body))
    assert report["status"] == "partial" and report["scan_complete"]
    assert report["data_records"] == report["invalid_record_count"] == 29
    assert len(report["invalid_examples"]) == 20 and report["invalid_reasons"]["invalid_date"] == 25
    assert report["duplicate_date_rows"] == 2 and report["duplicate_date_excess"] == 1
    assert report["exact_empty_text"] == report["whitespace_only_text"] == 1
    assert len(report["missing_dates"]) == 1825
    assert report["date_max"] == "2024-01-01" and report["source_unchanged"]


@pytest.mark.parametrize(
    "body,field_limit",
    [
        (b'Date,Text\n2019-01-01,"unterminated', 1000),
        (b"Date,Text\n2019-01-01,abcdefghijk", 10),
        (b"Date,Text\n2019-01-01,\xff", 1000),
    ],
)
def test_syntax_unicode_and_fixed_field_limit_fail_partial(tmp_path, body, field_limit):
    before = csv.field_size_limit()
    report = driver.audit_file(local_record(tmp_path, body), field_limit=field_limit)
    assert report["status"] == "partial" and not report["scan_complete"]
    assert report["errors"] and report["source_unchanged"]
    assert csv.field_size_limit() == before


@pytest.mark.parametrize(
    "command,status,exit_code",
    [
        ("acquire", "downloaded_unparsed", 0),
        ("acquire", "partial", 1),
        ("acquire", "completed_structural_audit_only", 1),
        ("audit", "completed_structural_audit_only", 0),
        ("audit", "partial", 1),
        ("audit", "downloaded_unparsed", 1),
    ],
)
def test_cli_exits_for_its_own_completion_state_after_printing_full_result(
    monkeypatch, capsys, command, status, exit_code
):
    payload = {"status": status, "records": [{"detail": "完整合成结果😀"}], "errors": ["kept"]}
    monkeypatch.setattr(driver, command, lambda *_: payload)
    monkeypatch.setattr(
        sys, "argv", ["driver.py", command, "--protocol", "synthetic", "--protocol-sha256", "x"]
    )
    with pytest.raises(SystemExit) as error:
        driver.main()
    assert error.value.code == exit_code
    assert json.loads(capsys.readouterr().out) == payload


def test_cli_validate_and_actual_failed_reuse_exit_codes(contract, monkeypatch, capsys):
    path, protocol, signature, _ = contract
    monkeypatch.setattr(
        sys,
        "argv",
        ["driver.py", "validate", "--protocol", str(path), "--protocol-sha256", signature],
    )
    with pytest.raises(SystemExit) as valid:
        driver.main()
    assert valid.value.code == 0
    assert json.loads(capsys.readouterr().out)["status"] == "contract_validated_only"
    Path(protocol["reuse_existing"]["path"]).write_bytes(b"changed")
    monkeypatch.setattr(
        sys,
        "argv",
        ["driver.py", "acquire", "--protocol", str(path), "--protocol-sha256", signature],
    )
    with pytest.raises(SystemExit) as failed:
        driver.main()
    assert failed.value.code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "partial" and payload["request_attempts"] == 0
    assert payload["records"][0]["sha256"] == hashlib.sha256(b"changed").hexdigest()
    assert payload["errors"]
