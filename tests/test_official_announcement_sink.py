"""隔离目录测试公告原件持久化、并发及中断。"""

import base64
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from fund_research import official_announcement_sink as module


def record(raw=b"partial"):
    return dict(
        page=1,
        method="GET",
        endpoint="https://example.org",
        parameters={},
        fetch=dict(
            worker_status="completed",
            result=dict(
                raw_bytes=raw,
                sha256=hashlib.sha256(raw).hexdigest(),
                complete=False,
                error={"type": "Timeout"},
                observed_at="2026-11-17T00:00:00+00:00",
            ),
        ),
    )


def test_roundtrip_repeated_and_concurrent(tmp_path):
    save = module.capture_sink(tmp_path)
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(save, [record() for _ in range(8)]))
    assert len(set(paths)) == 8
    for path in paths:
        payload = json.loads(path.read_text())
        result = payload["record"]["fetch"]["result"]
        assert (
            base64.b64decode(result["raw_base64"]) == b"partial"
            and result["error"]["type"] == "Timeout"
        )


def test_failure_and_collision_preserve_files(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(module.uuid, "uuid4", lambda: SimpleNamespace(hex="fixed"))
    save = module.capture_sink(tmp_path)
    original = save(record())
    before = original.read_bytes()
    with pytest.raises(FileExistsError):
        save(record(b"other"))
    assert original.read_bytes() == before and not list(tmp_path.glob(".pending-*"))

    def fail(*args, **kwargs):
        raise OSError("synthetic link failure")

    monkeypatch.setattr(module.os, "link", fail)
    with pytest.raises(OSError, match="synthetic"):
        save(record())
    assert original.read_bytes() == before and not list(tmp_path.glob(".pending-*"))


def test_invalid_hash_rejected(tmp_path):
    row = record()
    row["fetch"]["result"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="hash"):
        module.capture_sink(tmp_path)(row)
    assert not list(tmp_path.glob("capture-*.json"))


def test_durable_sink_runs_before_parser(tmp_path, monkeypatch):
    from fund_research import official_announcement_discovery as discovery

    original = record()
    original["fetch"]["result"]["complete"] = True
    original["fetch"]["result"]["error"] = None
    monkeypatch.setattr(discovery, "fetch_bounded", lambda **kwargs: original["fetch"])

    def parse(*args, **kwargs):
        captures = list(tmp_path.glob("capture-*.json"))
        assert len(captures) == 1
        assert (
            base64.b64decode(
                json.loads(captures[0].read_text())["record"]["fetch"]["result"]["raw_base64"]
            )
            == b"partial"
        )
        return {"coverage_status": "unknown", "announcements": []}

    monkeypatch.setattr(discovery.huaan_discovery, "parse_directory", parse)
    result = discovery.discover(
        site="huaan",
        fund_code="022653",
        pages=[1],
        max_pages=1,
        total_seconds=5,
        page_seconds=2,
        max_bytes=100,
        timeout=(1, 1),
        capture_sink=module.capture_sink(tmp_path),
    )
    assert result["pages"][0]["status"] == "parsed"


def test_directory_fsync_failure_leaves_published_record_and_retry_is_distinct(
    tmp_path, monkeypatch
):
    import os
    import stat

    save = module.capture_sink(tmp_path)
    original = module.os.fsync

    def fail_directory(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError("directory fsync failed")
        return original(fd)

    monkeypatch.setattr(module.os, "fsync", fail_directory)
    with pytest.raises(OSError, match="directory fsync failed"):
        save(record())
    first = list(tmp_path.glob("capture-*.json"))
    assert len(first) == 1
    before = first[0].read_bytes()
    monkeypatch.setattr(module.os, "fsync", original)
    second = save(record())
    assert second != first[0] and first[0].read_bytes() == before
    assert len(list(tmp_path.glob("capture-*.json"))) == 2
