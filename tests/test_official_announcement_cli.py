"""公告发现命令使用离线传输验证原件持久化与逐页错误。"""

import base64
import hashlib
import json

from fund_research import official_announcement_cli as cli
from fund_research import official_announcement_discovery as discovery


def args(path):
    return [
        "--site",
        "huaan",
        "--fund-code",
        "022653",
        "--page",
        "1",
        "--page",
        "1",
        "--output-dir",
        str(path),
        "--max-pages",
        "2",
        "--total-seconds",
        "10",
        "--page-seconds",
        "2",
        "--max-bytes",
        "100",
        "--connect-timeout",
        "1",
        "--read-timeout",
        "1",
        "--user-agent",
        "offline-test",
    ]


def test_command_saves_each_raw_response_before_parse(tmp_path, monkeypatch, capsys):
    raw = b"offline raw"
    calls = []

    def fetch(**kwargs):
        calls.append(kwargs)
        return {
            "worker_status": "completed",
            "result": {
                "complete": True,
                "raw_bytes": raw,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "observed_at": "2026-11-17T00:00:00+00:00",
            },
        }

    def parse(*a, **kw):
        assert len(list((tmp_path / "captures").glob("capture-*.json"))) == len(calls)
        return {"coverage_status": "unknown"}

    monkeypatch.setattr(discovery, "fetch_bounded", fetch)
    monkeypatch.setattr(discovery.huaan_discovery, "parse_directory", parse)
    assert cli.main(args(tmp_path / "captures")) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["coverage_status"] == "unknown"
    assert [r["page"] for r in output["pages"]] == [1, 1]
    paths = [r["capture_path"] for r in output["pages"]]
    assert len(set(paths)) == 2
    for path in paths:
        envelope = json.loads(open(path).read())
        assert base64.b64decode(envelope["record"]["fetch"]["result"]["raw_base64"]) == raw
    assert all(c["user_agent"] == "offline-test" for c in calls)


def test_failure_reports_and_preserves_partial_response(tmp_path, monkeypatch, capsys):
    raw = b"partial"
    monkeypatch.setattr(
        discovery,
        "fetch_bounded",
        lambda **kw: {
            "worker_status": "completed",
            "result": {
                "complete": False,
                "raw_bytes": raw,
                "sha256": hashlib.sha256(raw).hexdigest(),
            },
        },
    )
    assert cli.main(args(tmp_path)) == 1
    pages = json.loads(capsys.readouterr().out)["pages"]
    assert all(p["status"] == "fetch_failed" and p["capture_path"] for p in pages)
    assert (
        base64.b64decode(
            json.loads(open(pages[0]["capture_path"]).read())["record"]["fetch"]["result"][
                "raw_base64"
            ]
        )
        == raw
    )


def test_rejects_wrong_fund_and_blank_user_agent(tmp_path, capsys):
    options = args(tmp_path)
    options[options.index("022653")] = "999999"
    assert cli.main(options) == 2
    assert "unsupported" in capsys.readouterr().err
    options = args(tmp_path)
    options[-1] = ""
    assert cli.main(options) == 2
    assert "user agent" in capsys.readouterr().err


def test_sink_failure_stops_parsing_and_reports_unknown_path(tmp_path, monkeypatch, capsys):
    raw = b"raw"
    monkeypatch.setattr(
        discovery,
        "fetch_bounded",
        lambda **kw: {
            "worker_status": "completed",
            "result": {
                "complete": True,
                "raw_bytes": raw,
                "sha256": hashlib.sha256(raw).hexdigest(),
            },
        },
    )

    def fail(_):
        raise OSError("disk failure")

    monkeypatch.setattr(cli, "capture_sink", lambda _: fail)

    def parse(*args, **kwargs):
        raise AssertionError("parse must follow durable capture")

    monkeypatch.setattr(discovery.huaan_discovery, "parse_directory", parse)
    assert cli.main(args(tmp_path)) == 1
    pages = json.loads(capsys.readouterr().out)["pages"]
    assert all(p["status"] == "sink_failed" and p["capture_path"] is None for p in pages)
    assert all("disk failure" in p["reason"] for p in pages)


def test_invalid_configuration_creates_no_output_directory(tmp_path, capsys):
    root = tmp_path / "not-created"
    options = args(root)
    options[options.index("022653")] = "999999"
    assert cli.main(options) == 2
    assert not root.exists()
    capsys.readouterr()
    options = args(root)
    options[options.index("--max-pages") + 1] = "1"
    assert cli.main(options) == 2
    assert not root.exists()


def test_exhausted_total_budget_marks_unrequested_and_exits_one(tmp_path, monkeypatch, capsys):
    times = iter([0.0, 0.0, 20.0])
    monkeypatch.setattr(discovery.time, "monotonic", lambda: next(times))
    raw = b"partial"
    calls = []

    def fetch(**kwargs):
        calls.append(kwargs)
        return {
            "worker_status": "completed",
            "result": {
                "complete": False,
                "raw_bytes": raw,
                "sha256": hashlib.sha256(raw).hexdigest(),
            },
        }

    monkeypatch.setattr(discovery, "fetch_bounded", fetch)
    assert cli.main(args(tmp_path / "captures")) == 1
    rows = json.loads(capsys.readouterr().out)["pages"]
    assert rows[0]["status"] == "fetch_failed" and rows[0]["capture_path"]
    assert rows[1]["status"] == "not_requested" and rows[1]["capture_path"] is None
    assert len(calls) == 1
