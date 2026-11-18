"""核验证监会离线入口读取合成原件并拒绝失败的 HTTP 状态。"""

import hashlib
import json

from fund_research.csrc_discovery_cli import main


def test_saved_capture_cli(tmp_path, capsys):
    raw = b'{"iTotalRecords":0,"iTotalDisplayRecords":0,"aaData":[]}'
    body = tmp_path / "page.body"
    body.write_bytes(raw)
    metadata = tmp_path / "page.json"
    record = {
        "method": "GET",
        "status": 200,
        "url": "http://eid.csrc.gov.cn/fund/disclose/advanced_search_report.do",
        "parameters": {"aoData": json.dumps([{"name": "fundCode", "value": "123456"}])},
        "completed_at": "2026-11-18T06:15:26+00:00",
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    metadata.write_text(json.dumps(record))
    assert main([str(body), str(metadata), "--fund-code", "123456"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["announcements"] == []
    assert result["source"]["authenticity"] == "unknown"
    record["status"] = 503
    metadata.write_text(json.dumps(record))
    assert main([str(body), str(metadata), "--fund-code", "123456"]) == 2
    assert "successful GET" in capsys.readouterr().err


def test_rejects_hash_and_fund_code_mismatches(tmp_path, capsys):
    raw = b'{"iTotalRecords":0,"iTotalDisplayRecords":0,"aaData":[]}'
    body = tmp_path / "page.body"
    body.write_bytes(raw)
    metadata = tmp_path / "page.json"
    record = {
        "method": "GET",
        "status": 200,
        "url": "http://eid.csrc.gov.cn/fund/disclose/advanced_search_report.do",
        "parameters": {"aoData": json.dumps([{"name": "fundCode", "value": "123456"}])},
        "completed_at": "2026-11-18T06:15:26+00:00",
        "sha256": "0" * 64,
    }
    metadata.write_text(json.dumps(record))
    assert main([str(body), str(metadata), "--fund-code", "123456"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "sha256 mismatch" in json.loads(captured.err)["reason"]

    record["sha256"] = hashlib.sha256(raw).hexdigest()
    metadata.write_text(json.dumps(record))
    assert main([str(body), str(metadata), "--fund-code", "654321"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "request fund code mismatch" in json.loads(captured.err)["reason"]
