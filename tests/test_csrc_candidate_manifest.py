"""用合成原件检查证监会候选重放、重复和映射证据哈希。"""

import hashlib
import json

import pytest

from fund_research.csrc_candidate_manifest import inspect_candidates


def test_candidates_and_empty_capture(tmp_path):
    def ref(path, raw):
        path.write_bytes(raw)
        return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}

    evidence = ref(tmp_path / "mapping", b"mapping evidence")
    row = {
        "fundCode": "123456",
        "reportName": "announcement",
        "reportCode": "FC000",
        "uploadDate": "2021-01-01",
        "reportSendDate": "2021-01-02",
    }
    raw = json.dumps({"iTotalRecords": 2, "iTotalDisplayRecords": 2, "aaData": [row, row]}).encode()
    body = ref(tmp_path / "body", raw)
    metadata = {
        "method": "GET",
        "status": 200,
        "url": "http://eid.csrc.gov.cn/fund/disclose/advanced_search_report.do",
        "parameters": {"aoData": json.dumps([{"name": "fundCode", "value": "123456"}])},
        "completed_at": "2026-11-18T06:15:26+00:00",
        "sha256": body["sha256"],
    }
    meta = ref(tmp_path / "metadata", json.dumps(metadata).encode())
    kwargs = dict(
        capture={"metadata": meta, "body": body},
        query_code="123456",
        target_share={"fund_code": "654321", "share_class": "I"},
        mapping_evidence=[evidence],
    )
    result = inspect_candidates(**kwargs)
    assert [item["position"] for item in result["candidates"]] == [0, 1]
    assert result["candidates"][0]["link_status"] == "missing"
    assert result["candidates"][0]["report_code"] == "FC000"
    assert result["mapping_status"] == result["coverage_status"] == "unknown"
    (tmp_path / "mapping").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        inspect_candidates(**kwargs)
    (tmp_path / "mapping").write_bytes(b"mapping evidence")
    empty = b'{"iTotalRecords":0,"iTotalDisplayRecords":0,"aaData":[]}'
    kwargs["capture"]["body"] = ref(tmp_path / "body", empty)
    metadata["sha256"] = kwargs["capture"]["body"]["sha256"]
    kwargs["capture"]["metadata"] = ref(tmp_path / "metadata", json.dumps(metadata).encode())
    assert inspect_candidates(**kwargs)["candidates"] == []
