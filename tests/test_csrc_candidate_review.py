"""使用合成来源验证只读候选审阅准备状态与原件校验。"""

import hashlib
import json

import pytest

from fund_research.csrc_candidate_review import inspect_candidate_review


def test_review_gaps_and_references(tmp_path):
    def ref(name, raw):
        path = tmp_path / name
        path.write_bytes(raw)
        return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}

    row = {"fundCode": "123456", "reportName": "公告", "reportCode": "FC000"}
    raw = json.dumps({"iTotalRecords": 2, "iTotalDisplayRecords": 2, "aaData": [row, row]}).encode()
    body = ref("body", raw)
    metadata = {
        "method": "GET",
        "status": 200,
        "url": "http://eid.csrc.gov.cn/fund/disclose/advanced_search_report.do",
        "parameters": {"aoData": json.dumps([{"name": "fundCode", "value": "123456"}])},
        "completed_at": "2026-01-01T00:00:00+00:00",
        "sha256": body["sha256"],
    }
    manifest_args = {
        "capture": {"metadata": ref("metadata", json.dumps(metadata).encode()), "body": body},
        "query_code": "123456",
        "target_share": {"fund_code": "654321", "share_class": "I"},
        "mapping_evidence": [ref("mapping", b"mapping")],
    }
    kwargs = {
        "manifest_args": manifest_args,
        "position": 1,
        "reviewed_at": "2026-01-03T00:00:00+00:00",
    }
    result = inspect_candidate_review(**kwargs)
    assert result["capture"] == manifest_args["capture"]
    assert result["source"]["observed_at"] == "2026-01-01T00:00:00+00:00"
    assert result["reviewed_at"] == "2026-01-03T00:00:00+00:00"
    assert result["time_declaration"] == "caller_reported_order_only"
    assert result["time_verified"] is False
    assert result["candidate"]["position"] == 1
    assert result["candidate"]["link_status"] == "missing"
    assert "announcement_missing" in result["gaps"]
    announcement = {
        "file": ref("pdf", b"document"),
        "url": "https://example.org/doc.pdf",
        "observed_at": "2026-01-02T00:00:00+00:00",
        "location": "page 1",
    }
    kwargs.update(announcement=announcement, share_location="page 2", association="matching title")
    result = inspect_candidate_review(**kwargs)
    assert result["readiness"] == "ready_for_manual_review"
    assert result["candidate"]["link"] is None
    assert result["declaration_status"] == "caller_declared_unverified"
    kwargs["correction"] = {
        "file": ref("correction", b"correction"),
        "location": "page 1",
        "basis": "declared",
    }
    assert inspect_candidate_review(**kwargs)["correction_status"] == "unknown"
    (tmp_path / "pdf").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        inspect_candidate_review(**kwargs)
    (tmp_path / "pdf").write_bytes(b"document")
    kwargs["position"] = 2
    with pytest.raises(ValueError, match="position"):
        inspect_candidate_review(**kwargs)
    kwargs["position"] = 0
    kwargs["reviewed_at"] = "2025-01-01T00:00:00+00:00"
    with pytest.raises(ValueError, match="after review"):
        inspect_candidate_review(**kwargs)
