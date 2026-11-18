"""用合成响应核验证监会公告离线解析的顺序、空值与来源契约。"""

import hashlib
import json

import pytest

from fund_research.csrc_discovery import parse_directory


def parse(data, code="123456"):
    raw = json.dumps(data, ensure_ascii=False).encode()
    return parse_directory(
        raw,
        requested_fund_code=code,
        endpoint="http://eid.csrc.gov.cn/fund/disclose/advanced_search_report.do",
        parameters={"aoData": json.dumps([{"name": "fundCode", "value": code}])},
        observed_at="2026-11-18T06:15:26+00:00",
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def test_empty_and_duplicate_rows():
    empty = parse({"iTotalRecords": 0, "iTotalDisplayRecords": 0, "aaData": []})
    assert empty["announcements"] == []
    row = {"fundCode": "654321", "reportName": "公告", "attachFilePath": "", "uploadInfoId": 12}
    result = parse({"iTotalRecords": 2, "iTotalDisplayRecords": 2, "aaData": [row, row]})
    assert [x["position"] for x in result["announcements"]] == [0, 1]
    assert result["announcements"][0]["fund_code"] == "654321"
    assert result["announcements"][0]["link"] == ""
    assert result["announcements"][0]["fund_mapping_status"] == "unverified_candidate"
    assert result["coverage_status"] == result["source"]["authenticity"] == "unknown"


def test_invalid_counts_rejected():
    with pytest.raises(ValueError, match="counts"):
        parse({"iTotalRecords": 0, "iTotalDisplayRecords": 0, "aaData": [{}]})


def test_missing_link_from_saved_response_shape():
    row = {
        "reportName": "公告",
        "fundCode": "123456",
        "uploadInfoId": 42,
        "uploadInfoDetailId": 43,
        "tableName": "PDF",
    }
    result = parse({"iTotalRecords": 1, "iTotalDisplayRecords": 1, "aaData": [row]})
    item = result["announcements"][0]
    assert item["position"] == 0
    assert item["link"] is None
    assert item["link_status"] == "missing"
    assert "attachFilePath" not in item["raw_fields"]


def test_empty_link_is_present():
    row = {"reportName": "公告", "fundCode": "123456", "attachFilePath": ""}
    item = parse({"iTotalRecords": 1, "iTotalDisplayRecords": 1, "aaData": [row]})["announcements"][
        0
    ]
    assert item["link"] == ""
    assert item["link_status"] == "present"
