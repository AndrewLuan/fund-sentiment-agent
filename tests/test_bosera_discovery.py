"""使用合成目录响应核验博时公告发现的身份、顺序及失败边界。"""

import hashlib
import json

import pytest

from fund_research.bosera_discovery import parse_directory


def parse(data, **changes):
    raw = json.dumps(data).encode()
    kwargs = dict(
        fund_code="023520",
        page=1,
        endpoint="https://www.bosera.com/column/infoList.json",
        method="POST",
        form={"pageNo": "1", "classid": "0002000200030005", "fundCode": "023520"},
        observed_at="2026-11-17T00:00:00+08:00",
        sha256=hashlib.sha256(raw).hexdigest(),
    )
    kwargs.update(changes)
    return parse_directory(raw, **kwargs)


def sample():
    row = dict(
        id=12,
        title="测试公告",
        originalTime="2026-11-16",
        url="/column/infoDetail.do?infoid=12&classid=0002000200030005&fundCode=023520",
    )
    return dict(
        retCode="0",
        data=dict(
            fundCode="023520",
            startDate="",
            endDate="",
            year=None,
            month=None,
            title="",
            poster="",
            content="",
            paginator=dict(total=2, page=1, totalRecord=2),
            resultList=[row, dict(row)],
        ),
    )


def test_rows_duplicates_and_unknown_coverage():
    result = parse(sample())
    assert len(result["announcements"]) == 2
    assert [r["position"] for r in result["announcements"]] == [0, 1]
    assert result["pagination"]["total_pages"] == 2 and result["coverage_status"] == "unknown"
    assert not result["time_verified"]


def test_identity_and_dates():
    data = sample()
    data["data"]["resultList"][0]["originalTime"] = "2027-01-01"
    assert parse(data)["announcements"][0]["availability"] == "unknown_future_date"
    for changes in (dict(page=2), dict(fund_code="023521"), dict(sha256="0" * 64)):
        with pytest.raises(ValueError):
            parse(sample(), **changes)
    data = sample()
    data["data"]["resultList"][0]["url"] = "https://attacker.example/column/infoDetail.do?infoid=12"
    with pytest.raises(ValueError):
        parse(data)


def test_bad_request_filters_counts_and_url():
    for change in (
        dict(endpoint="https://example.org/"),
        dict(method="GET"),
        dict(form={"pageNo": "1", "classid": "bad", "fundCode": "023520"}),
    ):
        with pytest.raises(ValueError):
            parse(sample(), **change)
    for key, value in (("startDate", "2026-01-01"), ("title", "筛选")):
        data = sample()
        data["data"][key] = value
        with pytest.raises(ValueError, match="filters"):
            parse(data)
    data = sample()
    data["data"]["paginator"]["totalRecord"] = 0
    with pytest.raises(ValueError, match="count"):
        parse(data)
    data = sample()
    data["data"]["resultList"][0]["url"] = "\n" + data["data"]["resultList"][0]["url"]
    with pytest.raises(ValueError, match="characters"):
        parse(data)
    assert parse(sample())["source"]["verified"] is False


def test_duplicate_json_keys():
    raw = b'{"retCode":"1","retCode":"0"}'
    with pytest.raises(ValueError, match="duplicate"):
        parse_directory(
            raw,
            fund_code="023520",
            page=1,
            endpoint="https://www.bosera.com/column/infoList.json",
            method="POST",
            form={"pageNo": "1", "classid": "0002000200030005", "fundCode": "023520"},
            observed_at="2026-11-17T00:00:00+08:00",
            sha256=hashlib.sha256(raw).hexdigest(),
        )


def test_nonempty_total_rejects_empty_legal_page():
    data = sample()
    data["data"]["resultList"] = []
    with pytest.raises(ValueError, match="count"):
        parse(data)
    data["data"]["paginator"] = dict(total=1, page=1, totalRecord=0)
    assert parse(data)["announcements"] == []
