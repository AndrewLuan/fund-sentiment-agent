"""使用合成响应核验中欧公告发现身份、分页和未知范围。"""

import hashlib
import json
from copy import deepcopy

import pytest

from fund_research.zofund_discovery import parse_directory

ENDPOINT = "https://www.zofund.com/ws-business-server/fund/productAnn"
PARAMS = dict(
    productId=391,
    pageNum=1,
    pageSize=10,
    isPreview="0",
    type="2",
    startDate="",
    endDate="",
    keyword="",
    selectTime="",
    siteno="main",
    merchantId="0",
)


def sample():
    item = dict(
        productId=176,
        adType="2",
        adId=12,
        title="公告",
        pubDate="2026-11-16 09:00:00",
        attachmentUrl="/2026/example.pdf",
        contentType="2",
    )
    return dict(
        code=0,
        msg="ok",
        data=dict(pageNum=1, pageSize=10, total=2, pages=1, list=[item, dict(item)]),
    )


def parse(data, **changes):
    raw = json.dumps(data, ensure_ascii=False).encode()
    kwargs = dict(
        endpoint=ENDPOINT,
        method="GET",
        params=PARAMS,
        observed_at="2026-11-17T00:00:00+08:00",
        sha256=hashlib.sha256(raw).hexdigest(),
    )
    kwargs.update(changes)
    return parse_directory(raw, **kwargs)


def test_duplicates_scope_and_caller_declaration():
    result = parse(sample())
    assert len(result["announcements"]) == 2 and [
        x["position"] for x in result["announcements"]
    ] == [0, 1]
    assert result["announcements"][0]["fund_class_applicability"] == "unknown"
    assert result["requested_product_id"] == 391 and result["response_product_id"] == 176
    assert (
        result["coverage_status"] == "unknown"
        and result["time_verified"] is False
        and result["source"]["verified"] is False
    )


def test_rejects_request_response_and_future_date():
    for change in (
        dict(method="POST"),
        dict(params=dict(PARAMS, productId=176)),
        dict(params=dict(PARAMS, keyword="分红")),
        dict(sha256="0" * 64),
    ):
        with pytest.raises(ValueError):
            parse(sample(), **change)
    for key, value in [("productId", 391), ("attachmentUrl", "#"), ("pubDate", "2026-99-99")]:
        data = sample()
        data["data"]["list"][0][key] = value
        with pytest.raises(ValueError):
            parse(data)
    data = sample()
    data["data"]["list"][0]["pubDate"] = "2026-11-18"
    assert parse(data)["announcements"][0]["availability"] == "unknown_future_date"
    data = deepcopy(sample())
    data["data"]["pages"] = 2
    with pytest.raises(ValueError, match="pagination"):
        parse(data)


def test_last_page_cannot_exceed_remaining_total():
    data = sample()
    data["data"].update(pageNum=2, total=11, pages=2)
    with pytest.raises(ValueError, match="announcement list"):
        parse(data, params=dict(PARAMS, pageNum=2))
    data["data"]["list"] = data["data"]["list"][:1]
    assert len(parse(data, params=dict(PARAMS, pageNum=2))["announcements"]) == 1


def test_same_day_future_time_uses_china_timezone():
    data = sample()
    data["data"]["list"][0]["pubDate"] = "2026-11-17 00:00:01"
    result = parse(data)
    assert result["announcements"][0]["availability"] == "unknown_future_time"
    assert result["announcements"][0]["published_at_raw"] == "2026-11-17 00:00:01"
    data["data"]["list"][0]["pubDate"] = "2026-11-16 23:59:59"
    assert parse(data)["announcements"][0]["availability"] == "time_not_future"
