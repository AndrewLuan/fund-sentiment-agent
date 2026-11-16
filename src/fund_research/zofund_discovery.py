"""离线解析中欧003096临时公告接口的已保存原始响应。

parse_directory 接收调用者声明的 GET 身份、参数、观察时间及原字节 SHA256，
核对已观察的391请求与176响应映射、分页和公告行；保留顺序、重复及日期原文。
接口参数和时间由调用者声明，结果保持未认证；每份公告的份额适用性及完整覆盖
需要逐条核验。此模块不联网、不写文件、不执行公告或访问账户。
"""

import hashlib
import json
import re
from datetime import date, datetime
from urllib.parse import urljoin, urlsplit
from zoneinfo import ZoneInfo

from .paper import _instant


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def parse_directory(raw, *, endpoint, method, params, observed_at, sha256):
    """解析单页已知请求，输出来源声明与待核验的公告候选。"""
    if not isinstance(raw, bytes) or not raw or hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("response sha256 mismatch")
    if endpoint != "https://www.zofund.com/ws-business-server/fund/productAnn" or method != "GET":
        raise ValueError("unsupported caller-reported endpoint or method")
    if not isinstance(params, dict):
        raise ValueError("invalid request parameters")
    page = params.get("pageNum")
    expected = dict(
        productId=391,
        pageNum=page,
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
    if (
        type(page) is not int
        or page < 1
        or type(params.get("productId")) is not int
        or type(params.get("pageSize")) is not int
        or params != expected
    ):
        raise ValueError("unsupported caller-reported request parameters")
    observed = _instant(observed_at)
    try:
        data = json.loads(raw, object_pairs_hook=_unique, parse_constant=_constant)
        if type(data["code"]) is not int or data["code"] != 0:
            raise ValueError("response status mismatch")
        body = data["data"]
        current, size, total, pages = (body[k] for k in ("pageNum", "pageSize", "total", "pages"))
        if (
            any(type(x) is not int for x in (current, size, total, pages))
            or current != page
            or size != 10
            or total < 1
            or pages != (total + size - 1) // size
            or current > pages
        ):
            raise ValueError("response pagination mismatch")
        entries = body["list"]
        if (
            not isinstance(entries, list)
            or not entries
            or len(entries) > size
            or len(entries) > total - (current - 1) * size
        ):
            raise ValueError("invalid announcement list")
        rows = []
        for item in entries:
            if (
                type(item["productId"]) is not int
                or item["productId"] != 176
                or item["adType"] != "2"
            ):
                raise ValueError("response product or type mismatch")
            identifier, title, published, href = (
                item["adId"],
                item["title"],
                item["pubDate"],
                item["attachmentUrl"],
            )
            if (
                type(identifier) is not int
                or identifier < 1
                or not isinstance(title, str)
                or not title.strip()
                or not isinstance(published, str)
                or not isinstance(href, str)
            ):
                raise ValueError("invalid announcement row")
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}(?: \d{2}:\d{2}:\d{2})?", published):
                raise ValueError("invalid publication date")
            published_time = datetime.fromisoformat(published)
            day = date.fromisoformat(published[:10])
            if item["contentType"] != "2" or not href or re.search(r"[\x00-\x20\x7f]", href):
                raise ValueError("unknown announcement target")
            target = urljoin(endpoint, href)
            parsed = urlsplit(target)
            if (
                parsed.scheme != "https"
                or parsed.netloc != "www.zofund.com"
                or not parsed.path.lower().endswith(".pdf")
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError("invalid announcement origin or target")
            if len(published) > 10:
                availability = (
                    "unknown_future_time"
                    if published_time.replace(tzinfo=ZoneInfo("Asia/Shanghai")) > observed
                    else "time_not_future"
                )
            else:
                availability = (
                    "unknown_future_date"
                    if day > observed.astimezone(ZoneInfo("Asia/Shanghai")).date()
                    else "date_not_future"
                )
            rows.append(
                dict(
                    position=len(rows),
                    id=identifier,
                    title=title,
                    published_at_raw=published,
                    url=target,
                    availability=availability,
                    fund_class_applicability="unknown",
                )
            )
    except (KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("unrecognized announcement response") from exc
    return dict(
        source=dict(
            endpoint=endpoint,
            method=method,
            params=dict(params),
            declaration="caller_reported",
            verified=False,
        ),
        requested_product_id=391,
        response_product_id=176,
        requested_fund_code="003096",
        requested_share_class="C",
        observed_at=observed.isoformat(),
        observed_at_source="caller_reported",
        time_verified=False,
        sha256=sha256,
        pagination=dict(
            current_page=current, page_size=size, total_records=total, total_pages=pages
        ),
        announcements=rows,
        coverage_status="unknown",
    )
