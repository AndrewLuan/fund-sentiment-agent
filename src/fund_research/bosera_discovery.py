"""离线解析博时基金公告目录的 JSON 原件，保留公告顺序与重复。

观察时间由调用者声明；页面与正文覆盖、公告语义及历史可用时间保持未知。
"""

import hashlib
import json
import re
from datetime import date
from urllib.parse import parse_qs, urljoin, urlsplit
from zoneinfo import ZoneInfo

from .paper import _instant


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def parse_directory(raw, *, fund_code, page, observed_at, sha256, endpoint, method, form):
    """核验原件、请求身份及响应分页，返回页面级发现记录。"""
    if not isinstance(raw, bytes) or not raw or hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("JSON sha256 mismatch")
    if not isinstance(fund_code, str) or not re.fullmatch(r"[0-9]{6}", fund_code):
        raise ValueError("invalid fund code")
    if isinstance(page, bool) or not isinstance(page, int) or page < 1:
        raise ValueError("invalid page")
    if endpoint != "https://www.bosera.com/column/infoList.json" or method != "POST":
        raise ValueError("unsupported caller-reported endpoint or method")
    if form != {"pageNo": str(page), "classid": "0002000200030005", "fundCode": fund_code}:
        raise ValueError("unsupported caller-reported request form")
    observed = _instant(observed_at)
    try:
        data = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
        if data["retCode"] != "0" or data["data"]["fundCode"] != fund_code:
            raise ValueError("response identity mismatch")
        body = data["data"]
        filters = {
            key: body[key]
            for key in ("startDate", "endDate", "year", "month", "title", "poster", "content")
        }
        if filters != {
            "startDate": "",
            "endDate": "",
            "year": None,
            "month": None,
            "title": "",
            "poster": "",
            "content": "",
        }:
            raise ValueError("response filters mismatch")
        paging = body["paginator"]
        total, current, count = paging["total"], paging["page"], paging["totalRecord"]
        if any(isinstance(x, bool) or not isinstance(x, int) for x in (total, current, count)):
            raise ValueError("invalid pagination")
        if total < 1 or count < 0 or current != page or page > total:
            raise ValueError("pagination mismatch")
        entries = body["resultList"]
        if not isinstance(entries, list) or len(entries) > count or (count > 0 and not entries):
            raise ValueError("invalid announcement list or total count")
        rows = []
        for item in entries:
            identifier, title, day, href = (
                item["id"],
                item["title"],
                item["originalTime"],
                item["url"],
            )
            if isinstance(identifier, bool) or not isinstance(identifier, int) or identifier < 1:
                raise ValueError("invalid announcement identity")
            if not isinstance(title, str) or not title.strip() or not isinstance(day, str):
                raise ValueError("invalid announcement row")
            if date.fromisoformat(day).isoformat() != day or not isinstance(href, str):
                raise ValueError("invalid announcement date or URL")
            if re.search(r"[\x00-\x20\x7f]", href):
                raise ValueError("invalid announcement URL characters")
            target = urljoin("https://www.bosera.com/", href)
            parsed = urlsplit(target)
            query = parse_qs(parsed.query, keep_blank_values=True)
            if (
                parsed.scheme != "https"
                or parsed.netloc != "www.bosera.com"
                or parsed.path != "/column/infoDetail.do"
                or parsed.fragment
                or query
                != {
                    "infoid": [str(identifier)],
                    "classid": ["0002000200030005"],
                    "fundCode": [fund_code],
                }
            ):
                raise ValueError("announcement URL identity mismatch")
            rows.append(
                dict(
                    position=len(rows),
                    id=identifier,
                    title=title.strip(),
                    published_date=day,
                    url=target,
                    availability="unknown_future_date"
                    if date.fromisoformat(day)
                    > observed.astimezone(ZoneInfo("Asia/Shanghai")).date()
                    else "date_not_future",
                )
            )
    except (KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("unrecognized Bosera response") from exc
    return dict(
        fund_code=fund_code,
        source=dict(
            endpoint=endpoint,
            method=method,
            form=dict(form),
            declaration="caller_reported",
            verified=False,
        ),
        filters=filters,
        observed_at=observed.isoformat(),
        observed_at_source="caller_reported",
        time_verified=False,
        sha256=sha256,
        announcements=rows,
        pagination=dict(current_page=current, total_pages=total, total_records=count),
        coverage_status="unknown",
    )
