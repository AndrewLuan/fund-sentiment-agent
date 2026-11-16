"""离线核对公司行为公告目录的证据结构。

inspect_coverage 接收调用者冻结的检索范围、逐页元数据与原始字节；核验基金份额、
日期、事件类型、声明的连续游标、原件 SHA256 和观察/核验时间，并保留首个失败原因。
它只核对输入之间的结构一致性；页面来源、游标与终止声明的真实性、管理人身份、
目录范围和公告语义仍由调用者核验；
函数不联网、不写账本、不登记分红，也不生成可直接用于收益结算的完整性声明。
"""

import hashlib
import ipaddress
import re
from datetime import date
from urllib.parse import urlsplit

from .paper import _instant


def _valid_directory(value):
    """只核对 HTTPS URL 结构，不认证网站身份或页面内容。"""
    if (
        not isinstance(value, str)
        or not value
        or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in value)
        or "\\" in value
    ):
        return False
    try:
        url = urlsplit(value)
        if (
            url.scheme != "https"
            or not url.hostname
            or url.username is not None
            or url.password is not None
        ):
            return False
        port = url.port
        if port is not None and not 1 <= port <= 65535:
            return False
        host = url.hostname
        try:
            ipaddress.ip_address(host)
            return True
        except ValueError:
            labels = host.rstrip(".").encode("idna").decode("ascii").split(".")
            return bool(labels) and all(
                re.fullmatch(r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?", label)
                for label in labels
            )
    except (ValueError, UnicodeError):
        return False


def inspect_coverage(request, pages, *, now):
    """返回结构核验状态及原因；pages 为元数据与原始 bytes 的有序列表。"""
    reasons = []
    try:
        current = _instant(now)
        code = request["fund_code"]
        share_class = request["share_class"]
        start = date.fromisoformat(request["from_date"])
        end = date.fromisoformat(request["through_date"])
        event_types = request["event_types"]
        directory = request["directory_url"]
        if not isinstance(code, str) or not re.fullmatch(r"[0-9]{6}", code):
            raise ValueError("invalid fund code")
        if not isinstance(share_class, str) or not share_class.strip():
            raise ValueError("missing share class")
        if (
            start > end
            or start.isoformat() != request["from_date"]
            or end.isoformat() != request["through_date"]
        ):
            raise ValueError("invalid date range")
        if (
            not isinstance(event_types, list)
            or set(event_types) != {"cash_dividend", "share_conversion"}
            or len(event_types) != 2
        ):
            raise ValueError("invalid event types")
        if not _valid_directory(directory):
            raise ValueError("invalid directory")
        if not isinstance(pages, list) or not pages:
            raise ValueError("missing pages")
        expected_cursor = None
        seen = set()
        for index, page in enumerate(pages):
            cursor = page["cursor"]
            if cursor != expected_cursor or cursor in seen:
                raise ValueError("broken or repeated page cursor")
            seen.add(cursor)
            if (
                page["fund_code"],
                page["share_class"],
                page["from_date"],
                page["through_date"],
                page["directory_url"],
            ) != (code, share_class, request["from_date"], request["through_date"], directory):
                raise ValueError("page scope mismatch")
            raw = page["raw_bytes"]
            digest = page["sha256"]
            if (
                not isinstance(raw, bytes)
                or not raw
                or not isinstance(digest, str)
                or hashlib.sha256(raw).hexdigest() != digest
            ):
                raise ValueError("page bytes or sha256 mismatch")
            observed = _instant(page["observed_at"])
            verified = _instant(page["verified_at"])
            if observed > verified or verified > current:
                raise ValueError("invalid observation or verification time")
            expected_cursor = page["next_cursor"]
            if expected_cursor is not None and (
                not isinstance(expected_cursor, str) or not expected_cursor.strip()
            ):
                raise ValueError("invalid next cursor")
            if index < len(pages) - 1 and expected_cursor is None:
                raise ValueError("page after terminal cursor")
        if expected_cursor is not None:
            raise ValueError("missing next page")
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        reasons.append(str(exc))
    return {
        "status": "structure_verified" if not reasons else "unknown",
        "reasons": reasons,
        "coverage_status": "unknown",
        "page_count": len(pages) if isinstance(pages, list) else 0,
    }
