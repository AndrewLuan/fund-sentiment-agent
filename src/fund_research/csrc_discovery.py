"""离线解析证监会披露站已保存的公告查询响应。

parse_directory 复用相邻公告解析器的原字节 SHA256 和调用者声明来源契约，
接受查询代码、URL、参数和观察时间，返回按原序排列的公告及原始字段，position 是零基页内序号。
响应中的基金代码仅作为与请求代码关联的未认证候选；链接保留原字段，
来源真实性、目录覆盖与公告适用份额均待核验。本模块不联网、不写文件；
输入结构、哈希或 JSON 错误时抛出 ValueError。
"""

import hashlib
import json
import re
from urllib.parse import urlsplit

from .paper import _instant


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def parse_directory(raw, *, requested_fund_code, endpoint, parameters, observed_at, sha256):
    """核对原件并保留查询、公告原序和未认证的代码关联。"""
    if not isinstance(raw, bytes) or hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("response sha256 mismatch")
    if not isinstance(requested_fund_code, str) or not re.fullmatch(
        r"[0-9]{6}", requested_fund_code
    ):
        raise ValueError("invalid requested fund code")
    parts = urlsplit(endpoint)
    if (parts.scheme, parts.netloc, parts.path, parts.query, parts.fragment) != (
        "http",
        "eid.csrc.gov.cn",
        "/fund/disclose/advanced_search_report.do",
        "",
        "",
    ):
        raise ValueError("unsupported endpoint")
    if not isinstance(parameters, dict) or not isinstance(parameters.get("aoData"), str):
        raise ValueError("invalid request parameters")
    try:
        ao_data = json.loads(
            parameters["aoData"], object_pairs_hook=_unique, parse_constant=_invalid_constant
        )
        codes = [item["value"] for item in ao_data if item["name"] == "fundCode"]
        if codes != [requested_fund_code]:
            raise ValueError("request fund code mismatch")
        data = json.loads(raw, object_pairs_hook=_unique, parse_constant=_invalid_constant)
        total, display, entries = (
            data["iTotalRecords"],
            data["iTotalDisplayRecords"],
            data["aaData"],
        )
        if (
            type(total) is not int
            or type(display) is not int
            or total < 0
            or display < 0
            or not isinstance(entries, list)
            or len(entries) > display
            or display > total
        ):
            raise ValueError("invalid result counts")
        rows = []
        for position, item in enumerate(entries):
            code, title = item["fundCode"], item["reportName"]
            if not isinstance(code, str) or not isinstance(title, str) or not title:
                raise ValueError("invalid announcement identity")
            if "attachFilePath" in item and not isinstance(item["attachFilePath"], str):
                raise ValueError("invalid announcement link")
            rows.append(
                dict(
                    position=position,
                    fund_code=code,
                    title=title,
                    link=item.get("attachFilePath"),
                    link_status="present" if "attachFilePath" in item else "missing",
                    raw_fields=item,
                    fund_mapping_status="unverified_candidate",
                    fund_class_applicability="unknown",
                )
            )
    except (KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("unrecognized CSRC response") from exc
    return dict(
        requested_fund_code=requested_fund_code,
        source=dict(
            endpoint=endpoint,
            parameters=parameters,
            declaration="caller_reported",
            authenticity="unknown",
            observed_at=_instant(observed_at).isoformat(),
            time_verified=False,
            sha256=sha256,
        ),
        total_records=total,
        total_display_records=display,
        announcements=rows,
        coverage_status="unknown",
    )
