"""用合成原件验证公告分页、范围及时间契约。"""

import hashlib
from copy import deepcopy

from fund_research.corporate_action_evidence import inspect_coverage


def fixture():
    req = dict(
        fund_code="000001",
        share_class="C",
        from_date="2026-01-01",
        through_date="2026-02-01",
        event_types=["cash_dividend", "share_conversion"],
        directory_url="https://manager.example/announcements",
    )
    pages = []
    for cursor, nxt, raw in [(None, "page-2", b"page one"), ("page-2", None, b"page two")]:
        pages.append(
            dict(
                cursor=cursor,
                next_cursor=nxt,
                raw_bytes=raw,
                sha256=hashlib.sha256(raw).hexdigest(),
                observed_at="2026-02-02T10:00:00+00:00",
                verified_at="2026-02-02T11:00:00+00:00",
                **{
                    k: req[k]
                    for k in (
                        "fund_code",
                        "share_class",
                        "from_date",
                        "through_date",
                        "directory_url",
                    )
                },
            )
        )
    return req, pages


def test_valid_structure_does_not_claim_complete_coverage():
    req, pages = fixture()
    result = inspect_coverage(req, pages, now="2026-02-02T12:00:00+00:00")
    assert result == {
        "status": "structure_verified",
        "reasons": [],
        "coverage_status": "unknown",
        "page_count": 2,
    }


def test_incomplete_corrupt_or_mismatched_evidence_unknown():
    req, pages = fixture()
    variants = []
    variants.append(pages[:1])
    x = deepcopy(pages)
    x[1]["cursor"] = None
    variants.append(x)
    x = deepcopy(pages)
    x[1]["raw_bytes"] = b"changed"
    variants.append(x)
    x = deepcopy(pages)
    x[1]["share_class"] = "A"
    variants.append(x)
    x = deepcopy(pages)
    x[1]["observed_at"] = "2026-02-03T12:00:00+00:00"
    variants.append(x)
    x = deepcopy(pages)
    x[0]["verified_at"] = "2026-02-03T12:00:00+00:00"
    variants.append(x)
    x = deepcopy(pages)
    x[0]["next_cursor"] = None
    variants.append(x)
    for variant in variants:
        result = inspect_coverage(req, variant, now="2026-02-02T12:00:00+00:00")
        assert (
            result["status"] == "unknown"
            and result["coverage_status"] == "unknown"
            and result["reasons"]
        )


def test_malformed_urls_and_non_ascii_codes_are_unknown():
    req, pages = fixture()
    for url in (
        "https://",
        "https://@/abc",
        "https://example.com:bad/",
        "https://example.com:70000/",
        "https://user@example.com/",
        "https://exa mple.com/",
        "https://example.com\\@bad/",
        "https://../",
    ):
        altered = dict(req, directory_url=url)
        adjusted = [dict(page, directory_url=url) for page in pages]
        result = inspect_coverage(altered, adjusted, now="2026-02-02T12:00:00+00:00")
        assert result["status"] == result["coverage_status"] == "unknown"
    for code in ("１２３４５６", "١٢٣٤٥٦"):
        altered = dict(req, fund_code=code)
        adjusted = [dict(page, fund_code=code) for page in pages]
        assert (
            inspect_coverage(altered, adjusted, now="2026-02-02T12:00:00+00:00")["status"]
            == "unknown"
        )


def test_extreme_times_and_first_failure_are_unknown():
    from datetime import datetime, timedelta, timezone

    req, pages = fixture()
    overflow = datetime.max.replace(tzinfo=timezone(timedelta(hours=-12)))
    result = inspect_coverage(req, pages, now=overflow)
    assert result["status"] == "unknown" and result["reasons"]
    pages[0]["observed_at"] = overflow
    result = inspect_coverage(req, pages, now="2026-02-02T12:00:00+00:00")
    assert result["status"] == "unknown" and result["reasons"]
    req["fund_code"] = "invalid"
    req["directory_url"] = "https://"
    result = inspect_coverage(req, pages, now="2026-02-02T12:00:00+00:00")
    assert result["reasons"] == ["invalid fund code"]
