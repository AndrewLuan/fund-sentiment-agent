"""使用合成目录检查华安公告行、分页、原件身份与失败边界。"""

import hashlib

import pytest

from fund_research.huaan_discovery import parse_directory

URL = "https://www.huaan.com.cn/list/624/1.shtml"
HTML = b"""<html><ul class="list"><li class="li fl"><a class="link fl" href="/upload2010/a.pdf">Announcement A</a><span class="date fr">2026-11-16</span></li><li class="li fl"><a class="link fl" href="/upload2010/a.pdf">Announcement A</a><span class="date fr">2026-11-16</span></li></ul><div class="page_box"><a class="this">1</a><a href="2.shtml">2</a><a class="next" href="2.shtml"> </a></div></html>"""


def parse(raw=HTML, url=URL, digest=None):
    return parse_directory(
        raw,
        url=url,
        observed_at="2026-11-17T00:00:00+00:00",
        sha256=digest or hashlib.sha256(raw).hexdigest(),
    )


def test_order_duplicates_and_visible_pagination():
    result = parse()
    assert [x["position"] for x in result["announcements"]] == [0, 1]
    assert (
        result["announcements"][0]["url"]
        == result["announcements"][1]["url"]
        == "https://www.huaan.com.cn/upload2010/a.pdf"
    )
    assert result["pagination"]["current_page"] == 1 and [
        x["page"] for x in result["pagination"]["visible_links"]
    ] == [2, 2]
    assert result["coverage_status"] == "unknown"
    assert result["observed_at_source"] == "caller_reported" and result["time_verified"] is False


def test_rejects_bad_identity_and_structure():
    with pytest.raises(ValueError, match="sha256"):
        parse(digest="0" * 64)
    with pytest.raises(ValueError, match="directory URL"):
        parse(url="https://evil.example/list/624/1.shtml")
    with pytest.raises(ValueError, match="structure"):
        parse(raw=b"<html>error</html>")
    with pytest.raises(ValueError, match="current page"):
        parse(url="https://www.huaan.com.cn/list/624/2.shtml")
    with pytest.raises(ValueError, match="origin"):
        parse(raw=HTML.replace(b"/upload2010/a.pdf", b"https://evil.example/a.pdf"))


@pytest.mark.parametrize("href", [b"", b"#", b"#section", b"1.shtml", b"/list/624/1.shtml"])
def test_placeholder_and_directory_links_reject_page(href):
    raw = HTML.replace(b"/upload2010/a.pdf", href, 1)
    with pytest.raises(ValueError, match="announcement target"):
        parse(raw=raw)


def test_future_publication_preserved_and_marked_unknown():
    raw = HTML.replace(b"2026-11-16", b"2026-11-18", 1)
    result = parse(raw=raw)
    assert result["announcements"][0]["published_date"] == "2026-11-18"
    assert result["announcements"][0]["availability"] == "unknown_future_date"
    assert result["announcements"][1]["availability"] == "date_not_future"
