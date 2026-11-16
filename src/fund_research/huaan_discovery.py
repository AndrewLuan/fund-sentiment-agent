"""解析已保存的华安信息披露目录页面，生成有序公告发现记录。

parse_directory 接收原始 HTML 字节、官方目录 URL、调用者声明的观察时间和 SHA256，使用
BeautifulSoup 提取页面公告行与可见页码链接，保留顺序和重复。输出只描述输入页，
观察时间未经过认证；日期比较只依据该声明。函数不访问网络、不读取账户，
不判断公告正文、份额类别、实际可用时间或目录覆盖完整性。
"""

import hashlib
import re
from datetime import date
from urllib.parse import urljoin, urlsplit
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup

from .paper import _instant


def parse_directory(raw_html, *, url, observed_at, sha256):
    """核验原件和目录身份，返回公告行、可见分页及 unknown 覆盖状态。"""
    if not isinstance(raw_html, bytes) or not raw_html:
        raise ValueError("nonempty raw HTML bytes required")
    if not isinstance(sha256, str) or hashlib.sha256(raw_html).hexdigest() != sha256:
        raise ValueError("HTML sha256 mismatch")
    parts = urlsplit(url)
    match = re.fullmatch(r"/list/624/([1-9][0-9]*)\.shtml", parts.path)
    if (
        parts.scheme != "https"
        or parts.netloc != "www.huaan.com.cn"
        or not match
        or parts.query
        or parts.fragment
    ):
        raise ValueError("unsupported Huaan directory URL")
    observed_time = _instant(observed_at)
    observed = observed_time.isoformat()
    soup = BeautifulSoup(raw_html, "html.parser")
    containers = soup.select("ul.list")
    page_boxes = soup.select("div.page_box")
    if len(containers) != 1 or len(page_boxes) != 1:
        raise ValueError("unrecognized directory structure")
    rows = []
    for li in containers[0].find_all("li", recursive=False):
        links = li.select("a.link[href]")
        dates = li.select("span.date")
        if len(links) != 1 or len(dates) != 1:
            raise ValueError("unrecognized announcement row")
        title = links[0].get_text(" ", strip=True)
        day = dates[0].get_text(strip=True)
        if not title or date.fromisoformat(day).isoformat() != day:
            raise ValueError("invalid announcement row")
        href = links[0]["href"].strip()
        if not href or href.startswith("#"):
            raise ValueError("invalid announcement target")
        target = urljoin(url, href)
        target_parts = urlsplit(target)
        if target_parts.scheme != "https" or target_parts.netloc != "www.huaan.com.cn":
            raise ValueError("unexpected announcement origin")
        if re.fullmatch(r"/list/624/([1-9][0-9]*)\.shtml", target_parts.path):
            raise ValueError("invalid announcement target")
        availability = (
            "unknown_future_date"
            if date.fromisoformat(day) > observed_time.astimezone(ZoneInfo("Asia/Shanghai")).date()
            else "date_not_future"
        )
        rows.append(
            dict(
                position=len(rows),
                title=title,
                published_date=day,
                url=target,
                availability=availability,
            )
        )
    current = page_boxes[0].select("a.this")
    if len(current) != 1 or current[0].get_text(strip=True) != match.group(1):
        raise ValueError("current page mismatch")
    visible = []
    for link in page_boxes[0].find_all("a", href=True):
        target = urljoin(url, link["href"])
        page = urlsplit(target)
        number = re.fullmatch(r"/list/624/([1-9][0-9]*)\.shtml", page.path)
        if (
            page.scheme != "https"
            or page.netloc != "www.huaan.com.cn"
            or not number
            or page.query
            or page.fragment
        ):
            raise ValueError("unexpected pagination URL")
        visible.append(
            dict(
                label=link.get_text(" ", strip=True),
                page=int(number.group(1)),
                url=target,
                role=list(link.get("class", [])),
            )
        )
    return dict(
        url=url,
        observed_at=observed,
        observed_at_source="caller_reported",
        time_verified=False,
        sha256=sha256,
        announcements=rows,
        pagination=dict(current_page=int(match.group(1)), visible_links=visible),
        coverage_status="unknown",
    )
