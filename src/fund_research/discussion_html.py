"""提取集思录和V2EX已下载页面的主帖与回复，不执行采集、标注或历史入库。

extract_jisilu_page 接收 UTF-8 解码后的 HTML 和实际来源 URL，核对 URL 的问题 ID
与页面标记。BeautifulSoup 负责 DOM/CSS 选择，extract_html_evidence 负责正文、图片
属性及链接交接；这里只补原入口缺少的逐帖边界、作者与日期归属。
_one 要求结构唯一；_post 保存每个 DOM 片段、正文、引用区域和可定位的结构错误。
回复顺序及重复均保留，坏回复返回 partial，不能静默跳过后声称完整。点赞者不是
作者；当前主帖结构没有已核验的作者位置，明确保持未知。日期保留源端文字和角色，
不补时区、创建时间、编辑历史或可用时间；带“修改”的回复时间不当作发布时间。
原页面字符串哈希与 DOM 序列化片段哈希含义不同。调用方须另外保存 HTTP 原字节、
实际获取时间及失败记录。当前页面可能仅含部分回复，解析成功也不认证完整讨论或
历史版本；本模块不自动采纳文本、生成舆情分数或接入预测。
extract_v2ex_page 校验URL与topic votes标记，_v2ex_post从各帖自身的元数据容器
读取作者和时间，保留可见相对时间及title属性的完整时间，不自动换算发布时间。
_v2ex_reply_metadata 支持正文同级及双层flex-one-row两种已核验结构，要求作者与
时间位于同一候选容器；多个候选返回结构错误，原正文与片段继续保存。
V2EX附言暂不解析，保留原片段并返回partial；缺失正文、身份或时间也明确报错，
不从相邻帖子、回复计数或当前时钟补齐。两种入口共用BeautifulSoup和原文适配。
"""

import re
from collections import Counter
from hashlib import sha256
from urllib.parse import urlsplit

from bs4 import BeautifulSoup

from fund_research.evidence_text import extract_html_evidence


def _one(node, selector):
    matches = node.select(selector)
    if len(matches) != 1:
        raise ValueError(f"expected one {selector}, found {len(matches)}")
    return matches[0]


def _post(node, *, kind, post_id):
    fragment = str(node)
    result = {
        "kind": kind,
        "post_id": post_id,
        "serialized_html": fragment,
        "serialized_html_sha256": sha256(fragment.encode()).hexdigest(),
        "body": None,
        "quoted_regions": [],
        "author": None,
        "source_times": [],
        "errors": [],
    }
    try:
        selector = (
            ".aw-question-detail-txt"
            if kind == "question"
            else ".aw-dynamic-topic-content .markitup-box"
        )
        body = _one(node, selector)
        result["body"] = extract_html_evidence(str(body))
        # 引用仍保留在原正文；这里只提供区域边界，不将其再计为独立帖子。
        result["quoted_regions"] = [
            extract_html_evidence(str(quote)) for quote in body.select("blockquote")
        ]
        if kind == "question":
            metadata = _one(node, ".aw-question-detail-meta")
            for item in metadata.select(":scope > div:first-child > span"):
                text = item.get_text(" ", strip=True)
                role = (
                    "publication"
                    if text.startswith("发表时间")
                    else "modification"
                    if text.startswith("最后修改时间")
                    else "unknown"
                )
                result["source_times"].append({"role": role, "text": text})
        else:
            author = _one(node, ".publisher > a.aw-user-name")
            result["author"] = {
                "source_id": author.get("data-id"),
                "name": author.get_text(" ", strip=True),
                "href": author.get("href"),
            }
            metadata = _one(node, ".aw-dynamic-topic-meta")
            for item in metadata.select(":scope > span"):
                text = item.get_text(" ", strip=True)
                result["source_times"].append(
                    {"role": "modification" if "修改" in text else "unspecified", "text": text}
                )
        if not result["source_times"]:
            result["errors"].append("source time element missing")
    except ValueError as exc:
        result["errors"].append(str(exc))
    return result


def extract_jisilu_page(raw_html: str, *, source_url: str) -> dict:
    """返回当前页面逐帖材料和解析状态；不推断历史日期或跨页面完整性。"""
    if not isinstance(raw_html, str) or not isinstance(source_url, str):
        raise ValueError("HTML 和来源 URL 必须为字符串")
    url = urlsplit(source_url)
    match = re.fullmatch(r"/question/([0-9]+)/?", url.path)
    if (
        url.scheme not in {"http", "https"}
        or url.hostname not in {"jisilu.cn", "www.jisilu.cn", "app.jisilu.cn"}
        or url.username is not None
        or url.password is not None
        or not match
    ):
        raise ValueError("需要集思录问题页来源 URL")
    raw_bytes = raw_html.encode("utf-8", errors="strict")
    soup = BeautifulSoup(raw_html, "html.parser")
    question = _one(soup, ".aw-question-detail-title")
    identity = _one(question, '#question_topic_editor[data-type="question"]')
    question_id = match[1]
    if identity.get("data-id") != question_id:
        raise ValueError("来源 URL 与页面问题 ID 不一致")
    title = _one(question, "h1").get_text(" ", strip=True)
    posts = [_post(question, kind="question", post_id=question_id)]
    for node in soup.select('[id^="answer_list_"]'):
        identifier = re.fullmatch(r"answer_list_([0-9]+)", node["id"])
        post = _post(node, kind="reply", post_id=identifier[1] if identifier else None)
        if not identifier:
            post["errors"].append("invalid reply DOM id")
        posts.append(post)
    repeated = [key for key, count in Counter(p["post_id"] for p in posts[1:]).items() if count > 1]
    return {
        "source_url": source_url,
        "html_sha256": sha256(raw_bytes).hexdigest(),
        "question_id": question_id,
        "title": title,
        "posts": posts,
        "status": "partial" if any(p["errors"] for p in posts) else "parsed",
        "duplicate_reply_ids": repeated,
        "coverage": "current_html_only",
        "full_discussion_status": "unverified",
        "historical_version_status": "unverified",
        "date_timezone": None,
        "semantic_annotation": False,
    }


def _v2ex_reply_metadata(body):
    """在当前回复的已知元数据位置中选择唯一容器。"""
    candidates = [body.parent, *body.parent.select(":scope > .flex-one-row > .flex-one-row")]
    metadata = [
        node
        for node in candidates
        if node.select(':scope > strong > a[href^="/member/"], :scope > span.ago')
    ]
    if len(metadata) != 1:
        raise ValueError(f"expected one reply metadata container, found {len(metadata)}")
    return metadata[0]


def _v2ex_post(node, *, kind, post_id):
    fragment = str(node)
    result = {
        "kind": kind,
        "post_id": post_id,
        "serialized_html": fragment,
        "serialized_html_sha256": sha256(fragment.encode()).hexdigest(),
        "body": None,
        "quoted_regions": [],
        "author": None,
        "source_times": [],
        "errors": [],
    }
    try:
        body = _one(
            node, ":scope > .cell > .topic_content" if kind == "topic" else ".reply_content"
        )
        result["body"] = extract_html_evidence(str(body))
        result["quoted_regions"] = [
            extract_html_evidence(str(quote)) for quote in body.select("blockquote")
        ]
        if not result["body"]["text"].strip():
            result["errors"].append("body text empty; content availability unknown")
        if kind == "topic":
            metadata = _one(node, ":scope > .header > small.gray")
            author = _one(metadata, ':scope > a[href^="/member/"]')
            time_selector = ":scope > span[title]"
        else:
            metadata = _v2ex_reply_metadata(body)
            author = _one(metadata, ':scope > strong > a[href^="/member/"]')
            time_selector = ":scope > span.ago[title]"
        result["author"] = {
            "name": author.get_text(" ", strip=True),
            "href": author["href"],
        }
        time = _one(metadata, time_selector)
        result["source_times"] = [
            {"role": "unspecified", "text": time.get_text(" ", strip=True), "title": time["title"]}
        ]
        if not time["title"].strip():
            result["errors"].append("source time title empty")
    except ValueError as exc:
        result["errors"].append(str(exc))
    return result


def extract_v2ex_page(raw_html: str, *, source_url: str) -> dict:
    """读取当前HTML中的主题及回复；附言原样保留但不混入主帖。"""
    if not isinstance(raw_html, str) or not isinstance(source_url, str):
        raise ValueError("HTML 和来源 URL 必须为字符串")
    url = urlsplit(source_url)
    match = re.fullmatch(r"/t/([0-9]+)/?", url.path)
    if (
        url.scheme not in {"http", "https"}
        or url.hostname not in {"v2ex.com", "www.v2ex.com"}
        or url.username is not None
        or url.password is not None
        or not match
    ):
        raise ValueError("需要V2EX主题页来源URL")
    soup = BeautifulSoup(raw_html, "html.parser")
    header = _one(soup, ".header")
    identity = _one(header, '[id^="topic_"][id$="_votes"]')
    topic_id = match[1]
    if identity["id"] != f"topic_{topic_id}_votes":
        raise ValueError("来源URL与页面主题ID不一致")
    title = _one(header, "h1").get_text(" ", strip=True)
    main = header.find_parent(class_="box")
    if main is None:
        raise ValueError("缺少V2EX主题容器")
    posts = [_v2ex_post(main, kind="topic", post_id=topic_id)]
    for node in soup.select('[id^="r_"]'):
        identifier = re.fullmatch(r"r_([0-9]+)", node["id"])
        post = _v2ex_post(node, kind="reply", post_id=identifier[1] if identifier else None)
        if identifier is None:
            post["errors"].append("invalid reply DOM id")
        posts.append(post)
    supplements = [str(node) for node in main.select(".subtle")]
    repeated = [key for key, count in Counter(p["post_id"] for p in posts[1:]).items() if count > 1]
    return {
        "source_url": source_url,
        "html_sha256": sha256(raw_html.encode("utf-8", errors="strict")).hexdigest(),
        "topic_id": topic_id,
        "title": title,
        "posts": posts,
        "unparsed_supplement_html": supplements,
        "status": "partial" if supplements or any(p["errors"] for p in posts) else "parsed",
        "duplicate_reply_ids": repeated,
        "coverage": "current_html_only",
        "full_discussion_status": "unverified",
        "historical_version_status": "unverified",
        "date_timezone": None,
        "semantic_annotation": False,
    }
