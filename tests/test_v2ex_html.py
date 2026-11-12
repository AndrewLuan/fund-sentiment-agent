"""用合成V2EX页面验证作者、时间和正文不会跨帖串联。

page/reply只提供当前核验结构，不复制真实用户文本。测试覆盖身份冲突、重复回复、
缺失或空正文、引用内伪元数据及附言隔离，确认结构失败仍保留原片段。
flex_reply覆盖双层flex-one-row的回复头部、混合布局、元数据缺失和容器歧义。
全部为同步离线测试，不访问论坛，不将时间属性当作历史版本认证。
"""

import pytest

from fund_research.discussion_html import extract_v2ex_page

URL = "https://www.v2ex.com/t/123#reply2"


def page(replies="", supplement=""):
    return f"""<div class="box"><div class="header"><h1>示例主题</h1>
    <div id="topic_123_votes"></div><small class="gray">
    <a href="/member/owner">主帖作者</a>
    <span title="2026-11-02 15:00:00 +08:00">10 mins ago</span>
    </small></div><div class="cell"><div class="topic_content">主帖正文</div></div>
    {supplement}</div>{replies}"""


def reply(identifier="456", body="回复正文", author="reader"):
    return f"""<div id="r_{identifier}"><table><tr><td>
    <strong><a href="/member/{author}">{author}</a></strong>
    <span class="ago" title="2026-11-02 15:05:00 +08:00">5 mins ago</span>
    <div class="reply_content">{body}</div></td></tr></table></div>"""


def flex_reply(identifier="456", body="回复正文", author="reader"):
    header = f"""<div class="flex-one-row"><div class="flex-one-row gap10">
    <strong><a href="/member/{author}">{author}</a></strong><div class="badges"></div>
    <span class="ago" title="2026-11-02 15:05:00 +08:00">5 mins ago</span></div>
    <div class="flex-one-row gap10"><span class="no">1</span></div></div>"""
    return f'<div id="r_{identifier}"><table><tr><td>{header}<div class="reply_content">{body}</div></td></tr></table></div>'


def test_old_and_flex_layout_preserve_each_post_identity():
    result = extract_v2ex_page(
        page(reply("100", author="older") + flex_reply(author="newer")), source_url=URL
    )
    assert result["status"] == "parsed"
    assert [p["author"]["name"] for p in result["posts"]] == ["主帖作者", "older", "newer"]
    answer = result["posts"][2]
    assert answer["source_times"][0]["title"] == "2026-11-02 15:05:00 +08:00"
    assert answer["body"]["text"] == "回复正文"


@pytest.mark.parametrize("missing", ["author", "time", "both"])
def test_flex_missing_metadata_keeps_body_and_known_fields(missing):
    raw = flex_reply()
    if missing in {"author", "both"}:
        raw = raw.replace('<strong><a href="/member/reader">reader</a></strong>', "")
    if missing in {"time", "both"}:
        raw = raw.replace(
            '<span class="ago" title="2026-11-02 15:05:00 +08:00">5 mins ago</span>', ""
        )
    result = extract_v2ex_page(page(raw), source_url=URL)
    answer = result["posts"][1]
    assert result["status"] == "partial"
    assert answer["body"]["text"] == "回复正文"
    assert answer["errors"]
    assert answer["source_times"] == []
    assert answer["author"] == (
        {"name": "reader", "href": "/member/reader"} if missing == "time" else None
    )


@pytest.mark.parametrize(
    "extra",
    [
        '<strong><a href="/member/other">other</a></strong>',
        '<span class="ago" title="2026-11-02 15:10:00 +08:00">now</span>',
        '<div class="flex-one-row"><div class="flex-one-row"><strong><a href="/member/other">other</a></strong></div></div>',
    ],
)
def test_ambiguous_reply_headers_preserve_fragment(extra):
    raw = flex_reply().replace('<div class="reply_content">', extra + '<div class="reply_content">')
    result = extract_v2ex_page(page(raw), source_url=URL)
    answer = result["posts"][1]
    assert result["status"] == "partial"
    assert answer["author"] is None
    assert answer["source_times"] == []
    assert answer["errors"] == ["expected one reply metadata container, found 2"]
    assert extra in answer["serialized_html"]


def test_nested_quote_cannot_supply_flex_metadata():
    fake = '<blockquote><div class="flex-one-row"><div class="flex-one-row"><strong><a href="/member/quoted">quoted</a></strong><span class="ago" title="2000">old</span></div></div></blockquote>'
    raw = flex_reply(body=fake).replace('<strong><a href="/member/reader">reader</a></strong>', "")
    result = extract_v2ex_page(page(raw), source_url=URL)
    answer = result["posts"][1]
    assert answer["author"] is None
    assert answer["errors"]
    assert "quoted" in answer["quoted_regions"][0]["text"]


@pytest.mark.parametrize(
    "replacement",
    [
        '<strong><a href="/member/reader">reader</a><a href="/member/other">other</a></strong>',
        '<strong><a href="/member/reader">reader</a></strong><span class="ago" title="2000">old</span>',
    ],
)
def test_multiple_authors_or_times_in_flex_header_are_errors(replacement):
    raw = flex_reply().replace('<strong><a href="/member/reader">reader</a></strong>', replacement)
    result = extract_v2ex_page(page(raw), source_url=URL)
    assert result["status"] == "partial"
    assert result["posts"][1]["errors"]


def test_each_post_keeps_its_own_author_time_and_quote_context():
    raw = page(reply(body='<blockquote>快跑<img alt="狗头"></blockquote>只是引用'))
    result = extract_v2ex_page(raw, source_url=URL)
    main, answer = result["posts"]
    assert main["author"] == {"name": "主帖作者", "href": "/member/owner"}
    assert answer["author"]["name"] == "reader"
    assert main["source_times"][0]["text"] == "10 mins ago"
    assert answer["source_times"][0]["title"] == "2026-11-02 15:05:00 +08:00"
    assert answer["source_times"][0]["role"] == "unspecified"
    assert answer["body"]["text"] == "快跑狗头\n只是引用"
    assert answer["quoted_regions"][0]["text"] == "快跑狗头"
    assert result["status"] == "parsed"
    assert result["historical_version_status"] == "unverified"


def test_duplicate_replies_and_partial_failures_are_retained():
    malformed = reply("999").replace('class="reply_content"', 'class="unknown-body"')
    result = extract_v2ex_page(page(malformed + reply() + reply()), source_url=URL)
    assert result["status"] == "partial"
    assert len(result["posts"]) == 4
    assert result["duplicate_reply_ids"] == ["456"]
    assert result["posts"][1]["body"] is None
    assert "unknown-body" in result["posts"][1]["serialized_html"]
    assert result["posts"][2] == result["posts"][3]


def test_quoted_metadata_cannot_replace_missing_reply_metadata():
    fake = '<blockquote><strong><a href="/member/quoted">引用者</a></strong><span class="ago" title="2020">旧时</span></blockquote>'
    raw = reply(body=fake).replace('<strong><a href="/member/reader">reader</a></strong>', "")
    result = extract_v2ex_page(page(raw), source_url=URL)
    answer = result["posts"][1]
    assert answer["body"] is not None
    assert answer["author"] is None
    assert answer["errors"]
    assert result["status"] == "partial"


@pytest.mark.parametrize("body", ["", " "])
def test_empty_reply_is_not_reported_as_complete_content(body):
    result = extract_v2ex_page(page(reply(body=body)), source_url=URL)
    assert result["status"] == "partial"
    assert result["posts"][1]["errors"]


def test_supplement_not_merged_into_earlier_main_post():
    result = extract_v2ex_page(
        page(supplement='<div class="subtle">后来补充</div>'), source_url=URL
    )
    assert result["posts"][0]["body"]["text"].strip() == "主帖正文"
    assert "后来补充" in result["unparsed_supplement_html"][0]
    assert result["status"] == "partial"


def test_missing_time_preserves_known_author_without_borrowing_topic_time():
    raw = reply().replace(
        '<span class="ago" title="2026-11-02 15:05:00 +08:00">5 mins ago</span>', ""
    )
    result = extract_v2ex_page(page(raw), source_url=URL)
    assert result["posts"][1]["author"]["name"] == "reader"
    assert result["posts"][1]["source_times"] == []
    assert result["status"] == "partial"


@pytest.mark.parametrize(
    "raw",
    ["", "<h1>登录</h1>", page().replace("topic_123_votes", "topic_999_votes"), page() + page()],
)
def test_missing_or_conflicting_topic_identity_rejected(raw):
    with pytest.raises(ValueError):
        extract_v2ex_page(raw, source_url=URL)


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/t/123",
        "https://www.v2ex.com/member/123",
        "https://user@www.v2ex.com/t/123",
    ],
)
def test_wrong_source_rejected(url):
    with pytest.raises(ValueError):
        extract_v2ex_page(page(), source_url=url)


def test_invalid_reply_id_keeps_fragment_and_diagnostic():
    result = extract_v2ex_page(page(reply("bad")), source_url=URL)
    assert result["posts"][1]["post_id"] is None
    assert result["posts"][1]["errors"] == ["invalid reply DOM id"]
