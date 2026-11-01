"""用合成讨论页检查逐帖身份和日期边界，不访问网站或认证历史版本。

page/reply 构造主帖、回复、点赞者与修改标记。测试覆盖页面身份冲突、结构缺失、
重复回复、引用和表情，以及后续回复不能继承主帖时间。所有断言针对公开解析结果；
来源时间保持原文，不把可解析或无修改标记当成历史可用证明。
"""

import pytest

from fund_research.discussion_html import extract_jisilu_page

URL = "https://www.jisilu.cn/question/123?gopage-true__page-2"


def page(replies="", *, identity="123"):
    return f'''
    <div class="aw-question-detail-title"><h1>合成讨论</h1>
      <div id="question_topic_editor" data-type="question" data-id="{identity}"></div>
      <div class="aw-question-detail-txt"><p>主帖</p></div>
      <div class="aw-question-detail-meta"><div>
        <span>发表时间 2019-12-15 11:19</span>
        <span>最后修改时间 2019-12-18 05:46</span>
      </div><p><a class="aw-user-name" data-id="999">点赞者</a></p></div>
    </div>{replies}'''


def reply(identifier="456", time="2021-02-26 09:15", body="回复"):
    return f"""
    <div id="answer_list_{identifier}">
      <div class="aw-dynamic-topic-content">
        <p class="publisher"><a class="aw-user-name" data-id="7" href="/people/example">作者</a></p>
        <p><a class="aw-user-name" data-id="999">点赞者</a></p>
        <div class="markitup-box">{body}</div>
      </div><div class="aw-dynamic-topic-meta"><span>{time}</span><a>引用</a></div>
    </div>"""


def test_post_dates_and_author_stay_attached_to_own_container():
    result = extract_jisilu_page(page(reply()), source_url=URL)
    main, answer = result["posts"]
    assert main["author"] is None
    assert answer["author"]["source_id"] == "7"
    assert main["source_times"] == [
        {"role": "publication", "text": "发表时间 2019-12-15 11:19"},
        {"role": "modification", "text": "最后修改时间 2019-12-18 05:46"},
    ]
    assert answer["source_times"] == [{"role": "unspecified", "text": "2021-02-26 09:15"}]
    assert result["date_timezone"] is None
    assert result["historical_version_status"] == "unverified"
    assert result["full_discussion_status"] == "unverified"
    assert result["status"] == "parsed"


def test_modified_reply_is_not_given_a_creation_date():
    answer = extract_jisilu_page(page(reply(time="2022-04-27 15:17修改")), source_url=URL)["posts"][
        1
    ]
    assert answer["source_times"] == [{"role": "modification", "text": "2022-04-27 15:17修改"}]


def test_duplicates_and_quote_regions_keep_original_body():
    body = '<blockquote>快跑<img alt="[狗头]"></blockquote><p>只是引用</p>'
    raw = page(reply(body=body) + reply(body=body))
    result = extract_jisilu_page(raw, source_url=URL)
    assert len(result["posts"]) == 3
    assert result["duplicate_reply_ids"] == ["456"]
    assert result["posts"][1] == result["posts"][2]
    assert result["posts"][1]["body"]["text"] == "快跑[狗头]\n只是引用"
    assert result["posts"][1]["quoted_regions"][0]["text"] == "快跑[狗头]"


def test_bad_reply_kept_with_raw_fragment_and_partial_status():
    malformed = reply().replace('class="markitup-box"', 'class="changed-template"')
    result = extract_jisilu_page(page(malformed + reply("789")), source_url=URL)
    assert result["status"] == "partial"
    assert len(result["posts"]) == 3
    assert result["posts"][1]["body"] is None
    assert "changed-template" in result["posts"][1]["serialized_html"]
    assert result["posts"][1]["errors"]
    assert result["posts"][2]["body"]["text"] == "回复"


def test_absent_time_not_filled_from_main_or_adjacent_reply():
    raw = page(reply().replace("<span>2021-02-26 09:15</span>", "") + reply("789"))
    result = extract_jisilu_page(raw, source_url=URL)
    assert result["status"] == "partial"
    assert result["posts"][1]["source_times"] == []
    assert result["posts"][2]["source_times"]


@pytest.mark.parametrize("raw", ["", "<h1>登录</h1>", page(identity="999"), page() + page()])
def test_missing_ambiguous_or_conflicting_page_identity_rejected(raw):
    with pytest.raises(ValueError):
        extract_jisilu_page(raw, source_url=URL)


@pytest.mark.parametrize(
    "url",
    [
        "https://example.org/question/123",
        "https://www.jisilu.cn/people/123",
        "file:///question/123",
    ],
)
def test_unrecognized_source_url_rejected(url):
    with pytest.raises(ValueError):
        extract_jisilu_page(page(), source_url=url)


def test_invalid_reply_id_kept_as_error():
    result = extract_jisilu_page(page(reply("bad")), source_url=URL)
    assert result["status"] == "partial"
    assert result["posts"][1]["post_id"] is None
    assert "invalid reply DOM id" in result["posts"][1]["errors"]
