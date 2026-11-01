"""验证 HTML 舆情交接的语义线索保留；所有文本均为合成数据。

覆盖表情 alt/title、缺说明图片、重复出现、引用段落、隐藏脚本与原文哈希。
帖子适配用合成记录复现“正文空但 truncated=false”，核对摘要身份、未知空值与
输入隔离；字段类型错误不强转。正文与摘要同时存在时分别保留，不拼接造成重复。
不发送网络请求或读取真实帖子，不用正确解析来证明来源观点真实或图片内容已核实。
"""

from hashlib import sha256

import pytest
from pydantic import ValidationError

from fund_research.evidence_text import extract_html_evidence, extract_post_evidence


def test_image_alt_and_title_preserve_ambiguity_cues_and_original():
    raw = '<p>一定涨<img alt="[狗头]" title="另一个标题" src="https://example.org/a.png"></p>'
    result = extract_html_evidence(raw)
    assert result["text"] == "一定涨[狗头]"
    assert result["raw_html"] == raw
    assert result["html_sha256"] == sha256(raw.encode()).hexdigest()
    assert result["images"] == [
        {"alt": "[狗头]", "title": "另一个标题", "src": "https://example.org/a.png"}
    ]
    assert result["images_fetched"] is False
    assert result["semantic_annotation"] is False


def test_duplicates_links_and_quotes_retained():
    raw = '<a href="/post/1">引用</a><blockquote>快跑<br>只是转述</blockquote>'
    raw += '<img title="[笑]" src="/a"><img title="[笑]" src="/a">'
    result = extract_html_evidence(raw)
    assert result["text"] == "引用快跑\n只是转述\n[笑][笑]"
    assert len(result["images"]) == 2
    assert result["images"][0] == result["images"][1]
    assert result["links"] == [{"text": "引用", "href": "/post/1"}]


def test_hidden_scripts_not_presented_as_visible_author_text():
    raw = (
        "<script>buy()</script><style>.sell{}</style><template>隐藏</template><p>可见&amp;文本</p>"
    )
    result = extract_html_evidence(raw)
    assert result["text"] == "可见&文本"
    assert result["raw_html"] == raw


def test_blank_alt_falls_back_to_title_and_unknown_image_remains_unknown():
    result = extract_html_evidence('<img alt=" " title="[疑问]"><img src="/unknown">')
    assert result["text"] == "[疑问][图片：未提供文字说明]"
    assert result["images"][0]["alt"] == " "
    assert result["images"][1]["alt"] is None


@pytest.mark.parametrize("raw", [None, 123, b"hello"])
def test_unknown_input_not_coerced_to_empty(raw):
    with pytest.raises(ValueError, match="字符串"):
        extract_html_evidence(raw)


def test_empty_input_preserved_not_assigned_neutral():
    result = extract_html_evidence("")
    assert result["text"] == ""
    assert result["images"] == []
    assert result["semantic_annotation"] is False


def test_blank_body_with_false_truncation_retains_description_identity():
    result = extract_post_evidence(
        {"text": "", "description": "<p>先观望，摘要到此……</p>", "truncated": False}
    )
    assert result["body_status"] == "blank"
    assert result["body"]["raw_html"] == ""
    assert result["selected_text"] == "先观望，摘要到此……"
    assert result["selected_text_kind"] == "description"
    assert result["source_truncated"] is False
    assert result["full_text_status"] == "unverified"


def test_body_and_description_remain_separate_and_original_is_isolated():
    source = {
        "text": '<p>我还持有<img alt="[疑问]"></p>',
        "description": "我还持有",
        "user": {"id": 12},
        "truncated": True,
    }
    result = extract_post_evidence(source)
    assert result["selected_text"] == "我还持有[疑问]"
    assert result["selected_text_kind"] == "body"
    assert result["description"]["text"] == "我还持有"
    assert result["body"]["images"][0]["alt"] == "[疑问]"
    assert result["source_truncated"] is True
    assert result["full_text_status"] == "unverified"
    result["source_record"]["user"]["id"] = 99
    assert source["user"]["id"] == 12


@pytest.mark.parametrize("source", [{}, {"text": None, "title": "只有标题"}])
def test_missing_body_does_not_turn_title_into_body_or_create_neutral_text(source):
    result = extract_post_evidence(source)
    assert result["source_record"] == source
    assert result["body"] is None
    assert result["body_status"] == "missing"
    assert result["selected_text_kind"] is None
    assert result["selected_text"] is None
    assert result["semantic_annotation"] is False


def test_invisible_body_does_not_hide_a_readable_description():
    result = extract_post_evidence(
        {"text": "<script>hidden()</script><p> </p>", "description": "摘要"}
    )
    assert result["body_status"] == "blank"
    assert result["selected_text_kind"] == "description"
    assert "hidden()" in result["body"]["raw_html"]


@pytest.mark.parametrize("source", [{"text": 3}, {"description": False}, {"truncated": "false"}])
def test_source_field_types_are_not_silently_coerced(source):
    with pytest.raises(ValidationError):
        extract_post_evidence(source)


def test_post_input_must_be_an_object():
    with pytest.raises(ValueError, match="对象"):
        extract_post_evidence([])
