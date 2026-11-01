"""验证 HTML 舆情交接的语义线索保留；所有文本均为合成数据。

覆盖表情 alt/title、缺说明图片、重复出现、引用段落、隐藏脚本与原文哈希。
不发送网络请求或读取真实帖子，不用正确解析来证明来源观点真实或图片内容已核实。
"""

from hashlib import sha256

import pytest

from fund_research.evidence_text import extract_html_evidence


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
