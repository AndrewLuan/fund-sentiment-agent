"""验证编号网页摘录的来源隔离和失败边界，不访问网页或账本。

复用真实入口及合成多来源返回，检查错误块、重复来源、CRLF、空行和重复正文。
行内编号保持原样，不被解析器删除或解释成新的来源。
方括号页面引用复用同一草稿、分页与摘录链路，核对原串拼接和跨来源行号隔离。
HTML中的混合财经引用标签沿用原正文摘录，URL、空标题与引用字符完整保存。
PDF行号保存所选页区间，并检验全局行号、页号顺序、混合格式及缺行；原普通网页输出保持。
跨页行保存半开页范围，验证两端顺序、局部选择、原文哈希及旧单页结构。
来源头的重写说明通过草稿、分页及局部摘录完整传递，原URL与表示身份分别保存。
缺失行、重复行号、倒序、不明续行与搜索摘要均不得静默形成证据。
"""

from copy import deepcopy
from hashlib import sha256

import pytest

from fund_research.web_capture import extract_web_excerpt, prepare_web_capture, read_web_source

SEP = "-" * 80 + "\n"


def block(body, url="https://example.org/a"):
    return f"标题 ({url})\n\ue200cite\ue202source\ue201 [wordlim: 200]\n{body}\n"


def capture(raw):
    return {
        "started_at": "2025-01-01T01:00:00+08:00",
        "completed_at": "2025-01-01T01:00:01+08:00",
        "parameters": {"open": [{"ref_id": "https://example.org/a"}]},
        "result": raw,
    }


def extract(raw, **kwargs):
    return extract_web_excerpt(
        capture(raw), **dict(source_index=0, start_line=0, end_line=1, outcome="completed") | kwargs
    )


def test_summary_representation_flows_through_capture_pagination_and_excerpt():
    primary = "https://example.org/post%2C123"
    original = "https://example.org/post,123"
    raw = block("L0: 首句😀\nL1: 后续观点", f"{primary} ; rewritten summary of {original}")
    payload = capture(raw)
    saved = deepcopy(payload)
    report = prepare_web_capture(payload, outcome="completed")
    representation = {"kind": "rewritten_summary", "original_url": original}
    assert report["search_run"]["raw_response"] == raw
    assert report["search_run"]["results"][0]["url"] == primary
    assert report["search_run"]["results"][0]["snippet"] == ""
    assert report["inspection"]["results_audit"]["matches"] is True
    page = read_web_source(payload, source_index=0, start_character=40, max_characters=30)
    assert page["source_representation"] == representation
    assert page["content"] == raw[40:70]
    result = extract_web_excerpt(
        payload, source_index=0, start_line=1, end_line=2, outcome="completed"
    )
    assert result["source_representation"] == representation
    assert result["url"] == primary and result["content"] == "后续观点"
    assert result["full_text_verified"] is False
    assert result["raw_response_sha256"] == sha256(raw.encode()).hexdigest()
    assert payload == saved


def test_bracket_page_format_flows_through_capture_pagination_and_excerpt():
    selected = block("L0: 原句😀\nL1: 【0†普通网页链接†example.org】").replace(
        "\ue200cite\ue202source\ue201", "【turn123view0】"
    )
    raw = SEP.join([block("L0: 另一条消息"), selected]).replace("\n", "\r\n")
    payload = capture(raw)
    before = deepcopy(payload)
    draft = prepare_web_capture(payload, outcome="completed")
    assert draft["search_run"]["raw_response"] == raw
    assert draft["inspection"]["source_count"] == 2
    pieces, offset = [], 0
    while offset is not None:
        page = read_web_source(payload, source_index=1, start_character=offset, max_characters=23)
        pieces.append(page["content"])
        offset = page["next_start_character"]
    assert "".join(pieces) == selected.replace("\n", "\r\n")
    excerpt = extract_web_excerpt(
        payload, source_index=1, start_line=0, end_line=2, outcome="completed"
    )
    assert excerpt["content"] == "原句😀\n【0†普通网页链接†example.org】"
    assert excerpt["source_fragment_sha256"] == sha256("".join(pieces).encode()).hexdigest()
    assert payload == before


def test_html_financial_label_uses_existing_capture_and_excerpt():
    marker = "\ue200cite\ue202市场CPI同比2.3% AI概念动态\ue201"
    raw = f" (https://example.org/a)\n\ue200cite\ue202sample\ue201 [wordlim: 200]\nL0: <p>{marker}</p>\nL1: <p>原观点</p>"
    payload = capture(raw)
    draft = prepare_web_capture(payload, outcome="completed")
    assert draft["search_run"]["raw_response"] == raw
    assert draft["search_run"]["results"][0]["title"] == ""
    result = extract_web_excerpt(
        payload, source_index=0, start_line=0, end_line=2, outcome="completed"
    )
    assert result["content"] == f"<p>{marker}</p>\n<p>原观点</p>"
    assert result["raw_response_sha256"] == sha256(raw.encode()).hexdigest()


def test_pdf_excerpt_preserves_page_spans_and_original_text():
    body = "L0@P0: 页首\nL1@P0: 原句😀\nL2@P0: \nL3@P1: 下一页\nL4@P1: 末行"
    raw = block(body).replace("\n", "\r\n")
    payload = capture(raw)
    original = deepcopy(payload)
    result = extract_web_excerpt(
        payload, source_index=0, start_line=1, end_line=4, outcome="completed"
    )
    assert result["content"] == "原句😀\n\n下一页"
    assert result["pdf_page_numbering"] == "zero_based"
    assert result["pdf_page_spans"] == [
        {"page_index": 0, "line_interval": [1, 3]},
        {"page_index": 1, "line_interval": [3, 4]},
    ]
    assert result["raw_response_sha256"] == sha256(raw.encode()).hexdigest()
    assert payload == original


def test_web_excerpt_retains_original_schema():
    result = extract(block("L0: 普通网页"), start_line=0, end_line=1)
    assert "pdf_page_spans" not in result and "pdf_page_numbering" not in result


def test_pdf_cross_page_lines_preserve_ranges_without_duplicating_text():
    body = "L0@P0: 页首\nL1@P0-1: 跨页😀\nL2@P0-1: \nL3@P1: 第二页\nL4@P1-2: 跨页尾句\nL5@P2: 末页"
    raw = block(body).replace("\n", "\r\n")
    payload = capture(raw)
    before = deepcopy(payload)
    result = extract_web_excerpt(
        payload, source_index=0, start_line=1, end_line=5, outcome="completed"
    )
    assert result["content"] == "跨页😀\n\n第二页\n跨页尾句"
    assert result["pdf_page_spans"] == [
        {"page_interval": [0, 2], "line_interval": [1, 3]},
        {"page_index": 1, "line_interval": [3, 4]},
        {"page_interval": [1, 3], "line_interval": [4, 5]},
    ]
    assert result["pdf_page_interval_convention"] == "zero_based_half_open"
    assert result["raw_response_sha256"] == sha256(raw.encode()).hexdigest()
    assert result["content_sha256"] == sha256(result["content"].encode()).hexdigest()
    assert payload == before
    # 同一原串选取单页行时继续输出原单页结构。
    selected = extract(raw, start_line=3, end_line=4)
    assert selected["pdf_page_spans"] == [{"page_index": 1, "line_interval": [3, 4]}]
    assert "pdf_page_interval_convention" not in selected


@pytest.mark.parametrize(
    "body",
    [
        "L0@P1-1: 空范围\nL1@P2: 正文",
        "L0@P2-1: 倒序范围\nL1@P2: 正文",
        "L0@P-1-2: 负页号\nL1@P2: 正文",
        "L0@P0-: 残缺\nL1@P2: 正文",
        "L0@P0-1-2: 多段\nL1@P2: 正文",
        "L0@P1-2: 正文\nL1@P0-3: 起点倒序",
        "L0@P0-2: 正文\nL1@P1: 终点倒序",
        "L0@P0-1: 正文\nL2@P1: 缺行",
        "L0@P0-1: 正文\nL0@P1: 重复行",
        "L0@P0-1: 正文\nL1: 混合格式",
    ],
)
def test_invalid_cross_page_numbering_rejected(body):
    with pytest.raises(ValueError):
        extract(block(body), start_line=0, end_line=2)


def test_invalid_cross_page_line_outside_selection_is_rejected():
    with pytest.raises(ValueError):
        extract(block("L0@P2-1: 错误范围\nL1@P2: 已选"), start_line=1, end_line=2)


def test_large_page_interval_keeps_compact_metadata():
    result = extract(block(f"L0@P0-{10**15}: 跨页范围"))
    assert result["pdf_page_spans"] == [{"page_interval": [0, 10**15 + 1], "line_interval": [0, 1]}]


@pytest.mark.parametrize(
    "body",
    [
        "L0@P0: 首行\nL2@P0: 缺行",
        "L0@P0: 首行\nL0@P1: 重复全局行号",
        "L0@P1: 首行\nL1@P0: 倒序页号",
        "L0@P0: 首行\nL1: 混合格式",
        "L0: 首行\nL1@P0: 混合格式",
        "L0@P-1: 错误页号\nL1@P0: 尾行",
        "L0@P0@P1: 错误页号\nL1@P0: 尾行",
        "L0@p0: 错误页号\nL1@P0: 尾行",
    ],
)
def test_pdf_malformed_or_incomplete_numbering_is_rejected(body):
    with pytest.raises(ValueError):
        extract(block(body), start_line=0, end_line=2)


def test_malformed_pdf_first_line_is_not_skipped_before_requested_lines():
    with pytest.raises(ValueError, match="格式"):
        extract(block("L0 @P0: 未知格式\nL1@P0: 可见"), start_line=1, end_line=2)


def test_source_mapping_preserves_duplicate_url_content_blanks_and_raw_hash():
    raw = SEP.join(
        [block("error", ""), block("L0: 别人的话"), block("L5: 😀原话\nL6: \nL7: 😀原话")]
    ).replace("\n", "\r\n")
    original = capture(raw)
    saved = deepcopy(original)
    actual = extract_web_excerpt(
        original, source_index=2, start_line=5, end_line=8, outcome="partial", error="首块失败"
    )
    assert actual["content"] == "😀原话\n\n😀原话"
    assert actual["source_index"] == 2 and actual["search_result_index"] == 1
    assert actual["raw_response_sha256"] == sha256(raw.encode()).hexdigest()
    assert actual["content_sha256"] == sha256(actual["content"].encode()).hexdigest()
    assert actual["line_interval"] == [5, 8]
    assert actual["full_text_verified"] is False
    assert original == saved


@pytest.mark.parametrize(
    "body,kwargs,message",
    [
        ("L0: a\nL2: c", {"end_line": 3}, "缺行"),
        ("L0: a", {"start_line": 1, "end_line": 2}, "缺行"),
        ("L0: a\nL0: b", {}, "重复或倒序"),
        ("L0: a\nL2: b\nL1: c", {}, "重复或倒序"),
        ("L0: a\n未编号续行", {}, "不明续行"),
        ("plain text", {}, "缺行"),
        ("L0: a", {"end_line": 10**15}, "缺行"),
    ],
)
def test_incomplete_or_ambiguous_numbering_fails(body, kwargs, message):
    with pytest.raises(ValueError, match=message):
        extract(block(body), **kwargs)


def test_gap_outside_selected_range_does_not_claim_whole_page_complete():
    actual = extract(block("L0: other\nL20: selected\nL21: next"), start_line=20, end_line=22)
    assert actual["content"] == "selected\nnext"
    assert actual["content_scope"] == "excerpt"
    assert actual["full_text_verified"] is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"source_index": -1},
        {"source_index": 1},
        {"start_line": -1},
        {"end_line": 0},
        {"source_index": True},
        {"start_line": "0"},
        {"end_line": 1.5},
    ],
)
def test_invalid_source_and_window_fail(kwargs):
    with pytest.raises(ValueError):
        extract(block("L0: a"), **kwargs)


def test_error_block_cannot_become_evidence_and_search_cannot_become_page():
    with pytest.raises(ValueError, match="错误来源"):
        extract(block("L0: error", ""), outcome="failed", error="读取失败")
    original = capture(block("L0: search snippet"))
    original["parameters"] = {"search_query": [{"q": "q"}]}
    with pytest.raises(ValueError, match="搜索摘要"):
        extract_web_excerpt(original, source_index=0, start_line=0, end_line=1, outcome="completed")


def test_inline_identifier_remains_in_selected_numbered_text():
    marker = "\ue200cite\ue202TR2025SH1000042-2\ue201"
    raw = block(f"L0: 项目{marker}\nL1: 重复{marker}")
    actual = extract(raw, end_line=2)
    assert actual["content"] == f"项目{marker}\n重复{marker}"
    assert actual["content_sha256"] == sha256(actual["content"].encode()).hexdigest()
    assert actual["raw_response_sha256"] == sha256(raw.encode()).hexdigest()
