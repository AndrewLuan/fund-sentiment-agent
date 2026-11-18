"""离线验证网页工具字符串的来源检查，不访问网络或使用真实帖子。

复现正文长横线和多行标题导致的漏项，检查重复、错误块、字符区间、CRLF与哈希。
单页及跨页PDF行标记在首来源、普通分隔和相连分隔处均按正文语法检查。
验证正文数字引用及行内字母数字编号保持原串且不增加来源数；编号区分引用行与正文。
汉字及已观察字符集内的混合财经标签独立记录，残缺标签、标题和行首位置继续拒绝。
混合标签覆盖空标题HTML、重复来源、长度上限及原字符区间；ASCII独立标签保持原规则。
行首栏目标签由调用者显式声明偏移；缺省保留歧义错误，分隔符与URL标题仍校验。
数字引用覆盖来源引用行摘要与后续正文，前者记录placement，后者保持原字段。
未知、残缺、嵌套及标题标记仍拒绝，行首数字标记保留来源边界检查。
模糊分隔符及未知格式应失败；结果比较只核对标题/URL，不冒充正文与全网完整性。
CLI 测试读取临时 JSON 并确认没有创建研究账本，覆盖格式错误的非零退出。
前置 robots 提示与首标题分开，CRLF/字符区间可还原原串；正文同文不移除，
未知提示边界拒绝，重新检查旧标题清单报告差异而不改写原记录。
正文尾横线与工具分隔符相连时，检查唯一来源头、原正文/区间/哈希与解释记录；
多处长横线仍可能造成歧义，不能通过选择最后一处隐藏候选。
空搜索只识别完整两行工具提示；原串、哈希与清单审计保持，残缺及正文同文不误判。
方括号view/search/news/reddit/youtube/academia引用覆盖新旧格式混合、重复、CRLF与Unicode偏移，保留正文普通链接。
未知方括号编号、残缺、标题或正文位置以及多个分隔符均验证为格式错误。
来源头重写声明与链接分开，覆盖重复、哈希、清单比对、未知附注及正常编码URL。
"""

import json
from hashlib import sha256
from pathlib import Path

import pytest
from typer.testing import CliRunner

from fund_research.cli import app
from fund_research.models import MAX_RAW_RESPONSE_BYTES
from fund_research.web_response import inspect_web_response

SEP = "-" * 80 + "\n"
CONFIG = Path(__file__).resolve().parents[1] / "config/project.toml"
EMPTY_SEARCH = "Empty search results\nNo results were found for the provided queries"


def block(title="标题", url="https://example.org/a", body="L0: 正文", ref="sample0"):
    return f"{title} ({url})\n\ue200cite\ue202{ref}\ue201 [wordlim: 200]\n{body}"


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_rewritten_summary_header_separates_urls_and_preserves_raw(newline):
    primary = "https://example.org/post%2C123.html"
    original = "https://example.org/post,123.html"
    summary = block(title="观点😀", url=f"{primary} ; rewritten summary of {original}")
    pieces = [summary, block(), summary]
    raw = SEP.join(pieces).replace("\n", newline)
    results = [
        {"url": url, "title": title}
        for url, title in [
            (primary, "观点😀"),
            ("https://example.org/a", "标题"),
            (primary, "观点😀"),
        ]
    ]
    report = inspect_web_response(raw, results=results)
    assert report["source_count"] == 3 and report["results_audit"]["matches"] is True
    for index, source in enumerate(report["sources"]):
        assert raw[slice(*source["raw_character_span"])] == pieces[index].replace("\n", newline)
        assert (
            source["raw_block_sha256"]
            == sha256(pieces[index].replace("\n", newline).encode()).hexdigest()
        )
        if index == 1:
            assert "source_representation" not in source
        else:
            assert source["url"] == primary
            assert source["source_representation"] == {
                "kind": "rewritten_summary",
                "original_url": original,
            }
    assert report["raw_response_sha256"] == sha256(raw.encode()).hexdigest()
    old_results = [{"url": f"{primary} ; rewritten summary of {original}", "title": "观点😀"}]
    assert inspect_web_response(summary, results=old_results)["results_audit"]["matches"] is False


@pytest.mark.parametrize(
    "url",
    [
        "https://example.org/a ; rewritten summary of ",
        "https://example.org/a ; rewritten summary of file:///tmp/a",
        "https://example.org/a ; rewritten summary of https://example.org/b ; rewritten summary of https://example.org/c",
        "https://example.org/a ; unknown description",
        "https://example.org/a ; rewritten summary of https://example.org/b extra",
        "https://example.org/a b",
        "https://example.org/a\tmore",
        "https://example.org/a\u3000more",
    ],
)
def test_header_urls_reject_ambiguous_whitespace_and_summary_metadata(url):
    with pytest.raises(ValueError):
        inspect_web_response(block(url=url))


@pytest.mark.parametrize("url", ["https://example.org/a;b", "https://example.org/a%20b"])
def test_encoded_space_and_semicolon_paths_remain_links(url):
    source = inspect_web_response(block(url=url))["sources"][0]
    assert source["url"] == url and "source_representation" not in source


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("kind", ["view", "search", "news", "reddit", "youtube", "academia"])
def test_bracket_page_headers_preserve_mixed_sources_and_offsets(newline, kind):
    bracket = block(title="标题😀", body="L0: 正文【0†普通链接†example.org】").replace(
        "\ue200cite\ue202sample0\ue201", f"【turn123{kind}45】"
    )
    pieces = [bracket, block(ref="old1"), bracket]
    raw = SEP.join(pieces).replace("\n", newline)
    supplied = [
        {"url": "https://example.org/a", "title": name} for name in ["标题😀", "标题", "标题😀"]
    ]
    result = inspect_web_response(raw, results=supplied)
    assert result["source_count"] == 3
    assert result["results_audit"]["matches"] is True
    for source, piece in zip(result["sources"], pieces, strict=True):
        original = piece.replace("\n", newline)
        assert raw[slice(*source["raw_character_span"])] == original
        assert source["raw_block_sha256"] == sha256(original.encode()).hexdigest()
    assert result["raw_response_sha256"] == sha256(raw.encode()).hexdigest()


@pytest.mark.parametrize(
    "marker",
    [
        "【turn123view0",
        "【turn123image0】",
        "【turn123search】",
        "【turn123news0",
        "【turn123news-1】",
        "【turn123view】",
        "【turnabcview0】",
        "【turn123VIEW0】",
        "【turn123reddit】",
        "【turn123youtube-1】",
        "【turn123reddit0",
        "【turnabcyoutube0】",
        "【turn123youtube0reddit1】",
        "【turn123academia】",
        "【turn123academia-1】",
    ],
)
def test_unknown_bracket_headers_fail_alone_and_after_valid_source(marker):
    invalid = block().replace("\ue200cite\ue202sample0\ue201", marker)
    for raw in (invalid, SEP.join([block(), invalid])):
        with pytest.raises(ValueError):
            inspect_web_response(raw)


@pytest.mark.parametrize(
    "raw",
    [
        block(title="题【turn123view0】"),
        block(body="L0: 正文【turn123view0】"),
        block(body="【turn123view0】\nL0: 模糊来源"),
        block() + SEP + SEP + block().replace("\ue200cite\ue202sample0\ue201", "【turn123view0】"),
    ],
)
@pytest.mark.parametrize("kind", ["view", "search", "news", "reddit", "youtube", "academia"])
def test_bracket_markers_require_unambiguous_source_position(raw, kind):
    raw = raw.replace("turn123view0", f"turn123{kind}0")
    with pytest.raises(ValueError):
        inspect_web_response(raw)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("trailing", [False, True])
def test_exact_empty_search_preserves_raw_hash_and_empty_audit(newline, trailing):
    raw = EMPTY_SEARCH.replace("\n", newline) + (newline if trailing else "")
    report = inspect_web_response(raw, results=[])
    assert report["empty_search_result"] is True
    assert report["source_count"] == 0 and report["sources"] == []
    assert report["tool_notices"] == []
    assert report["results_audit"]["matches"] is True
    assert report["results_audit"]["expected_url_header_count"] == 0
    assert report["raw_response_bytes"] == len(raw.encode())
    assert report["raw_response_sha256"] == sha256(raw.encode()).hexdigest()
    assert report["search_completeness"] == "unverified"
    mismatch = inspect_web_response(raw, results=[{"url": "https://example.com", "title": "额外"}])
    assert mismatch["results_audit"]["matches"] is False
    assert mismatch["results_audit"]["mismatch_indices"] == [0]


@pytest.mark.parametrize(
    "raw", ["", " ", "Empty search results", EMPTY_SEARCH + "more", "prefix" + EMPTY_SEARCH]
)
def test_empty_search_does_not_accept_unknown_or_incomplete_text(raw):
    with pytest.raises(ValueError, match="未识别完整工具引用格式"):
        inspect_web_response(raw)


def test_empty_search_words_inside_body_remain_a_source():
    raw = block(body=EMPTY_SEARCH)
    report = inspect_web_response(raw)
    assert report["source_count"] == 1
    assert "empty_search_result" not in report


def test_multiline_titles_and_long_horizontal_rule_preserve_all_sources():
    pieces = [
        block(body="L0: 正文\nL1: " + "-" * 103 + "\nL2: 更多文字"),
        block(title="一\n二\n" * 10 + "多行标题", ref="sample1"),
        block("Internal Error", "", "URL unavailable", "sample2"),
    ]
    raw = SEP.join(pieces)
    result = inspect_web_response(raw)
    assert result["source_count"] == 3
    assert "inline_identifier_citations" not in result
    assert result["sources"][1]["title"] == "一\n二\n" * 10 + "多行标题"
    assert result["sources"][2]["url"] is None
    assert result["sources"][2]["header_status"] == "missing_url"
    for source, piece in zip(result["sources"], pieces, strict=True):
        start, end = source["raw_character_span"]
        assert raw[start:end] == piece
        assert source["raw_block_sha256"] == sha256(piece.encode()).hexdigest()
    assert result["raw_response_sha256"] == sha256(raw.encode()).hexdigest()
    assert result["raw_response_bytes"] == len(raw.encode())
    assert result["source_readability"] == result["search_completeness"] == "unverified"


def test_repeated_urls_and_titles_are_not_deduplicated():
    raw = SEP.join([block(), block(), block("另一标题", ref="sample1")])
    assert inspect_web_response(raw)["source_count"] == 3
    supplied = [{"url": "https://example.org/a", "title": "标题"}] * 2
    output = inspect_web_response(raw, results=supplied)
    assert output["results_audit"]["matches"] is False
    assert output["results_audit"]["mismatch_indices"] == [2]
    supplied.append({"url": "https://example.org/a", "title": "另一标题"})
    assert inspect_web_response(raw, results=supplied)["results_audit"]["matches"] is True


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("body_hyphens", [1, 2, 23])
def test_joined_separator_preserves_body_hyphens_and_duplicate_sources(newline, body_hyphens):
    piece = block(body="表格末项😀 " + "-" * body_hyphens).replace("\n", newline)
    separator = SEP.replace("\n", newline)
    raw = separator.join([piece, piece, piece])
    result = inspect_web_response(raw)
    assert result["source_count"] == 3
    assert len(result["joined_separators"]) == 2
    for source in result["sources"]:
        assert raw[slice(*source["raw_character_span"])] == piece
        assert source["raw_block_sha256"] == sha256(piece.encode()).hexdigest()
    for index, joined in enumerate(result["joined_separators"]):
        assert joined["preceding_source_index"] == index
        assert joined["body_hyphen_count"] == body_hyphens
        assert raw[slice(*joined["separator_character_span"])] == separator
        assert raw[slice(*joined["raw_run_character_span"])] == "-" * body_hyphens + separator
    assert result["raw_response_sha256"] == sha256(raw.encode()).hexdigest()


def test_numbered_body_long_rule_is_not_a_joined_source_header():
    first = block(body="L0: 前文\nL1: " + "-" * 103 + "\nL2: 表格 --")
    raw = SEP.join([first, block(title="下一\n来源", ref="sample1")])
    result = inspect_web_response(raw)
    assert result["source_count"] == 2
    assert result["sources"][1]["title"] == "下一\n来源"
    assert raw[slice(*result["sources"][0]["raw_character_span"])] == first
    assert result["joined_separators"][0]["body_hyphen_count"] == 2


def test_ordinary_boundary_keeps_body_long_rule_without_joined_interpretation():
    first = block(body="正文\n" + "-" * 82 + "\n更多正文")
    result = inspect_web_response(SEP.join([first, block(ref="sample1")]))
    assert result["source_count"] == 2
    assert result["joined_separators"] == []
    assert result["sources"][0]["raw_block_sha256"] == sha256(first.encode()).hexdigest()


def test_multiple_joined_header_candidates_are_rejected():
    first = block(body="正文\n" + "-" * 82 + "\n可能是多行标题也可能是正文 --")
    with pytest.raises(ValueError, match="多个候选"):
        inspect_web_response(SEP.join([first, block(ref="sample1")]))


def test_joined_rule_followed_by_numbered_header_is_rejected():
    raw = SEP.join([block(body="正文 --"), block(title="L2: 不明确标题", ref="sample1")])
    with pytest.raises(ValueError):
        inspect_web_response(raw)


def test_inventory_order_and_titles_are_checked_but_snippets_are_not():
    raw = SEP.join([block("第一"), block("第二", ref="sample1")])
    supplied = [
        {"url": "https://example.org/a", "title": "第二"},
        {"url": "https://example.org/a", "title": "第一"},
    ]
    assert inspect_web_response(raw, results=supplied)["results_audit"]["mismatch_indices"] == [
        0,
        1,
    ]
    supplied.reverse()
    supplied[0]["snippet"] = "此函数没有核验这个字段"
    audit = inspect_web_response(raw, results=supplied)["results_audit"]
    assert audit["matches"] is True
    assert audit["snippets_checked"] is False


def test_error_without_url_is_kept_outside_expected_url_results():
    raw = SEP.join([block(), block("Internal Error", "", "unavailable", "sample1")])
    result = inspect_web_response(raw, results=[{"title": "标题", "url": "https://example.org/a"}])
    assert result["source_count"] == 2
    assert result["results_audit"]["expected_url_header_count"] == 1
    assert result["results_audit"]["matches"] is True


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_leading_robots_notice_preserves_offsets_and_audits_old_title(newline):
    message = (
        "Blocked by robots.txt\n"
        "The following domains cannot be accessed (non-retryable error): a.example, b.example"
    ).replace("\n", newline)
    separator = SEP.replace("\n", newline)
    source = block(title="多行\n标题😀").replace("\n", newline)
    raw = message + separator + separator.join([source, source])
    old_results = [
        {
            "url": "https://example.org/a",
            "title": message + separator + "多行" + newline + "标题😀",
        },
        {"url": "https://example.org/a", "title": "多行" + newline + "标题😀"},
    ]
    result = inspect_web_response(raw, results=old_results)
    assert result["source_count"] == 2
    assert [s["title"] for s in result["sources"]] == ["多行" + newline + "标题😀"] * 2
    assert result["results_audit"]["mismatch_indices"] == [0]
    assert result["raw_response_sha256"] == sha256(raw.encode()).hexdigest()
    notice = result["tool_notices"][0]
    assert notice["declared_domains"] == ["a.example", "b.example"]
    assert raw[slice(*notice["raw_character_span"])] == message
    assert raw[slice(*notice["separator_character_span"])] == separator
    assert notice["raw_notice_sha256"] == sha256(message.encode()).hexdigest()
    for item in result["sources"]:
        assert raw[slice(*item["raw_character_span"])] == source
        assert item["raw_block_sha256"] == sha256(source.encode()).hexdigest()


def test_robots_words_in_body_are_not_reclassified_as_tool_notice():
    body = "L0: Blocked by robots.txt\nL1: The following domains cannot be accessed"
    raw = block(body=body)
    result = inspect_web_response(raw)
    assert result["tool_notices"] == []
    assert raw[slice(*result["sources"][0]["raw_character_span"])] == raw


def test_robots_phrase_in_multiline_article_title_is_not_a_tool_notice():
    title = "Blocked by robots.txt\n是文章标题"
    result = inspect_web_response(block(title=title))
    assert result["tool_notices"] == []
    assert result["sources"][0]["title"] == title


@pytest.mark.parametrize("separator", ["\n", "-" * 79 + "\n", "-" * 81 + "\n"])
def test_unknown_robots_notice_boundary_is_not_absorbed_into_title(separator):
    raw = (
        "Blocked by robots.txt\n"
        "The following domains cannot be accessed (non-retryable error): example.org"
        + separator
        + block()
    )
    with pytest.raises(ValueError, match="robots 访问提示边界"):
        inspect_web_response(raw)


def test_exact_horizontal_rule_in_body_is_ambiguous_not_silently_split():
    raw = SEP.join([block(body="L0: 正文\nL1: " + SEP + "L2: 后文"), block(ref="sample1")])
    with pytest.raises(ValueError, match="多个候选"):
        inspect_web_response(raw)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_inline_numeric_citations_preserve_sources_and_original_offsets(newline):
    markers = ["\ue200cite\ue2025\ue201", "\ue200cite\ue2022\ue201"]
    pieces = [
        block(body=f"正文😀至少{markers[0]}日\n重复{markers[1]}日及{markers[1]}日"),
        block(title="下一来源", ref="sample1", body=f"另文{markers[0]}日"),
    ]
    raw = SEP.join(pieces).replace("\n", newline)
    result = inspect_web_response(raw)
    assert result["source_count"] == 2
    assert [c["source_index"] for c in result["body_numeric_citations"]] == [0, 0, 0, 1]
    assert [c["numeric_text"] for c in result["body_numeric_citations"]] == ["5", "2", "2", "5"]
    for citation, expected in zip(
        result["body_numeric_citations"],
        [markers[0], markers[1], markers[1], markers[0]],
        strict=True,
    ):
        assert raw[slice(*citation["raw_character_span"])] == expected
    for source, expected in zip(result["sources"], pieces, strict=True):
        expected = expected.replace("\n", newline)
        assert raw[slice(*source["raw_character_span"])] == expected
        assert source["raw_block_sha256"] == sha256(expected.encode()).hexdigest()
    assert result["raw_response_sha256"] == sha256(raw.encode()).hexdigest()


@pytest.mark.parametrize(
    "raw",
    [
        block(title="标题\ue200cite\ue2025\ue201"),
        block(body="数字引用\ue200cite\ue2025"),
        block(body="未知格式\ue200cite\ue2025x\ue201"),
        block(body="非ASCII数字\ue200cite\ue202５\ue201"),
        block(body="嵌套\ue200cite\ue202\ue200cite\ue2022\ue201"),
        block(body="正文\n\ue200cite\ue2025\ue201"),
    ],
)
def test_extra_citations_outside_known_body_format_still_rejected(raw):
    with pytest.raises(ValueError):
        inspect_web_response(raw)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("bracket", [False, True])
def test_numeric_citations_on_source_line_preserve_location_and_body_contract(newline, bracket):
    token = "\ue200cite\ue2022002\ue201"
    first = block(title="来源😀", body=f"正文{token}号").replace(
        "[wordlim: 200]", f"[wordlim: 200] Published: today; 文号{token}与{token}"
    )
    if bracket:
        first = first.replace("\ue200cite\ue202sample0\ue201", "【turn123search0】")
    raw = SEP.join([first, block(ref="sample1"), first]).replace("\n", newline)
    result = inspect_web_response(raw)
    assert result["source_count"] == 3
    entries = result["body_numeric_citations"]
    assert [row["source_index"] for row in entries] == [0, 0, 0, 2, 2, 2]
    for index, row in enumerate(entries):
        assert raw[slice(*row["raw_character_span"])] == token
        assert row["numeric_text"] == "2002"
        if index % 3 < 2:
            assert row["placement"] == "source_citation_line"
        else:
            assert set(row) == {"source_index", "numeric_text", "raw_character_span"}
    assert result["raw_response_sha256"] == sha256(raw.encode()).hexdigest()


@pytest.mark.parametrize(
    "token",
    [
        "\ue200cite\ue2022002",
        "\ue200cite\ue2022002x\ue201",
        "\ue200cite\ue202２００２\ue201",
        "\ue200cite\ue202\ue200cite\ue2022002\ue201",
    ],
)
def test_invalid_numeric_citations_on_source_line_still_fail(token):
    raw = block().replace("[wordlim: 200]", f"[wordlim: 200] 文号{token}")
    with pytest.raises(ValueError):
        inspect_web_response(raw)


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "unrecognized output",
        None,
        {},
        "\ud800",
        block() + "\n" + block(ref="sample1"),
        block() + "\nL1: \ue200cite\ue202embedded\ue201",
        "L0: bad title\n" + block(),
        block(url="https://"),
        "a" * (MAX_RAW_RESPONSE_BYTES + 1),
    ],
)
def test_unknown_malformed_or_oversized_input_rejected(raw):
    with pytest.raises(ValueError):
        inspect_web_response(raw)


def test_crlf_and_unicode_offsets_refer_to_original_string():
    raw = SEP.join([block(title="甲😀"), block(title="乙", ref="sample1")]).replace("\n", "\r\n")
    result = inspect_web_response(raw)
    assert result["raw_response_sha256"] == sha256(raw.encode()).hexdigest()
    assert "\r\n" in raw[slice(*result["sources"][0]["raw_character_span"])]
    assert result["sources"][1]["title"] == "乙"


def test_extra_provided_result_is_reported():
    audit = inspect_web_response(
        block(),
        results=[
            {"url": "https://example.org/a", "title": "标题"},
            {"url": "https://example.org/extra"},
        ],
    )["results_audit"]
    assert audit["mismatch_indices"] == [1]


@pytest.mark.parametrize("results", [{}, [None], [{"url": "not-a-url"}]])
def test_invalid_result_schema_rejected(results):
    with pytest.raises(ValueError):
        inspect_web_response(block(), results=results)


def test_cli_inspects_without_writing_ledger(tmp_path):
    payload = tmp_path / "capture.json"
    raw = block().replace("\n", "\r\n")
    payload.write_text(json.dumps({"raw_response": raw}))
    data = tmp_path / "ledger"
    result = CliRunner().invoke(
        app,
        [
            "--config",
            str(CONFIG),
            "--data-dir",
            str(data),
            "inspect-web-response",
            str(payload),
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["raw_response_sha256"] == sha256(raw.encode()).hexdigest()
    assert not data.exists()


@pytest.mark.parametrize("payload", [{}, [], {"raw_response": "unknown"}])
def test_cli_missing_or_unrecognized_response_fails(tmp_path, payload):
    path = tmp_path / "capture.json"
    path.write_text(json.dumps(payload))
    result = CliRunner().invoke(app, ["--config", str(CONFIG), "inspect-web-response", str(path)])
    assert result.exit_code != 0
    assert "Invalid value" in result.output


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_inline_identifier_in_source_line_and_body_preserves_offsets_and_repeats(newline):
    identifier = "\ue200cite\ue202TR2025SH1000042-2\ue201"
    other = "\ue200cite\ue202Ab1-CD2-3\ue201"
    numeric = "\ue200cite\ue2027\ue201"
    piece = block(title="多行\n来源😀", body=f"L0: 正文{identifier}与{other}及{numeric}")
    piece = piece.replace(
        "[wordlim: 200]", f"[wordlim: 200] Published: yesterday; 项目{identifier}"
    )
    raw = SEP.join([piece, piece]).replace("\n", newline)
    result = inspect_web_response(raw)
    assert result["source_count"] == 2
    entries = result["inline_identifier_citations"]
    assert [c["source_index"] for c in entries] == [0, 0, 0, 1, 1, 1]
    assert [c["placement"] for c in entries] == ["source_citation_line", "body", "body"] * 2
    assert [c["identifier_text"] for c in entries] == [
        "TR2025SH1000042-2",
        "TR2025SH1000042-2",
        "Ab1-CD2-3",
    ] * 2
    for entry, expected in zip(entries, [identifier, identifier, other] * 2, strict=True):
        assert raw[slice(*entry["raw_character_span"])] == expected
    assert [c["numeric_text"] for c in result["body_numeric_citations"]] == ["7", "7"]
    for source in result["sources"]:
        assert raw[slice(*source["raw_character_span"])] == piece.replace("\n", newline)
    assert result["raw_response_sha256"] == sha256(raw.encode()).hexdigest()


@pytest.mark.parametrize(
    "raw",
    [
        block(title="标题\ue200cite\ue202TR2025-2\ue201"),
        block(ref="sample\ue200cite\ue202TR2025-2\ue201"),
        block(body="正文\n\ue200cite\ue202TR2025-2\ue201"),
        block(body="正文\n  \ue200cite\ue202TR2025-2\ue201"),
        block(body="正文\n\t\ue200cite\ue202TR2025-2\ue201"),
        block(body="正文\ue200cite\ue202TR2025-2"),
        *[
            block(body=f"正文\ue200cite\ue202{identifier}\ue201")
            for identifier in ["TR2025", "5x-2", "TR--2", "TR-", "TR_2", "TR 2-3", "ＴＲ2025-2"]
        ],
    ],
)
def test_inline_identifier_does_not_relax_unknown_or_source_boundary_formats(raw):
    with pytest.raises(ValueError):
        inspect_web_response(raw)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_inline_chinese_label_keeps_duplicate_sources_and_offsets(newline):
    marker = "\ue200cite\ue202消息面\ue201"
    piece = block(body=f"L0: 正文😀{marker}").replace(
        "[wordlim: 200]", f"[wordlim: 200] 表格 | ---{marker}"
    )
    raw = SEP.join([piece, piece]).replace("\n", newline)
    report = inspect_web_response(raw)
    assert report["source_count"] == 2
    assert "inline_identifier_citations" not in report
    assert [row["source_index"] for row in report["inline_text_citations"]] == [0, 0, 1, 1]
    assert [row["placement"] for row in report["inline_text_citations"]] == [
        "source_citation_line",
        "body",
    ] * 2
    for row in report["inline_text_citations"]:
        assert row["label_text"] == "消息面"
        assert raw[slice(*row["raw_character_span"])] == marker
    for row in report["sources"]:
        assert raw[slice(*row["raw_character_span"])] == piece.replace("\n", newline)
    assert report["raw_response_sha256"] == sha256(raw.encode()).hexdigest()


@pytest.mark.parametrize(
    "raw",
    [
        block(title="标题\ue200cite\ue202消息面\ue201"),
        block(ref="sample\ue200cite\ue202消息面\ue201"),
        block(body="正文\n\ue200cite\ue202消息面\ue201"),
        block(body="正文\n  \ue200cite\ue202消息面\ue201"),
        block(body="正文\ue200cite\ue202消息面"),
        *[
            block(body=f"正文\ue200cite\ue202{label}\ue201")
            for label in ["消息-面", "消息。", "消息面" * 65, "消息\t面", "消息/面"]
        ],
    ],
)
def test_chinese_label_does_not_relax_other_boundaries(raw):
    with pytest.raises(ValueError):
        inspect_web_response(raw)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_mixed_chinese_financial_labels_keep_empty_title_html_and_source_boundaries(newline):
    labels = [
        "指数上涨1.5% A股投资观点与市场回顾 " + "内容" * 12,
        "4月CPI同比增长2.3% 核心CPI增长2.8%",
        "消息1",
        "消息 面",
        "标题" * 64,
    ]
    tokens = [f"\ue200cite\ue202{label}\ue201" for label in labels]
    body = "\n".join(f"L{i}: <p>{token} 原文😀</p>" for i, token in enumerate(tokens))
    piece = block(title="", body=body)
    raw = SEP.join([piece, piece]).replace("\n", newline)
    report = inspect_web_response(raw)
    assert report["source_count"] == 2
    assert [source["title"] for source in report["sources"]] == ["", ""]
    assert [entry["label_text"] for entry in report["inline_text_citations"]] == labels * 2
    for entry, token in zip(report["inline_text_citations"], tokens * 2, strict=True):
        assert raw[slice(*entry["raw_character_span"])] == token
        assert entry["placement"] == "body"
    for source in report["sources"]:
        assert raw[slice(*source["raw_character_span"])] == piece.replace("\n", newline)
    assert report["raw_response_sha256"] == sha256(raw.encode()).hexdigest()


@pytest.mark.parametrize(
    "body",
    [
        "\ue200cite\ue202市场CPI2.3%\ue201",
        "  \ue200cite\ue202市场CPI2.3%\ue201",
        "L0: \ue200cite\ue202CPI2.3%\ue201",
        "L0: \ue200cite\ue202市场\nCPI2.3%\ue201",
        "L0: \ue200cite\ue202市场CPI2.3%",
        "L0: \ue200cite\ue202市场\ue200cite\ue202引用\ue201\ue201",
        "L0: \ue200cite\ue202" + "中" * 129 + "\ue201",
    ],
)
def test_mixed_label_unknown_or_misplaced_markers_still_fail(body):
    with pytest.raises(ValueError):
        inspect_web_response(block(body=body))


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_line_start_section_labels_preserve_source_count_and_text(newline):
    first = "\ue200cite\ue202食品饮料\ue201"
    second = "\ue200cite\ue202银行CPI2.3%\ue201"
    piece = block(body=f"摘要😀\n\n{first} 栏目原话\n\n{second} 另一栏目")
    raw = SEP.join([piece, block(ref="next"), piece]).replace("\n", newline)
    with pytest.raises(ValueError):
        inspect_web_response(raw)
    offsets = sorted(
        position for token in (first, second) for position in (raw.index(token), raw.rindex(token))
    )
    report = inspect_web_response(raw, body_text_citation_offsets=offsets)
    assert report["source_interpretation"]["body_text_citation_offsets"] == offsets
    assert report["source_count"] == 3
    entries = report["inline_text_citations"]
    assert [entry["source_index"] for entry in entries] == [0, 0, 2, 2]
    assert [entry["line_start"] for entry in entries] == [True] * 4
    assert [entry["placement"] for entry in entries] == ["body"] * 4
    for entry, token in zip(entries, [first, second] * 2, strict=True):
        assert raw[slice(*entry["raw_character_span"])] == token
    for source, text in zip(report["sources"], [piece, block(ref="next"), piece], strict=True):
        assert raw[slice(*source["raw_character_span"])] == text.replace("\n", newline)
        assert (
            source["raw_block_sha256"] == sha256(text.replace("\n", newline).encode()).hexdigest()
        )


@pytest.mark.parametrize(
    "body",
    [
        "摘要\n" + SEP + "\ue200cite\ue202食品饮料\ue201 正文",
        "摘要\n尾行" + "-" * 81 + "\n\ue200cite\ue202食品饮料\ue201 正文",
        "摘要\n另一来源 (https://example.org/new)\n\ue200cite\ue202食品饮料\ue201 正文",
        "摘要\n\ue200cite\ue202食品饮料\ue201 [wordlim: 200] 正文",
        "摘要\n\ue200cite\ue202未知-label\ue201 正文",
        "摘要\n\ue200cite\ue202食品饮料\ue201 \ue200cite\ue202未知\ue201",
    ],
)
def test_section_label_does_not_hide_ambiguous_or_unknown_sources(body):
    with pytest.raises(ValueError):
        inspect_web_response(block(body=body))
    raw = block(body=body)
    offset = raw.index("\ue200cite\ue202", raw.index("摘要"))
    with pytest.raises(ValueError):
        inspect_web_response(raw, body_text_citation_offsets=[offset])


@pytest.mark.parametrize("suffix", ["\n", " \n", "\n\n", " \n \n"])
def test_declared_label_still_rejects_loose_url_header(suffix):
    raw = (
        block(body="正文")
        + "\nSecond (https://example.org/second)"
        + suffix
        + "\ue200cite\ue202中文来源\ue201 extra"
    )
    with pytest.raises(ValueError):
        inspect_web_response(raw)
    with pytest.raises(ValueError):
        inspect_web_response(
            raw, body_text_citation_offsets=[raw.index("\ue200cite\ue202中文来源")]
        )


def test_unknown_source_shape_needs_explicit_recorded_interpretation():
    raw = block(body="正文\nSecond missing URL\n\ue200cite\ue202中文来源\ue201 extra")
    with pytest.raises(ValueError):
        inspect_web_response(raw)
    report = inspect_web_response(
        raw, body_text_citation_offsets=[raw.index("\ue200cite\ue202中文来源")]
    )
    assert report["source_interpretation"]["status"] == "caller_declared_body_text_citations"


@pytest.mark.parametrize("offsets", [[True], [-1], [0, 0], [10**10], ["1"], "0", [0]])
def test_invalid_declared_offsets_fail(offsets):
    with pytest.raises(ValueError):
        inspect_web_response(block(), body_text_citation_offsets=offsets)


def test_chinese_source_identifier_with_real_header_retains_source_identity():
    raw = SEP.join([block(), block(title="第二来源", ref="食品饮料")])
    report = inspect_web_response(raw)
    assert report["source_count"] == 2
    assert "inline_text_citations" not in report


@pytest.mark.parametrize("marker", ["L0@P0", "L0@P0-1", "L0@P2-1"])
@pytest.mark.parametrize("prefix", ["", "regular", "joined"])
def test_pdf_numbered_body_cannot_become_source_title(marker, prefix):
    first = {"": "", "regular": block() + SEP, "joined": block().rstrip() + "-" * 81 + "\n"}[prefix]
    raw = first + block(title=f"{marker}: 伪装标题", ref="next")
    with pytest.raises(ValueError, match="来源边界" if prefix == "joined" else "标题/URL"):
        inspect_web_response(raw)


def test_tool_redirect_only_from_unique_source_metadata_line():
    import hashlib

    metadata = (
        'Source: open({"ref_id":"https://example.org/a","lineno":null}); '
        "Redirected to URL: https://example.org/b; Total lines: 1"
    )
    raw = (
        "标题 (https://example.org/a)\n\ue200cite\ue202turn1view0\ue201 "
        + metadata
        + "\nL0: 正文\n"
    )
    report = inspect_web_response(raw)
    redirect = report["sources"][0]["tool_reported_redirect"]
    assert (redirect["from_url"], redirect["to_url"], redirect["declaration"]) == (
        "https://example.org/a",
        "https://example.org/b",
        "tool_reported",
    )
    start, end = redirect["raw_character_span"]
    assert raw[start:end] == redirect["raw_text"]
    assert hashlib.sha256(raw[start:end].encode()).hexdigest() == redirect["sha256"]
    plain = raw.replace(metadata, "normal metadata").replace("L0: 正文", "L0: " + metadata)
    assert "tool_reported_redirect" not in inspect_web_response(plain)["sources"][0]
    for bad in (
        metadata.replace("Source: open(", "Other: open("),
        metadata + "; " + metadata,
        metadata.replace("https://example.org/b", "not-a-url"),
    ):
        with pytest.raises(ValueError):
            inspect_web_response(raw.replace(metadata, bad))


def test_redirect_is_attached_to_its_own_source():
    first = (
        "一 (https://example.org/a)\n\ue200cite\ue202turn1view0\ue201 "
        'Source: open({"ref_id":"https://example.org/a"}); '
        "Redirected to URL: https://example.org/b; Total lines: 1\nL0: 一\n"
    )
    second = "二 (https://example.org/c)\n\ue200cite\ue202turn2view0\ue201\nL0: 二\n"
    sources = inspect_web_response(first + "-" * 80 + "\n" + second)["sources"]
    assert sources[0]["tool_reported_redirect"]["to_url"] == "https://example.org/b"
    assert "tool_reported_redirect" not in sources[1]


@pytest.mark.parametrize(
    "parameters",
    [
        '{"ref_id":"https://example.org/a","ref_id":"https://example.org/b"}',
        '[{"ref_id":"https://example.org/a"}]',
        "null",
    ],
)
def test_redirect_rejects_ambiguous_or_non_object_source(parameters):
    raw = (
        "标题 (https://example.org/a)\n\ue200cite\ue202turn1view0\ue201 "
        f"Source: open({parameters}); Redirected to URL: https://example.org/b; Total lines: 1\nL0: 正文"
    )
    with pytest.raises(ValueError):
        inspect_web_response(raw)
