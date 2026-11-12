"""离线验证工具封装到检索草稿的交接，不调用搜索、模型或真实研究账本。

合成返回覆盖错误块与重复来源交错、正文数字引用、行内编号、CRLF及搜索/页面差别；
跨平台来源标记及recency参数通过草稿、分页和CLI逐字保留。
来源引用行摘要中的数字标记通过草稿、模型校验及分页原样传递，并保留位置诊断。
纯汉字行内标签也保留在原摘要中，不拆成新来源或改写原返回。
坏时间、错误状态和混合工具参数应拒绝。CLI 验证只读整理不创建账本，
其 request-only 输出可由既有 search-run 在临时目录登记，并保持原始返回哈希。
带前置 robots 提示的返回必须声明部分失败；来源标题纠正但原串、重复和映射保持。
正文末尾横线与工具分隔符相连时，复用检查器的显式解释，搜索片段保留正文横线。
完整空搜索提示可按显式状态整理并交给原账本；页面参数不能消费该提示。
来源分页测试验证Unicode/CRLF逐字符拼回、错误块与重复来源、边界及CLI只读行为；
分页不会将未读内容、空搜索或边界歧义认证为已读网页全文。
显式栏目偏移在转换与分页中传递并留存，CLI完整报告保存该解释，原四字段保持。
system2搜索参数原样进入草稿；新旧参数混合继续拒绝，方括号搜索和新闻引用共用分页。
调用者显式provider通过Python及CLI进入草稿；空白/非字符串拒绝，默认名称保持兼容。
"""

import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest
from typer.testing import CliRunner

from fund_research.cli import app
from fund_research.models import MAX_RAW_RESPONSE_BYTES, SearchRunInput
from fund_research.web_capture import prepare_web_capture, read_web_source

CONFIG = Path(__file__).resolve().parents[1] / "config/project.toml"
SEP = "-" * 80 + "\n"


def block(title="标题", url="https://example.org/a", body="L0: 正文😀"):
    return f"{title} ({url})\n\ue200cite\ue202sample\ue201 [wordlim: 200]\n{body}"


def capture(raw=None, parameters=None):
    return {
        "started_at": "2025-01-01T01:00:00+08:00",
        "completed_at": "2025-01-01T01:00:01+08:00",
        "parameters": parameters or {"search_query": [{"q": "基金"}], "response_length": "long"},
        "result": block() if raw is None else raw,
    }


@pytest.mark.parametrize(
    "kinds",
    [("search", "news", "search"), ("search", "reddit", "youtube", "reddit", "news", "academia")],
)
def test_system2_capture_preserves_parameters_and_bracket_sources(tmp_path, kinds):
    pieces = [
        block().replace("\ue200cite\ue202sample\ue201", f"【turn88{kind}7】") for kind in kinds
    ]
    payload = capture(
        SEP.join(pieces),
        {"system2_search_query": [{"q": "科创板😀", "recency": 7}], "response_length": "long"},
    )
    before = deepcopy(payload)
    provider = "Codex Apps search_service.web_run"
    report = prepare_web_capture(payload, outcome="completed", provider=provider)
    assert report["response_kind"] == "search"
    assert report["inspection"]["source_count"] == len(kinds)
    assert report["search_run"]["parameters"] == payload["parameters"]
    assert report["search_run"]["provider"] == provider
    assert report["search_run"]["raw_response"] == payload["result"]
    assert report["inspection"]["results_audit"]["matches"] is True
    for index, expected in enumerate(pieces):
        page = read_web_source(payload, source_index=index, max_characters=4000)
        assert page["content"] == expected
    assert payload == before
    path = tmp_path / "capture.json"
    path.write_text(json.dumps(payload))
    response = CliRunner().invoke(
        app,
        [
            "--config",
            str(CONFIG),
            "--data-dir",
            str(tmp_path / "ledger"),
            "prepare-web-capture",
            str(path),
            "--outcome",
            "completed",
            "--provider",
            provider,
        ],
    )
    assert response.exit_code == 0, response.output
    assert json.loads(response.stdout) == report
    assert not (tmp_path / "ledger").exists()


@pytest.mark.parametrize("provider", [None, 5, True, "", "  "])
def test_provider_requires_explicit_nonempty_tool_name(provider):
    with pytest.raises(ValueError, match="provider"):
        prepare_web_capture(capture(), outcome="completed", provider=provider)


def test_default_provider_keeps_existing_identity():
    assert (
        prepare_web_capture(capture(), outcome="completed")["search_run"]["provider"]
        == "Codex web.run"
    )


def test_declared_sections_flow_through_capture_reader_and_cli(tmp_path):
    marker = "\ue200cite\ue202食品饮料\ue201"
    raw = block(body=f"摘要😀\n{marker} 栏目正文")
    offsets = [raw.index(marker)]
    payload = capture(raw)
    original = deepcopy(payload)
    report = prepare_web_capture(payload, outcome="completed", body_text_citation_offsets=offsets)
    assert report["search_run"]["raw_response"] == raw
    interpretation = report["inspection"]["source_interpretation"]
    parts, start = [], 0
    while start is not None:
        page = read_web_source(
            payload,
            source_index=0,
            start_character=start,
            max_characters=17,
            body_text_citation_offsets=offsets,
        )
        assert page["source_interpretation"] == interpretation
        parts.append(page["content"])
        start = page["next_start_character"]
    assert "".join(parts) == raw and payload == original
    path = tmp_path / "capture.json"
    path.write_text(json.dumps(payload))
    args = [
        "--config",
        str(CONFIG),
        "--data-dir",
        str(tmp_path / "ledger"),
        "prepare-web-capture",
        str(path),
        "--outcome",
        "completed",
        "--body-text-offset",
        str(offsets[0]),
    ]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["inspection"]["source_interpretation"] == interpretation
    assert CliRunner().invoke(app, args + ["--request-only"]).exit_code != 0
    assert not (tmp_path / "ledger").exists()


def test_source_reader_pages_preserve_exact_unicode_errors_and_duplicates():
    good = block("多行\n标题", body="搜索片段😀é\n" * 150)
    bad = block("Internal Error", "", "Timed out")
    raw = SEP.join([bad, good, good]).replace("\n", "\r\n")
    original = capture(raw)
    saved = deepcopy(original)
    for index, expected in enumerate([bad, good, good]):
        parts, start = [], 0
        while start is not None:
            page = read_web_source(
                original, source_index=index, start_character=start, max_characters=37
            )
            parts.append(page["content"])
            assert len(page["content"]) <= 37
            assert raw[slice(*page["raw_character_span"])] == page["content"]
            assert page["content_sha256"] == sha256(page["content"].encode()).hexdigest()
            assert page["source_count"] == 3 and page["source_index"] == index
            assert page["source_character_span"][0] == start
            start = page["next_start_character"]
        assert "".join(parts) == expected.replace("\n", "\r\n")
        assert page["source_fragment_sha256"] == sha256("".join(parts).encode()).hexdigest()
        assert page["full_webpage_verified"] is False
        assert page["human_review_verified"] is False
        assert page["entire_returned_source_in_this_page"] is False
    assert original == saved


@pytest.mark.parametrize(
    "options",
    [
        {"source_index": True},
        {"source_index": 1},
        {"source_index": -1},
        {"source_index": 0, "start_character": 10**8},
        {"source_index": 0, "max_characters": 4001},
        {"source_index": 0, "max_characters": 0},
    ],
)
def test_source_reader_rejects_bad_boundaries(options):
    with pytest.raises(ValueError):
        read_web_source(capture(), **options)


def test_source_reader_empty_unknown_format_and_reversed_times():
    for value in [
        capture("Empty search results\nNo results were found for the provided queries"),
        capture("unknown"),
        {**capture(), "completed_at": "2024-01-01T00:00:00Z"},
    ]:
        with pytest.raises(ValueError):
            read_web_source(value, source_index=0)
    page = read_web_source(capture(), source_index=0)
    assert page["content"] == capture()["result"]
    assert page["next_start_character"] is None
    assert page["entire_returned_source_in_this_page"] is True


def test_source_reader_cli_is_read_only_and_continues_at_explicit_offset(tmp_path):
    path, ledger_path = tmp_path / "capture.json", tmp_path / "ledger"
    payload = json.dumps(capture(), ensure_ascii=False)
    path.write_text(payload)
    response = CliRunner().invoke(
        app,
        [
            "--config",
            str(CONFIG),
            "--data-dir",
            str(ledger_path),
            "read-web-source",
            str(path),
            "--source-index",
            "0",
            "--start-character",
            "7",
            "--max-characters",
            "20",
        ],
    )
    assert response.exit_code == 0, response.output
    result = json.loads(response.stdout)
    assert result["content"] == capture()["result"][7:27]
    assert result["next_start_character"] == 27
    assert not ledger_path.exists()
    assert path.read_text() == payload


@pytest.mark.parametrize("key", ["search_query", "system2_search_query"])
def test_completed_empty_search_has_no_sources_and_preserves_capture(key):
    raw = "Empty search results\nNo results were found for the provided queries"
    original = capture(raw, {key: [{"q": "test"}]})
    report = prepare_web_capture(original, outcome="completed")
    assert report["source_map"] == []
    assert report["inspection"]["empty_search_result"] is True
    request = SearchRunInput.model_validate(report["search_run"])
    assert request.results == []
    assert request.outcome == "completed" and request.error is None
    assert request.raw_response == raw and request.parameters == original["parameters"]
    assert request.started_at.isoformat() == original["started_at"]
    with pytest.raises(ValueError, match="只适用于 search_query"):
        prepare_web_capture(
            capture(raw, {"open": [{"ref_id": "https://example.com"}]}), outcome="completed"
        )


def test_interleaved_errors_duplicates_and_unicode_preserve_result_mapping():
    good = block(title="多行\n标题", body="正文\ue200cite\ue2022\ue201日😀")
    bad = block("Internal Error", "", "Timed out")
    raw = SEP.join([bad, good, bad, good]).replace("\n", "\r\n")
    original = capture(raw)
    saved = deepcopy(original)
    report = prepare_web_capture(original, outcome="partial", error="两处读取失败")
    request = SearchRunInput.model_validate(report["search_run"])
    assert original == saved
    assert request.raw_response == raw
    assert request.parameters == original["parameters"]
    assert [s["search_result_index"] for s in report["source_map"]] == [None, 0, None, 1]
    assert [s["source_index"] for s in report["source_map"]] == [0, 1, 2, 3]
    assert len(request.results) == 2 and request.results[0] == request.results[1]
    assert request.results[0].title == "多行\r\n标题"
    expected = good[good.index("\ue200") :].replace("\n", "\r\n")
    assert request.results[0].snippet == expected
    assert report["inspection"]["raw_response_sha256"] == sha256(raw.encode()).hexdigest()
    assert len(report["inspection"]["body_numeric_citations"]) == 2
    assert report["inspection"]["results_audit"]["matches"]


def test_source_line_numeric_reference_survives_capture_and_pagination():
    token = "\ue200cite\ue2022002\ue201"
    raw = block().replace("[wordlim: 200]", f"[wordlim: 200] 文号{token}年")
    original = capture(raw)
    saved = deepcopy(original)
    report = prepare_web_capture(original, outcome="completed")
    request = SearchRunInput.model_validate(report["search_run"])
    assert request.raw_response == raw and token in request.results[0].snippet
    assert report["inspection"]["body_numeric_citations"][0]["placement"] == "source_citation_line"
    assert report["inspection"]["results_audit"]["matches"] is True
    page = read_web_source(original, source_index=0, max_characters=4000)
    assert page["content"] == raw and original == saved


@pytest.mark.parametrize("action", ["open", "click"])
def test_page_output_does_not_relabel_page_text_as_search_snippet(action):
    original = capture(parameters={action: [{"ref_id": "known"}]})
    report = prepare_web_capture(original, outcome="completed", method_id="caller-method")
    assert report["response_kind"] == "page"
    assert report["search_run"]["results"][0]["snippet"] == ""
    assert report["search_run"]["raw_response"] == original["result"]
    assert report["search_run"]["method_id"] == "caller-method"
    assert json.loads(report["search_run"]["query"]) == original["parameters"]


def test_all_error_response_can_be_saved_as_failed_without_fabricated_results():
    raw = block("Internal Error", "", "Failed to fetch https://example.org/a:403")
    report = prepare_web_capture(capture(raw), outcome="failed", error="403")
    assert report["search_run"]["results"] == []
    assert report["search_run"]["raw_response"] == raw
    assert report["source_map"] == [{"source_index": 0, "search_result_index": None}]
    with pytest.raises(ValueError, match="无 URL"):
        prepare_web_capture(capture(raw), outcome="completed")


def test_joined_separator_keeps_complete_search_snippet_and_actual_capture():
    piece = block(body="表格数值 --")
    original = capture(SEP.join([piece, piece]))
    saved = deepcopy(original)
    result = prepare_web_capture(original, outcome="completed")
    assert original == saved
    assert result["search_run"]["raw_response"] == original["result"]
    assert len(result["search_run"]["results"]) == 2
    for row in result["search_run"]["results"]:
        assert row["snippet"] == piece[piece.index("\ue200") :]
    assert result["source_map"] == [
        {"source_index": 0, "search_result_index": 0},
        {"source_index": 1, "search_result_index": 1},
    ]
    assert result["inspection"]["results_audit"]["matches"]
    assert result["inspection"]["joined_separators"][0]["body_hyphen_count"] == 2


def test_robots_notice_requires_partial_and_preserves_search_results():
    prefix = (
        "Blocked by robots.txt\n"
        "The following domains cannot be accessed (non-retryable error): example.org"
    )
    original = capture(prefix + SEP + SEP.join([block(), block()]))
    saved = deepcopy(original)
    with pytest.raises(ValueError, match="robots 访问受限提示"):
        prepare_web_capture(original, outcome="completed")
    report = prepare_web_capture(original, outcome="partial", error="原站访问受限，仅取得索引片段")
    assert original == saved
    assert report["search_run"]["raw_response"] == original["result"]
    assert report["search_run"]["results"][0]["title"] == "标题"
    assert report["search_run"]["results"][0] == report["search_run"]["results"][1]
    assert report["source_map"] == [
        {"source_index": 0, "search_result_index": 0},
        {"source_index": 1, "search_result_index": 1},
    ]
    assert report["inspection"]["tool_notices"][0]["message"] == prefix
    assert report["inspection"]["results_audit"]["matches"]


@pytest.mark.parametrize(
    "options",
    [
        {"outcome": "partial"},
        {"outcome": "partial", "error": " "},
        {"outcome": "failed", "error": "结果仍存在"},
        {"outcome": "completed", "error": "发生错误"},
        {"outcome": "unknown"},
    ],
)
def test_outcome_is_explicit_and_must_match_existing_execution_contract(options):
    with pytest.raises(ValueError):
        prepare_web_capture(capture(), **options)


@pytest.mark.parametrize(
    "patch",
    [
        {"started_at": "2025-01-01"},
        {"completed_at": "2024-01-01T00:00:00Z"},
        {"result": {"text": "nested object is not actual string"}},
        {"result": "unrecognized output"},
        {"result": "\ud800"},
        {"result": "a" * (MAX_RAW_RESPONSE_BYTES + 1)},
        {"extra": "not silently dropped"},
        {"parameters": {"search_query": [], "open": []}},
        {"parameters": {"system2_search_query": [], "open": []}},
        {"parameters": {"search_query": [], "system2_search_query": []}},
        {"parameters": {"response_length": "long"}},
        {"parameters": {"finance": []}},
        {"parameters": {"search_query": [{"q": float("nan")}]}},
    ],
)
def test_invalid_capture_or_unsupported_operations_fail(patch):
    with pytest.raises(ValueError):
        prepare_web_capture({**capture(), **patch}, outcome="completed")


def test_cli_draft_is_read_only_and_registers_through_existing_command(tmp_path):
    original = capture(SEP.join([block(), block()]))
    path = tmp_path / "capture.json"
    path.write_text(json.dumps(original))
    data = tmp_path / "data"
    runner = CliRunner()
    prefix = ["--config", str(CONFIG), "--data-dir", str(data)]
    args = ["prepare-web-capture", str(path), "--outcome", "completed"]
    report = runner.invoke(app, prefix + args)
    assert report.exit_code == 0, report.output
    assert len(json.loads(report.stdout)["source_map"]) == 2
    result = runner.invoke(app, prefix + args + ["--request-only"])
    assert result.exit_code == 0, result.output
    assert not data.exists()
    draft = tmp_path / "draft.json"
    draft.write_text(result.stdout)
    registered = runner.invoke(app, prefix + ["search-run", str(draft)])
    assert registered.exit_code == 0, registered.output
    record = json.loads(registered.stdout)
    assert len(record["results"]) == 2
    assert record["raw_response"] == original["result"]
    assert record["raw_response_sha256"] == sha256(original["result"].encode()).hexdigest()
    assert json.loads(path.read_text()) == original


def test_cli_unknown_format_fails_without_creating_ledger(tmp_path):
    path = tmp_path / "capture.json"
    path.write_text(json.dumps(capture("unknown")))
    data = tmp_path / "data"
    result = CliRunner().invoke(
        app,
        [
            "--config",
            str(CONFIG),
            "--data-dir",
            str(data),
            "prepare-web-capture",
            str(path),
            "--outcome",
            "completed",
        ],
    )
    assert result.exit_code != 0 and "Invalid value" in result.output
    assert not data.exists()


@pytest.mark.parametrize(
    ("label", "field"),
    [("TR2025SH1000042-2", "inline_identifier_citations"), ("消息面", "inline_text_citations")],
)
def test_inline_label_keeps_search_snippet_and_does_not_add_source(label, field):
    marker = f"\ue200cite\ue202{label}\ue201"
    piece = block().replace("[wordlim: 200]", f"[wordlim: 200] Published: yesterday; 项目{marker}")
    original = capture(SEP.join([piece, piece]))
    saved = deepcopy(original)
    result = prepare_web_capture(original, outcome="completed")
    assert original == saved
    assert result["search_run"]["raw_response"] == original["result"]
    assert result["source_map"] == [
        {"source_index": 0, "search_result_index": 0},
        {"source_index": 1, "search_result_index": 1},
    ]
    assert len(result["search_run"]["results"]) == 2
    for item in result["search_run"]["results"]:
        assert item["snippet"] == piece[piece.index("\ue200") :]
    assert result["inspection"]["results_audit"]["matches"]
    assert [c["placement"] for c in result["inspection"][field]] == ["source_citation_line"] * 2
