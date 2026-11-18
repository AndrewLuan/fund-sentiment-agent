"""功能概述：检查已保存的 Codex 网页工具字符串，辅助小批次来源交接。

inspect_web_response 复用标准正则、SHA256 和 Pydantic URL/结果契约，识别当前
已观察到的“标题(URL)、工具引用、正文”格式；不按正文横线直接分割。多行标题
不设行数上限，来源顺序及重复保留，缺 URL 的错误块单列。字节上限复用 models。
开头已观察到的 robots 访问提示按明确前缀及分隔符单列为 tool_notices，保留提示、
分隔符的原字符区间和提示哈希，不计作来源或混入首标题；未知提示边界报错。
仅在返回开头识别此格式，正文中的同类文字保持原样，不据提示执行重试或访问。
正文内已观察到的数字引用单列为 body_numeric_citations，保留字符区间及重复，
保留完整 ASCII 数字标记；来源引用行摘要中的数字标记增加placement字段，
其余正文维持原字段。标题、行首和嵌套位置继续校验，数字含义由调用者核对。
字母数字分段的行内编号可出现在来源引用行附带的片段或后续正文，
inline_identifier_citations 分别记录位置与原编号；仅支持字母开头、短横线分段的
完整 ASCII 标记，不认证文档身份。标题、嵌套或行首标记不因此放宽。
已观察到的汉字行内引用标签由 inline_text_citations 单列；标签可包含ASCII字母、
数字、空格、小数点与百分号，总长1—128字符且至少含一个汉字。沿用相同位置
边界，保留原标签及字符区间；混合财经标题和短标签使用同一记录格式。
_source_citations 仅在调用者显式声明body_text_citation_offsets时解释行首栏目：
偏移对应完整原串的Unicode字符位置，标签后须有同一行文字。分隔符、URL标题
结尾、wordlim来源元数据继续核验。报告保存调用者解释；缺省路径保留歧义错误。
引用之间若有多个可能分隔符、缺失边界或未知格式则报错，不能认证无歧义的解析。
没有独立80横线边界时，_JOINED_SEPARATOR 检查正文尾横线与分隔符相连的格式；
仅接受后接合法来源头的唯一候选，将末80横线解释为工具分隔符，其余保留为正文。
joined_separators 显式记录此解释及原字符区间；不把普通正文长横线普遍当作边界，
多个候选仍拒绝，既有独立边界检查和前置 robots 提示的格式要求保持不变。
返回来源字符区间和哈希，供调用者核对原串；可对比既有 results 的标题/URL顺序，
来源标题检查同时识别单页和跨页PDF行标记，将这些编号正文留在正文结构中。
只报告差异，不补写或修改搜索记录。工具样式可以变化，此入口不是通用网页解析器。
cli 的 inspect-web-response 调用本模块；不联网、执行网页内容、解析时间或写账本。
结构匹配不证明调用真实性、网页可读性、结果完整召回或历史可用性。
完整返回若仅为已观察到的两行 Empty search results 提示，保留原串指纹并报告
empty_search_result 和零来源；空白、残缺或新增文字仍不据此解释为无结果。
来源头支持已观察到的【turn数字view/search/news/reddit/youtube/academia数字】标记，
直接识别原字符区间，混合平台返回沿用同一来源边界校验。
两种引用格式共用标题、URL与分隔符检查，重复来源保持原顺序；方括号工具标记
限定为来源引用行的开头，其他位置或未知编号格式继续进入明确的格式错误路径。
_header_url 将已观察到的“URL ; rewritten summary of 原URL”拆成链接与表示元数据，
source_representation 保留工具声明的原URL，原头部字符区间及哈希保持完整。
URL中的原始空白或其他空白附注须人工核对；百分号编码和普通分号路径保持有效。
来源引用行的唯一 Source.open 与 Redirected to URL 可作为工具声明提取，保留原行、
字符区间及哈希；该声明不认证 HTTP 状态、Location 或逐跳过程。
"""

import json
import re
from hashlib import sha256

from pydantic import HttpUrl, TypeAdapter

from .models import MAX_RAW_RESPONSE_BYTES, SearchResult

_CITATION = re.compile(
    r"^(?P<token>\ue200cite\ue202[^\r\n\ue201]+\ue201|【turn[0-9]+(?:view|search|news|reddit|youtube|academia)[0-9]+】)[^\r\n]*",
    re.MULTILINE,
)
_MARKER_START = re.compile(r"\ue200cite\ue202|【turn")
_BODY_NUMERIC_CITATION = re.compile(r"\ue200cite\ue202(?P<number>[0-9]+)\ue201")
_INLINE_IDENTIFIER_CITATION = re.compile(
    r"\ue200cite\ue202(?P<identifier>[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+)\ue201"
)
_TEXT_LABEL_CHARACTERS = r"\u3400-\u4dbf\u4e00-\u9fffA-Za-z0-9 .%"
_INLINE_TEXT_CITATION = re.compile(
    r"\ue200cite\ue202"
    rf"(?P<label>(?=[{_TEXT_LABEL_CHARACTERS}]*[\u3400-\u4dbf\u4e00-\u9fff])"
    rf"[{_TEXT_LABEL_CHARACTERS}]{{1,128}})\ue201"
)
_SEPARATOR = re.compile(r"(?<!-)-{80}(?!-)\r?\n")
_JOINED_SEPARATOR = re.compile(r"(?<!-)(?P<body_hyphens>-+)(?P<separator>-{80}\r?\n)")
_ROBOTS_PREFIX = re.compile(
    r"\ABlocked by robots\.txt\r?\nThe following domains cannot be accessed"
)
_DOMAIN_TEXT = r"[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?"
_LEADING_ROBOTS_NOTICE = re.compile(
    r"\A(?P<message>Blocked by robots\.txt\r?\n"
    r"The following domains cannot be accessed \(non-retryable error\): "
    rf"(?P<domains>{_DOMAIN_TEXT}(?:, {_DOMAIN_TEXT})*))"
    r"(?P<separator>-{80}(?!-)\r?\n)"
)
_HEADER = re.compile(r"(?P<title>.*?) \((?P<url>https?://[^\r\n]+|)\)\r?\n\Z", re.DOTALL)
_URL = TypeAdapter(HttpUrl)
_RESULTS = TypeAdapter(list[SearchResult])
_EMPTY_SEARCH_RESPONSE = re.compile(
    r"Empty search results\r?\nNo results were found for the provided queries(?:\r?\n)?"
)
_URL_HEADER_END = re.compile(r" \((?:https?://[^\r\n]+|)\)[ \t]*(?:\r?\n[ \t]*)+\Z")
_NUMBERED_BODY_LINE = re.compile(r"^L[0-9]+(?:@P[0-9]+(?:-[0-9]+)?)?:", re.MULTILINE)


def _header_url(value: str) -> tuple[str, dict | None]:
    """分开来源头的明确重写标记与URL；原串仍由来源字符区间完整保存。"""
    if not value:
        return value, None
    parts = value.split(" ; rewritten summary of ")
    if len(parts) > 2:
        raise ValueError("来源头包含多个重写说明，需核对原返回")
    for part in parts:
        if not part or any(character.isspace() for character in part):
            raise ValueError("来源URL含原始空白或未知附注，需核对原返回")
        _URL.validate_python(part)
    representation = (
        {"kind": "rewritten_summary", "original_url": parts[1]} if len(parts) == 2 else None
    )
    return parts[0], representation


def _unique_json_object(pairs):
    """拒绝工具声明参数中的重复 JSON 键。"""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _tool_reported_redirect(line: str, start: int) -> dict | None:
    """只解析来源引用行上的唯一工具报告；正文文本不参与。"""
    marker = "Redirected to URL: "
    if marker not in line:
        return None
    if line.count(marker) != 1 or line.count("Source: open(") != 1:
        raise ValueError("重定向报告来源缺失或不唯一")
    match = re.search(r"Source: open\((\{[^\r\n]*?\})\); Redirected to URL: ([^;\s]+)(?:;|$)", line)
    if not match:
        raise ValueError("重定向报告格式不明确")
    try:
        source = json.loads(match.group(1), object_pairs_hook=_unique_json_object)
        if not isinstance(source, dict):
            raise ValueError("source parameters must be an object")
        origin, target = source["ref_id"], match.group(2)
        if not isinstance(origin, str) or any(c.isspace() for c in origin):
            raise ValueError("invalid source URL")
        _URL.validate_python(origin)
        _URL.validate_python(target)
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError("重定向报告 URL 或来源参数无效") from exc
    return dict(
        from_url=origin,
        to_url=target,
        declaration="tool_reported",
        raw_text=line,
        raw_character_span=[start, start + len(line)],
        sha256=sha256(line.encode("utf-8")).hexdigest(),
    )


def _source_citations(raw: str, offsets: list[int] | None):
    """核对调用者声明的栏目位置；缺省保留所有行首引用为来源头候选。"""
    if offsets is None:
        offsets = []
    if not isinstance(offsets, list) or any(type(x) is not int or x < 0 for x in offsets):
        raise ValueError("body_text_citation_offsets 须为非负整数列表")
    if len(set(offsets)) != len(offsets):
        raise ValueError("正文栏目偏移不能重复")
    requested = set(offsets)
    sources, body_starts = [], set()
    for candidate in _CITATION.finditer(raw):
        label = _INLINE_TEXT_CITATION.match(raw, candidate.start(), candidate.end())
        if candidate.start() in requested and sources and label is not None:
            suffix = raw[label.end() : candidate.end()].strip()
            start, end = sources[-1].end(), candidate.start()
            if (
                suffix
                and not suffix.startswith("[wordlim:")
                and not suffix.startswith(("\ue200cite\ue202", "【turn"))
                and _SEPARATOR.search(raw, start, end) is None
                and _JOINED_SEPARATOR.search(raw, start, end) is None
                and _URL_HEADER_END.search(raw, start, end) is None
            ):
                body_starts.add(candidate.start())
                continue
        if candidate.start() in requested:
            raise ValueError("声明的正文栏目位置与格式或来源边界冲突")
        sources.append(candidate)
    if requested != body_starts:
        raise ValueError("声明的正文栏目偏移未对应完整行首标记")
    return sources, body_starts


def inspect_web_response(
    raw_response: str,
    *,
    results: list[dict] | None = None,
    body_text_citation_offsets: list[int] | None = None,
) -> dict:
    """只读检查已知工具格式；有歧义时拒绝猜边界，results 是可选调用者清单。"""
    if not isinstance(raw_response, str):
        raise ValueError("raw_response 必须为实际工具返回的字符串")
    raw_bytes = raw_response.encode("utf-8", errors="strict")
    if len(raw_bytes) > MAX_RAW_RESPONSE_BYTES:
        raise ValueError("raw_response 超过 1 MiB，不能截断后检查")
    citations, body_text_starts = _source_citations(raw_response, body_text_citation_offsets)
    empty_search = _EMPTY_SEARCH_RESPONSE.fullmatch(raw_response) is not None
    if not citations and not empty_search:
        raise ValueError("未识别完整工具引用格式；保留原串并人工检查")

    tool_notices = []
    first_source_start = 0
    notice = _LEADING_ROBOTS_NOTICE.match(raw_response)
    if notice:
        first_source_start = notice.end()
        tool_notices.append(
            {
                "kind": "robots_blocked",
                "message": notice["message"],
                "declared_domains": notice["domains"].split(", "),
                "raw_character_span": list(notice.span("message")),
                "separator_character_span": list(notice.span("separator")),
                "raw_notice_sha256": sha256(notice["message"].encode("utf-8")).hexdigest(),
            }
        )
    elif _ROBOTS_PREFIX.match(raw_response):
        raise ValueError("未识别 robots 访问提示边界；保留原串并人工检查")

    boundaries = []
    joined_separators = []
    for index, (previous, current) in enumerate(zip(citations, citations[1:])):
        candidates = list(_SEPARATOR.finditer(raw_response, previous.end(), current.start()))
        if not candidates:
            joined = []
            for candidate in _JOINED_SEPARATOR.finditer(
                raw_response, previous.end(), current.start()
            ):
                header = raw_response[candidate.end() : current.start()]
                if _HEADER.fullmatch(header) and not _NUMBERED_BODY_LINE.search(header):
                    joined.append(candidate)
            if len(joined) != 1:
                raise ValueError("来源边界缺失或有多个候选；不能只按横线猜测")
            candidate = joined[0]
            boundaries.append(candidate.span("separator"))
            joined_separators.append(
                {
                    "preceding_source_index": index,
                    "body_hyphen_count": len(candidate["body_hyphens"]),
                    "raw_run_character_span": list(candidate.span()),
                    "separator_character_span": list(candidate.span("separator")),
                    "interpretation": "last_80_hyphens_are_tool_separator",
                }
            )
            continue
        if len(candidates) != 1:
            raise ValueError("来源边界缺失或有多个候选；不能只按横线猜测")
        boundaries.append(candidates[0].span())

    sources = []
    body_numeric_citations = []
    inline_identifier_citations = []
    inline_text_citations = []
    for index, citation in enumerate(citations):
        start = boundaries[index - 1][1] if index else first_source_start
        end = boundaries[index][0] if index < len(boundaries) else len(raw_response)
        header = raw_response[start : citation.start()]
        match = _HEADER.fullmatch(header)
        if not match or _NUMBERED_BODY_LINE.search(header):
            raise ValueError("来源标题/URL边界不符合已知格式，不能静默丢弃片段")
        url, representation = _header_url(match["url"])
        block = raw_response[start:end]
        primary_token_end = citation.end("token")
        for marker in _MARKER_START.finditer(raw_response, start, end):
            if marker.start() == citation.start():
                continue
            numeric = _BODY_NUMERIC_CITATION.match(raw_response, marker.start(), end)
            identifier = _INLINE_IDENTIFIER_CITATION.match(raw_response, marker.start(), end)
            text_label = _INLINE_TEXT_CITATION.match(raw_response, marker.start(), end)
            if marker.start() >= primary_token_end and numeric is not None:
                body_numeric_citations.append(
                    {
                        "source_index": index,
                        "numeric_text": numeric["number"],
                        "raw_character_span": [numeric.start(), numeric.end()],
                        **(
                            {"placement": "source_citation_line"}
                            if marker.start() < citation.end()
                            else {}
                        ),
                    }
                )
            elif (
                marker.start() >= primary_token_end
                and (identifier is not None or text_label is not None)
                and (
                    raw_response[
                        raw_response.rfind("\n", start, marker.start()) + 1 : marker.start()
                    ].strip()
                    or marker.start() in body_text_starts
                )
            ):
                inline = identifier if identifier is not None else text_label
                collection = (
                    inline_identifier_citations if identifier is not None else inline_text_citations
                )
                label = (
                    {"identifier_text": inline["identifier"]}
                    if identifier is not None
                    else {"label_text": inline["label"]}
                )
                collection.append(
                    {
                        "source_index": index,
                        **label,
                        "placement": (
                            "source_citation_line" if marker.start() < citation.end() else "body"
                        ),
                        "raw_character_span": [inline.start(), inline.end()],
                        **({"line_start": True} if marker.start() in body_text_starts else {}),
                    }
                )
            else:
                raise ValueError("未识别完整工具引用格式；保留原串并人工检查")
        redirect = _tool_reported_redirect(citation.group(), citation.start())
        sources.append(
            {
                "source_index": index,
                "title": match["title"].strip(),
                "url": url or None,
                "header_status": "url_present" if url else "missing_url",
                "raw_character_span": [start, end],
                "header_character_span": [start, citation.start()],
                "raw_block_sha256": sha256(block.encode("utf-8")).hexdigest(),
                **({"source_representation": representation} if representation else {}),
                **({"tool_reported_redirect": redirect} if redirect else {}),
            }
        )

    audit = None
    if results is not None:
        supplied = _RESULTS.validate_python(results)
        expected = [s for s in sources if s["url"] is not None]
        mismatch = []
        for index in range(max(len(supplied), len(expected))):
            actual_pair = (
                (str(supplied[index].url), supplied[index].title) if index < len(supplied) else None
            )
            expected_pair = (
                (str(_URL.validate_python(expected[index]["url"])), expected[index]["title"])
                if index < len(expected)
                else None
            )
            if actual_pair != expected_pair:
                mismatch.append(index)
        audit = {
            "scope": "ordered_header_urls_and_titles_only",
            "provided_count": len(supplied),
            "expected_url_header_count": len(expected),
            "matches": not mismatch,
            "mismatch_indices": mismatch,
            "snippets_checked": False,
        }
    report = {
        "raw_response_sha256": sha256(raw_bytes).hexdigest(),
        "raw_response_bytes": len(raw_bytes),
        "source_count": len(sources),
        "sources": sources,
        "tool_notices": tool_notices,
        "joined_separators": joined_separators,
        "body_numeric_citations": body_numeric_citations,
        "results_audit": audit,
        "coverage_scope": "supplied_tool_string_only",
        "source_readability": "unverified",
        "search_completeness": "unverified",
    }
    if inline_identifier_citations:
        report["inline_identifier_citations"] = inline_identifier_citations
    if inline_text_citations:
        report["inline_text_citations"] = inline_text_citations
    if empty_search:
        report["empty_search_result"] = True
    if body_text_starts:
        report["source_interpretation"] = {
            "status": "caller_declared_body_text_citations",
            "body_text_citation_offsets": sorted(body_text_starts),
            "offset_unit": "unicode_characters_in_complete_raw_response",
        }
    return report
