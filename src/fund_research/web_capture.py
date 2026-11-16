"""将已保存的 Codex 网页工具调用转换为检索登记草稿，不执行网络或账本操作。

_Capture 复用 Record、AwareDatetime 与 JsonValue 校验真实保存的四字段封装。
prepare_web_capture 依据 parameters 区分纯搜索与打开/点击，调用现有来源检查器，
搜索接受已观察到的search_query或system2_search_query单一入口，原参数键和值保留。
provider由调用者按实际工具身份声明，默认沿用Codex web.run，进入检索草稿后原样保留。
按原序生成 SearchRunInput，并返回原来源序号到 results 序号的显式映射。
无 URL 的块保留在原文及报告中，不伪造 URL；重复来源不合并。
已识别的前置 robots 提示由 inspection.tool_notices 单独保留；有提示时不能声明
completed，调用方须按实际内容声明 partial/failed 并附原因，不自动重试或改写状态。
搜索 snippet 是标题头之后的原始工具片段（含工具引用和元数据），页面 snippet 留空，
检查器的source_representation随分页与摘录传递，保留工具重写声明及原URL；
URL取明确的来源链接，原始返回和摘要表示的真实性仍由调用者审阅。
正文仍在原串。
调用方必须声明 outcome/error，混合操作、未知格式及不一致状态拒绝，不猜测可读性。
CLI prepare-web-capture 使用此函数；输出 search_run 可交给既有 search-run 登记。
prepare_web_evidence_draft 读取已登记 SearchRun，逐字段核验 capture 后复用摘录，
返回 EvidenceInput 草稿及完整摘录元数据；不写账本，人工提供基金、发布日期和来源类型。
extract_web_excerpt 复用同一检查器，从单个页面来源按显式半开行区间提取文字。
拒绝缺行、重复或倒序行号与不明续行；保留重复内容和空行，仅去行号并统一为LF。
摘录附原返回和来源片段哈希，不推断作者、日期、正文完整性或材料是否属于评论。
编号摘录接收网页L数字、PDF的L数字@P页号及@P起页-末页。单页保留page_index，
跨页行以半开page_interval保存完整范围；所选行区间沿用line_interval。
全局行号严格递增，同来源编号格式一致，页范围起点和终点分别非递减。
这些区间表达工具返回顺序；报纸多栏和文章归属继续通过原版面核实。
各入口可接收body_text_citation_offsets，向同一来源检查器传递调用者的栏目解释；
原始四字段封装保持原样，解释随检查、分页与摘录输出保存。
不认证调用真实性、历史可用性、方法存在性或未来时间，后两项继续由 Ledger 核验。
检查器识别的完整空搜索提示仅能交给纯搜索参数；生成空 results/source_map，
调用状态仍由调用者声明，不将提示改写为错误页、网页正文或全网无讨论的证明。
read_web_source 复用四字段封装和来源检查器，按显式来源及字符偏移分页读取原串，
每页最多4000个Unicode字符，返回下一偏移、局部/全局区间和哈希；不重复输出整批片段。
支持搜索、页面及无URL错误块，保留原字符和重复；读完返回片段不认证网页全文或已人工审阅。
"""

import json
import re
from hashlib import sha256

from pydantic import AwareDatetime, JsonValue, StrictStr

from .models import EvidenceInput, Record, SearchRun, SearchRunInput
from .web_response import inspect_web_response


class _Capture(Record):
    started_at: AwareDatetime
    completed_at: AwareDatetime
    parameters: dict[str, JsonValue]
    result: StrictStr


def read_web_source(
    capture: dict,
    *,
    source_index: int,
    start_character: int = 0,
    max_characters: int = 2000,
    body_text_citation_offsets: list[int] | None = None,
) -> dict:
    """分段读取已保存来源；字符偏移为Python字符串索引，不是UTF-8字节或网页行号。"""
    if any(type(value) is not int for value in (source_index, start_character, max_characters)):
        raise ValueError("来源序号、字符偏移及页长必须是整数")
    if source_index < 0 or start_character < 0 or not 1 <= max_characters <= 4000:
        raise ValueError("来源与偏移须非负，页长须为1至4000字符")
    saved = _Capture.model_validate(capture)
    if saved.completed_at < saved.started_at:
        raise ValueError("调用完成时间不能早于开始时间")
    inspection = inspect_web_response(
        saved.result, body_text_citation_offsets=body_text_citation_offsets
    )
    if source_index >= inspection["source_count"]:
        raise ValueError("来源序号超出返回范围")
    source = inspection["sources"][source_index]
    offset, limit = source["raw_character_span"]
    length = limit - offset
    if start_character >= length:
        raise ValueError("字符偏移超出来源范围")
    end = min(start_character + max_characters, length)
    content = saved.result[offset + start_character : offset + end]
    return {
        "source_index": source_index,
        "source_count": inspection["source_count"],
        "source_characters": length,
        "source_character_span": [start_character, end],
        "raw_character_span": [offset + start_character, offset + end],
        "next_start_character": end if end < length else None,
        "entire_returned_source_in_this_page": start_character == 0 and end == length,
        "content": content,
        "content_sha256": sha256(content.encode()).hexdigest(),
        "source_fragment_sha256": source["raw_block_sha256"],
        "raw_response_sha256": inspection["raw_response_sha256"],
        "observed_at": saved.completed_at.isoformat(),
        "full_webpage_verified": False,
        "human_review_verified": False,
        **(
            {"source_representation": source["source_representation"]}
            if "source_representation" in source
            else {}
        ),
        **(
            {"source_interpretation": inspection["source_interpretation"]}
            if "source_interpretation" in inspection
            else {}
        ),
    }


def prepare_web_capture(
    capture: dict,
    *,
    outcome: str,
    error: str | None = None,
    method_id: str | None = None,
    body_text_citation_offsets: list[int] | None = None,
    provider: str = "Codex web.run",
) -> dict:
    """输出经过既有契约校验的草稿、来源映射与检查报告；不登记或改写输入。"""
    capture = _Capture.model_validate(capture)
    if not isinstance(provider, str) or not provider.strip():
        raise ValueError("provider 须填写实际工具提供方名称")
    actions = set(capture.parameters) - {"response_length"}
    if actions in ({"search_query"}, {"system2_search_query"}):
        kind = "search"
    elif actions and actions <= {"open", "click"}:
        kind = "page"
    else:
        raise ValueError(
            "只支持单一 search_query/system2_search_query 或 open/click；混合或未知操作须另行整理"
        )

    raw = capture.result
    inspection = inspect_web_response(raw, body_text_citation_offsets=body_text_citation_offsets)
    if inspection.get("empty_search_result") and kind != "search":
        raise ValueError(
            "空搜索提示只适用于 search_query/system2_search_query，不能作为页面读取结果"
        )
    if outcome == "completed" and inspection["tool_notices"]:
        raise ValueError("返回含 robots 访问受限提示，不能声明 completed；请保留提示并说明失败范围")
    results, source_map = [], []
    for source in inspection["sources"]:
        result_index = None
        if source["url"] is not None:
            result_index = len(results)
            results.append(
                {
                    "url": source["url"],
                    "title": source["title"],
                    "snippet": (
                        raw[source["header_character_span"][1] : source["raw_character_span"][1]]
                        if kind == "search"
                        else ""
                    ),
                }
            )
        source_map.append(
            {"source_index": source["source_index"], "search_result_index": result_index}
        )
    if outcome == "completed" and any(x["search_result_index"] is None for x in source_map):
        raise ValueError("存在无 URL 来源块，不能声明 completed；保留原文并说明部分或全部失败")
    request = SearchRunInput(
        provider=provider,
        query=json.dumps(capture.parameters, ensure_ascii=False, sort_keys=True, allow_nan=False),
        started_at=capture.started_at,
        completed_at=capture.completed_at,
        parameters=capture.parameters,
        raw_response=raw,
        results=results,
        outcome=outcome,
        error=error,
        method_id=method_id,
    )
    payload = request.model_dump(mode="json")
    return {
        "search_run": payload,
        "source_map": source_map,
        "response_kind": kind,
        "inspection": inspect_web_response(
            raw, results=payload["results"], body_text_citation_offsets=body_text_citation_offsets
        ),
    }


def extract_web_excerpt(
    capture: dict,
    *,
    source_index: int,
    start_line: int,
    end_line: int,
    outcome: str,
    error: str | None = None,
    body_text_citation_offsets: list[int] | None = None,
) -> dict:
    """按来源及[start_line, end_line)摘录编号页面；无网络、账本或输入修改。"""
    if any(type(value) is not int for value in (source_index, start_line, end_line)):
        raise ValueError("来源序号和行区间必须是整数")
    if source_index < 0 or start_line < 0 or end_line <= start_line:
        raise ValueError("来源序号和半开行区间无效")
    report = prepare_web_capture(
        capture, outcome=outcome, error=error, body_text_citation_offsets=body_text_citation_offsets
    )
    if report["response_kind"] != "page":
        raise ValueError("搜索摘要不能作为编号页面摘录")
    sources = report["inspection"]["sources"]
    if source_index >= len(sources):
        raise ValueError("来源序号超出返回范围")
    source = sources[source_index]
    result_index = report["source_map"][source_index]["search_result_index"]
    if result_index is None:
        raise ValueError("无URL的错误来源不能摘录为证据")
    raw = report["search_run"]["raw_response"]
    fragment = raw[slice(*source["raw_character_span"])]
    body = raw[source["header_character_span"][1] : source["raw_character_span"][1]]
    lines = {}
    pages = {}
    previous = -1
    previous_page = -1
    previous_page_end = -1
    pdf_numbering = None
    for line in body.splitlines():
        match = re.fullmatch(r"L([0-9]+)(?:@P([0-9]+)(?:-([0-9]+))?)?: ?(.*)", line)
        if not match:
            if re.match(r"L[0-9]+[ \t]*[@:]", line):
                raise ValueError("编号页面的行号或PDF页号格式无法识别")
            if previous >= 0 and line.strip():
                raise ValueError("编号页面含不明续行，需核对原返回")
            continue
        number = int(match[1])
        is_pdf = match[2] is not None
        if pdf_numbering is None:
            pdf_numbering = is_pdf
        elif is_pdf != pdf_numbering:
            raise ValueError("同一来源的网页和PDF编号格式须一致")
        if is_pdf:
            page = int(match[2])
            page_end = int(match[3]) if match[3] is not None else page
            if match[3] is not None and page_end <= page:
                raise ValueError("PDF跨页范围的末页必须大于起页")
            if page < previous_page or page_end < previous_page_end:
                raise ValueError("PDF页号出现倒序")
            previous_page = page
            previous_page_end = page_end
            pages[number] = (
                {"page_interval": [page, page_end + 1]}
                if match[3] is not None
                else {"page_index": page}
            )
        if number <= previous:
            raise ValueError("编号页面含重复或倒序行号")
        previous = number
        lines[number] = match[4]
    # 先检查现有键，避免对调用者给出的巨大区间分配列表。
    selected = [number for number in lines if start_line <= number < end_line]
    if len(selected) != end_line - start_line:
        raise ValueError("请求摘录区间存在缺行或不可见行")
    content = "\n".join(lines[number] for number in selected)
    page_spans = []
    if pdf_numbering:
        for number in selected:
            page = pages[number]
            if (
                page_spans
                and {key: value for key, value in page_spans[-1].items() if key != "line_interval"}
                == page
            ):
                page_spans[-1]["line_interval"][1] = number + 1
            else:
                page_spans.append({**page, "line_interval": [number, number + 1]})
    result = report["search_run"]["results"][result_index]
    return {
        "source_index": source_index,
        "search_result_index": result_index,
        "url": result["url"],
        "title": result["title"],
        "line_interval": [start_line, end_line],
        "line_interval_convention": "zero_based_half_open",
        "content": content,
        "content_scope": "excerpt",
        "full_text_verified": False,
        "observed_at": report["search_run"]["completed_at"],
        "raw_response_sha256": report["inspection"]["raw_response_sha256"],
        "source_fragment_sha256": sha256(fragment.encode()).hexdigest(),
        "content_sha256": sha256(content.encode()).hexdigest(),
        **(
            {"source_interpretation": report["inspection"]["source_interpretation"]}
            if "source_interpretation" in report["inspection"]
            else {}
        ),
        **(
            {"source_representation": source["source_representation"]}
            if "source_representation" in source
            else {}
        ),
        **(
            {"pdf_page_spans": page_spans, "pdf_page_numbering": "zero_based"}
            if pdf_numbering
            else {}
        ),
        **(
            {"pdf_page_interval_convention": "zero_based_half_open"}
            if any("page_interval" in span for span in page_spans)
            else {}
        ),
    }


def prepare_web_evidence_draft(
    capture: dict,
    ledger,
    search_run_id: str,
    *,
    source_index: int,
    start_line: int,
    end_line: int,
    related_funds: list[str],
    published_at=None,
    source_kind: str = "web",
    body_text_citation_offsets: list[int] | None = None,
) -> dict:
    """核验已登记调用并生成证据草稿；不修改账本或输入。"""
    records = [SearchRun.model_validate(row) for row in ledger.records("search_runs")]
    matches = [row for row in records if str(row.search_run_id) == str(search_run_id)]
    if len(matches) != 1:
        raise ValueError("检索调用 ID 必须唯一存在于账本")
    run = matches[0]
    report = prepare_web_capture(
        capture,
        provider=run.provider,
        outcome=run.outcome,
        error=run.error,
        method_id=run.method_id,
        body_text_citation_offsets=body_text_citation_offsets,
    )
    if report["response_kind"] != "page":
        raise ValueError("仅支持页面调用")
    registered = SearchRunInput.model_validate(
        run.model_dump(include=set(SearchRunInput.model_fields))
    )
    prepared = SearchRunInput.model_validate(report["search_run"])
    if registered != prepared:
        raise ValueError("capture 与已登记检索调用不一致")
    excerpt = extract_web_excerpt(
        capture,
        source_index=source_index,
        start_line=start_line,
        end_line=end_line,
        outcome=run.outcome,
        error=run.error,
        body_text_citation_offsets=body_text_citation_offsets,
    )
    index = excerpt["search_result_index"]
    if report["source_map"][source_index]["search_result_index"] != index:
        raise ValueError("来源映射不一致")
    if index >= len(run.results) or str(run.results[index].url) != excerpt["url"]:
        raise ValueError("摘录 URL 与检索结果不一致")
    evidence = EvidenceInput(
        url=excerpt["url"],
        title=excerpt["title"],
        content=excerpt["content"],
        observed_at=excerpt["observed_at"],
        published_at=published_at,
        query=run.query,
        related_funds=related_funds,
        source_kind=source_kind,
        search_run_id=run.search_run_id,
        search_result_index=index,
        provenance={
            "content_scope": "excerpt",
            "serialized_fragment_sha256": excerpt["source_fragment_sha256"],
            "source_representation": excerpt.get("source_representation"),
        },
    )
    if evidence.observed_at < run.completed_at:
        raise ValueError("证据获取时间早于检索完成时间")
    return {
        "evidence": evidence.model_dump(mode="json"),
        "excerpt": excerpt,
        "source_map": report["source_map"],
    }
