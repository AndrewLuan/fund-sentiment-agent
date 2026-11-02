"""将已保存的 Codex 网页工具调用转换为检索登记草稿，不执行网络或账本操作。

_Capture 复用 Record、AwareDatetime 与 JsonValue 校验真实保存的四字段封装。
prepare_web_capture 依据 parameters 区分纯搜索与打开/点击，调用现有来源检查器，
按原序生成 SearchRunInput，并返回原来源序号到 results 序号的显式映射。
无 URL 的块保留在原文及报告中，不伪造 URL；重复来源不合并。搜索 snippet 是
标题头之后的原始工具片段（含工具引用和元数据），页面 snippet 留空，正文仍在原串。
调用方必须声明 outcome/error，混合操作、未知格式及不一致状态拒绝，不猜测可读性。
CLI prepare-web-capture 使用此函数；输出 search_run 可交给既有 search-run 登记。
不认证调用真实性、历史可用性、方法存在性或未来时间，后两项继续由 Ledger 核验。
"""

import json

from pydantic import AwareDatetime, JsonValue, StrictStr

from .models import Record, SearchRunInput
from .web_response import inspect_web_response


class _Capture(Record):
    started_at: AwareDatetime
    completed_at: AwareDatetime
    parameters: dict[str, JsonValue]
    result: StrictStr


def prepare_web_capture(
    capture: dict,
    *,
    outcome: str,
    error: str | None = None,
    method_id: str | None = None,
) -> dict:
    """输出经过既有契约校验的草稿、来源映射与检查报告；不登记或改写输入。"""
    capture = _Capture.model_validate(capture)
    actions = set(capture.parameters) - {"response_length"}
    if actions == {"search_query"}:
        kind = "search"
    elif actions and actions <= {"open", "click"}:
        kind = "page"
    else:
        raise ValueError("只支持纯 search_query 或 open/click；混合或未知操作须另行整理")

    raw = capture.result
    inspection = inspect_web_response(raw)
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
        provider="Codex web.run",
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
        "inspection": inspect_web_response(raw, results=payload["results"]),
    }
