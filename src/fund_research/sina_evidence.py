"""功能概述：离线整理新浪 comment5 /page/info 的普通列表与热评，不另建客户端。

extract_sina_comments 接收已解码原响应及调用者从页面取得的 channel/newsid，
用 Pydantic 检查成功状态、新闻绑定和两类列表，再复用 evidence_text 解析正文。
内部模型只检查已用字段；输出深拷贝保留未知字段、原始时间、计数、顺序及重复。
同一评论在普通列表和热评中分别保留；不会将源 total/show 解释为已读数量或人数。
失败、缺失列表、坏行和新闻绑定不符均报错，不跳过或转成空舆情。有效空列表仅
描述本次响应。缺失正文不回填新闻标题、父评论或作者信息；完整性仍未核验。
供 Codex 小批次来源整理使用；不联网、写账本、关联基金或推断态度及历史可用时间。
"""

from copy import deepcopy

from pydantic import BaseModel, ConfigDict, StrictInt, StrictStr

from fund_research.evidence_text import extract_html_evidence


class _StrictFields(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)


class _Status(_StrictFields):
    code: StrictInt


class _News(_StrictFields):
    channel: StrictStr
    newsid: StrictStr


class _Comment(_StrictFields):
    mid: StrictStr | None = None
    channel: StrictStr | None = None
    newsid: StrictStr | None = None
    uid: StrictStr | None = None
    nick: StrictStr | None = None
    time: StrictStr | None = None
    content: StrictStr | None = None


class _Result(_StrictFields):
    status: _Status
    news: _News
    cmntlist: list[_Comment]
    hot_list: list[_Comment]


class _Response(_StrictFields):
    result: _Result


def extract_sina_comments(
    source_response: dict, *, expected_channel: str, expected_newsid: str
) -> dict:
    """保留两个列表的独立位置；绑定值由已读取页面提供，不能根据响应自行认证。"""
    if not isinstance(source_response, dict):
        raise ValueError("评论响应必须为已解码的原始对象")
    if any(not isinstance(v, str) or not v.strip() for v in (expected_channel, expected_newsid)):
        raise ValueError("必须提供非空的预期 channel/newsid")
    result = _Response.model_validate(source_response).result
    if result.status.code != 0:
        raise ValueError("源 API 状态失败，不能解释为有效空评论")
    if (result.news.channel, result.news.newsid) != (expected_channel, expected_newsid):
        raise ValueError("源新闻与预期 channel/newsid 不符")

    rows = []
    for name in ("cmntlist", "hot_list"):
        for index, comment in enumerate(getattr(result, name)):
            if (comment.channel is not None and comment.channel != expected_channel) or (
                comment.newsid is not None and comment.newsid != expected_newsid
            ):
                raise ValueError("评论行与预期 channel/newsid 不符")
            parsed = extract_html_evidence(comment.content) if comment.content is not None else None
            rows.append(
                {
                    "source_list": name,
                    "source_index": index,
                    "source_record": deepcopy(source_response["result"][name][index]),
                    "source_record_id": comment.mid,
                    "author": {"source_id": comment.uid, "name": comment.nick},
                    "source_time_fields": {"time": comment.time},
                    "content": parsed,
                    "selected_text": parsed["text"] if parsed and parsed["text"].strip() else None,
                    "content_scope": "excerpt",
                    "full_text_status": "unverified",
                }
            )
    return {
        "source_response": deepcopy(source_response),
        "rows": rows,
        "response_status": "source_success",
        "returned_count_by_list": {
            "cmntlist": len(result.cmntlist),
            "hot_list": len(result.hot_list),
        },
        "source_counts": deepcopy(source_response["result"].get("count")),
        "list_completeness": "unverified",
        "semantic_annotation": False,
    }
