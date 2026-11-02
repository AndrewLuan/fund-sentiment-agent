"""功能概述：将东方财富 postCenterList 原始响应整理为可检查的列表摘录。

复用 Pydantic 检查响应和已知字段，复用 evidence_text 的 HTML 解析器；不另建
网络客户端。输入为已解码 JSON 对象，输出保留整个原响应、行顺序、重复及未知字段。
正文、标题、转述来源、提问和答复分别解析，不推断说话者或拼接成一个人的态度。
列表材料始终为摘录；账号、日期和数量只是源声明，不认证独立人数、历史可用性、
完整正文或完整列表。失败、缺失结果和坏行直接报错，不转成有效空列表或跳过坏行。
不联网、取图、解释情绪、关联基金或写入账本；供 Codex 整理广域小批次材料使用。
"""

from copy import deepcopy

from pydantic import BaseModel, ConfigDict, StrictBool, StrictInt, StrictStr

from fund_research.evidence_text import extract_html_evidence


class _Author(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)

    user_id: StrictStr | None = None
    user_nickname: StrictStr | None = None


class _Post(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)

    post_id: StrictInt | StrictStr | None = None
    post_user: _Author | None = None
    post_content: StrictStr | None = None
    post_title: StrictStr | None = None
    post_abstract: StrictStr | None = None
    source_post_content: StrictStr | None = None
    source_post_title: StrictStr | None = None
    ask_question: StrictStr | None = None
    ask_answer: StrictStr | None = None
    post_publish_time: StrictStr | None = None
    post_display_time: StrictStr | None = None
    post_last_time: StrictStr | None = None
    post_mod_time: StrictStr | None = None
    post_add_time: StrictStr | None = None
    source_publish_time: StrictStr | None = None
    post_pic_url: list[StrictStr] | None = None


class _Response(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)

    re: StrictBool
    result: list[_Post]
    count: StrictInt | None = None


_TEXT_FIELDS = (
    "post_content",
    "post_title",
    "post_abstract",
    "source_post_content",
    "source_post_title",
    "ask_question",
    "ask_answer",
)
_TIME_FIELDS = (
    "post_publish_time",
    "post_display_time",
    "post_last_time",
    "post_mod_time",
    "post_add_time",
    "source_publish_time",
)


def extract_eastmoney_author_list(source_response: dict) -> dict:
    """离线整理一份列表响应；成功空结果仅指本次源响应，不认证作者没有帖子。"""
    if not isinstance(source_response, dict):
        raise ValueError("列表响应必须为已解码的原始对象")
    response = _Response.model_validate(source_response)
    if not response.re:
        raise ValueError("源响应 re=false，不能解释为有效空列表")

    rows = []
    for index, post in enumerate(response.result):
        text_fields = {
            name: extract_html_evidence(value) if value is not None else None
            for name in _TEXT_FIELDS
            for value in (getattr(post, name),)
        }
        selected = next(
            (
                name
                for name in ("post_content", "post_abstract")
                if text_fields[name] and text_fields[name]["text"].strip()
            ),
            None,
        )
        rows.append(
            {
                "source_index": index,
                "source_record": deepcopy(source_response["result"][index]),
                "source_record_id": str(post.post_id) if post.post_id is not None else None,
                "author": {
                    "source_id": post.post_user.user_id if post.post_user else None,
                    "name": post.post_user.user_nickname if post.post_user else None,
                },
                "text_fields": text_fields,
                "selected_text_kind": selected,
                "selected_text": text_fields[selected]["text"] if selected else None,
                "source_time_fields": {name: getattr(post, name) for name in _TIME_FIELDS},
                "source_image_urls": deepcopy(post.post_pic_url),
                "content_scope": "excerpt",
                "full_text_status": "unverified",
                "speaker_attribution": "unverified",
            }
        )
    return {
        "source_response": deepcopy(source_response),
        "rows": rows,
        "response_status": "source_success",
        "returned_count": len(rows),
        "source_count": response.count,
        "list_completeness": "unverified",
        "images_fetched": False,
        "semantic_annotation": False,
    }
