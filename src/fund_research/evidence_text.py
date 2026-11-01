"""功能概述：为 HTML 舆情片段和帖子字段生成可读文本，保留原始输入及材料层级。

extract_html_evidence 复用 BeautifulSoup 解析 HTML，保留每个 img 的 alt/title/src
和每个链接的文字/href，原行顺序与重复均不删。图片优先显示非空 alt，其次 title，
都没有则显示未知图片占位；这些属性只是来源声明，不表示已看过图片或识别反讽。
代码库关系：供 Codex 整理非 LLM 数据客户端的原始帖子正文，输出可作为 evidence
交接材料；不替代 models.EvidenceInput 的 URL、获取时间、基金关系和来源核验。
extract_post_evidence 适配 text/description/title/truncated 字段，复用 Pydantic 严格
检查字段类型，再分别调用 HTML 解析器。正文不可读时才展示摘要，并明确标记来源；
空正文不能因 truncated=false 被视为全文。保留未知字段和空值，不合并引用者声音。
输入输出与副作用：输入原始 HTML 字符串，返回原文、SHA256、可读文本及媒体/链接
清单；移除 script/style/template 的不可见文本，处理段落换行，不访问链接、不执行
脚本、不做情绪分类、不登记账本。帖子入口接收已解码字典并深拷贝留存，未知字段只
保存不执行；所有正文完整性保持未核验。空材料不制造中性情绪，类型错误直接报告。
"""

from copy import deepcopy
from hashlib import sha256

from bs4 import BeautifulSoup, NavigableString
from pydantic import BaseModel, ConfigDict, StrictBool, StrictStr


def extract_html_evidence(raw_html: str) -> dict:
    if not isinstance(raw_html, str):
        raise ValueError("HTML 必须为原始字符串；未知输入不能填空")
    raw_bytes = raw_html.encode("utf-8", errors="strict")
    soup = BeautifulSoup(raw_html, "html.parser")
    for hidden in soup.find_all(["script", "style", "template"]):
        hidden.decompose()

    images = []
    for node in soup.find_all("img"):
        item = {key: node.get(key) for key in ("alt", "title", "src")}
        images.append(item)
        label = next(
            (item[key].strip() for key in ("alt", "title") if item[key] and item[key].strip()),
            None,
        )
        node.replace_with(NavigableString(label or "[图片：未提供文字说明]"))
    links = [{"text": node.get_text(), "href": node.get("href")} for node in soup.find_all("a")]
    for node in soup.find_all("br"):
        node.replace_with(NavigableString("\n"))
    for node in soup.find_all(["p", "div", "li", "blockquote"]):
        node.append(NavigableString("\n"))
    return {
        "raw_html": raw_html,
        "html_sha256": sha256(raw_bytes).hexdigest(),
        "text": soup.get_text().strip(),
        "images": images,
        "links": links,
        "images_fetched": False,
        "semantic_annotation": False,
    }


class _PostTextFields(BaseModel):
    model_config = ConfigDict(extra="ignore")

    text: StrictStr | None = None
    description: StrictStr | None = None
    title: StrictStr | None = None
    truncated: StrictBool | None = None


def extract_post_evidence(source_record: dict) -> dict:
    """分别保留正文、摘要和标题；展示回退不改变材料来源或认证正文完整性。"""
    if not isinstance(source_record, dict):
        raise ValueError("帖子输入必须为已解码的原始对象")
    fields = _PostTextFields.model_validate(source_record)
    parsed = {
        name: extract_html_evidence(value) if value is not None else None
        for name, value in (
            ("body", fields.text),
            ("description", fields.description),
            ("title", fields.title),
        )
    }
    body_status = (
        "missing"
        if fields.text is None
        else "present"
        if parsed["body"]["text"].strip()
        else "blank"
    )
    selected = next(
        (name for name in ("body", "description") if parsed[name] and parsed[name]["text"].strip()),
        None,
    )
    return {
        "source_record": deepcopy(source_record),
        **parsed,
        "body_status": body_status,
        "selected_text_kind": selected,
        "selected_text": parsed[selected]["text"] if selected else None,
        "source_truncated": fields.truncated,
        "full_text_status": "unverified",
        "semantic_annotation": False,
    }
