"""功能概述：为 HTML 舆情片段生成可读文本，同时保留图片文字与原始输入。

extract_html_evidence 复用 BeautifulSoup 解析 HTML，保留每个 img 的 alt/title/src
和每个链接的文字/href，原行顺序与重复均不删。图片优先显示非空 alt，其次 title，
都没有则显示未知图片占位；这些属性只是来源声明，不表示已看过图片或识别反讽。
代码库关系：供 Codex 整理非 LLM 数据客户端的原始帖子正文，输出可作为 evidence
交接材料；不替代 models.EvidenceInput 的 URL、获取时间、基金关系和来源核验。
输入输出与副作用：输入原始 HTML 字符串，返回原文、SHA256、可读文本及媒体/链接
清单；移除 script/style/template 的不可见文本，处理段落换行，不访问链接、不执行
脚本、不做情绪分类、不登记账本。空或无正文输入保留为空，不制造中性情绪。
"""

from hashlib import sha256

from bs4 import BeautifulSoup, NavigableString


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
