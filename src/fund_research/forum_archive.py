"""将 V2EX 原始主题归档转为有独立时间的候选文本，供既有文本研究入口使用。

topic_events 复用 Pydantic 校验正文和补充，按显式 candidate_fields 或节点发现候选。
默认仍使用标题/正文；可另行排除节点或标题正则命中，不依据补充或收益筛选。
这些规则是候选过滤，不是语义认证；选定主题的正文和补充原文仍完整保留。当前正文
从 last_modified 起假定可用；补充从自身创建与父正文可用时间中的较晚者起算，
防止用后来修改的正文决定更早补充是否入选。last_touched 不参与时间判断。
read_v2ex_events 复用 gzip/json/hashlib 完整读取固定文件，核对哈希、总行数、
逐行结构和归档时间上限；任何失败都抛错，不返回部分集合或静默跳行。
daily_forum_text 用 pandas 按北京时间的可用日聚合，原文、重复和行序保留。
下一自然日12点为显式研究可用时间；无事件日期不创建空行，不前填。
调用者保存真实取得时间、来源版本、协议及返回清单，再冻结与价格相同的样本。
这里只补现有 CSV/标题入口缺少的嵌套补充时间适配；不访问网络、拟合、写文件，
不证明归档曾在历史时点存在，也不把字面候选视为情绪或全网覆盖。
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
from pydantic import BaseModel, ConfigDict, StrictInt, StrictStr, model_validator

EVENT_COLUMNS = [
    "line",
    "raw_line_sha256",
    "topic_id",
    "url",
    "part",
    "part_index",
    "source_created_at",
    "parent_modified_at",
    "assumed_source_available_at",
    "text",
]


class _Supplement(BaseModel):
    model_config = ConfigDict(strict=True)
    created: StrictInt
    content: StrictStr


class _Node(BaseModel):
    model_config = ConfigDict(strict=True)
    name: StrictStr


class _Topic(BaseModel):
    model_config = ConfigDict(strict=True)
    id: StrictInt
    title: StrictStr
    content: StrictStr
    url: StrictStr
    created: StrictInt
    last_modified: StrictInt
    node: _Node
    supplements: list[_Supplement]

    @model_validator(mode="after")
    def chronology(self):
        if self.id <= 0 or self.created <= 0 or self.last_modified < self.created:
            raise ValueError("主题 ID 或正文时间无效")
        if any(item.created < self.created for item in self.supplements):
            raise ValueError("补充不能早于主题创建")
        url = urlparse(self.url)
        if (
            url.scheme not in ("https", "http")
            or url.netloc not in ("v2ex.com", "www.v2ex.com")
            or url.path != f"/t/{self.id}"
            or url.query
            or url.fragment
        ):
            raise ValueError("主题 URL 与 ID 不符")
        return self


def _rules(values: tuple[str, ...]) -> None:
    if not isinstance(values, tuple) or any(type(v) is not str or not v.strip() for v in values):
        raise ValueError("候选规则必须为非空字符串组成的 tuple")


def topic_events(
    row: dict,
    *,
    candidate_nodes: tuple[str, ...],
    candidate_terms: tuple[str, ...],
    candidate_fields: tuple[str, ...] = ("title", "content"),
    excluded_nodes: tuple[str, ...] = (),
    excluded_title_pattern: str | None = None,
) -> list[dict]:
    """验证每个主题；仅选中主题输出正文及补充，不利用补充反选早期正文。"""
    _rules(candidate_nodes)
    _rules(candidate_terms)
    _rules(candidate_fields)
    _rules(excluded_nodes)
    if not candidate_fields or not set(candidate_fields) <= {"title", "content"}:
        raise ValueError("候选字段只允许 title/content，不能使用补充")
    if excluded_title_pattern is not None and (
        type(excluded_title_pattern) is not str or not excluded_title_pattern.strip()
    ):
        raise ValueError("标题排除正则必须为非空字符串或 None")
    exclusion = re.compile(excluded_title_pattern) if excluded_title_pattern is not None else None
    if not candidate_nodes and not candidate_terms:
        raise ValueError("至少指定一个候选规则")
    topic = _Topic.model_validate(row)
    times = [topic.created, topic.last_modified, *(s.created for s in topic.supplements)]
    # 非候选也验证时间可表示性，不能以过滤隐藏损坏行。
    for value in times:
        datetime.fromtimestamp(value, timezone.utc)
    selected = topic.node.name in candidate_nodes or any(
        term in getattr(topic, field) for term in candidate_terms for field in candidate_fields
    )
    if (
        not selected
        or topic.node.name in excluded_nodes
        or (exclusion is not None and exclusion.search(topic.title))
    ):
        return []
    parts = [("main", 0, topic.created, topic.title + "\n" + topic.content)]
    parts.extend(
        ("supplement", i, s.created, s.content) for i, s in enumerate(topic.supplements, 1)
    )
    return [
        {
            "topic_id": topic.id,
            "url": topic.url,
            "part": kind,
            "part_index": index,
            "source_created_at": datetime.fromtimestamp(created, timezone.utc),
            "parent_modified_at": datetime.fromtimestamp(topic.last_modified, timezone.utc),
            "assumed_source_available_at": datetime.fromtimestamp(
                max(created, topic.last_modified), timezone.utc
            ),
            "text": text,
        }
        for kind, index, created, text in parts
    ]


def read_v2ex_events(
    path: Path,
    *,
    expected_sha256: str,
    expected_rows: int,
    archive_at: datetime,
    candidate_nodes: tuple[str, ...],
    candidate_terms: tuple[str, ...],
    temporal_integrity: str,
    candidate_fields: tuple[str, ...] = ("title", "content"),
    excluded_nodes: tuple[str, ...] = (),
    excluded_title_pattern: str | None = None,
    max_line_bytes: int = 16 * 1024 * 1024,
    max_decoded_bytes: int = 4 * 1024**3,
) -> tuple[pd.DataFrame, dict]:
    """完整校验固定 gzip；返回候选事件和来源摘要，失败时不返回部分资料。"""
    if temporal_integrity != "unverified":
        raise ValueError("此入口只接受显式 unverified 档案研究，不接受 challenged/rejected")
    if archive_at.tzinfo is None or archive_at.utcoffset() is None:
        raise ValueError("archive_at 必须有时区")
    for value in (expected_rows, max_line_bytes, max_decoded_bytes):
        if type(value) is not int or value < 1:
            raise ValueError("行数与读取预算必须为正整数")
    _rules(candidate_nodes)
    _rules(candidate_terms)
    rows, decoded, selected, records = 0, 0, 0, []
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
        if actual != expected_sha256:
            raise ValueError("归档 SHA256 不符")
        source.seek(0)
        with gzip.GzipFile(fileobj=source) as stream:
            while raw := stream.readline(max_line_bytes + 1):
                rows += 1
                decoded += len(raw)
                if len(raw) > max_line_bytes or decoded > max_decoded_bytes:
                    raise ValueError(f"归档读取预算超限，行 {rows}")
                row = json.loads(raw)
                events = topic_events(
                    row,
                    candidate_nodes=candidate_nodes,
                    candidate_terms=candidate_terms,
                    candidate_fields=candidate_fields,
                    excluded_nodes=excluded_nodes,
                    excluded_title_pattern=excluded_title_pattern,
                )
                all_times = [
                    row["created"],
                    row["last_modified"],
                    *(s["created"] for s in row["supplements"]),
                ]
                if max(all_times) > archive_at.timestamp():
                    raise ValueError(f"来源时间晚于归档版本，行 {rows}")
                selected += bool(events)
                for event in events:
                    records.append(
                        {"line": rows, "raw_line_sha256": hashlib.sha256(raw).hexdigest(), **event}
                    )
    if rows != expected_rows:
        raise ValueError("归档完整行数不符")
    return pd.DataFrame(records, columns=EVENT_COLUMNS), {
        "source_sha256": actual,
        "source_rows": rows,
        "decoded_bytes": decoded,
        "selected_topics": selected,
        "event_rows": len(records),
        "complete_stream": True,
        "temporal_integrity": temporal_integrity,
        "usage_restriction": "archival_research_only",
        "selection": {
            "candidate_nodes": list(candidate_nodes),
            "candidate_terms": list(candidate_terms),
            "candidate_fields": list(candidate_fields),
            "excluded_nodes": list(excluded_nodes),
            "excluded_title_pattern": excluded_title_pattern,
        },
    }


def daily_forum_text(events: pd.DataFrame) -> pd.DataFrame:
    """聚合适配器产生的事件，不生成无记录日；输出可与价格样本按日期内连接。"""
    columns = [
        "source_date",
        "base_nav_date",
        "assumed_available_at",
        "daily_text",
        "event_count",
        "source_row_present",
    ]
    if set(EVENT_COLUMNS) - set(events.columns):
        raise ValueError("缺少事件来源字段")
    if events.empty:
        return pd.DataFrame(columns=columns)
    frame = events.copy()
    if not frame.text.map(lambda x: isinstance(x, str)).all():
        raise ValueError("事件文本必须为字符串")
    times = frame.assumed_source_available_at
    if not times.map(
        lambda x: isinstance(x, datetime) and x.tzinfo is not None and x.utcoffset() is not None
    ).all():
        raise ValueError("事件时间必须有时区")
    if (frame.line < 1).any() or (frame.part_index < 0).any():
        raise ValueError("无效来源位置")
    frame["source_date"] = (
        pd.to_datetime(times, utc=True)
        .dt.tz_convert("Asia/Shanghai")
        .dt.tz_localize(None)
        .dt.normalize()
    )
    frame = frame.sort_values(["line", "part_index"], kind="stable")
    daily = (
        frame.groupby("source_date", sort=True)
        .agg(daily_text=("text", "\n".join), event_count=("text", "size"))
        .reset_index()
    )
    daily["base_nav_date"] = daily.source_date + pd.Timedelta(days=1)
    daily["assumed_available_at"] = (daily.base_nav_date + pd.Timedelta(hours=12)).dt.tz_localize(
        "Asia/Shanghai"
    )
    daily["source_row_present"] = True
    return daily[columns]
