# 功能：把 CMIN 原始标题连接到调用者声明的基金持仓子集，只返回文本交接及来源。
# TitleLink/TitleSubset 保存明确证券/文件关系、范围引用和映射可用时间；不猜名称或权重。
# link_cmin_titles 复用 titles._checked_archive、exposure 整快照选择和档案时间规则；
# 快照、映射、标题分别过截止检查；实体归属质疑独立于时间判断，整次连接拒绝。
# 缺失/晚到直接报错，不退旧快照或把未知填空；不自动识别或修复错误映射。
# 使用 pandas isin 选择原行，关联边不会复制标题；不同原始行的同文重复和原顺序保留。
# 只有完整声明子集在有效日历内零记录才输出空文本，不表示全基金或全网无新闻。
# 返回 rows DataFrame 和 provenance；不修改输入、不读取任何持仓/映射引用，无网络、
# 训练、账本或导出。除读取本模块及直接复用模块的源码计算指纹外，无文件读取副作用。
# 所有结果仅限档案研究；选择成功、调用者声明和本地哈希都不认证历史版本或实体真实性。

import hashlib
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import AwareDatetime, Field, TypeAdapter

from . import experiment, exposure, titles
from .models import Nonempty, Record, TemporalIntegrity, check_temporal_integrity

ROW_ID = ["source_sha256", "repository_path", "excel_row"]
OUTPUT_COLUMNS = [
    "fund_code",
    "base_nav_date",
    "cutoff_at",
    "snapshot_id",
    "holdings_ref",
    "scope_ref",
    "source_date",
    "title_assumed_available_at",
    "daily_text",
    "title_count",
    "source_row_present",
    "source_row_refs",
]


class TitleLink(Record):
    """明确的证券/原始文件关系；引用只保留，不由此认证实体。"""

    security_ref: Nonempty
    repository_path: Nonempty


class TitleSubset(Record):
    """一份快照的一份有界子集声明；首版不接受未知、失败或空关系。"""

    snapshot_id: Nonempty
    scope_status: Literal["declared_subset"]
    scope_ref: Nonempty
    mapping_available_at: AwareDatetime
    links: list[TitleLink] = Field(min_length=1)
    entity_mapping_status: Literal["unverified", "challenged", "rejected"] = "unverified"
    entity_mapping_reason: str = ""
    temporal_integrity: TemporalIntegrity = Field(default_factory=TemporalIntegrity)


def link_cmin_titles(
    archive: dict,
    requests: list[exposure.ExposureRequest | dict],
    snapshots: list[exposure.HoldingsSnapshot | dict],
    subsets: list[TitleSubset | dict],
    *,
    title_availability: dict,
) -> dict:
    """按原请求顺序返回声明子集文本；所有前置检查完成后才聚合原始行。"""
    raw, audit = titles._checked_archive(archive)
    queries = TypeAdapter(list[exposure.ExposureRequest]).validate_python(requests)
    versions = TypeAdapter(list[exposure.HoldingsSnapshot]).validate_python(snapshots)
    scopes = TypeAdapter(list[TitleSubset]).validate_python(subsets)
    for scope in scopes:
        if scope.entity_mapping_status != "unverified":
            raise ValueError(
                f"{scope.snapshot_id} 实体映射 {scope.entity_mapping_status} 阻止连接: "
                f"{scope.entity_mapping_reason}; scope_ref={scope.scope_ref}"
            )
    scope_records = [item.model_dump(mode="json") for item in scopes]
    check_temporal_integrity(scope_records, location="subsets")
    selections = exposure.select_holdings_snapshots(queries, versions)
    version_by_id = {item.snapshot_id: item for item in versions}
    scope_by_id = {item.snapshot_id: item for item in scopes}
    if len(scope_by_id) != len(scopes):
        raise ValueError("每个 snapshot_id 只能有一份子集声明")
    if set(scope_by_id) - set(version_by_id):
        raise ValueError("子集声明引用未知 snapshot_id")
    source_hashes = {
        item["source"]["repository_path"]: item["source"]["sha256"].lower()
        for item in audit["files"]
    }
    if raw.duplicated(ROW_ID).any():
        raise ValueError("标题原始行身份重复，不能去重后继续")
    if not raw["source_sha256"].eq(raw["repository_path"].map(source_hashes)).all():
        raise ValueError("标题原始行文件/摘要与 archive 文件清单不符")
    for scope in scopes:
        if any(link.repository_path not in source_hashes for link in scope.links):
            raise ValueError(f"{scope.snapshot_id} 子集声明的文件不在完整 archive 中")

    normalized = {
        "requests": [item.model_dump(mode="json") for item in queries],
        "snapshots": [item.model_dump(mode="json") for item in versions],
        "subsets": scope_records,
    }
    provenance = {
        "kind": "historical_archive",
        "retrieved_at": max(
            pd.Timestamp(item["source"]["retrieved_at"]) for item in audit["files"]
        ).isoformat(),
        "availability_assumption": title_availability,
        "usage_restriction": "archival_research_only",
        "point_in_time_status": "historical_assumptions_unverified",
        "manifest": {
            "title_archive_audit": audit,
            **normalized,
            "normalized_input_sha256": {
                name: titles._json_hash(value) for name, value in normalized.items()
            },
            "code_sha256": {
                Path(module.__file__).name: hashlib.sha256(
                    Path(module.__file__).read_bytes()
                ).hexdigest()
                for module in (exposure, titles, experiment)
            },
            "subset_semantics": "caller-declared subset only; no full-portfolio or entity certification",
            "duplicate_policy": "retain original rows/order; relation edges select by membership without multiplying rows",
            "empty_day": "zero archived rows in the complete declared subset, not no news on the web",
            "source_row_present": "prepared calendar row for a complete declared subset, including zero-title days",
            "time_rule": "snapshot, mapping and assumed title availability must each be <= cutoff_at",
            "retrieval_note": "retrieved_at is the latest actual title-file retrieval; mapping assumptions remain in scope_ref",
        },
    }
    provenance["manifest"]["code_sha256"]["title_links.py"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    assumption = experiment._archive_context(provenance)
    provenance["availability_assumption"] = assumption
    prepared = []
    for selection, query in zip(selections, queries, strict=True):
        identity = selection["snapshot_id"]
        key = f"{query.fund_code}/{query.base_nav_date}"
        if identity is None or identity not in scope_by_id:
            raise ValueError(f"{key} 缺少可用快照或明确子集声明，不能填空或回退")
        scope = scope_by_id[identity]
        cutoff = pd.Timestamp(query.cutoff_at).tz_convert("UTC")
        if pd.Timestamp(version_by_id[identity].available_at).tz_convert("UTC") > cutoff:
            raise ValueError(f"{key} 快照晚于截止时间")
        if pd.Timestamp(scope.mapping_available_at).tz_convert("UTC") > cutoff:
            raise ValueError(f"{key} 映射晚于截止时间")
        base = pd.Timestamp(query.base_nav_date)
        source_date = base - pd.Timedelta(assumption["lag_calendar_days"], unit="D")
        calendar = audit["declared_calendar"]
        if not pd.Timestamp(calendar["start"]) <= source_date <= pd.Timestamp(calendar["end"]):
            raise ValueError(f"{key} 标题 source_date 超出归档声明日历")
        available = base.tz_localize(assumption["timezone"]) + pd.Timedelta(
            assumption["available_hour"], unit="h"
        )
        if available.tz_convert("UTC") > cutoff:
            raise ValueError(f"{key} 标题假定可用时间晚于截止时间")
        prepared.append((selection, scope, base, source_date, available))

    result = []
    for selection, scope, base, source_date, available in prepared:
        selected = raw.loc[
            raw["source_date"].eq(source_date)
            & raw["repository_path"].isin([link.repository_path for link in scope.links])
        ]
        result.append(
            {
                **selection,
                "base_nav_date": base,
                "scope_ref": scope.scope_ref,
                "source_date": source_date,
                "title_assumed_available_at": available,
                "daily_text": selected["title"].str.cat(sep="\n"),
                "title_count": len(selected),
                "source_row_present": True,
                "source_row_refs": selected[ROW_ID].to_dict("records"),
            }
        )
    return {"rows": pd.DataFrame(result, columns=OUTPUT_COLUMNS), "provenance": provenance}
