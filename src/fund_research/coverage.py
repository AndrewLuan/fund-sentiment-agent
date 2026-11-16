"""汇总账本中实际选入的证据，帮助 Codex 选择后续小批次来源。

CoverageRequest 固定带时区的可用截止、可选采集起点、显式基金标签及证据ID清单。
显式ID必须非空、唯一且存在于输入；它与时间和基金筛选取交集，不绕过截止。
summarize_evidence_coverage 复用 Evidence/Pydantic 校验，按获取与登记时间选取，
用 pandas 分组及计数展示来源、材料层级、已声明账号和来源ID；不删除重复证据。
账号及来源ID按 URL host 分域，仅统计调用者已提供字段，名字不作为账号身份。
原始 source_times 不提升为 published_at；采集窗口不等于帖子发布时间窗口。
source_representation_counts 单独展示工具声明的重写摘要及未声明项；未声明不证明原文。
输入列表的规范化 JSON 哈希和选中证据ID随结果保留。重复 evidence_id 拒绝，
但不同 evidence_id 的相同正文、来源ID或URL全部保留，不认证独立人群或完整性。
本模块无网络、账本写入、训练与语义推断；cli 的 evidence-coverage 使用此入口。
SearchCoverageRequest 与 summarize_search_coverage 为检索账本提供同类只读概览，
按完成和登记时间、显式调用ID选取；返回每次原查询、参数、状态与URL域名计数。
_search_hosts 使用 pandas 汇总结果条目及涉及调用数，重复URL仍计为多个返回条目。
不从查询文字猜平台、不把URL结果当作可读正文；无结果和失败调用仍列在报告中。
"""

import json
from datetime import datetime
from hashlib import sha256
from typing import Annotated, Self
from uuid import UUID

import pandas as pd
from pydantic import AwareDatetime, Field, TypeAdapter, model_validator

from .models import Evidence, FundCode, Nonempty, Record, SearchRun


class CoverageRequest(Record):
    as_of: AwareDatetime
    observed_since: AwareDatetime | None = None
    fund_code: FundCode | None = None
    evidence_ids: Annotated[list[Nonempty], Field(min_length=1)] | None = None

    @model_validator(mode="after")
    def interval(self) -> Self:
        if self.observed_since is not None and self.observed_since > self.as_of:
            raise ValueError("observed_since 不能晚于 as_of")
        if self.evidence_ids is not None and len(self.evidence_ids) != len(set(self.evidence_ids)):
            raise ValueError("evidence_ids 不能重复；不同证据ID的重复内容仍保留")
        return self


class SearchCoverageRequest(Record):
    as_of: AwareDatetime
    completed_since: AwareDatetime | None = None
    search_run_ids: Annotated[list[UUID], Field(min_length=1)] | None = None

    @model_validator(mode="after")
    def interval(self) -> Self:
        if self.completed_since is not None and self.completed_since > self.as_of:
            raise ValueError("completed_since 不能晚于 as_of")
        if self.search_run_ids is not None and len(self.search_run_ids) != len(
            set(self.search_run_ids)
        ):
            raise ValueError("search_run_ids 不能重复；不同调用中的重复结果仍保留")
        return self


def _search_hosts(frame: pd.DataFrame) -> list[dict]:
    """按精确URL域名计数；调用ID去重只用于涉及调用数，不删除任何结果条目。"""
    return [
        {
            "source_host": host,
            "result_entries": len(group),
            "search_runs": int(group.search_run_id.nunique()),
        }
        for host, group in frame.groupby("source_host", sort=True)
    ]


def summarize_search_coverage(
    records: list[SearchRun | dict],
    *,
    as_of: datetime | str,
    completed_since: datetime | str | None = None,
    search_run_ids: list[str | UUID] | None = None,
) -> dict:
    """汇总实际登记的检索返回范围，保留失败、空结果及原查询参数，不推断正文覆盖。"""
    request = SearchCoverageRequest(
        as_of=as_of, completed_since=completed_since, search_run_ids=search_run_ids
    )
    runs = TypeAdapter(list[SearchRun]).validate_python(records)
    ids = [run.search_run_id for run in runs]
    if len(ids) != len(set(ids)):
        raise ValueError("输入 search_run_id 不能重复")
    requested = set(request.search_run_ids) if request.search_run_ids is not None else None
    if requested is not None and (missing := requested - set(ids)):
        raise ValueError(f"请求的检索ID不存在：{', '.join(sorted(str(x) for x in missing))}")
    selected = [
        run
        for run in runs
        if run.completed_at <= request.as_of
        and run.recorded_at <= request.as_of
        and (request.completed_since is None or run.completed_at >= request.completed_since)
        and (requested is None or run.search_run_id in requested)
    ]
    frame = pd.DataFrame(
        [
            {"search_run_id": str(run.search_run_id), "source_host": result.url.host}
            for run in selected
            for result in run.results
        ],
        columns=["search_run_id", "source_host"],
    )
    normalized = [run.model_dump(mode="json") for run in runs]
    return {
        "selection": request.model_dump(mode="json"),
        "input_records": len(runs),
        "excluded_records": len(runs) - len(selected),
        "input_records_sha256": sha256(
            json.dumps(normalized, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest(),
        "hash_scope": "All normalized SearchRun records in input order, not ledger file bytes",
        "selected_search_run_ids": [str(run.search_run_id) for run in selected],
        "summary": {
            "search_runs": len(selected),
            "result_entries": len(frame),
            "runs_without_results": sum(not run.results for run in selected),
            "runs_with_raw_response": sum(run.raw_response is not None for run in selected),
            "outcomes": {
                state: sum(run.outcome == state for run in selected)
                for state in ["completed", "partial", "failed"]
            },
        },
        "by_source_host": _search_hosts(frame),
        "runs": [
            {
                "search_run_id": str(run.search_run_id),
                "provider": run.provider,
                "query": run.query,
                "parameters": run.model_dump(mode="json", include={"parameters"})["parameters"],
                "started_at": run.started_at.isoformat(),
                "completed_at": run.completed_at.isoformat(),
                "recorded_at": run.recorded_at.isoformat(),
                "method_id": run.method_id,
                "outcome": run.outcome,
                "error": run.error,
                "raw_response_sha256": run.raw_response_sha256,
                "result_entries": len(run.results),
                "by_source_host": _search_hosts(
                    frame.loc[frame.search_run_id == str(run.search_run_id)]
                ),
            }
            for run in selected
        ],
        "interpretation": [
            "Result entries are caller-recorded URLs, not verified readable pages, people or relevant discussions.",
            "Queries and parameters are preserved without inferring requested platforms or per-query results.",
            "Exact URL hosts remain separate; platform ownership and independent audiences are not inferred.",
            "Repeated result entries and empty or failed calls are retained; outcomes describe calls, not each URL.",
            "The completion window is not a source publication window; explicit IDs intersect time filters.",
            "Raw response presence does not certify result-list completeness; use inspect-web-response when applicable.",
        ],
    }


def _summary(frame: pd.DataFrame, observed_since: datetime | None) -> dict:
    """统计已选记录；去重仅用于描述声明键数量，不修改证据选择。"""
    authors = frame[["source_host", "author_id"]].dropna()
    sources = frame[["source_host", "source_record_id"]].dropna()
    published = pd.to_datetime(frame["published_at"], utc=True)
    return {
        "evidence_records": len(frame),
        "content_scopes": {
            str(k): int(v) for k, v in frame.groupby("content_scope").size().items()
        },
        "source_representation_counts": {
            str(k): int(v) for k, v in frame.groupby("source_representation").size().items()
        },
        "source_kinds": {str(k): int(v) for k, v in frame.groupby("source_kind").size().items()},
        "declared_account_keys": len(authors.drop_duplicates()),
        "records_without_account_id": len(frame) - len(authors),
        "declared_source_record_keys": len(sources.drop_duplicates()),
        "repeated_source_record_entries": len(sources) - len(sources.drop_duplicates()),
        "records_without_source_record_id": len(frame) - len(sources),
        "known_published_at_records": int(published.notna().sum()),
        "unknown_published_at_records": int(published.isna().sum()),
        "published_before_observed_since_records": (
            int((published < observed_since).sum()) if observed_since is not None else None
        ),
    }


def summarize_evidence_coverage(
    records: list[Evidence | dict],
    *,
    as_of: datetime | str,
    observed_since: datetime | str | None = None,
    fund_code: str | None = None,
    evidence_ids: list[str] | None = None,
) -> dict:
    """返回全部合格证据ID及分域计数；基金筛选仅使用 related_funds 显式标签。"""
    request = CoverageRequest(
        as_of=as_of, observed_since=observed_since, fund_code=fund_code, evidence_ids=evidence_ids
    )
    evidence = TypeAdapter(list[Evidence]).validate_python(records)
    ids = [e.evidence_id for e in evidence]
    if len(ids) != len(set(ids)):
        raise ValueError("evidence_id 不能重复；不同证据ID的重复内容仍保留")
    requested_ids = set(request.evidence_ids) if request.evidence_ids is not None else None
    if requested_ids is not None and (missing := requested_ids - set(ids)):
        raise ValueError(f"请求的证据ID不存在：{', '.join(sorted(missing))}")
    selected = [
        e
        for e in evidence
        if e.observed_at <= request.as_of
        and e.recorded_at <= request.as_of
        and (request.observed_since is None or e.observed_at >= request.observed_since)
        and (request.fund_code is None or request.fund_code in e.related_funds)
        and (requested_ids is None or e.evidence_id in requested_ids)
    ]
    rows = []
    for e in selected:
        provenance = e.provenance
        author_id = provenance.author.source_id if provenance and provenance.author else None
        source_id = provenance.source_record_id if provenance else None
        rows.append(
            {
                "source_host": e.url.host,
                "author_id": author_id if author_id and author_id.strip() else None,
                "source_record_id": source_id if source_id and source_id.strip() else None,
                "content_scope": provenance.content_scope if provenance else "unknown",
                "source_representation": (
                    provenance.source_representation.kind
                    if provenance and provenance.source_representation
                    else "not_declared"
                ),
                "source_kind": e.source_kind,
                "published_at": e.published_at,
            }
        )
    frame = pd.DataFrame(
        rows,
        columns=[
            "source_host",
            "author_id",
            "source_record_id",
            "content_scope",
            "source_representation",
            "source_kind",
            "published_at",
        ],
    )
    normalized = [e.model_dump(mode="json") for e in evidence]
    return {
        "selection": request.model_dump(mode="json"),
        "input_records": len(evidence),
        "excluded_records": len(evidence) - len(selected),
        "input_records_sha256": sha256(
            json.dumps(normalized, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest(),
        "hash_scope": "All normalized Evidence records in input order, not ledger file bytes",
        "selected_evidence_ids": [e.evidence_id for e in selected],
        "summary": _summary(frame, request.observed_since),
        "by_source_host": [
            {"source_host": host, **_summary(group, request.observed_since)}
            for host, group in frame.groupby("source_host", sort=True)
        ],
        "interpretation": [
            "Counts describe selected evidence, not independent people or whole-market coverage.",
            "Account and source keys are declared IDs scoped by exact URL host; names do not merge identities.",
            "Repeated evidence is retained; a repeated source key does not prove identical text.",
            "The observation window is not a publication window; raw source_times remain uninterpreted.",
            "Representation counts describe tool declarations; not_declared does not certify original text.",
            "Fund selection uses explicit related_funds only; omitted tags do not establish irrelevance.",
            "Explicit evidence IDs intersect time and fund filters; selected IDs retain input order.",
        ],
    }
