# 功能概述：把当前 Codex 明确选入的舆情标注转换为可追溯数值特征；不检索网页、
# 不调用模型、不训练预测器，也不写账本或输出文件。
# 主要职责：AnnotationInput/Annotation 定义语义、恐慌、相关性及不可回写的标注身份；
# SnapshotInput 定义 CLI 与账本共用的选取条件；build_snapshot 校验引用、版本和时间，
# 返回单行 CSV 文本及 manifest。态度和恐慌可分别显式为 null，但至少一项已知；
# 相关性仍必填。各特征只在自身已知项上等权计算，负面比例以已知 polarity < 0
# 计数，分母不含未知态度；整列未知时 CSV 留空，清单报告各列有效与缺失条数。
# AnnotationContext 保存可选的原句、说话者、对象、期限、条件及表达类型；
# AnnotationInput.validate_contexts 核对原句在绑定证据中出现，不认证其语义归属。
# contexts 缺省为空，保留顺序与重复，不作为额外样本或数值特征；旧记录无需迁移。
# SnapshotInput.feature_set 默认 basic；dispersion 显式增加 polarity_std，复用 pandas
# 总体标准差(ddof=0)描述所选态度的离散程度，已知态度少于两条时留空并说明原因。
# 已知条数仍报告实际输入数；此指标不是独立投资者分歧、估计标准误或预测信号认证。
# relevance 只汇总、不自动筛选或加权；同一证据不能同时选多个 revision，重复内容若
# 属于不同 evidence_id 则全部保留。diagnostics 只描述这批样本，不表示独立信息量。
# 代码库关系：复用 models.Record/Evidence/Method、Pydantic 与 pandas；现有 experiment
# 可以直接读取 CSV 的基金/日期/获取/截止四列及数值列。标注和快照持久化由 ledger/cli
# 负责，方法全文继续由现有 Method 保存。特征方法必须含本文件当前完整文本，防止
# 算法更换后仍使用旧版本登记时间。build_snapshot 仅为验证版本读取自身源文件。
# 输入输出与边界：所有时间带时区；effective observed_at 包括原文获取/登记、语义
# 标注登记和两个方法登记时间，晚于 cutoff 一律拒绝。manifest 的生成时间独立记录，
# recorded_asof_verified 仅验证所提供项目账本时间，不能证明网页内容及历史发布时间
# 真实，也不证明历史预测实际发生。未标注、错基金、引用缺失或输入损坏均明确报错。

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal, Self
from zoneinfo import ZoneInfo

import pandas as pd
from pydantic import AwareDatetime, Field, TypeAdapter, field_validator, model_validator

from .models import Evidence, FundCode, Method, Nonempty, Probability, Record

FEATURE_COLUMNS = ["negative_share", "panic_mean", "polarity_mean", "relevance_mean"]


class AnnotationContext(Record):
    """单段原句对应的人工语境解释；可空字段不由基金、作者或日期自动补齐。"""

    quote: Nonempty
    speaker: Nonempty | None = None
    target: Nonempty | None = None
    horizon: Nonempty | None = None
    condition: Nonempty | None = None
    expression_type: Nonempty | None = None

    @field_validator("quote", "speaker", "target", "horizon", "condition", "expression_type")
    @classmethod
    def meaningful_text(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("语境文字不能仅为空白；未知字段使用 null")
        return value


class AnnotationInput(Record):
    """由 Codex 提供的单条语义标注，身份和登记时间由账本添加。"""

    evidence_id: Nonempty
    fund_code: FundCode
    method_id: Nonempty
    polarity: Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)] | None
    panic_level: Probability | None
    relevance: Probability
    rationale: Nonempty
    contexts: list[AnnotationContext] = Field(default_factory=list)
    supersedes_id: Nonempty | None = None

    def validate_contexts(self, content: str) -> None:
        """仅认证逐字引用存在，不做标准化、去重、语言转换或语义推断。"""
        if any(context.quote not in content for context in self.contexts):
            raise ValueError("标注语境的 quote 必须逐字出现在绑定证据 content 中")

    @model_validator(mode="after")
    def known_signal(self) -> Self:
        if self.polarity is None and self.panic_level is None:
            raise ValueError("polarity 和 panic_level 至少一项已知；均未知时保留证据而不填零标注")
        return self


class Annotation(AnnotationInput):
    annotation_id: Nonempty
    recorded_at: AwareDatetime


class SnapshotInput(Record):
    """显式选择一批标注；不按最新版本、相关度或发布时间隐式选样。"""

    annotation_ids: Annotated[list[Nonempty], Field(min_length=1)]
    fund_code: FundCode
    base_nav_date: date
    cutoff_at: AwareDatetime
    annotation_method_id: Nonempty
    feature_method_id: Nonempty
    feature_set: Literal["basic", "dispersion"] = "basic"

    @model_validator(mode="after")
    def selection(self) -> Self:
        if len(set(self.annotation_ids)) != len(self.annotation_ids):
            raise ValueError("annotation_ids 不能重复")
        if self.cutoff_at.astimezone(ZoneInfo("Asia/Shanghai")).date() < self.base_nav_date:
            raise ValueError("cutoff_at 当地日期不能早于基础净值日期")
        return self


def _index(records: list, field: str) -> dict:
    """身份不唯一时拒绝解析，避免同一 ID 的内容依赖输入顺序。"""
    result = {}
    for record in records:
        identity = getattr(record, field)
        if identity in result:
            raise ValueError(f"{field} 存在重复记录：{identity}")
        result[identity] = record
    return result


def _method_hash(method: Method) -> str:
    """按现有 Ledger.add_method 的身份规则验证所引用方法内容。"""
    identity = method.model_dump(exclude={"method_id", "recorded_at"})
    return sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _check_revision(annotation: Annotation, by_id: dict[str, Annotation]) -> None:
    """核验所选 revision 的祖先身份和时间；历史版本保留但不自动选入。"""
    seen = {annotation.annotation_id}
    current = annotation
    while current.supersedes_id:
        if current.supersedes_id in seen:
            raise ValueError("标注 supersedes_id 形成循环")
        if current.supersedes_id not in by_id:
            raise ValueError(f"被替代标注不存在：{current.supersedes_id}")
        prior = by_id[current.supersedes_id]
        if (prior.evidence_id, prior.fund_code) != (current.evidence_id, current.fund_code):
            raise ValueError("被替代标注必须指向同一证据和基金")
        if prior.recorded_at > current.recorded_at:
            raise ValueError("被替代标注不能晚于当前标注登记时间")
        seen.add(prior.annotation_id)
        current = prior


def build_snapshot(
    annotations: list[Annotation],
    evidence: list[Evidence],
    methods: list[Method],
    *,
    annotation_ids: list[str],
    fund_code: str,
    base_nav_date: date,
    cutoff_at: datetime,
    annotation_method_id: str,
    feature_method_id: str,
    generated_at: datetime,
    feature_set: Literal["basic", "dispersion"] = "basic",
) -> dict:
    """返回 csv/manifest；全部来源在截止时可用，否则拒绝导出历史时点特征。"""
    request = SnapshotInput(
        annotation_ids=annotation_ids,
        fund_code=fund_code,
        base_nav_date=base_nav_date,
        cutoff_at=cutoff_at,
        annotation_method_id=annotation_method_id,
        feature_method_id=feature_method_id,
        feature_set=feature_set,
    )
    generated_at = TypeAdapter(AwareDatetime).validate_python(generated_at)
    if request.cutoff_at > generated_at:
        raise ValueError("cutoff_at 不能晚于 generated_at")

    by_annotation = _index(annotations, "annotation_id")
    by_evidence = _index(evidence, "evidence_id")
    by_method = _index(methods, "method_id")
    referenced_methods = {}
    for role, identity in (
        ("annotation", request.annotation_method_id),
        ("feature", request.feature_method_id),
    ):
        if identity not in by_method:
            raise ValueError(f"{role} 方法不存在：{identity}")
        method = by_method[identity]
        digest = _method_hash(method)
        if digest != identity:
            raise ValueError(f"{role} 方法内容与 method_id 哈希不符")
        referenced_methods[role] = method

    source_bytes = Path(__file__).read_bytes()
    source_text = source_bytes.decode("utf-8")
    if source_text not in referenced_methods["feature"].files.values():
        raise ValueError("特征方法必须包含当前 sentiment.py 的完整文本")

    selected = []
    sources = []
    seen_evidence = set()
    for identity in sorted(request.annotation_ids):
        if identity not in by_annotation:
            raise ValueError(f"标注不存在：{identity}")
        annotation = by_annotation[identity]
        if annotation.fund_code != request.fund_code:
            raise ValueError("所选标注基金与请求基金不一致")
        if annotation.method_id != request.annotation_method_id:
            raise ValueError("所选标注必须使用同一指定标注方法")
        if annotation.evidence_id in seen_evidence:
            raise ValueError("同一证据只能选择一个标注 revision")
        if annotation.evidence_id not in by_evidence:
            raise ValueError(f"证据不存在：{annotation.evidence_id}")
        item = by_evidence[annotation.evidence_id]
        annotation.validate_contexts(item.content)
        if item.related_funds and request.fund_code not in item.related_funds:
            raise ValueError("证据相关基金列表不包含请求基金")
        if annotation.recorded_at < max(
            item.observed_at, item.recorded_at, referenced_methods["annotation"].recorded_at
        ):
            raise ValueError("标注登记时间不能早于证据获取、登记或标注方法登记时间")
        _check_revision(annotation, by_annotation)
        selected.append(annotation)
        sources.append(item)
        seen_evidence.add(item.evidence_id)

    latest_observed = max(item.observed_at for item in sources)
    latest_evidence_recorded = max(item.recorded_at for item in sources)
    latest_annotated = max(item.recorded_at for item in selected)
    effective_observed = max(
        latest_observed,
        latest_evidence_recorded,
        latest_annotated,
        *(method.recorded_at for method in referenced_methods.values()),
    )
    if effective_observed > request.cutoff_at:
        raise ValueError("证据、标注或方法在 cutoff_at 之后取得或登记，不能作为当时特征")

    values = pd.DataFrame(
        [item.model_dump(include={"polarity", "panic_level", "relevance"}) for item in selected],
        dtype=float,
    )
    known = values.count()
    feature_known_counts = {
        "negative_share": int(known["polarity"]),
        "panic_mean": int(known["panic_level"]),
        "polarity_mean": int(known["polarity"]),
        "relevance_mean": int(known["relevance"]),
    }
    row = {
        "fund_code": request.fund_code,
        "base_nav_date": request.base_nav_date.isoformat(),
        "observed_at": _iso(effective_observed),
        "cutoff_at": _iso(request.cutoff_at),
        "negative_share": (
            float((values["polarity"].dropna() < 0).mean()) if known["polarity"] else None
        ),
        "panic_mean": float(values["panic_level"].mean()) if known["panic_level"] else None,
        "polarity_mean": float(values["polarity"].mean()) if known["polarity"] else None,
        "relevance_mean": float(values["relevance"].mean()),
    }
    feature_columns = FEATURE_COLUMNS.copy()
    if request.feature_set == "dispersion":
        feature_columns.append("polarity_std")
        feature_known_counts["polarity_std"] = int(known["polarity"])
        row["polarity_std"] = (
            float(values["polarity"].dropna().std(ddof=0)) if known["polarity"] >= 2 else None
        )
    csv = pd.DataFrame([row]).to_csv(index=False, lineterminator="\n")
    domains = sorted({item.url.host for item in sources if item.url.host})
    queries = sorted({item.query for item in sources})
    manifest = {
        "schema_version": 1,
        "fund_code": request.fund_code,
        "base_nav_date": request.base_nav_date.isoformat(),
        "cutoff_at": _iso(request.cutoff_at),
        "observed_at": _iso(effective_observed),
        "generated_at": _iso(generated_at),
        "asof_status": "recorded_asof_verified",
        "asof_note": "仅核验项目账本的获取和登记时间，不证明网页内容或历史发布时间真实，也不证明历史预测实际发生。",
        "annotation_ids": [item.annotation_id for item in selected],
        "evidence_ids": [item.evidence_id for item in sources],
        "annotation_method_id": request.annotation_method_id,
        "feature_method_id": request.feature_method_id,
        "methods": {
            role: {
                "method_id": method.method_id,
                "snapshot_sha256": _method_hash(method),
                "recorded_at": _iso(method.recorded_at),
                "files_sha256": {
                    name: sha256(text.encode("utf-8")).hexdigest()
                    for name, text in method.files.items()
                },
            }
            for role, method in referenced_methods.items()
        },
        "code_sha256": sha256(source_bytes).hexdigest(),
        "csv_sha256": sha256(csv.encode("utf-8")).hexdigest(),
        "feature_columns": feature_columns,
        "latest_source_observed_at": _iso(latest_observed),
        "latest_source_recorded_at": _iso(latest_evidence_recorded),
        "latest_annotation_recorded_at": _iso(latest_annotated),
        "diagnostics": {
            "annotation_count": len(selected),
            "feature_known_counts": feature_known_counts,
            "feature_missing_counts": {
                name: len(selected) - count for name, count in feature_known_counts.items()
            },
            "evidence_count": len(sources),
            "domain_count": len(domains),
            "domains": domains,
            "distinct_query_strings": queries,
            "distinct_query_string_count": len(queries),
            "note": "表达和来源数量不是独立证据数；不同查询字符串数量不是查询执行次数，也不代表全网覆盖。重复内容保留，这些诊断字段不默认入模。",
        },
    }
    if request.feature_set == "dispersion":
        manifest["feature_set"] = request.feature_set
        manifest["feature_parameters"] = {"polarity_std": {"ddof": 0, "min_known": 2}}
        manifest["diagnostics"]["insufficient_feature_values"] = (
            ["polarity_std"] if known["polarity"] < 2 else []
        )
    return {"csv": csv, "manifest": manifest}
