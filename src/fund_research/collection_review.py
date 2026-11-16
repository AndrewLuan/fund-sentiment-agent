"""登记前向采集计划和逐基金日审阅结果，保留来源覆盖与有效观点。

CollectionPlanInput 将既有评价计划的一个位置、信息截止、查询槽位和采集方法绑定；
register_collection_plan 使用账本时钟及锁在评价开始前固定内容。每个槽位有独立查询
和审阅上限，相同查询、URL 与文本可以在不同槽位或结果位置重复出现。
CollectionReviewInput 显式声明已审阅的搜索结果位置、缺口及观点标注与基金关系依据；
register_collection_review 检查来源、引用和时序并追加不可变记录。状态分为有观点、
规定范围完成无观点、范围不完整；coverage_complete 独立标示有观点时的缺口。
compare_collection_forecast 只读检查指定前向预测与计划、审阅及截止的记录关系；
复用 Ledger.validate_forecast_dependencies 和 SnapshotInput 核对预测显式引用的快照，
逐标注列出其所在快照及缺失项；快照引用不证明算法实际读取了该特征。
复用 Ledger 的 FileLock、jsonlines、SearchRun、Evidence、Annotation 与评价计划；
CLI 调用本模块。不联网、不训练、不预测、不断言网页真实或人工审阅确实完成。
调用者声明的查询覆盖、关系与语义是研究判断；内容哈希只保证本地身份一致。
"""

from __future__ import annotations

import json
from datetime import date
from hashlib import sha256
from typing import TYPE_CHECKING, Annotated, Literal, Self
from uuid import UUID, uuid4

from pydantic import AwareDatetime, Field, StrictBool, StrictInt, TypeAdapter, model_validator

from .evaluation_plan import EvaluationPlan, _index, _verify_method_identity
from .models import Evidence, Forecast, FundCode, Method, Nonempty, Record, SearchRun
from .sentiment import Annotation, SnapshotInput

if TYPE_CHECKING:
    from .ledger import Ledger


class QuerySlot(Record):
    slot: Nonempty
    query: Nonempty
    max_results: Annotated[StrictInt, Field(ge=1, le=100)]


class CollectionPlanInput(Record):
    evaluation_plan_id: Nonempty
    fund_code: FundCode
    target_nav_date: date
    information_cutoff: AwareDatetime
    collection_method_id: Nonempty
    slots: Annotated[list[QuerySlot], Field(min_length=1)]

    @model_validator(mode="after")
    def unique_slots(self) -> Self:
        if len({slot.slot for slot in self.slots}) != len(self.slots):
            raise ValueError("查询槽位身份不能重复")
        if any(not slot.slot.strip() or not slot.query.strip() for slot in self.slots):
            raise ValueError("槽位和查询不能仅为空白")
        return self


def _identity(request: CollectionPlanInput) -> str:
    data = request.model_dump(mode="json", exclude={"collection_plan_id", "recorded_at"})
    return sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class CollectionPlan(CollectionPlanInput):
    collection_plan_id: Nonempty
    recorded_at: AwareDatetime

    @model_validator(mode="after")
    def identity(self) -> Self:
        if self.collection_plan_id != _identity(self):
            raise ValueError("采集计划内容与身份不一致")
        return self


class ReviewedSlot(Record):
    slot: Nonempty
    search_run_id: UUID
    reviewed_indices: list[Annotated[StrictInt, Field(ge=0)]]

    @model_validator(mode="after")
    def unique_indices(self) -> Self:
        if len(set(self.reviewed_indices)) != len(self.reviewed_indices):
            raise ValueError("同一槽位审阅位置不能重复")
        return self


class ReviewedView(Record):
    annotation_id: Nonempty
    relation_kind: Literal["direct", "index", "industry", "asset", "disclosed_holding"]
    relation_evidence_id: Nonempty
    relation_reason: Nonempty
    quote: Nonempty


class CollectionReviewInput(Record):
    collection_plan_id: Nonempty
    reviewed_slots: list[ReviewedSlot]
    views: list[ReviewedView]
    review_complete: StrictBool
    gaps: list[Nonempty] = Field(default_factory=list)

    @model_validator(mode="after")
    def uniqueness(self) -> Self:
        if len({x.slot for x in self.reviewed_slots}) != len(self.reviewed_slots):
            raise ValueError("一个槽位只能绑定一次检索")
        if len({x.search_run_id for x in self.reviewed_slots}) != len(self.reviewed_slots):
            raise ValueError("一次检索不能重复绑定多个槽位")
        if len({x.annotation_id for x in self.views}) != len(self.views):
            raise ValueError("观点标注不能重复选择")
        if any(not x.strip() for x in self.gaps):
            raise ValueError("缺口说明不能仅为空白")
        if self.review_complete and self.gaps:
            raise ValueError("声明完成时不能同时声明缺口")
        if not self.review_complete and not self.gaps:
            raise ValueError("审阅未完成时须记录缺口")
        return self


class CollectionReview(CollectionReviewInput):
    review_id: UUID
    recorded_at: AwareDatetime
    coverage_complete: StrictBool
    status: Literal["views_present", "reviewed_no_views", "incomplete"]

    @model_validator(mode="after")
    def consistent_status(self) -> Self:
        expected = (
            "views_present"
            if self.views
            else "reviewed_no_views"
            if self.coverage_complete
            else "incomplete"
        )
        if self.status != expected or (self.coverage_complete and not self.review_complete):
            raise ValueError("审阅状态与观点及完成声明不一致")
        return self


def register_collection_plan(store: Ledger, request: CollectionPlanInput) -> CollectionPlan:
    request = CollectionPlanInput.model_validate(request.model_dump())
    with store.lock:
        plans = _index(store._read("evaluation_plans"), EvaluationPlan, "plan_id")
        if request.evaluation_plan_id not in plans:
            raise ValueError("评价计划不存在")
        parent = plans[request.evaluation_plan_id]
        rows = [
            row
            for row in parent.expected_panel
            if (row.fund_code, row.target_nav_date) == (request.fund_code, request.target_nav_date)
        ]
        if len(rows) != 1 or not parent.starts_at < request.information_cutoff <= rows[0].deadline:
            raise ValueError("采集位置或信息截止与评价计划不一致")
        methods = _index(store._read("methods"), Method, "method_id")
        if request.collection_method_id not in methods:
            raise ValueError("采集方法不存在")
        method = methods[request.collection_method_id]
        _verify_method_identity(method)
        now = store.clock()
        if method.recorded_at > now or parent.recorded_at > now:
            raise ValueError("采集方法和评价计划须先登记")
        existing = _index(store._read("collection_plans"), CollectionPlan, "collection_plan_id")
        identity = _identity(request)
        if identity in existing:
            return existing[identity]
        if now >= parent.starts_at:
            raise ValueError("采集计划必须在评价开始前登记")
        item = CollectionPlan(**request.model_dump(), collection_plan_id=identity, recorded_at=now)
        store._append("collection_plans", item.model_dump(mode="json"))
        return item


def register_collection_review(store: Ledger, request: CollectionReviewInput) -> CollectionReview:
    request = CollectionReviewInput.model_validate(request.model_dump())
    with store.lock:
        plans = _index(store._read("collection_plans"), CollectionPlan, "collection_plan_id")
        if request.collection_plan_id not in plans:
            raise ValueError("采集计划不存在")
        plan = plans[request.collection_plan_id]
        now = store.clock()
        if plan.recorded_at > now:
            raise ValueError("采集计划登记时间晚于审阅")
        if now > plan.information_cutoff:
            raise ValueError("审阅记录必须在信息截止前登记")
        runs = _index(store._read("search_runs"), SearchRun, "search_run_id")
        evidence = _index(store._read("evidence"), Evidence, "evidence_id")
        annotations = _index(store._read("annotations"), Annotation, "annotation_id")
        methods = _index(store._read("methods"), Method, "method_id")
        if plan.collection_method_id not in methods:
            raise ValueError("采集方法不存在")
        _verify_method_identity(methods[plan.collection_method_id])
        if methods[plan.collection_method_id].recorded_at > plan.recorded_at:
            raise ValueError("采集方法登记晚于计划")
        slots = {slot.slot: slot for slot in plan.slots}
        selections = {row.slot: row for row in request.reviewed_slots}
        if not set(selections) <= set(slots):
            raise ValueError("审阅包含未计划的槽位")
        complete = request.review_complete and set(selections) == set(slots)
        for name, selection in selections.items():
            if selection.search_run_id not in runs:
                raise ValueError("检索记录不存在")
            run = runs[selection.search_run_id]
            if run.query != slots[name].query or run.started_at < plan.recorded_at:
                raise ValueError("检索查询或开始时间与计划不一致")
            if run.method_id != plan.collection_method_id:
                raise ValueError("检索方法与采集计划不一致")
            if run.recorded_at > now or run.completed_at > plan.information_cutoff:
                raise ValueError("检索记录晚于审阅时间")
            if any(i >= len(run.results) for i in selection.reviewed_indices):
                raise ValueError("审阅结果序号越界")
            required = set(range(min(len(run.results), slots[name].max_results)))
            complete = complete and run.outcome == "completed" and bool(run.raw_response)
            complete = complete and required <= set(selection.reviewed_indices)
        selected_evidence = set()
        for view in request.views:
            if view.annotation_id not in annotations or view.relation_evidence_id not in evidence:
                raise ValueError("观点标注或关联依据不存在")
            annotation = annotations[view.annotation_id]
            if annotation.fund_code != plan.fund_code or annotation.evidence_id not in evidence:
                raise ValueError("观点基金或证据不匹配")
            source = evidence[annotation.evidence_id]
            relation = evidence[view.relation_evidence_id]
            if source.evidence_id in selected_evidence:
                raise ValueError("同一证据只能选择一个观点标注")
            selected_evidence.add(source.evidence_id)
            if (
                source.recorded_at < source.observed_at
                or relation.recorded_at < relation.observed_at
            ):
                raise ValueError("证据登记时间不能早于获取时间")
            if source.search_run_id not in {s.search_run_id for s in selections.values()}:
                raise ValueError("观点须关联本次审阅的检索")
            selection = next(
                s for s in selections.values() if s.search_run_id == source.search_run_id
            )
            if source.search_result_index not in selection.reviewed_indices:
                raise ValueError("观点须来自已审阅的结果位置")
            run = runs[source.search_run_id]
            result = run.results[source.search_result_index]
            if (
                source.url != result.url
                or source.query != run.query
                or source.observed_at < run.completed_at
            ):
                raise ValueError("观点证据与检索结果或获取时间不一致")
            if source.related_funds and plan.fund_code not in source.related_funds:
                raise ValueError("观点证据的基金关联不匹配")
            if view.quote not in source.content:
                raise ValueError("观点原句必须逐字出现在证据中")
            annotation.validate_contexts(source.content)
            if not view.relation_reason.strip():
                raise ValueError("关联依据说明不能为空")
            if annotation.method_id not in methods:
                raise ValueError("观点标注方法不存在")
            _verify_method_identity(methods[annotation.method_id])
            if annotation.recorded_at < max(
                source.observed_at, source.recorded_at, methods[annotation.method_id].recorded_at
            ):
                raise ValueError("观点标注早于其证据或标注方法")
            if (
                max(
                    source.observed_at,
                    source.recorded_at,
                    relation.observed_at,
                    relation.recorded_at,
                    annotation.recorded_at,
                    methods[annotation.method_id].recorded_at,
                )
                > now
            ):
                raise ValueError("观点及关联依据须在审阅前可用")
        status = (
            "views_present" if request.views else "reviewed_no_views" if complete else "incomplete"
        )
        item = CollectionReview(
            **request.model_dump(),
            review_id=uuid4(),
            recorded_at=now,
            coverage_complete=complete,
            status=status,
        )
        store._append("collection_reviews", item.model_dump(mode="json"))
        return item


def compare_collection_forecast(store: Ledger, review_id: UUID, prediction_id: str) -> dict:
    with store.lock:
        reviews = _index(store._read("collection_reviews"), CollectionReview, "review_id")
        forecasts = _index(store._read("predictions"), Forecast, "prediction_id")
        plans = _index(store._read("collection_plans"), CollectionPlan, "collection_plan_id")
        evals = _index(store._read("evaluation_plans"), EvaluationPlan, "plan_id")
        if review_id not in reviews or prediction_id not in forecasts:
            raise ValueError("审阅或预测不存在")
        review = reviews[review_id]
        plan = plans[review.collection_plan_id]
        parent = evals[plan.evaluation_plan_id]
        row = next(
            r
            for r in parent.expected_panel
            if (r.fund_code, r.target_nav_date) == (plan.fund_code, plan.target_nav_date)
        )
        forecast = forecasts[prediction_id]
        annotations = _index(store._read("annotations"), Annotation, "annotation_id")
        expected = {annotations[v.annotation_id].evidence_id for v in review.views}
        selected_ids = {view.annotation_id for view in review.views}
        snapshot_references = {identity: [] for identity in sorted(selected_ids)}
        other_annotations = set()
        if forecast.sentiment_snapshot_ids:
            store.validate_forecast_dependencies([forecast])
            for snapshot_id in forecast.sentiment_snapshot_ids:
                snapshot = store.sentiment_snapshot(snapshot_id)
                recorded_at = TypeAdapter(AwareDatetime).validate_python(snapshot["recorded_at"])
                if recorded_at > forecast.issued_at:
                    raise ValueError("预测引用的舆情快照晚于预测登记时间")
                manifest = snapshot["result"]["manifest"]
                selection = SnapshotInput.model_validate(
                    {key: manifest[key] for key in SnapshotInput.model_fields if key in manifest}
                )
                for annotation_id in selection.annotation_ids:
                    if annotation_id in snapshot_references:
                        snapshot_references[annotation_id].append(snapshot_id)
                    else:
                        other_annotations.add(annotation_id)
        missing_annotations = [key for key, ids in snapshot_references.items() if not ids]
        if not selected_ids:
            membership_status = "no_reviewed_views"
        elif len(missing_annotations) == len(selected_ids):
            membership_status = "none_referenced"
        elif missing_annotations:
            membership_status = "partially_referenced"
        else:
            membership_status = "all_referenced"
        checks = {
            "forward_on_time": forecast.mode == "forward" and not forecast.late,
            "candidate_method": forecast.method_id == parent.candidate_method_id,
            "case": (forecast.fund_code, forecast.base_nav_date, forecast.target_nav_date)
            == (row.fund_code, row.base_nav_date, row.target_nav_date),
            "deadline": forecast.deadline == row.deadline,
            "information_cutoff": forecast.information_cutoff == plan.information_cutoff,
            "review_before_cutoff": review.recorded_at <= forecast.information_cutoff,
            "review_before_issue": review.recorded_at <= forecast.issued_at,
            "view_evidence_included": expected <= set(forecast.evidence_ids),
        }
        return {
            "review_id": str(review_id),
            "prediction_id": prediction_id,
            "aligned": all(checks.values()),
            "aligned_scope": "仅指下列 checks 中的预测字段与证据身份对齐",
            "checks": checks,
            "coverage_complete": review.coverage_complete,
            "status": review.status,
            "scope": "字段与证据身份对齐；不证明标注或快照实际进入预测计算",
            "annotation_snapshots": {
                "status": membership_status,
                "reviewed_annotation_count": len(selected_ids),
                "forecast_snapshot_ids": forecast.sentiment_snapshot_ids,
                "references": snapshot_references,
                "missing_annotation_ids": missing_annotations,
                "other_annotation_ids": sorted(other_annotations),
                "scope": "预测声明快照的标注引用；不证明算法实际读取特征",
            },
        }
