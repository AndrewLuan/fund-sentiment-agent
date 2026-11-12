"""事前登记基金预测评估计划，并复用账本与现有比较器作本地一致性评审。

EvaluationPlanInput固定方法身份、开始时间、基金日期面板、对齐与Brier改善门槛；
EvaluationPlan增加内容哈希及账本登记时刻，读取时重算身份并核对登记先于开始。
开始与截止统一为UTC，面板及依赖身份按固定顺序保存；依赖方法和舆情快照时序在预测时刻核对。
register_plan在Ledger的同一FileLock内检查已有计划、方法和预测，最后采样时钟
后追加evaluation_plans；相同请求返回原记录，历史窗口与已有预测位置拒绝新登记。
review_plan持同一可重入锁读取计划、方法、证据、预测和最新结算，核对方法内容身份、
证据时间、归档行情字节与可用截止，复用Ledger的舆情快照依赖校验和forecast_report。
compare_forecast_cases承担面板覆盖及日期等权评分；完整准时面板才比较预定门槛。
重叠计划全部列出，结算更正形成新的当前投影；规则满足表示声明条件满足，采用决定
仍由后续研究流程处理。CLI通过Ledger入口使用本模块；没有网络、训练、订单或日程操作。
本地一致性校验描述当前账本及归档，原站真实性和方法实际执行过程需各自证据支持。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from typing import TYPE_CHECKING, Annotated, Literal, Self
from zoneinfo import ZoneInfo

import pandas as pd
from pydantic import AwareDatetime, Field, field_validator, model_validator

from .forecast_comparison import _ExpectedCase, compare_forecast_cases
from .models import Evidence, Forecast, Method, Nonempty, Outcome, Record

if TYPE_CHECKING:
    from .ledger import Ledger

_SHANGHAI = ZoneInfo("Asia/Shanghai")


class EvaluationPlanInput(Record):
    name: Nonempty
    hypothesis: Nonempty
    candidate_method_id: Nonempty
    reference_method_id: Nonempty
    dependency_method_ids: list[Nonempty] = Field(default_factory=list)
    starts_at: AwareDatetime
    expected_panel: Annotated[list[_ExpectedCase], Field(min_length=1)]
    alignment: Literal["strict", "same_deadline"] = "strict"
    primary_metric: Literal["brier_score"] = "brier_score"
    target: Literal["official_unit_nav_return"] = "official_unit_nav_return"
    minimum_brier_improvement: Annotated[float, Field(gt=0, le=1)]

    @field_validator("minimum_brier_improvement", mode="before")
    @classmethod
    def numeric_threshold(cls, value):
        if isinstance(value, bool):
            raise ValueError("改善门槛必须为正数")
        return value

    @field_validator("expected_panel")
    @classmethod
    def unique_panel(cls, rows):
        keys = {(row.fund_code, row.target_nav_date) for row in rows}
        if len(keys) != len(rows):
            raise ValueError("面板含重复基金目标日")
        normalized = [
            row.model_copy(update={"deadline": row.deadline.astimezone(timezone.utc)})
            for row in rows
        ]
        return sorted(normalized, key=lambda row: (row.target_nav_date, row.fund_code))

    @field_validator("starts_at")
    @classmethod
    def utc_start(cls, value):
        return value.astimezone(timezone.utc)

    @field_validator("dependency_method_ids")
    @classmethod
    def ordered_dependencies(cls, values):
        if len(values) != len(set(values)):
            raise ValueError("计划依赖方法不能重复")
        return sorted(values)

    @model_validator(mode="after")
    def temporal_scope(self) -> Self:
        if self.candidate_method_id == self.reference_method_id:
            raise ValueError("计划必须指定两个不同方法")
        for row in self.expected_panel:
            deadline_day = row.deadline.astimezone(_SHANGHAI).date()
            if row.deadline <= self.starts_at:
                raise ValueError("计划开始必须早于每个提交截止")
            if not row.base_nav_date <= deadline_day < row.target_nav_date:
                raise ValueError("上海时间截止日期须处于基准日至目标日前一日")
        return self


def plan_identity(request: EvaluationPlanInput) -> str:
    """按规范化请求内容计算身份，登记时刻独立由账本赋值。"""
    payload = request.model_dump(mode="json", exclude={"plan_id", "recorded_at"})
    return sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class EvaluationPlan(EvaluationPlanInput):
    plan_id: Nonempty
    recorded_at: AwareDatetime

    @model_validator(mode="after")
    def identity_and_registration(self) -> Self:
        if self.plan_id != plan_identity(self):
            raise ValueError("评估计划内容与身份哈希不一致")
        if self.recorded_at >= self.starts_at:
            raise ValueError("评估计划须在开始前登记")
        return self


def _index(rows, model, key):
    """校验记录并拒绝重复身份，防止字典覆盖隐藏账本损坏。"""
    parsed = [model.model_validate(row) for row in rows]
    result = {getattr(row, key): row for row in parsed}
    if len(result) != len(parsed):
        raise ValueError(f"账本含重复 {key}")
    return result


def _verify_method_identity(method: Method) -> None:
    """沿用Ledger.add_method的内容身份算法核对实际依赖方法。"""
    identity = method.model_dump(include={"name", "hypothesis", "files", "parent_method_id"})
    actual = sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if actual != method.method_id or not method.files or not all(method.files.values()):
        raise ValueError("方法内容与身份哈希不一致")


def _plan_methods(store: Ledger, plan, at: datetime) -> dict[str, Method]:
    methods = _index(store._read("methods"), Method, "method_id")
    for key in (plan.candidate_method_id, plan.reference_method_id, *plan.dependency_method_ids):
        if key not in methods:
            raise ValueError("计划引用的方法不存在")
        method = methods[key]
        _verify_method_identity(method)
        if method.recorded_at > at:
            raise ValueError("方法须在计划登记前或同时登记")
    return methods


def register_plan(store: Ledger, request: EvaluationPlanInput) -> EvaluationPlan:
    """在同一账本锁下登记未来计划；过期的相同请求仍返回原记录。"""
    request = EvaluationPlanInput.model_validate(request.model_dump())
    identity = plan_identity(request)
    with store.lock:
        plans = _index(store._read("evaluation_plans"), EvaluationPlan, "plan_id")
        if identity in plans:
            existing = plans[identity]
            _plan_methods(store, existing, existing.recorded_at)
            return existing
        keys = {(row.fund_code, row.target_nav_date) for row in request.expected_panel}
        forecasts = _index(store._read("predictions"), Forecast, "prediction_id")
        if any((row.fund_code, row.target_nav_date) in keys for row in forecasts.values()):
            raise ValueError("计划位置已有预测，须选择未来的新评价范围")
        methods = _plan_methods(store, request, store.clock())
        now = store.clock()
        if any(
            methods[key].recorded_at > now
            for key in (
                request.candidate_method_id,
                request.reference_method_id,
                *request.dependency_method_ids,
            )
        ):
            raise ValueError("方法须在计划登记前或同时登记")
        if now >= request.starts_at or any(
            day <= now.astimezone(_SHANGHAI).date() for _, day in keys
        ):
            raise ValueError("评估计划须在开始前登记且目标晚于上海登记日期")
        plan = EvaluationPlan(**request.model_dump(), plan_id=identity, recorded_at=now)
        store._append("evaluation_plans", plan.model_dump(mode="json"))
        return plan


def _audit_forecasts(store: Ledger, plan, report, methods, now) -> None:
    """核对计划方法的前向记录及已有归档；复用净值与舆情依赖校验。"""
    from .ledger import validate_history

    evidence = _index(store._read("evidence"), Evidence, "evidence_id")
    keys = {(row.fund_code, row.target_nav_date) for row in plan.expected_panel}
    histories = {}
    for case in report["cases"]:
        forecast = Forecast.model_validate(case["forecast"])
        if (
            (forecast.fund_code, forecast.target_nav_date) not in keys
            or forecast.method_id not in {plan.candidate_method_id, plan.reference_method_id}
            or forecast.mode != "forward"
        ):
            continue
        if not plan.starts_at <= forecast.issued_at <= now:
            raise ValueError("计划预测登记时刻不在已开始的评估范围")
        if forecast.target_nav_date <= forecast.issued_at.astimezone(_SHANGHAI).date():
            raise ValueError("计划前向预测目标须晚于上海登记日期")
        if methods[forecast.method_id].recorded_at > forecast.information_cutoff:
            raise ValueError("预测方法晚于信息截止")
        for key in forecast.evidence_ids:
            if (
                key not in evidence
                or max(evidence[key].observed_at, evidence[key].recorded_at)
                > forecast.information_cutoff
            ):
                raise ValueError("计划预测证据缺失或晚于信息截止")
        digest = forecast.data_snapshot_sha256
        if digest not in histories:
            payload = (store.root / "snapshots" / f"{digest}.csv").read_bytes()
            if sha256(payload).hexdigest() != digest:
                raise ValueError("归档行情快照哈希不一致")
            histories[digest] = validate_history(
                pd.read_csv(BytesIO(payload), dtype={"fund_code": str}), now
            )
        history = histories[digest]
        known = history.loc[history.fund_code == forecast.fund_code]
        if known.empty or forecast.base_nav_date not in set(known.nav_date):
            raise ValueError("归档行情缺少计划基金的基准净值")
        if (history.observed_at > forecast.information_cutoff).any() or (
            history.nav_date >= forecast.target_nav_date
        ).any():
            raise ValueError("归档行情包含截止后数据或目标日净值")
        if (
            (known.nav_date > forecast.base_nav_date) & (known.nav_date < forecast.target_nav_date)
        ).any():
            raise ValueError("归档行情存在中间净值日期")
        for identity in forecast.sentiment_snapshot_ids:
            manifest = store.sentiment_snapshot(identity)["result"]["manifest"]
            for field in ("annotation_method_id", "feature_method_id"):
                key = manifest.get(field)
                if key not in methods:
                    raise ValueError("舆情快照依赖方法不存在")
                if key not in {
                    plan.candidate_method_id,
                    plan.reference_method_id,
                    *plan.dependency_method_ids,
                }:
                    raise ValueError("舆情快照方法未列入事前计划")
                _verify_method_identity(methods[key])
        store._validate_forecast_sentiment(
            forecast, evidence=evidence, methods=methods, now=forecast.issued_at
        )
        outcome = case["latest_outcome"]
        if outcome is not None and any(
            datetime.fromisoformat(outcome[key]) > now for key in ("recorded_at", "observed_at")
        ):
            raise ValueError("计划结算时间晚于评审时刻")


def review_plan(store: Ledger, plan_id: str) -> dict:
    """按当前最新结算评审预注册规则，保持账户、方法及旧评审原样。"""
    with store.lock:
        plans = _index(store._read("evaluation_plans"), EvaluationPlan, "plan_id")
        if plan_id not in plans:
            raise ValueError("评估计划不存在")
        plan = plans[plan_id]
        methods = _plan_methods(store, plan, plan.recorded_at)
        report = store.forecast_report()
        now = store.clock()
        if plan.recorded_at > now:
            raise ValueError("计划登记时刻晚于评审时刻")
        _audit_forecasts(store, plan, report, methods, now)
        keys = {(row.fund_code, row.target_nav_date) for row in plan.expected_panel}
        selected = {
            case["forecast"]["prediction_id"]: Forecast.model_validate(case["forecast"])
            for case in report["cases"]
            if (
                case["forecast"]["fund_code"],
                datetime.fromisoformat(case["forecast"]["target_nav_date"]).date(),
            )
            in keys
            and case["forecast"]["method_id"]
            in {plan.candidate_method_id, plan.reference_method_id}
            and case["forecast"]["mode"] == "forward"
        }
        latest, seen = {}, set()
        for raw in store._read("outcomes"):
            outcome = Outcome.model_validate(raw)
            if outcome.prediction_id not in selected:
                continue
            prior = latest.get(outcome.prediction_id)
            if outcome.outcome_id in seen or outcome.previous_outcome_id != (
                prior.outcome_id if prior else None
            ):
                raise ValueError("计划结算修订链不连续或身份重复")
            if (
                not selected[outcome.prediction_id].issued_at <= outcome.recorded_at <= now
                or outcome.observed_at > outcome.recorded_at
            ):
                raise ValueError("计划结算登记或获取时刻不一致")
            if prior and outcome.recorded_at < prior.recorded_at:
                raise ValueError("计划结算修订时间倒序")
            if (
                outcome.status == "settled"
                and outcome.observed_at.astimezone(_SHANGHAI).date()
                < selected[outcome.prediction_id].target_nav_date
            ):
                raise ValueError("计划结算获取早于目标日期")
            latest[outcome.prediction_id] = outcome
            seen.add(outcome.outcome_id)
        comparison = compare_forecast_cases(
            report,
            candidate_method_id=plan.candidate_method_id,
            reference_method_id=plan.reference_method_id,
            alignment=plan.alignment,
            expected_panel=[row.model_dump(mode="json") for row in plan.expected_panel],
        )
        complete = comparison["n_cases"] == len(plan.expected_panel)
        gain = comparison["point_estimates"]["brier_improvement"] if complete else None
        status = (
            "not_started"
            if now < plan.starts_at
            else "incomplete"
            if not complete
            else (
                "meets_declared_rule" if gain >= plan.minimum_brier_improvement else "rule_not_met"
            )
        )
        related = [
            other.model_dump(mode="json")
            for other in plans.values()
            if other.plan_id != plan_id
            and keys.intersection(
                (row.fund_code, row.target_nav_date) for row in other.expected_panel
            )
        ]
        hashes = {}
        for name in (
            "evaluation_plans",
            "methods",
            "evidence",
            "predictions",
            "outcomes",
            "annotations",
            "sentiment_snapshots",
        ):
            path = store.root / f"{name}.jsonl"
            hashes[name] = sha256(path.read_bytes()).hexdigest() if path.exists() else None
        return {
            "plan": plan.model_dump(mode="json"),
            "reviewed_at": now.isoformat(),
            "status": status,
            "audit_scope": "local_ledger_consistency",
            "source_ledger_sha256": hashes,
            "comparison": comparison,
            "overlapping_plans": related,
            "settlement_events": [
                row.model_dump(
                    mode="json",
                    include={
                        "prediction_id",
                        "outcome_id",
                        "recorded_at",
                        "observed_at",
                        "event_status",
                        "event_flags",
                    },
                )
                for row in latest.values()
            ],
            "decision_scope": "declared_brier_rule_current_projection",
            "automatic_adoption": False,
            "note": "完整准时面板按日期等权比较预定Brier门槛；结算更正会改变新评审。重叠计划全部列出，实际来源及稳定改进仍需独立证据。",
        }
