"""功能概述：把真实账本反馈交给宿主修改候选，并绑定现有未来评价计划。

主要职责：inspect_feedback 按 as_of 读取父方法的案例和日期等权胜率；
register_candidate 核对宿主已阅读的反馈哈希、依据案例及声明预算，再复用方法账本
保存改动、父版本、完整反馈和研究产物。bind_future_plan 复用 evaluation_plan 登记
共同基金日期窗口；review_cycle 复用原评审和比较器，返回当前规则决定及双侧分数。
代码库关系：Ledger 提供真实预测、结算和方法身份；provisional_trade_research、
paid_shadow_research_workflow 及数值实验的已保存结果可作为 research_artifacts 输入。
输入输出与副作用：仅登记 methods/evaluation_plans；CLI 独占新建 JSON 回执。
预算核对针对调用者声明的本轮用量，实际工具调用凭原产物核查。训练和 Dot 运行由
现有入口承担。所有读写沿用 Ledger 同步锁，失败保留原账本；未来决定为研究建议。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AwareDatetime, Field

from .evaluation_plan import EvaluationPlanInput, _verify_method_identity
from .ledger import Ledger
from .models import Method, Nonempty, Record

_MANIFEST = "feedback-cycle.json"
_SCHEMA = "feedback_cycle_v1"
_DEFAULT_MINIMUM_SETTLED_CASES = 4
Count = Annotated[int, Field(strict=True, ge=0)]


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _hash(value):
    return sha256(_json(value).encode()).hexdigest()


class ResearchBudget(Record):
    """本轮候选数、数值运行数与宿主检索/补读次数的声明上限。"""

    candidates: Annotated[int, Field(strict=True, ge=1)] = 1
    numeric_runs: Count = 1
    search_calls: Count = 0
    open_calls: Count = 0


class ResearchUsage(Record):
    candidates: Annotated[int, Field(strict=True, ge=1)] = 1
    numeric_runs: Count = 0
    search_calls: Count = 0
    open_calls: Count = 0


class CandidateInput(Record):
    parent_method_id: Nonempty
    name: Nonempty
    hypothesis: Nonempty
    kind: Literal["prompt", "skill", "workflow", "factor"]
    change_reason: Nonempty
    files: dict[Nonempty, Nonempty]
    feedback_as_of: AwareDatetime
    feedback_sha256: Nonempty
    basis_prediction_ids: Annotated[list[Nonempty], Field(min_length=1)]
    group: Literal["forward_on_time", "forward_late", "replay"] = "forward_on_time"
    minimum_settled_cases: Annotated[int, Field(strict=True, ge=1)] = _DEFAULT_MINIMUM_SETTLED_CASES
    budget: ResearchBudget = Field(default_factory=ResearchBudget)
    declared_usage: ResearchUsage = Field(default_factory=ResearchUsage)
    research_artifacts: dict[Nonempty, dict] = Field(default_factory=dict)


def _parent(store, identity):
    rows = [Method.model_validate(row) for row in store.records("methods")]
    if len({row.method_id for row in rows}) != len(rows):
        raise ValueError("duplicate method identity")
    matches = [row for row in rows if row.method_id == identity]
    if len(matches) != 1:
        raise ValueError("method unavailable")
    _verify_method_identity(matches[0])
    return matches[0]


def _scores(rows):
    """逐日期先均分，再对共同日期等权汇总方向与概率指标。"""
    days = defaultdict(list)
    for day, correct, brier in rows:
        days[day].append((float(correct), brier))
    if not days:
        return {"n_cases": 0, "n_dates": 0, "win_rate": None, "brier_score": None}
    return {
        "n_cases": sum(map(len, days.values())),
        "n_dates": len(days),
        "win_rate": sum(sum(x[0] for x in day) / len(day) for day in days.values()) / len(days),
        "brier_score": sum(sum(x[1] for x in day) / len(day) for day in days.values()) / len(days),
    }


def inspect_feedback(
    store,
    *,
    parent_method_id,
    as_of,
    group="forward_on_time",
    minimum_settled_cases=_DEFAULT_MINIMUM_SETTLED_CASES,
):
    """返回完整父方法反馈、可用案例 ID 和触发状态，保留待结算与未知案例。"""
    if group not in {"forward_on_time", "forward_late", "replay"}:
        raise ValueError("invalid feedback group")
    if type(minimum_settled_cases) is not int or minimum_settled_cases < 1:
        raise ValueError("minimum_settled_cases must be positive")
    if as_of.tzinfo is None or as_of.utcoffset() is None:
        raise ValueError("feedback cutoff must have a timezone")
    with store.lock:
        method = _parent(store, parent_method_id)
        if method.recorded_at > as_of:
            raise ValueError("parent method follows feedback cutoff")
        report = store.forecast_research_feedback(as_of)
        cases = [case for case in report["cases"] if case["group"] == f"{group}/{parent_method_id}"]
        selected = {
            **report,
            "cases": cases,
            "summaries": [
                row
                for row in report["summaries"]
                if row["method_id"] == parent_method_id and row["group"] == group
            ],
        }
        usable = [case for case in cases if case["feedback_status"] in {"correct", "incorrect"}]
        return {
            "schema": _SCHEMA,
            "status": "ready" if len(usable) >= minimum_settled_cases else "waiting",
            "parent_method_id": parent_method_id,
            "as_of": as_of.isoformat(),
            "group": group,
            "minimum_settled_cases": minimum_settled_cases,
            "additional_settled_cases_required": max(0, minimum_settled_cases - len(usable)),
            "status_counts": dict(Counter(case["feedback_status"] for case in cases)),
            "eligible_prediction_ids": [case["forecast"]["prediction_id"] for case in usable],
            "scores": _scores(
                [
                    (case["forecast"]["target_nav_date"], case["correct"], case["per_case_brier"])
                    for case in usable
                ]
            ),
            "feedback": selected,
            "feedback_sha256": _hash(selected),
        }


def register_candidate(store, request: CandidateInput):
    """固化真实反馈、宿主改动依据和声明用量，并复用 Ledger 方法版本。"""
    request = CandidateInput.model_validate(request.model_dump())
    budget, usage = request.budget.model_dump(), request.declared_usage.model_dump()
    if usage["candidates"] != 1 or any(usage[key] > budget[key] for key in budget):
        raise ValueError("declared research budget exceeded")
    if not request.files or _MANIFEST in request.files:
        raise ValueError("candidate files required; feedback manifest name is reserved")
    if len(set(request.basis_prediction_ids)) != len(request.basis_prediction_ids):
        raise ValueError("duplicate feedback basis")
    if usage["numeric_runs"] and not request.research_artifacts:
        raise ValueError("numeric research requires saved artifacts")
    with store.lock:
        inspected = inspect_feedback(
            store,
            parent_method_id=request.parent_method_id,
            as_of=request.feedback_as_of,
            group=request.group,
            minimum_settled_cases=request.minimum_settled_cases,
        )
        if inspected["feedback_sha256"] != request.feedback_sha256:
            raise ValueError("feedback changed; inspect the current snapshot")
        if not set(request.basis_prediction_ids) <= set(inspected["eligible_prediction_ids"]):
            raise ValueError("candidate basis must reference settled parent feedback")
        if inspected["status"] == "waiting":
            return inspected
        parent = _parent(store, request.parent_method_id)
        if all(parent.files.get(key) == value for key, value in request.files.items()):
            raise ValueError("candidate requires a concrete content change")
        manifest = {
            "schema": _SCHEMA,
            "request": request.model_dump(mode="json", exclude={"files", "research_artifacts"}),
            "feedback": inspected,
            "research_artifacts": request.research_artifacts,
            "research_artifact_sha256": {
                key: _hash(value) for key, value in request.research_artifacts.items()
            },
            "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "budget_verification": "caller_declared_usage",
        }
        method = store.add_method(
            name=request.name,
            hypothesis=request.hypothesis,
            files={**parent.files, **request.files, _MANIFEST: _json(manifest)},
            parent_method_id=request.parent_method_id,
        )
        return {
            "status": "candidate_registered",
            "candidate_method_id": method.method_id,
            "parent_method_id": method.parent_method_id,
            "content_fingerprint": method.method_id,
            "feedback_sha256": request.feedback_sha256,
            "budget": budget,
            "declared_usage": usage,
            "next_step": "bind_future_plan",
            "automatic_strategy_change": False,
        }


def _candidate(store, identity):
    method = _parent(store, identity)
    if _MANIFEST not in method.files:
        raise ValueError("feedback candidate manifest unavailable")
    manifest = json.loads(method.files[_MANIFEST])
    if (
        manifest["schema"] != _SCHEMA
        or manifest["request"]["parent_method_id"] != method.parent_method_id
    ):
        raise ValueError("candidate feedback identity mismatch")
    return method, manifest


def bind_future_plan(store, request: EvaluationPlanInput):
    """将反馈候选与父方法绑定到原事前计划，使用同一显式基金日期面板。"""
    with store.lock:
        method, manifest = _candidate(store, request.candidate_method_id)
        if request.reference_method_id != method.parent_method_id:
            raise ValueError("future reference must match candidate parent")
        if request.starts_at <= datetime.fromisoformat(manifest["request"]["feedback_as_of"]):
            raise ValueError("future window must follow feedback cutoff")
        return store.add_evaluation_plan(request).model_dump(mode="json")


def review_cycle(store, plan_id):
    """复用原计划评审输出共同日期双侧分数和继续观察/采用/保留建议。"""
    with store.lock:
        review = store.evaluation_review(plan_id)
        method, manifest = _candidate(store, review["plan"]["candidate_method_id"])
        if review["plan"]["reference_method_id"] != method.parent_method_id:
            raise ValueError("plan reference differs from candidate parent")
        comparison = review["comparison"]
        decision = {
            "meets_declared_rule": "adopt_candidate",
            "rule_not_met": "retain_existing_strategy",
        }.get(review["status"], "continue_observing")
        return {
            "schema": _SCHEMA,
            "plan_id": plan_id,
            "reviewed_at": review["reviewed_at"],
            "candidate_method_id": method.method_id,
            "parent_method_id": method.parent_method_id,
            "feedback_sha256": manifest["request"]["feedback_sha256"],
            "decision": decision,
            "decision_scope": "declared_future_brier_rule_recommendation",
            "automatic_strategy_change": False,
            "common_date_scores": {
                side: _scores(
                    [
                        (row["target_nav_date"], row[f"{side}_correct"], row[f"{side}_brier"])
                        for row in comparison["pairs"]
                    ]
                )
                for side in ("candidate", "reference")
            },
            "review": review,
        }


def main(argv=None):
    """独立模块命令供 Dot 使用；请求和回执均为显式 JSON 文件。"""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("operation", choices=["inspect", "register", "bind", "review"])
    parser.add_argument("--ledger-root", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if not (args.ledger_root / "methods.jsonl").is_file():
        parser.error("existing ledger methods.jsonl required")
    request = json.loads(args.request.read_text())
    # 先保留独占输出位置；重复调用在任何账本写入前终止，空回执表示执行中断。
    with args.output.open("x", encoding="utf-8") as handle:
        store = Ledger(args.ledger_root)
        if args.operation == "inspect":
            request["as_of"] = datetime.fromisoformat(request["as_of"])
            result = inspect_feedback(store, **request)
        elif args.operation == "register":
            result = register_candidate(store, CandidateInput.model_validate(request))
        elif args.operation == "bind":
            result = bind_future_plan(store, EvaluationPlanInput.model_validate(request))
        else:
            result = review_cycle(store, request["plan_id"])
        handle.write(_json(result) + "\n")
    print(_json(result))


if __name__ == "__main__":
    main()
