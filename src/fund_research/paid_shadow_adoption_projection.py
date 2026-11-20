# 功能概述：生成到账影子采用研究的可复核案例投影。
# 主要职责：project_assessment 对齐评价覆盖、逐例结果和动作比较，输出规范哈希；
# capture_current_assessment 在项目锁内用同一次评价结果生成投影。
# 代码库关系：输入来自 paid_shadow_future_evaluation 与 paid_shadow_adoption_assessment；
# 复用 paired_portfolio_protocol 的规范摘要，供后续评价存证与重验使用。
# 输入输出与副作用：投影为纯计算；采集入口复用到账复核，可能归档本地观察。

from copy import deepcopy
from decimal import Decimal

from .paired_portfolio_protocol import _digest


def project_assessment(evaluation, assessment):
    """保留实际覆盖、信号身份和到账结果，并核对采用比较的逐例范围。"""
    if not isinstance(evaluation, dict) or not isinstance(assessment, dict):
        raise ValueError("evaluation and assessment objects required")
    if (
        assessment.get("status") != "observed"
        or assessment.get("main_strategy_authorized") is not False
    ):
        raise ValueError("observed research assessment required")
    coverage = evaluation["coverage"]
    if (
        coverage.get("status") != "observed"
        or coverage.get("plan_id") != assessment.get("plan_id")
        or evaluation.get("target") != assessment.get("comparison", {}).get("target")
    ):
        raise ValueError("assessment and evaluation scope differ")
    rows = coverage["rows"]
    if any(
        row.get("status")
        not in {"paid_unverified", "other_action_observed", "no_advice_record_observed"}
        for row in rows
    ):
        raise ValueError("incomplete opportunity coverage")
    paid = [row for row in rows if row.get("status") == "paid_unverified"]
    pairs = evaluation["paired_cases"]
    outcomes = evaluation["outcomes"]
    compared = assessment["comparison"]["cases"]
    paid_ids = [row["binding_id"] for row in paid]
    case_ids = [row["binding_id"] for row in pairs] + [row["binding_id"] for row in outcomes]
    comparison_ids = [row["binding_id"] for row in compared]
    if (
        len(paid_ids) != len(set(paid_ids))
        or len(case_ids) != len(set(case_ids))
        or len(comparison_ids) != len(set(comparison_ids))
        or set(paid_ids) != set(case_ids)
        or set(case_ids) != set(comparison_ids)
        or any(row.get("status") != "zero_outcome" for row in outcomes)
    ):
        raise ValueError("paid case or comparison coverage differs")
    for row in paid:
        if not isinstance(row.get("signal_id"), str) or not row["signal_id"]:
            raise ValueError("paid case signal identity unavailable")
    sources = {row["binding_id"]: row for row in paid}
    for row in pairs:
        source = sources[row["binding_id"]]
        if any(row.get(key) != source.get(key) for key in ("fund_code", "target_date")):
            raise ValueError("paid case identity differs from coverage")
    for row in compared:
        if row.get("target_date") != sources[row["binding_id"]].get("target_date"):
            raise ValueError("comparison date differs from coverage")
    for row in outcomes:
        if Decimal(row["net_value_exact"]) != 0:
            raise ValueError("zero outcome has nonzero value")
    projection = {
        "schema": "paid_shadow_adoption_projection_v1",
        "policy_id": assessment["policy_id"],
        "plan_id": assessment["plan_id"],
        "target": evaluation["target"],
        "coverage_scope": coverage.get("scope"),
        "absence_authentication": coverage.get("absence_authentication"),
        "coverage_rows": deepcopy(rows),
        "paired_cases": deepcopy(pairs),
        "zero_outcomes": deepcopy(outcomes),
        "comparison": deepcopy(assessment["comparison"]),
        "outcome": assessment["outcome"],
    }
    return {"projection": projection, "projection_sha256": _digest(projection)}


def capture_current_assessment(session, policy_id):
    """在现有项目锁内，使用同一次评价结果建立证据投影。"""
    from . import paid_shadow_adoption_assessment as assessment

    with session.lock, session.ledger.lock:
        result = assessment.assess_policy(session, policy_id, include_evaluation=True)
        if result.get("status") != "observed":
            return {"status": result.get("status", "unknown"), "assessment": result}
        evidence = result.pop("evaluation_snapshot")
        projection = project_assessment(evidence, result)
        return {"status": "observed", "assessment": result, **projection}
