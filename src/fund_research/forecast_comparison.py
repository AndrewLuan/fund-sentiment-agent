"""对已保存预测报告中的两个方法做同条件逐例比较，不训练或更新账本。

compare_forecast_cases 用 Forecast/Outcome 校验原始记录，显式选择一种运行分组，
按基金和目标日关联候选与参照。基准日、信息截止、提交截止及两日净值须一致，
未配对和未结算项分别报告，不用缺失概率补样；重复预测身份或损坏结算直接报错。
评分复用 comparison 的配对行校验及 sklearn 日期均分差，只输出描述性点估计，
不强求长样本、不计算区间或自动晋升。输入为 forecast-report 的 cases；忽略已派生
的分数与对错字段，从不可变预测和最新结算重新计算。CLI 另存输入字节哈希。
只返回新字典，不改输入、不读净值文件、不联网或调用模型；报告本身不认证来源真实性。
"""

from collections.abc import Mapping
from typing import Any

from .comparison import _daily_differences, _mean_differences, _paired_frame
from .models import Forecast, Outcome

GROUPS = ("forward_on_time", "forward_late", "replay")


def _records(report: Mapping[str, Any]) -> list[tuple[Forecast, Outcome | None]]:
    if not isinstance(report, Mapping) or not isinstance(report.get("cases"), list):
        raise ValueError("需要 forecast-report 的 cases 列表")
    records, seen = [], set()
    for case in report["cases"]:
        if not isinstance(case, Mapping) or "forecast" not in case or "latest_outcome" not in case:
            raise ValueError("每个案例必须含 forecast 和 latest_outcome")
        forecast = Forecast.model_validate(case["forecast"])
        if forecast.prediction_id in seen:
            raise ValueError("报告含重复 prediction_id")
        seen.add(forecast.prediction_id)
        if forecast.late != (forecast.issued_at > forecast.deadline):
            raise ValueError("预测 late 与登记／截止时间不一致")
        raw = case["latest_outcome"]
        outcome = Outcome.model_validate(raw) if raw is not None else None
        if outcome is not None:
            if outcome.prediction_id != forecast.prediction_id:
                raise ValueError("结算与预测 prediction_id 不一致")
            if outcome.status == "settled":
                if any(
                    x is None for x in (outcome.base_nav, outcome.target_nav, outcome.actual_return)
                ):
                    raise ValueError("已结算案例缺少净值或收益")
                if outcome.actual_return != outcome.target_nav / outcome.base_nav - 1:
                    raise ValueError("结算收益与两日净值不一致")
        records.append((forecast, outcome))
    return records


def compare_forecast_cases(
    report: Mapping[str, Any],
    *,
    candidate_method_id: str,
    reference_method_id: str,
    group: str = "forward_on_time",
) -> dict[str, Any]:
    """返回共同案例分数差及全部未配对原因；正值表示候选优于参照。"""
    if (
        not isinstance(candidate_method_id, str)
        or not candidate_method_id.strip()
        or not isinstance(reference_method_id, str)
        or not reference_method_id.strip()
        or candidate_method_id == reference_method_id
    ):
        raise ValueError("必须指定两个不同且非空的方法 ID")
    if group not in GROUPS:
        raise ValueError(f"group 必须是 {GROUPS} 之一")
    selected = {candidate_method_id: {}, reference_method_id: {}}
    for forecast, outcome in _records(report):
        actual_group = (
            "replay"
            if forecast.mode == "replay"
            else "forward_late"
            if forecast.late
            else "forward_on_time"
        )
        if actual_group != group or forecast.method_id not in selected:
            continue
        key = (forecast.fund_code, forecast.target_nav_date)
        bucket = selected[forecast.method_id]
        if key in bucket:
            raise ValueError("同一方法和分组存在重复基金目标日")
        bucket[key] = (forecast, outcome)
    candidate, reference = selected[candidate_method_id], selected[reference_method_id]
    pairs, excluded = [], []
    for key in sorted(candidate.keys() | reference.keys(), key=lambda k: (k[1], k[0])):
        left, right = candidate.get(key), reference.get(key)
        reason = None
        if left is None or right is None:
            reason = "candidate_missing" if left is None else "reference_missing"
        else:
            lp, lo = left
            rp, ro = right
            if lo is None or ro is None or lo.status != "settled" or ro.status != "settled":
                reason = "unsettled"
            elif lp.base_nav_date != rp.base_nav_date:
                reason = "base_date_mismatch"
            elif (lp.information_cutoff, lp.deadline) != (rp.information_cutoff, rp.deadline):
                reason = "timing_mismatch"
            elif (lo.base_nav, lo.target_nav) != (ro.base_nav, ro.target_nav):
                reason = "outcome_mismatch"
        if reason:
            excluded.append(
                {
                    "fund_code": key[0],
                    "target_nav_date": key[1].isoformat(),
                    "reason": reason,
                    "candidate_prediction_id": left[0].prediction_id if left else None,
                    "reference_prediction_id": right[0].prediction_id if right else None,
                }
            )
            continue
        pairs.append(
            {
                "fund_code": key[0],
                "target_nav_date": key[1].isoformat(),
                "base_nav_date": lp.base_nav_date.isoformat(),
                "information_cutoff": lp.information_cutoff.isoformat(),
                "deadline": lp.deadline.isoformat(),
                "candidate_prediction_id": lp.prediction_id,
                "reference_prediction_id": rp.prediction_id,
                "candidate_outcome_id": lo.outcome_id,
                "reference_outcome_id": ro.outcome_id,
                "target_return": lo.actual_return,
                "y_up": int(lo.actual_return > 0),
                "p_up": lp.p_up,
                "baseline_p_up": rp.p_up,
            }
        )
    estimates, n_dates = None, 0
    if pairs:
        # 这里只适配既有数值函数的输入字段，不赋予登记预测独立实验测试集身份。
        frame, _ = _paired_frame({"status": "completed", "test_predictions": pairs})
        values = _mean_differences(_daily_differences(frame))
        estimates = {
            "direction_accuracy_gain": float(values[0]),
            "brier_improvement": float(values[1]),
        }
        n_dates = int(frame.target_nav_date.nunique())
    return {
        "purpose": "descriptive_recorded_forecast_comparison_no_model_selection",
        "group": group,
        "candidate_method_id": candidate_method_id,
        "reference_method_id": reference_method_id,
        "weighting": "equal_target_dates",
        "status": "paired" if pairs else "no_comparable_cases",
        "selected_candidate_count": len(candidate),
        "selected_reference_count": len(reference),
        "n_cases": len(pairs),
        "n_dates": n_dates,
        "point_estimates": estimates,
        "pairs": pairs,
        "excluded": excluded,
        "note": (
            "仅比较同组共同已结算且基准日、信息／提交截止和净值一致的案例。"
            "未配对项保留，不代表候选完成全部计划；正差表示候选较好，"
            "描述性点估计没有显著性或自动晋升含义，也不纠正选择性出预测与开发复用偏差。"
        ),
    }
