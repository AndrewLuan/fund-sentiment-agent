# 功能概述：对实验已保存的开发集折外预测做逐例复盘，不训练、选模或读取独立测试预测。
# 主要职责：summarize_development_cases 校验开发反馈声明、候选状态、逐例概率与日期，
# 按整体、基金、验证折及预测方向汇总，并保留原始案例和插补前特征供 Codex 检查。
# _folds 核对训练标签清除边界及验证范围；_cases 核对引用、标签、重复键和特征值；
# _group_metrics 直接复用 experiment._metrics 的目标日期等权评分，同时报告原始对错条数。
# 代码库关系：输入是 run_experiment 返回值或 ExperimentError.record；CLI 可包装输出，
# 此模块只读取候选 oof_predictions 与划分元数据，不读取 test_predictions 或模型文件。
# 输入输出与副作用：返回严格可 JSON 序列化的新字典，不修改输入、不写文件或调用模型。
# 完成状态和折覆盖共同决定 partial；失败候选已有合法案例仍可复盘，无预测候选明确留空。
# 保留档案限制、方法与数据哈希；若含原始特征，其列集合必须与该候选 feature_columns 相同。
# 完整性仅核对输入中的折元数据；开发案例参与方法选择，不能称为独立测试或前向预测效果。

from __future__ import annotations

import json
import math
import re
from datetime import date
from numbers import Integral, Real
from typing import Any

import pandas as pd

from fund_research.experiment import _metrics

_DATES = ("base_nav_date", "target_nav_date", "train_last_base_date", "train_last_target_date")
_FEEDBACK_STATES = {"not_started", "partial", "completed"}


def _day(value: Any, name: str) -> pd.Timestamp:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        raise ValueError(f"{name} 必须是 YYYY-MM-DD 日期，不能携带时间或时区")
    try:
        return pd.Timestamp(date.fromisoformat(value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 日期无效") from exc


def _number(value: Any, name: str, *, probability: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} 必须为有限数值")
    parsed = float(value)
    if probability and not 0 <= parsed <= 1:
        raise ValueError(f"{name} 概率必须介于 0 和 1")
    return parsed


def _folds(result: dict[str, Any]) -> list[dict[str, Any]]:
    folds = result.get("validation_folds")
    if not isinstance(folds, list) or not folds:
        raise ValueError("开发反馈必须有 validation_folds 划分元数据")
    try:
        test_start = _day(result["split"]["test"]["first_base_date"], "test.first_base_date")
    except (KeyError, TypeError) as exc:
        raise ValueError("开发反馈缺少测试分界日期元数据") from exc
    parsed = []
    previous_validation_end = None
    for fold_id, fold in enumerate(folds, start=1):
        if not isinstance(fold, dict):
            raise ValueError("validation_folds 每折必须是对象")
        item: dict[str, Any] = {"fold_id": fold_id}
        for kind in ("train", "validation"):
            bounds = fold.get(kind)
            if not isinstance(bounds, dict):
                raise ValueError(f"第 {fold_id} 折缺少 {kind} 范围")
            values = {
                key: _day(bounds.get(key), f"fold {fold_id} {kind}.{key}")
                for key in ("first_base_date", "last_base_date", "last_target_date")
            }
            for key in ("n_rows", "n_dates"):
                value = bounds.get(key)
                if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                    raise ValueError(f"第 {fold_id} 折 {kind}.{key} 必须为正整数")
                values[key] = int(value)
            if (
                values["first_base_date"] > values["last_base_date"]
                or values["last_base_date"] >= values["last_target_date"]
                or values["n_dates"] > values["n_rows"]
            ):
                raise ValueError(f"第 {fold_id} 折 {kind} 日期范围或数量无效")
            item[kind] = values
        train, validation = item["train"], item["validation"]
        if train["last_target_date"] >= validation["first_base_date"]:
            raise ValueError("训练标签日期必须早于验证首日")
        if validation["last_target_date"] >= test_start:
            raise ValueError("开发验证标签不能越过测试分界")
        if (
            previous_validation_end is not None
            and validation["first_base_date"] <= previous_validation_end
        ):
            raise ValueError("验证折基础日期范围不能重叠或倒序")
        previous_validation_end = validation["last_base_date"]
        item["baseline_p_up"] = _number(
            fold.get("baseline_p_up"), "fold baseline_p_up", probability=True
        )
        parsed.append(item)
    return parsed


def _cases(
    rows: Any,
    folds: list[dict[str, Any]],
    *,
    features_included: bool,
    feature_columns: list[str] | None,
) -> pd.DataFrame:
    if not isinstance(rows, list):
        raise ValueError("oof_predictions 必须是案例列表")
    records = []
    for original in rows:
        if not isinstance(original, dict):
            raise ValueError("每条开发案例必须是对象")
        fund = original.get("fund_code")
        if not isinstance(fund, str) or not fund.strip():
            raise ValueError("fund_code 必须为非空字符串")
        fold_id = original.get("fold_id")
        if (
            isinstance(fold_id, bool)
            or not isinstance(fold_id, Integral)
            or not 1 <= fold_id <= len(folds)
        ):
            raise ValueError("fold_id 必须是计划验证折内的 1-based 整数")
        row: dict[str, Any] = {"fund_code": fund, "fold_id": int(fold_id)}
        row.update({key: _day(original.get(key), key) for key in _DATES})
        fold = folds[fold_id - 1]
        validation = fold["validation"]
        if (
            row["train_last_base_date"] != fold["train"]["last_base_date"]
            or row["train_last_target_date"] != fold["train"]["last_target_date"]
        ):
            raise ValueError("案例训练边界与对应验证折不一致")
        if (
            not validation["first_base_date"]
            <= row["base_nav_date"]
            <= validation["last_base_date"]
            or not row["base_nav_date"] < row["target_nav_date"] <= validation["last_target_date"]
        ):
            raise ValueError("案例日期超出验证范围或目标日期未晚于基准日期")
        for key in ("p_up", "baseline_p_up"):
            row[key] = _number(original.get(key), key, probability=True)
        if row["baseline_p_up"] != fold["baseline_p_up"]:
            raise ValueError("案例 baseline_p_up 与对应训练折基线不一致")
        label = original.get("y_up")
        if isinstance(label, bool) or not isinstance(label, Integral) or label not in (0, 1):
            raise ValueError("y_up 必须为二元整数标签 0 或 1")
        row["y_up"] = int(label)
        row["target_return"] = _number(original.get("target_return"), "target_return")
        if row["y_up"] != int(row["target_return"] > 0):
            raise ValueError("y_up 与 target_return > 0 不一致；零收益是不涨")
        if ("features" in original) != features_included:
            raise ValueError("案例 features 与 features_included 声明不一致")
        if features_included:
            features = original["features"]
            if not isinstance(features, dict) or any(
                not isinstance(key, str) or not key for key in features
            ):
                raise ValueError("features 必须是数值列名到原始值的字典")
            if set(features) != set(feature_columns):
                raise ValueError("案例 features 列集合与候选 feature_columns 不一致")
            row["features"] = {
                key: None if value is None else _number(value, f"features.{key}")
                for key, value in features.items()
            }
        row["predicted_direction"] = "up" if row["p_up"] >= 0.5 else "not_up"
        row["correct"] = (row["p_up"] >= 0.5) == bool(row["y_up"])
        row["baseline_correct"] = (row["baseline_p_up"] >= 0.5) == bool(row["y_up"])
        row["per_case_brier"] = (row["p_up"] - row["y_up"]) ** 2
        row["baseline_brier"] = (row["baseline_p_up"] - row["y_up"]) ** 2
        records.append(row)
    frame = pd.DataFrame(records)
    if not frame.empty and (
        frame.duplicated(["fund_code", "base_nav_date"]).any()
        or frame.duplicated(["fund_code", "target_nav_date"]).any()
    ):
        raise ValueError("开发案例存在重复基金日期或跨折重复键")
    return frame


def _group_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    model = _metrics(frame["y_up"], frame["p_up"].to_numpy(), frame["target_nav_date"])
    model.update(
        {"n_correct": int(frame["correct"].sum()), "n_incorrect": int((~frame["correct"]).sum())}
    )
    baseline = _metrics(frame["y_up"], frame["baseline_p_up"].to_numpy(), frame["target_nav_date"])
    baseline.update(
        {
            "n_correct": int(frame["baseline_correct"].sum()),
            "n_incorrect": int((~frame["baseline_correct"]).sum()),
        }
    )
    return {**model, "baseline": baseline}


def summarize_development_cases(result: dict[str, Any]) -> dict[str, Any]:
    """汇总已保存的开发折外案例；缺少新式 OOF 记录时拒绝代用测试预测。"""
    if not isinstance(result, dict):
        raise ValueError("result 必须是原始实验结果对象")
    declaration = result.get("development_feedback")
    if not isinstance(declaration, dict):
        raise ValueError("旧实验没有开发 OOF 反馈，不能用 test_predictions 替代")
    if (
        declaration.get("evaluation_role") != "out_of_fold_development"
        or declaration.get("independent_test") is not False
        or declaration.get("direction_threshold") != 0.5
        or declaration.get("status") not in _FEEDBACK_STATES
        or not isinstance(declaration.get("features_included"), bool)
        or declaration.get("feature_stage")
        != ("pre_imputation" if declaration.get("features_included") else None)
    ):
        raise ValueError("development_feedback 的开发角色、阈值、状态或特征声明无效")
    if result.get("status") not in {"completed", "failed"}:
        raise ValueError("只复盘已完成或失败的实验结果")
    candidates = result.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("实验没有候选开发 OOF 反馈")
    folds = _folds(result)
    summaries = []
    names = set()
    total_cases = 0
    for candidate in candidates:
        if not isinstance(candidate, dict) or "oof_predictions" not in candidate:
            raise ValueError("候选缺少 OOF 记录；旧结果不能用于开发逐例复盘")
        name = candidate.get("name")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("候选 name 必须非空且唯一")
        names.add(name)
        status, feedback_status = candidate.get("status"), candidate.get("feedback_status")
        if status not in {"completed", "failed"} or feedback_status not in _FEEDBACK_STATES:
            raise ValueError("候选完成状态或 feedback_status 无效")
        feature_columns = candidate.get("feature_columns")
        if declaration["features_included"] and (
            not isinstance(feature_columns, list)
            or not feature_columns
            or any(not isinstance(column, str) or not column for column in feature_columns)
            or len(set(feature_columns)) != len(feature_columns)
        ):
            raise ValueError("含原始特征的候选必须声明非空且唯一的 feature_columns")
        frame = _cases(
            candidate["oof_predictions"],
            folds,
            features_included=declaration["features_included"],
            feature_columns=feature_columns,
        )
        summary: dict[str, Any] = {
            "name": name,
            "status": status,
            "feedback_status": feedback_status,
            "partial": status != "completed" or feedback_status != "completed",
            "has_predictions": not frame.empty,
            "overall": None,
            "by_fund": {},
            "by_fold": {},
            "by_predicted_direction": {},
            "fold_coverage": [],
            "cases": [],
        }
        if "error" in candidate:
            summary["error"] = candidate["error"]
        if "feature_columns" in candidate:
            summary["feature_columns"] = feature_columns
        for fold in folds:
            group = frame.loc[frame["fold_id"] == fold["fold_id"]] if not frame.empty else frame
            bounds = fold["validation"]
            if len(group) > bounds["n_rows"]:
                raise ValueError("OOF 案例数超过对应验证折的计划行数")
            complete = (
                len(group) == bounds["n_rows"]
                and group["base_nav_date"].nunique() == bounds["n_dates"]
                and group["base_nav_date"].min() == bounds["first_base_date"]
                and group["base_nav_date"].max() == bounds["last_base_date"]
                and group["target_nav_date"].max() == bounds["last_target_date"]
            )
            summary["fold_coverage"].append(
                {
                    "fold_id": fold["fold_id"],
                    "expected_n": bounds["n_rows"],
                    "observed_n": len(group),
                    "complete": bool(complete),
                }
            )
            summary["partial"] = summary["partial"] or not complete
        if not frame.empty:
            total_cases += len(frame)
            summary["overall"] = _group_metrics(frame)
            for column, key in (
                ("fund_code", "by_fund"),
                ("fold_id", "by_fold"),
                ("predicted_direction", "by_predicted_direction"),
            ):
                summary[key] = {
                    str(value): _group_metrics(group)
                    for value, group in frame.groupby(column, sort=True)
                }
            output_frame = frame.copy()
            for column in _DATES:
                output_frame[column] = output_frame[column].dt.strftime("%Y-%m-%d")
            summary["cases"] = output_frame.to_dict(orient="records")
        summaries.append(summary)
    if not total_cases:
        raise ValueError("所有候选均无开发 OOF 预测，无法生成逐例反馈")
    output = {
        "experiment_id": result.get("experiment_id"),
        "experiment_status": result["status"],
        **{
            key: declaration[key]
            for key in (
                "evaluation_role",
                "independent_test",
                "direction_threshold",
                "status",
                "features_included",
                "feature_stage",
            )
        },
        "partial": declaration["status"] != "completed"
        or any(candidate["partial"] for candidate in summaries),
        "weighting": "equal_target_dates",
        "candidates": summaries,
        "note": "开发折外案例参与方法选择；各分组在本组内按目标日期等权，对错条数为未加权计数；不排名或选择模型。",
    }
    for key in (
        "point_in_time_status",
        "usage_restriction",
        "sentiment_time_mode",
        "method_id",
        "code_hash",
        "data_hashes",
    ):
        if key in result:
            output[key] = result[key]
    # 只序列化选出的开发反馈；不读取独立测试预测或原始结果的其他对象。
    try:
        return json.loads(json.dumps(output, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError("开发反馈包含不能严格 JSON 序列化的值") from exc
