# 功能概述：对单个已完成实验的冻结测试预测与基线进行配对比较，描述结果的不确定性，
# 不读取行情、训练模型、选择候选或改变账本。沿用 experiment.py 的目标日期等权口径。
# 主要职责：compare_result 校验参数并返回可 JSON 序列化的点估计和日期块 Bootstrap
# 区间；_paired_frame 检查案例唯一性、日期、标签和概率，逐行基线存在时要求完整；
# _daily_differences 用 sklearn 指标先计算每个目标日期的平均准确率差与 Brier 改善；
# _mean_differences 提供 arch 所需的统计量，始终对日期等权，不按基金行数加权。
# 代码库关系：输入是实验账本 record["result"]，消费 test_predictions 与
# test_metrics.baseline_p_up；复用 experiment._date_column 的净值日期契约，
# sklearn.metrics 计算指标，arch.bootstrap.StationaryBootstrap 完成块采样和区间。
# 输入输出与副作用：只接受 completed 结果；不修改输入或写文件，不调用网络/LLM。
# 重复案例、空值、非法概率、非法参数和少于 max(20, 2*block_size) 个目标日期均报
# ValueError。该最小日期数只是项目接收条件，不保证统计充分性；零差的退化区间合法。
# block_size 表示按已观察目标日期排序后的平均块长；区间仅用于描述这批冻结结果，
# 不纠正历史数据可见性、测试集复用、方法选择偏差或市场结构变化。

from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral, Real
from typing import Any

import arch
import numpy as np
import pandas as pd
import sklearn
from arch.bootstrap import StationaryBootstrap
from sklearn.metrics import accuracy_score, brier_score_loss

from .experiment import _date_column

_METRIC_NAMES = ("direction_accuracy_gain", "brier_improvement")


def _paired_frame(result: Mapping[str, Any]) -> tuple[pd.DataFrame, str]:
    if not isinstance(result, Mapping) or result.get("status") != "completed":
        raise ValueError("只能比较 status=completed 的冻结实验结果")
    predictions = result.get("test_predictions")
    if (
        not isinstance(predictions, list)
        or not predictions
        or not all(isinstance(row, Mapping) for row in predictions)
    ):
        raise ValueError("test_predictions 必须是非空的预测记录列表")
    frame = pd.DataFrame.from_records(predictions)
    required = {"fund_code", "target_nav_date", "y_up", "p_up"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"测试预测缺少字段: {sorted(missing)}")
    if frame[list(required)].isna().any().any():
        raise ValueError("配对预测的必要字段不能为空或含 NaN")
    if (
        not frame["fund_code"]
        .map(lambda value: isinstance(value, str) and bool(value.strip()))
        .all()
    ):
        raise ValueError("fund_code 必须是非空字符串，以保留前导零")
    frame["target_nav_date"] = _date_column(frame["target_nav_date"], "target_nav_date")
    if frame.duplicated(["fund_code", "target_nav_date"]).any():
        raise ValueError("同一基金同一目标日期存在重复配对案例")

    if "baseline_p_up" in frame.columns:
        baseline_source = "test_predictions.baseline_p_up"
        if frame["baseline_p_up"].isna().any():
            raise ValueError("逐行 baseline_p_up 必须完整，不能用常数填补缺项")
    else:
        metrics = result.get("test_metrics")
        baseline = metrics.get("baseline_p_up") if isinstance(metrics, Mapping) else None
        if not isinstance(baseline, Real) or isinstance(baseline, (bool, np.bool_)):
            raise ValueError("缺少有效的 test_metrics.baseline_p_up 常数基线")
        frame["baseline_p_up"] = baseline
        baseline_source = "test_metrics.baseline_p_up"

    for column in ("y_up", "p_up", "baseline_p_up"):
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
        if not np.isfinite(frame[column]).all():
            raise ValueError(f"{column} 必须是有限数值，不能含 NaN 或无穷大")
    if not frame["y_up"].isin([0, 1]).all():
        raise ValueError("y_up 必须为二分类标签 0 或 1")
    for column in ("p_up", "baseline_p_up"):
        if not frame[column].between(0, 1).all():
            raise ValueError(f"{column} 概率必须在 [0, 1] 范围内")
    return frame.sort_values(["target_nav_date", "fund_code"]), baseline_source


def _daily_differences(frame: pd.DataFrame) -> np.ndarray:
    values = []
    for _, day in frame.groupby("target_nav_date", sort=True):
        labels = day["y_up"]
        model_probability = day["p_up"]
        baseline_probability = day["baseline_p_up"]
        values.append(
            [
                accuracy_score(labels, model_probability >= 0.5)
                - accuracy_score(labels, baseline_probability >= 0.5),
                brier_score_loss(labels, baseline_probability, pos_label=1)
                - brier_score_loss(labels, model_probability, pos_label=1),
            ]
        )
    return np.asarray(values, dtype=float)


def _mean_differences(daily_differences: np.ndarray) -> np.ndarray:
    return daily_differences.mean(axis=0)


def compare_result(
    result: Mapping[str, Any],
    *,
    block_size: int = 20,
    reps: int = 2000,
    seed: int = 0,
    confidence_level: float = 0.95,
    method: str = "percentile",
) -> dict[str, Any]:
    """比较冻结结果；正的准确率差和 Brier 改善均表示模型优于配对基线。"""
    for name, value, minimum in (
        ("block_size", block_size, 1),
        ("reps", reps, 2),
        ("seed", seed, 0),
    ):
        if not isinstance(value, Integral) or isinstance(value, bool) or value < minimum:
            raise ValueError(f"{name} 必须为不小于 {minimum} 的整数")
    if (
        not isinstance(confidence_level, Real)
        or isinstance(confidence_level, (bool, np.bool_))
        or not np.isfinite(confidence_level)
        or not 0 < confidence_level < 1
    ):
        raise ValueError("confidence_level 必须是介于 0 和 1 之间的有限数值")
    if method != "percentile":
        raise ValueError("当前仅支持 method=percentile")
    block_size, reps, seed = int(block_size), int(reps), int(seed)
    frame, baseline_source = _paired_frame(result)
    n_dates = int(frame["target_nav_date"].nunique())
    min_dates = max(20, 2 * block_size)
    if n_dates < min_dates:
        raise ValueError(f"目标日期样本过短：至少需要 {min_dates} 日，当前只有 {n_dates} 日")

    daily = _daily_differences(frame)
    estimates = _mean_differences(daily)
    bootstrap = StationaryBootstrap(block_size, daily, seed=seed)
    intervals = bootstrap.conf_int(
        _mean_differences,
        reps=reps,
        method=method,
        size=float(confidence_level),
        tail="two",
    )
    if not np.isfinite(estimates).all() or not np.isfinite(intervals).all():
        raise ValueError("Bootstrap 未能产生有限的点估计和区间")
    return {
        "purpose": "descriptive_comparison_no_model_selection",
        "weighting": "equal_target_dates",
        "bootstrap": "stationary",
        "baseline_source": baseline_source,
        "point_estimates": {
            name: float(estimates[index]) for index, name in enumerate(_METRIC_NAMES)
        },
        "intervals": {
            name: {"lower": float(intervals[0, index]), "upper": float(intervals[1, index])}
            for index, name in enumerate(_METRIC_NAMES)
        },
        "n_dates": n_dates,
        "n_cases": len(frame),
        "first_target_date": frame["target_nav_date"].min().date().isoformat(),
        "last_target_date": frame["target_nav_date"].max().date().isoformat(),
        "min_dates_required": min_dates,
        "block_size": block_size,
        "reps": reps,
        "seed": seed,
        "confidence_level": float(confidence_level),
        "method": method,
        "tail": "two",
        "versions": {
            "arch": arch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "limitations": [
            "最小日期数仅是项目接收条件，不保证统计充分性。",
            "块长按已观察目标日期计数；缺失日期不补齐，不等同于自然日。",
            "区间描述这批冻结结果，不纠正历史信息可见性、测试复用或方法选择偏差。",
            "日期块方法依赖局部时间结构可复用，不能保证市场变化后的预测效果。",
        ],
    }
