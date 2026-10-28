# 功能概述：对已有开发折外案例做概率诊断，不训练、校准、预测或比较候选优劣。
# 主要职责：summarize_probability_diagnostics 先调用 feedback.summarize_development_cases
# 校验原始 OOF 与折边界，只消费其已验证 cases；不重复原始 schema 校验，也不访问测试预测。
# _candidate 按候选全部案例的 target_nav_date 一次计算 1/当日案例数，跨验证折的同日
# 案例共用分母；_bins 将这些固定权重用于十个右闭概率箱，保留空箱，不在箱内重算日权重。
# confidence 指 max(p_up, 1-p_up)；weight_mass 单位为 target_date_equivalent，全部箱
# 之和等于候选目标日期数。三个整体参照复用 experiment._metrics，不改现有 0.5 归 up 规则。
# Brier 恒等式用 numpy.average 计算 confidence_penalty 与带符号 alignment_credit，
# reconstructed_brier=0.25+penalty-credit；它不是 Murphy 校准分解，不证明开发后再校准有效。
# 代码库关系：CLI 可调用唯一公开入口；保留 feedback 的来源、档案限制与 partial 判断。
# diagnostic_method 单独保存规则及本模块/feedback/experiment 源码 SHA256，不覆盖原预测身份。
# 输入输出与副作用：返回严格 JSON 对象，仅为诊断指纹读取这三个源码文件，不改输入、
# 不联网，不读取行情、预测文件或模型。
# 无预测候选保留十个空箱且整体诊断为 null；全部候选无预测时沿用 feedback 的拒绝行为。
# 各候选可能只有不同的部分案例，因此不排序、不推荐，不把开发结果称为独立测试。

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .experiment import _metrics
from .feedback import summarize_development_cases

_EDGES = [index / 10 for index in range(11)]


def _bins(probabilities: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> list[dict]:
    memberships = pd.cut(probabilities, bins=_EDGES, right=True, include_lowest=True, labels=False)
    total_weight = float(weights.sum())
    bins = []
    for index, (lower, upper) in enumerate(zip(_EDGES[:-1], _EDGES[1:], strict=True)):
        included = memberships == index
        count = int(included.sum())
        mass = float(weights[included].sum())
        item = {
            "lower": lower,
            "upper": upper,
            "left_closed": index == 0,
            "right_closed": True,
            "count": count,
            "weight_mass": mass,
            "weight_fraction": mass / total_weight if total_weight else 0.0,
            "mean_p_up": None,
            "observed_up_rate": None,
            "mean_confidence": None,
        }
        if count:
            selected, selected_weights = probabilities[included], weights[included]
            item.update(
                mean_p_up=float(np.average(selected, weights=selected_weights)),
                observed_up_rate=float(np.average(labels[included], weights=selected_weights)),
                mean_confidence=float(
                    np.average(np.maximum(selected, 1 - selected), weights=selected_weights)
                ),
            )
        bins.append(item)
    return bins


def _candidate(candidate: dict) -> dict:
    output = {
        key: value
        for key, value in candidate.items()
        if key
        in {
            "name",
            "status",
            "feedback_status",
            "partial",
            "has_predictions",
            "fold_coverage",
            "error",
            "feature_columns",
        }
    }
    output.update(scores=None, probability_summary=None, brier_identity=None)
    if not candidate["has_predictions"]:
        output["diagnostic_status"] = "no_predictions"
        output["bins"] = _bins(np.array([]), np.array([]), np.array([]))
        return output
    output["diagnostic_status"] = "partial" if candidate["partial"] else "completed"
    frame = pd.DataFrame(candidate["cases"])
    labels = frame["y_up"].to_numpy()
    probabilities = frame["p_up"].to_numpy()
    target_dates = frame["target_nav_date"]
    weights = 1 / target_dates.groupby(target_dates).transform("size").to_numpy()
    output["scores"] = {
        "model": _metrics(frame["y_up"], probabilities, target_dates),
        "frequency_baseline": _metrics(
            frame["y_up"], frame["baseline_p_up"].to_numpy(), target_dates
        ),
        "constant_half": _metrics(frame["y_up"], np.full(len(frame), 0.5), target_dates),
    }
    centered = probabilities - 0.5
    penalty = float(np.average(centered**2, weights=weights))
    credit = float(2 * np.average((labels - 0.5) * centered, weights=weights))
    output["brier_identity"] = {
        "reference_brier": 0.25,
        "confidence_penalty": penalty,
        "alignment_credit": credit,
        "reconstructed_brier": 0.25 + penalty - credit,
    }
    output["probability_summary"] = {
        "p_min": float(probabilities.min()),
        "p_max": float(probabilities.max()),
        "weighted_abs_distance_from_half": float(np.average(np.abs(centered), weights=weights)),
        "weighted_predicted_up_rate": float(np.average(probabilities >= 0.5, weights=weights)),
        "weight_mass": float(weights.sum()),
    }
    output["bins"] = _bins(probabilities, labels, weights)
    return output


def summarize_probability_diagnostics(result: dict[str, Any]) -> dict[str, Any]:
    """复用已验证开发反馈做固定分箱与 Brier 恒等式诊断；不排名或自动推荐。"""
    feedback = summarize_development_cases(result)
    output = {key: value for key, value in feedback.items() if key not in {"candidates", "note"}}
    output.update(
        candidates=[_candidate(candidate) for candidate in feedback["candidates"]],
        weight_mass_unit="target_date_equivalent",
        binning={
            "edges": _EDGES.copy(),
            "intervals": "[0,0.1], (0.1,0.2], ..., (0.9,1]",
            "weighting": "each candidate's complete observed case list: 1 / cases on target_nav_date; reuse within bins",
            "mean_confidence": "weighted mean of max(p_up, 1-p_up)",
        },
        notes=[
            "开发折外案例已用于方法选择；不属于独立测试或前向验证。",
            "每候选使用自己的现有案例；partial 候选可能覆盖不同日期，不自动排名或推荐。",
            "固定 0.5 概率按现有 >=0.5 规则归 up；其方向准确率是实际上涨标签的日期加权比例，不恒为 50%。",
            "Brier = 0.25 + E[(p-0.5)^2] - 2E[(y-0.5)(p-0.5)]；alignment_credit 可为负数。",
            "该恒等式不是 Murphy 校准分解；开发分箱不能证明据此再次校准后取得了新验证效果。",
        ],
    )
    output["diagnostic_method"] = {
        "name": "fixed_oof_probability_diagnostics",
        "bin_edges": _EDGES.copy(),
        "bin_intervals": output["binning"]["intervals"],
        "case_weighting": output["binning"]["weighting"],
        "scores": "fund_research.experiment._metrics for model, per-case frequency baseline, and constant 0.5",
        "brier_identity": "0.25 + E[(p-0.5)^2] - 2E[(y-0.5)(p-0.5)]; signed alignment credit; not Murphy decomposition",
        "recalibration": False,
        "new_validation": False,
        "probability_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "feedback_code_sha256": hashlib.sha256(
            Path(__file__).with_name("feedback.py").read_bytes()
        ).hexdigest(),
        "experiment_code_sha256": hashlib.sha256(
            Path(__file__).with_name("experiment.py").read_bytes()
        ).hexdigest(),
    }
    return json.loads(json.dumps(output, ensure_ascii=False, allow_nan=False))
