"""在冻结的稀疏日期上比较风险表达修正、恒定移位与原频率基线。

evaluate_risk_window 接收已审阅日信号和归档净值，复用 frequency.predict_frequency
计算严格早于基准日的完整共同窗口，不新写训练器或伪造历史获取时间。
experiment.build_features 只提供原始次日标签，_metrics 按目标日期等权评分；
probability_contrast 比较共同案例的输出，避免把恒定修正误说成文本贡献。
信号缺失保留为 None，不填零；风险比例0是已知无命中，比例1与同幅度恒定移位一致。
函数不下载、写账本、导出模型或自动采用方法；调用者必须先冻结并核验文本与标签。
默认限制2026年前归档，保留实际observed_at；不能将当前回放称为历史当时可用或真实预测。
测试使用合成表；真实运行交给Terra子会话并绑定协议、代码和输入哈希。
"""

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from . import experiment, frequency, ledger
from .feedback import _day, _number
from .probability_contrast import summarize_probability_contrasts

REFERENCE = "daily_recent252_prior"
CANDIDATES = [
    REFERENCE,
    "prior_minus_0.1_risk_share",
    "prior_plus_0.1_risk_share",
    "prior_minus_0.1",
    "prior_plus_0.1",
    "constant_half",
]


def evaluate_risk_window(history, signals):
    """只做归档开发比较；signals 每项为 source_date、base_date、risk_share。"""
    if not isinstance(signals, list) or not signals:
        raise ValueError("非空冻结日信号清单必填")
    days, seen = [], set()
    for row in signals:
        if not isinstance(row, dict) or set(row) != {"source_date", "base_date", "risk_share"}:
            raise ValueError("日信号必须包含明确的source_date/base_date/risk_share")
        source, base = _day(row["source_date"], "source_date"), _day(row["base_date"], "base_date")
        if base.date() - source.date() != timedelta(days=1) or base >= pd.Timestamp("2026-01-01"):
            raise ValueError("仅支持2026年前、来源次自然日的归档基准")
        if base in seen:
            raise ValueError("基准日重复")
        seen.add(base)
        risk = row["risk_share"]
        days.append(
            (source, base, None if risk is None else _number(risk, "risk_share", probability=True))
        )
    if all(risk is None for _, _, risk in days):
        raise ValueError("没有已知日信号，不进行金融评分")
    normalized = ledger.validate_history(history, datetime.now(timezone.utc))
    normalized["nav_date"] = experiment._date_column(normalized.nav_date, "nav_date")
    if normalized.empty or normalized.nav_date.ge("2026-01-01").any():
        raise ValueError("需要非空的2026年前归档净值")
    samples = experiment.build_features(normalized)
    funds = sorted(normalized.fund_code.unique())
    predictions, windows = [], []
    for source, base, risk in sorted(days):
        snapshot = normalized.loc[normalized.nav_date.le(base)].copy()
        output = frequency.predict_frequency(snapshot)
        if any(item["base_nav_date"] != str(base.date()) for item in output["predictions"]):
            raise ValueError("冻结基准日缺少共同净值")
        current = samples.loc[samples.base_nav_date.eq(base)].sort_values("fund_code")
        if current.fund_code.tolist() != funds or current.target_nav_date.nunique() != 1:
            raise ValueError("冻结日期缺少完整共同的次日标签")
        probabilities = {item["fund_code"]: item["p_up"] for item in output["predictions"]}
        frame = current[
            ["fund_code", "base_nav_date", "target_nav_date", "y_up", "target_return"]
        ].copy()
        frame[REFERENCE] = frame.fund_code.map(probabilities)
        frame["source_date"] = str(source.date())
        frame["risk_share"] = np.nan if risk is None else float(risk)
        for name, sign in [("minus", -1), ("plus", 1)]:
            frame[f"prior_{name}_0.1"] = np.clip(frame[REFERENCE] + sign * 0.1, 0.01, 0.99)
            frame[f"prior_{name}_0.1_risk_share"] = (
                np.nan
                if risk is None
                else np.clip(frame[REFERENCE] + sign * 0.1 * risk, 0.01, 0.99)
            )
        frame["constant_half"] = 0.5
        predictions.append(frame)
        windows.append(
            {
                "base_nav_date": str(base.date()),
                "training_range": output["training_range"],
                "training_target_dates": output["training_target_dates"],
                "training_up_labels": output["training_up_labels"],
                "training_samples_sha256": output["training_samples_sha256"],
                "calculation_id": output["calculation_id"],
                "information_cutoff": output["information_cutoff"],
            }
        )
    all_rows = pd.concat(predictions, ignore_index=True)
    common = all_rows.loc[all_rows.risk_share.notna()]

    def scores(rows, names):
        return (
            {
                name: experiment._metrics(rows.y_up, rows[name].to_numpy(), rows.target_nav_date)
                for name in names
            }
            if len(rows)
            else {}
        )

    result = {
        "status": "completed",
        "evaluation_status": "development_reuse",
        "point_in_time_status": "explicit_unverified_archive_assumption",
        "protocol": {"lookback_dates": 252, "step": 0.1, "clip": [0.01, 0.99]},
        "planned_dates": len(days),
        "signal_dates": int(common.base_nav_date.nunique()),
        "unique_signal_values": sorted(float(value) for value in common.risk_share.unique()),
        "changed_probability_dates": {
            name: int(common.loc[common[name].ne(common[REFERENCE]), "base_nav_date"].nunique())
            for name in CANDIDATES[1:3]
        },
        "metrics": scores(common, CANDIDATES),
        "by_target_date": {
            str(day.date()): scores(rows, CANDIDATES)
            for day, rows in common.groupby("target_nav_date")
        },
        "full_window_reference": scores(all_rows, [REFERENCE, "constant_half"]),
        "windows": windows,
        "formal_forecasts_created": False,
        "model_exported": False,
        "auto_adoption": False,
        "note": "调用者先冻结信号与原文；本函数不认证文本语义或历史可用性。共享日期不算多个独立信号，概率裁剪本身也可能改变边界频率。",
    }
    for field in ["base_nav_date", "target_nav_date"]:
        all_rows[field] = all_rows[field].dt.strftime("%Y-%m-%d")
    # pandas 序列化将缺失转为JSON null，保留日期与数值类型。
    result["development_predictions"] = json.loads(
        all_rows.to_json(orient="records", double_precision=15)
    )
    result["probability_contrasts"] = summarize_probability_contrasts(result, CANDIDATES)
    return result
