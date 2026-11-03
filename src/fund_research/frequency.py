"""为已研究的近期上涨频率提供只读推理入口，不训练或加载价格模型。

predict_frequency 接受规范净值表、目标日窗口长度及带时区信息截止，复用 ledger
的来源/获取时间校验与 experiment.build_features 的下一条净值标签和五行预热。
窗口仅含目标日期严格早于共同基础日的最近 N 个日期；使用 pandas 按日期等权
统计合并基金上涨比例。要求输入基金最新日期一致，窗口内各日期基金及收益起点
一致，不删除缺失基金以凑窗口，不填补净值。单一类别窗口可返回经验频率0或1。
CLI frequency-predict 调用此函数并补充实际输入文件哈希；本模块返回来源代码
指纹、明确基金集合、训练窗口与逐基金概率，不写账本或文件、不访问网络/LLM。
calculation_id 标识算法与参数，不是 Ledger 的 method_id；正式预测仍需独立登记。
该基线不验证来源公布时间、缺失估值日或未来优势，不预设当前项目监控基金。
"""

import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import pandas as pd

from . import experiment, ledger


def predict_frequency(
    history: pd.DataFrame,
    *,
    lookback_dates: int = 252,
    information_cutoff: datetime | None = None,
) -> dict:
    """按完整共同窗口计算日期等权频率；无隐式回退、模型训练或持久化副作用。"""
    if type(lookback_dates) is not int or lookback_dates < 1:
        raise ValueError("lookback_dates 必须为正整数")
    now = datetime.now(timezone.utc)
    cutoff = experiment._aware_timestamp(
        now if information_cutoff is None else information_cutoff, "information_cutoff"
    )
    if cutoff > pd.Timestamp(now):
        raise ValueError("information_cutoff 不能晚于当前时间")
    normalized = ledger.validate_history(history, now)
    if normalized.empty:
        raise ValueError("频率推理需要非空净值表")
    if (normalized.observed_at > cutoff).any():
        raise ValueError("行情 observed_at 晚于本次信息截止")
    latest = normalized.groupby("fund_code").nav_date.max()
    if latest.nunique() != 1:
        raise ValueError("合并频率要求所有输入基金具有相同最新净值日期")
    base_date = pd.Timestamp(latest.iloc[0])
    funds = sorted(latest.index.tolist())
    samples = experiment.build_features(normalized)
    available = samples.loc[samples.target_nav_date.lt(base_date)]
    dates = sorted(available.target_nav_date.unique())
    if len(dates) < lookback_dates:
        raise ValueError(f"截止前有效目标日期不足 {lookback_dates} 个，不能缩短窗口")
    selected_dates = dates[-lookback_dates:]
    recent = available.loc[available.target_nav_date.isin(selected_dates)].copy()
    grouped = recent.groupby("target_nav_date", sort=True)
    if not grouped.fund_code.nunique().eq(len(funds)).all():
        raise ValueError("频率窗口内基金覆盖不完整，不能忽略缺失基金")
    if not grouped.base_nav_date.nunique().eq(1).all():
        raise ValueError("频率窗口内同一目标日的收益起点不一致")
    probability = float(grouped.y_up.mean().mean())
    protocol = {
        "name": "pooled_recent_up_frequency",
        "lookback_target_dates": lookback_dates,
        "label": "next_recorded_nav_return > 0; zero is not up",
        "label_available_rule": "target_nav_date < base_nav_date",
        "weighting": "equal_target_dates",
        "sample_builder": "experiment.build_features; five-row price warmup",
        "cohort_fund_codes": funds,
    }
    code_hashes = {
        name: sha256(Path(path).read_bytes()).hexdigest()
        for name, path in {
            "frequency.py": __file__,
            "experiment.py": experiment.__file__,
            "ledger.py": ledger.__file__,
        }.items()
    }
    identity = {"protocol": protocol, "code_hashes": code_hashes}
    return {
        "mode": "frequency_inference",
        "calculation_id": sha256(
            json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest(),
        **identity,
        "generated_at": now.isoformat(),
        "information_cutoff": cutoff.isoformat(),
        "point_in_time_status": "observation_cutoff_checked",
        "point_in_time_note": "仅核对输入声明的获取时间；不认证历史公布版本或估值日历完整性。",
        "training_range": experiment._range(recent),
        "training_target_dates": [pd.Timestamp(day).date().isoformat() for day in selected_dates],
        "training_up_labels": int(recent.y_up.sum()),
        "training_samples_sha256": sha256(recent.to_csv(index=False).encode()).hexdigest(),
        "predictions": [
            {
                "fund_code": fund,
                "base_nav_date": base_date.date().isoformat(),
                "p_up": probability,
                "evidence_ids": [],
                "sentiment_snapshot_ids": [],
            }
            for fund in funds
        ],
        "formal_prediction_recorded": False,
        "target_date_status": "not_assigned",
        "auto_adoption": False,
        "sentiment_status": "not_used",
    }
