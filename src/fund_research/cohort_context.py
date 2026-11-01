"""构造滞后研究队列价格状态，复用已有收益计算与 pandas 时间关联。

build_cohort_context 接收固定基金集合的历史单位净值，调用 experiment._price_features
计算单期收益；merge_asof 仅取每个自然日之前或当日的最新净值行。队列须齐全、
四项统计须有数值且各基金来源净值日一致；超过 max_nav_age_days 的快照也不输出。
输出 factors 为现有档案实验接口的四个数值列及 source_date/假定可用时间，audit
保留每个日历日的来源净值日期和缺失原因；不修改原实验样本，不以零填缺失。
source_date 是派生快照日，base_nav_date 为下一自然日；真实下载时间由调用者另存。
代码不证明历史公布版本，不读取目标收益、不访问网络、不训练。调用者绑定原输入、
方法与协议后，通过 experiment.run_experiment 的 archive_assumption 模式评估。
"""

import numpy as np
import pandas as pd

from . import experiment

FEATURES = (
    "context_mean_return_1",
    "context_down_share",
    "context_dispersion_1",
    "context_own_return_1_x_down_share",
)


def build_cohort_context(
    history: pd.DataFrame, *, fund_codes: tuple[str, ...], max_nav_age_days: int = 7
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if (
        not isinstance(fund_codes, tuple)
        or len(fund_codes) < 2
        or any(not isinstance(code, str) or not code.strip() for code in fund_codes)
        or len(set(fund_codes)) != len(fund_codes)
    ):
        raise ValueError("必须显式提供至少两个不重复的基金代码")
    if type(max_nav_age_days) is not int or max_nav_age_days < 0:
        raise ValueError("来源净值最大日龄必须是非负整数")
    priced = experiment._price_features(history)
    if set(priced.fund_code) != set(fund_codes):
        raise ValueError("历史基金集合与固定研究队列不一致")
    start, end = priced.base_nav_date.min(), priced.base_nav_date.max()
    if end <= start:
        raise ValueError("至少需要两个不同净值日期")
    wide = pd.DataFrame({"source_date": pd.date_range(start, end - pd.Timedelta(days=1))})
    date_columns, return_columns = [], []
    for code in fund_codes:
        date_column, return_column = f"nav_date_{code}", f"return_1_{code}"
        dates = priced.loc[priced.fund_code == code, ["base_nav_date", "return_1"]].rename(
            columns={"base_nav_date": date_column, "return_1": return_column}
        )
        wide = pd.merge_asof(
            wide, dates, left_on="source_date", right_on=date_column, direction="backward"
        )
        date_columns.append(date_column)
        return_columns.append(return_column)

    complete = wide[date_columns + return_columns].notna().all(axis=1)
    equal_dates = wide[date_columns].eq(wide[date_columns[0]], axis=0).all(axis=1)
    ages = (wide.source_date - wide[date_columns[0]]).dt.days
    valid = complete & equal_dates & ages.le(max_nav_age_days)
    audit = wide[["source_date", *date_columns]].copy()
    audit["status"] = np.select(
        [~complete, ~equal_dates, ages.gt(max_nav_age_days)],
        ["incomplete", "unequal_nav_dates", "stale"],
        default="complete",
    )
    selected = wide.loc[valid].copy()
    values = selected[return_columns]
    mean = values.mean(axis=1)
    down = values.lt(0).mean(axis=1)
    dispersion = values.std(axis=1, ddof=0)
    frames = []
    for code, return_column in zip(fund_codes, return_columns, strict=True):
        frame = selected[["source_date"]].copy()
        frame["fund_code"] = code
        frame["base_nav_date"] = frame.source_date + pd.Timedelta(days=1)
        for name, hour in [("assumed_available_at", 12), ("cutoff_at", 23)]:
            frame[name] = (frame.base_nav_date + pd.Timedelta(hours=hour)).dt.tz_localize(
                "Asia/Shanghai"
            )
        frame[FEATURES[0]] = mean
        frame[FEATURES[1]] = down
        frame[FEATURES[2]] = dispersion
        frame[FEATURES[3]] = selected[return_column] * down
        frames.append(frame)
    factors = pd.concat(frames, ignore_index=True).sort_values(["base_nav_date", "fund_code"])
    return factors.reset_index(drop=True), audit.reset_index(drop=True)
