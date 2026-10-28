# 功能概述：按历史业务公告遮罩既有基础行情特征，生成一个不修改样本和标签的开发候选。
# 主要职责：EventAvailability/EventAnnouncement/EventArchive 用 Pydantic 校验公告来源与
# 时间假设；mask_event_features 复用完整 history 的观测顺序，为固定 samples 增加
# MASKED_PRICE_FEATURES 四列，分别用 k=1/3/5/5 的开闭区间判断是否置为 NaN。
# _sample_context 复用行情和日期校验，精确关联样本到原历史中的滞后日期；不重算任何特征。
# 代码库关系：复用 experiment.PRICE_FEATURES/_validate_history/_date_column 与 models.Record；
# 调用方继续使用已有训练折内 median imputer(add_indicator=True)，本文件不拟合、评分或选模。
# 输入输出与副作用：返回新 DataFrame 和严格 JSON 来源清单，不改原列、行序、索引或标签，
# 不读文件、不联网。未知基金或无完整历史上下文直接拒绝；重复公告 OR，并保留全部来源引用。
# 事件日期落在 (d[i-k],d[i]] 且公告假定可用时刻不晚于该行 cutoff 才能遮罩；volatility_5
# 独立按 k=5 遮罩，不能从已遮罩的 return_1 重算。缺失保留给折内 imputer，缺失指示也增加信号。
# retrieved_at 仅是实际下载时间；source_date+lag 与小时构成历史可用假设，不证明当时可见。
# metadata 固定标为 archival_research_only；不使用分红金额或折算比例，不修改原始收益目标。

from __future__ import annotations

import json
import re
from datetime import date, datetime, time, timedelta, timezone
from typing import Annotated, Any, Literal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from pydantic import AwareDatetime, ConfigDict, Field, HttpUrl, StrictInt, field_validator

from .experiment import PRICE_FEATURES, _date_column, _validate_history
from .models import FundCode, Record

MASKED_PRICE_FEATURES = [f"masked_{column}" for column in PRICE_FEATURES]
_LOOKBACKS = dict(zip(MASKED_PRICE_FEATURES, (1, 3, 5, 5), strict=True))


class EventAvailability(Record):
    """source_date 对应的历史可用时间假设；真实下载时间独立保留。"""

    model_config = ConfigDict(extra="allow")
    lag_calendar_days: Annotated[StrictInt, Field(ge=0)]
    available_hour: Annotated[StrictInt, Field(ge=0, le=23)]
    cutoff_hour: Annotated[StrictInt, Field(ge=0, le=23)]
    timezone: Literal["Asia/Shanghai"]


class EventAnnouncement(Record):
    """单个业务公告引用；不通过金额或比例调整收益。"""

    model_config = ConfigDict(extra="allow")
    fund_code: FundCode
    event_date: date
    source_date: date
    source_url: HttpUrl
    source_role: Literal["business_announcement"]
    retrieved_at: AwareDatetime
    response_sha256: Annotated[str, Field(pattern=r"^[0-9a-fA-F]{64}$")]

    @field_validator("event_date", "source_date", mode="before")
    @classmethod
    def plain_date(cls, value: Any) -> date:
        if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
            raise ValueError("公告与事件日期必须是 YYYY-MM-DD，不能携带时间或时区")
        return date.fromisoformat(value)

    @field_validator("source_url")
    @classmethod
    def https_only(cls, value: HttpUrl) -> HttpUrl:
        if value.scheme != "https":
            raise ValueError("公告 source_url 必须使用 HTTPS")
        return value

    @field_validator("retrieved_at")
    @classmethod
    def download_not_future(cls, value: datetime) -> datetime:
        if value > datetime.now(timezone.utc):
            raise ValueError("公告 retrieved_at 不能晚于当前时间")
        return value


class EventArchive(Record):
    """保留全部来源元数据，严格校验遮罩所使用的核心字段。"""

    model_config = ConfigDict(extra="allow")
    kind: Literal["historical_event_announcements"]
    availability_assumption: EventAvailability
    events: list[EventAnnouncement]


def _sample_context(nav: pd.DataFrame, samples: pd.DataFrame) -> pd.DataFrame:
    required = {"fund_code", "base_nav_date", *PRICE_FEATURES}
    if not isinstance(samples, pd.DataFrame) or not samples.columns.is_unique:
        raise ValueError("samples 必须是列名唯一的 DataFrame")
    if not required.issubset(samples.columns) or samples.empty:
        raise ValueError("samples 必须包含非空的基金/基准日期键及四个 PRICE_FEATURES")
    if set(MASKED_PRICE_FEATURES).intersection(samples.columns):
        raise ValueError("samples 已包含 masked 特征，不能覆盖既有候选")
    keys = samples[["fund_code", "base_nav_date"]].reset_index(drop=True).copy()
    if (
        not keys["fund_code"]
        .map(lambda value: isinstance(value, str) and bool(value.strip()))
        .all()
    ):
        raise ValueError("样本 fund_code 必须为非空字符串")
    keys["base_nav_date"] = _date_column(keys["base_nav_date"], "base_nav_date")
    if keys.duplicated(["fund_code", "base_nav_date"]).any():
        raise ValueError("samples 存在重复基金/基准日期键")
    context = nav[["fund_code", "nav_date"]].rename(columns={"nav_date": "base_nav_date"}).copy()
    grouped = context.groupby("fund_code", sort=False)["base_nav_date"]
    for lag in (1, 3, 5):
        context[f"lag_date_{lag}"] = grouped.shift(lag)
    keys["_row_position"] = np.arange(len(keys))
    joined = (
        keys.merge(
            context,
            on=["fund_code", "base_nav_date"],
            how="left",
            sort=False,
            validate="one_to_one",
            indicator=True,
        )
        .sort_values("_row_position")
        .reset_index(drop=True)
    )
    if (joined["_merge"] != "both").any():
        raise ValueError("samples 含未知基金或无法精确匹配 history 的基准日期")
    if joined["lag_date_5"].isna().any():
        raise ValueError("history 缺少样本所需的完整五条历史观测上下文")
    return joined


def mask_event_features(
    history: pd.DataFrame,
    samples: pd.DataFrame,
    event_archive: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """复制基础行情特征后分别遮罩；原样本、原特征、标签和行序保持不变。"""
    if not isinstance(event_archive, dict):
        raise ValueError("event_archive 必须是 JSON 来源对象")
    try:
        archive_payload = json.loads(json.dumps(event_archive, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError("event_archive 必须严格 JSON 可序列化") from exc
    archive = EventArchive.model_validate(archive_payload)
    nav = _validate_history(history)
    unknown = {event.fund_code for event in archive.events} - set(nav["fund_code"])
    if unknown:
        raise ValueError(f"公告含 history 中未知的基金: {sorted(unknown)}")
    context = _sample_context(nav, samples)
    assumption = archive.availability_assumption
    local_zone = ZoneInfo(assumption.timezone)
    cutoffs = context["base_nav_date"].dt.tz_localize(assumption.timezone) + pd.DateOffset(
        hours=assumption.cutoff_hour
    )
    extended = samples.copy(deep=True)
    for original, masked in zip(PRICE_FEATURES, MASKED_PRICE_FEATURES, strict=True):
        values = pd.to_numeric(samples[original], errors="raise").astype(float)
        if np.isinf(values.to_numpy()).any():
            raise ValueError(f"{original} 不能含非有限无穷值")
        extended[masked] = values
    masks = pd.DataFrame(False, index=context.index, columns=MASKED_PRICE_FEATURES)
    references: dict[int, list[dict[str, Any]]] = {}
    for event_index, event in enumerate(archive.events):
        available_day = event.source_date + timedelta(days=assumption.lag_calendar_days)
        available = pd.Timestamp(
            datetime.combine(available_day, time(assumption.available_hour), local_zone)
        )
        event_day = pd.Timestamp(event.event_date)
        eligible = (
            (context["fund_code"] == event.fund_code)
            & (event_day <= context["base_nav_date"])
            & (available <= cutoffs)
        )
        event_masks = {
            column: eligible & (context[f"lag_date_{lag}"] < event_day)
            for column, lag in _LOOKBACKS.items()
        }
        any_mask = pd.DataFrame(event_masks).any(axis=1)
        for column, condition in event_masks.items():
            masks[column] |= condition
        for position in np.flatnonzero(any_mask.to_numpy()):
            references.setdefault(int(position), []).append(
                {
                    "event_index": event_index,
                    "event_date": event.event_date.isoformat(),
                    "source_date": event.source_date.isoformat(),
                    "source_url": archive_payload["events"][event_index]["source_url"],
                    "source_role": event.source_role,
                    "retrieved_at": archive_payload["events"][event_index]["retrieved_at"],
                    "response_sha256": event.response_sha256,
                    "assumed_available_at": available.isoformat(),
                    "masked_columns": [
                        column
                        for column in MASKED_PRICE_FEATURES
                        if event_masks[column].iloc[position]
                    ],
                }
            )
    for column in MASKED_PRICE_FEATURES:
        positions = np.flatnonzero(masks[column].to_numpy())
        extended.iloc[positions, extended.columns.get_loc(column)] = np.nan
    affected = [
        {
            "fund_code": context.iloc[position]["fund_code"],
            "base_nav_date": context.iloc[position]["base_nav_date"].date().isoformat(),
            "cutoff_at": cutoffs.iloc[position].isoformat(),
            "masked_columns": [
                column for column in MASKED_PRICE_FEATURES if masks[column].iloc[position]
            ],
            "event_references": references[position],
        }
        for position in sorted(references)
    ]
    metadata = {
        "format": "fund-research-event-masked-features",
        "schema_version": 1,
        "usage_restriction": "archival_research_only",
        "point_in_time_status": "historical_archive_assumption",
        "masked_feature_columns": MASKED_PRICE_FEATURES.copy(),
        "mask_counts": {column: int(masks[column].sum()) for column in MASKED_PRICE_FEATURES},
        "affected_samples": affected,
        "availability_assumption": archive_payload["availability_assumption"],
        "event_archive": archive_payload,
        "method": {
            "rule": "d[i-k] < event_date <= d[i] and assumed_available_at <= base_date cutoff",
            "lookbacks": _LOOKBACKS.copy(),
            "mask_count_definition": "rows matching the rule, including already missing input values",
            "availability": "source_date + lag_calendar_days at available_hour Asia/Shanghai; cutoff uses cutoff_hour",
            "duplicate_event_policy": "OR_keep_all_announcements",
            "volatility": "mask original volatility_5 independently with k=5; do not recompute from masked returns",
            "imputation_note": "existing fold-local median imputer(add_indicator=True); missing indicators add a signal",
            "labels_modified": False,
            "amounts_or_ratios_used": False,
        },
    }
    return extended, json.loads(json.dumps(metadata, ensure_ascii=False, allow_nan=False))
