# 功能概述：把本地 Huang–Luk 日频中国 EPU 工作簿转换为历史研究数值特征；
# 复用 pandas/openpyxl 读取 Excel、pandas 精确关联和 numpy.log1p，不采集或训练模型。
# 主要职责：prepare_epu_features 接受文件、下载清单和基金/基准日期键，返回 features
# DataFrame 与 provenance 字典。_source_manifest 核对原始字节哈希、大小及真实下载时间；
# _read_index 逐行区分日期、空行和已知页脚，记录移除行并拒绝未知内容、缺日及重复日期；
# _keys 校验唯一的六位基金代码和无时区日期。所有错误均拒绝输出，不填零或前向填充。
# 代码库关系：输出可交给 experiment.py 的 archive_assumption 模式；只保留 log_epu
# 一个因子，EPU 表示政策不确定性，不代表看空比例。此模块不写 CLI、账本或结果文件。
# 输入输出与副作用：仅读取指定 XLSX 及本模块源码；下载清单和输入 DataFrame 不修改。
# source_date 精确等于基准日减自然日 lag，假定可用时刻为基准日 available_hour 整点，
# cutoff_at 固定基准日上海时间 23:00。provenance 保留真实 retrieved_at、原始下载
# 清单、行审计及本方法源码哈希；这些时间是假设，不生成 observed_at 或历史已核验标签。
# 来源清单中的显式 temporal_integrity 由 models 统一检查；质疑或拒绝状态在解析前阻断，
# 未验证状态原样保留，缺字段不自动补为可信，证据引用只作文本留存。

from __future__ import annotations

import hashlib
import io
import re
from copy import deepcopy
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .models import check_temporal_integrity

_TIMEZONE = "Asia/Shanghai"
_KNOWN_FOOTER = "18 June 2022 updated"
_KEY_COLUMNS = ["fund_code", "base_nav_date"]


def _source_manifest(raw: bytes, manifest: dict[str, Any]) -> tuple[str, str]:
    """校验下载清单；返回实际 SHA256 与带时区的下载时间。"""
    if not isinstance(manifest, dict):
        raise ValueError("source_manifest 必须是下载清单对象")
    check_temporal_integrity(manifest, location="source_manifest")
    expected = manifest.get("sha256")
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
        raise ValueError("下载清单必须含完整 sha256")
    actual = hashlib.sha256(raw).hexdigest()
    if expected.lower() != actual:
        raise ValueError("XLSX SHA256 与下载清单不符")
    size = manifest.get("bytes")
    if isinstance(size, bool) or not isinstance(size, int) or size != len(raw):
        raise ValueError("XLSX 字节数与下载清单 bytes 不符")
    try:
        retrieved_at = pd.Timestamp(manifest.get("retrieved_at"))
    except (TypeError, ValueError) as exc:
        raise ValueError("retrieved_at 必须是带时区的真实下载时间") from exc
    if pd.isna(retrieved_at) or retrieved_at.tzinfo is None:
        raise ValueError("retrieved_at 必须是带时区的真实下载时间")
    if retrieved_at > pd.Timestamp.now(tz="UTC"):
        raise ValueError("retrieved_at 不能晚于当前时间")
    return actual, retrieved_at.isoformat()


def _read_index(raw: bytes) -> tuple[pd.DataFrame, dict[str, Any]]:
    """解析两列数据；仅移除显式识别并留证的空行和已知页脚。"""
    frame = pd.read_excel(
        io.BytesIO(raw),
        sheet_name="CNEPU_Daily",
        engine="openpyxl",
        dtype=object,
        keep_default_na=False,
    )
    if list(frame.columns) != ["Date", "CNEPU_Daily"]:
        raise ValueError("EPU 工作表必须恰含 Date、CNEPU_Daily 两列")
    rows: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    footer_seen = False
    for position, (day, value) in enumerate(frame.itertuples(index=False, name=None), start=2):
        if day == "" and value == "":
            removed.append({"excel_row": position, "kind": "blank", "cells": ["", ""]})
            continue
        if day == _KNOWN_FOOTER and value == "":
            if footer_seen:
                raise ValueError("EPU 已知页脚重复")
            footer_seen = True
            removed.append({"excel_row": position, "kind": "known_footer", "cells": [day, ""]})
            continue
        if not isinstance(day, str) or not re.fullmatch(r"[0-9]{4}\.[0-9]{2}\.[0-9]{2}", day):
            raise ValueError(f"EPU 第 {position} 行包含未知日期或页脚: {day!r}")
        if footer_seen:
            raise ValueError("EPU 页脚后不能再出现数据行")
        try:
            parsed = datetime.strptime(day, "%Y.%m.%d")
        except ValueError as exc:
            raise ValueError(f"EPU 第 {position} 行日期无效: {day}") from exc
        if isinstance(value, bool) or value == "":
            raise ValueError(f"EPU 第 {position} 行必须是非负有限数值")
        try:
            numeric = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"EPU 第 {position} 行必须是非负有限数值") from exc
        if not np.isfinite(numeric) or numeric < 0:
            raise ValueError(f"EPU 第 {position} 行必须是非负有限数值")
        rows.append({"source_date": parsed, "log_epu": float(np.log1p(numeric))})
    if not rows:
        raise ValueError("EPU 工作表没有日频数据")
    index = pd.DataFrame(rows).sort_values("source_date").reset_index(drop=True)
    if index["source_date"].duplicated().any():
        raise ValueError("EPU 来源日期重复，不能自行选择修订版本")
    dates = index["source_date"]
    if len(index) != (dates.iloc[-1] - dates.iloc[0]).days + 1:
        raise ValueError("EPU 来源日期不完整，存在缺失自然日")
    audit = {
        "sheet_name": "CNEPU_Daily",
        "raw_rows": len(frame),
        "data_rows": len(index),
        "removed_rows": removed,
        "source_date_range": {
            "start": dates.iloc[0].date().isoformat(),
            "end": dates.iloc[-1].date().isoformat(),
        },
    }
    return index, audit


def _keys(frame: pd.DataFrame) -> pd.DataFrame:
    """验证实验关联键，保留调用者行顺序和基金代码前导零。"""
    if (
        not isinstance(frame, pd.DataFrame)
        or len(frame.columns) != 2
        or set(frame.columns) != set(_KEY_COLUMNS)
    ):
        raise ValueError("keys_dataframe 必须仅含 fund_code、base_nav_date 两列")
    if frame.empty or frame.isna().any().any():
        raise ValueError("基金日期键不能为空或含空值")
    result = frame[_KEY_COLUMNS].copy()
    if (
        not result["fund_code"]
        .map(lambda value: isinstance(value, str) and re.fullmatch(r"[0-9]{6}", value) is not None)
        .all()
    ):
        raise ValueError("fund_code 必须为六位数字字符串，保留前导零")
    if (
        not result["base_nav_date"]
        .map(lambda value: isinstance(value, (str, date, np.datetime64)))
        .all()
    ):
        raise ValueError("base_nav_date 必须是日期，不能使用数字时间戳")
    dates = pd.to_datetime(result["base_nav_date"], errors="raise")
    if not pd.api.types.is_datetime64_dtype(dates) or dates.isna().any():
        raise ValueError("base_nav_date 必须是无时区的日期")
    if (dates != dates.dt.normalize()).any():
        raise ValueError("base_nav_date 不能携带日内时间")
    result["base_nav_date"] = dates
    if result.duplicated(_KEY_COLUMNS).any():
        raise ValueError("基金日期键重复")
    return result


def prepare_epu_features(
    xlsx_path: str | Path,
    source_manifest: dict[str, Any],
    keys_dataframe: pd.DataFrame,
    *,
    lag_calendar_days: int = 1,
    available_hour: int = 12,
) -> dict[str, Any]:
    """返回精确日期匹配的 log1p(EPU) 特征和历史档案来源；不写文件。"""
    if (
        isinstance(lag_calendar_days, bool)
        or not isinstance(lag_calendar_days, int)
        or lag_calendar_days < 1
    ):
        raise ValueError("lag_calendar_days 必须为正整数")
    if (
        isinstance(available_hour, bool)
        or not isinstance(available_hour, int)
        or not 0 <= available_hour <= 22
    ):
        raise ValueError("available_hour 必须为 0..22 的整数")
    keys = _keys(keys_dataframe)
    raw = Path(xlsx_path).read_bytes()
    actual_hash, retrieved_at = _source_manifest(raw, source_manifest)
    index, audit = _read_index(raw)
    # 已校验为无时区午夜；显式自然日单位避免 pandas/NumPy 隐式 generic timedelta。
    keys["source_date"] = keys["base_nav_date"].to_numpy() - np.timedelta64(lag_calendar_days, "D")
    features = keys.merge(index, on="source_date", how="left", validate="many_to_one", sort=False)
    if features["log_epu"].isna().any():
        missing = (
            features.loc[features["log_epu"].isna(), "source_date"].dt.strftime("%Y-%m-%d").unique()
        )
        raise ValueError(f"EPU 缺少精确匹配的来源日期，不填充: {missing.tolist()}")
    base_local = features["base_nav_date"].dt.tz_localize(_TIMEZONE)
    features["assumed_available_at"] = base_local + pd.DateOffset(hours=available_hour)
    features["cutoff_at"] = base_local + pd.DateOffset(hours=23)
    features = features[
        _KEY_COLUMNS + ["source_date", "assumed_available_at", "cutoff_at", "log_epu"]
    ]
    provenance = {
        "kind": "historical_archive",
        "retrieved_at": retrieved_at,
        "availability_assumption": {
            "lag_calendar_days": lag_calendar_days,
            "available_hour": available_hour,
            "timezone": _TIMEZONE,
        },
        "manifest": {
            "source_manifest": deepcopy(source_manifest),
            "source_file": Path(xlsx_path).name,
            "sha256": actual_hash,
            "bytes": len(raw),
            "row_audit": audit,
            "method": {
                "feature": "log_epu",
                "transform": "numpy.log1p(CNEPU_Daily); finite nonnegative input",
                "join": "exact source_date = base_nav_date - lag_calendar_days; no filling",
                "cutoff": "base_nav_date 23:00 Asia/Shanghai",
                "interpretation": "政策不确定性指数，不是正负情绪或看空比例",
                "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            },
            "time_status": "retrospectively_downloaded; historical availability and revisions not verified",
        },
    }
    return {"features": features, "provenance": provenance}
