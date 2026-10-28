# 功能概述：读取本地 CMIN 三列标题 XLSX，生成可追溯的字面词出现率档案特征；
# 复用 pandas/openpyxl、numpy，不实现搜索、语义情绪分析、行情读取或模型训练。
# 主要职责：read_cmin_titles 按 sources 与 Excel 原行顺序返回 rows/audit；_read_rows
# 限定单工作表三列，校验 2018–2021 午夜日期和非空文本；字符串日期只接受完整 ISO
# YYYY-MM-DD，不猜年/月精度或歧义斜线格式，Excel 日期对象继续校验。_source 验证实际文件字节、
# SHA256、Git blob SHA1 与来源字段；commit 归属仍属清单声明，不是离线认证。
# prepare_title_features 复用 epu._keys 校验基金日期键，合并全部来源逐日计数，固定五词
# 逐标题仅计是否出现。重复行与重复标题保留，所有基金共用同一全市场标题代理。
# _summary 记录日期覆盖、缺月、重复和占位来源；_checked_archive 核对 read 输出的
# 固定契约与行/审计摘要，防止无意改动。这些本地哈希不是签名或来源真实性证明。
# 代码库关系：epu._source_manifest 复用既有字节/真实获取时间检查；输出可交给
# experiment 的 archive_assumption/development_only 入口，不产生正式前向记录。
# 输入输出与副作用：仅读取明确传入的 XLSX 与本模块源码，不改输入，不写文件或联网。
# 零记录日仅在声明的 2018–2021 来源日历内补 count=0，五词 share 保持 NaN；这不代表
# 全网无新闻。source_date=base-lag，假定可用时刻为基准日上海整点，cutoff 固定 23:00；
# retrieved_at 仅保存真实获取时间，归档没有历史 vintage，不伪造 observed_at。
# models.check_temporal_integrity 在读取来源和消费既有 audit 时检查全部嵌套来源判断；
# 任一 challenged/rejected 均阻止特征准备，未验证声明在原 audit/provenance 中原样保留。

from __future__ import annotations

import hashlib
import io
import json
import re
from copy import deepcopy
from datetime import date
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pandas as pd
from pydantic import HttpUrl

from .epu import _keys, _source_manifest
from .models import check_temporal_integrity

TITLE_WORDS = ("快跑", "恐慌", "暴跌", "大跌", "下跌")
TITLE_FEATURES = ["title_log_count", *[f"literal_title_share_{word}" for word in TITLE_WORDS]]
_START, _END = "2018-01-01", "2021-12-31"
_TIMEZONE = "Asia/Shanghai"
_VALUE_COLUMNS = ["source_date", "title", "source_name"]
_ROW_COLUMNS = _VALUE_COLUMNS + [
    "source_sha256",
    "repository_path",
    "excel_row",
    "source_placeholder",
]


def _json_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    ).hexdigest()


def _rows_hash(frame: pd.DataFrame) -> str:
    return hashlib.sha256(
        frame.to_csv(index=False, date_format="%Y-%m-%dT%H:%M:%S.%f", lineterminator="\n").encode(
            "utf-8"
        )
    ).hexdigest()


def _source(source: dict) -> tuple[bytes, dict]:
    if not isinstance(source, dict):
        raise ValueError("每个 source 必须是来源清单对象")
    path = source.get("xlsx_path")
    if not isinstance(path, (str, Path)) or not str(path).strip():
        raise ValueError("source 必须提供 xlsx_path")
    repository_path = source.get("repository_path")
    if (
        not isinstance(repository_path, str)
        or not repository_path.strip()
        or repository_path == "."
        or PurePosixPath(repository_path).is_absolute()
        or ".." in PurePosixPath(repository_path).parts
        or PurePosixPath(repository_path).as_posix() != repository_path
    ):
        raise ValueError("repository_path 必须是规范的仓库内相对路径")
    for key in ("commit_sha", "git_blob_sha"):
        if not isinstance(source.get(key), str) or not re.fullmatch(
            r"[0-9a-fA-F]{40}", source[key]
        ):
            raise ValueError(f"source 必须提供完整 {key}")
    if not isinstance(source.get("url"), str):
        raise ValueError("source 必须提供 HTTP(S) url")
    HttpUrl(source["url"])
    raw = Path(path).read_bytes()
    _source_manifest(raw, source)
    blob = hashlib.sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw).hexdigest()
    if blob != source["git_blob_sha"].lower():
        raise ValueError("XLSX Git blob SHA1 与 git_blob_sha 不符")
    saved = deepcopy(source)
    saved["xlsx_path"] = str(path)
    _json_hash(saved)
    return raw, saved


def _dates(values: pd.Series) -> pd.Series:
    if not values.map(lambda x: isinstance(x, (str, date, np.datetime64))).all():
        raise ValueError("source_date 必须是日期，不能使用数字时间戳")
    if not values.map(
        lambda x: (
            not isinstance(x, str) or re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", x) is not None
        )
    ).all():
        raise ValueError("source_date 日期无效：字符串必须是完整 ISO YYYY-MM-DD")
    try:
        dates = pd.to_datetime(values, errors="raise", format="mixed")
    except (TypeError, ValueError) as exc:
        raise ValueError("source_date 日期无效") from exc
    if dates.isna().any():
        raise ValueError("source_date 日期无效，不能包含空值")
    if not pd.api.types.is_datetime64_dtype(dates) or (dates != dates.dt.normalize()).any():
        raise ValueError("source_date 必须是无时区的午夜日期")
    if not dates.between(_START, _END).all():
        raise ValueError("source_date 必须位于声明的 2018–2021 日历内")
    return dates


def _read_rows(raw: bytes, source: dict) -> pd.DataFrame:
    with pd.ExcelFile(io.BytesIO(raw), engine="openpyxl") as workbook:
        if len(workbook.sheet_names) != 1:
            raise ValueError("CMIN 工作簿必须只有一个工作表，不能忽略额外表格")
        frame = pd.read_excel(workbook, header=None, dtype=object, keep_default_na=False)
    if len(frame.columns) != 3 or frame.empty:
        raise ValueError("CMIN 工作表必须是非空且恰有三列 source_date/title/source_name")
    frame.columns = _VALUE_COLUMNS
    frame["source_date"] = _dates(frame["source_date"])
    for column in ("title", "source_name"):
        if not frame[column].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
            raise ValueError(f"CMIN {column} 必须是非空文本")
    frame["source_sha256"] = source["sha256"].lower()
    frame["repository_path"] = source["repository_path"]
    frame["excel_row"] = np.arange(1, len(frame) + 1)
    frame["source_placeholder"] = frame["source_name"].str.strip().eq("--")
    return frame


def _summary(frame: pd.DataFrame) -> dict:
    dates = frame["source_date"]
    all_months = pd.period_range(_START, _END, freq="M")
    observed_months = dates.dt.to_period("M").unique()
    return {
        "row_count": len(frame),
        "source_date_range": {
            "start": dates.min().date().isoformat(),
            "end": dates.max().date().isoformat(),
        },
        "distinct_source_dates": int(dates.nunique()),
        "missing_months_in_declared_calendar": [
            str(month) for month in all_months if month not in observed_months
        ],
        "duplicate_title_rows": int(frame.duplicated("title", keep=False).sum()),
        "duplicate_title_excess_rows": int(frame.duplicated("title").sum()),
        "duplicate_full_rows": int(frame.duplicated(_VALUE_COLUMNS, keep=False).sum()),
        "duplicate_full_excess_rows": int(frame.duplicated(_VALUE_COLUMNS).sum()),
        "source_placeholder_rows": int(frame["source_placeholder"].sum()),
    }


def read_cmin_titles(sources: list[dict]) -> dict[str, Any]:
    """按来源和工作表行序保留全部标题；字节、日期或来源不符时拒绝输出。"""
    if not isinstance(sources, list) or not sources:
        raise ValueError("sources 必须是非空来源清单列表")
    check_temporal_integrity(sources, location="sources")
    frames, files, paths = [], [], set()
    for source in sources:
        raw, saved = _source(source)
        if saved["repository_path"] in paths:
            raise ValueError("同一 repository_path 不能重复输入")
        paths.add(saved["repository_path"])
        frame = _read_rows(raw, saved)
        frames.append(frame)
        files.append({"source": saved, **_summary(frame)})
    rows = pd.concat(frames, ignore_index=True)
    audit = {
        "kind": "cmin_title_archive",
        "declared_calendar": {"start": _START, "end": _END},
        "files": files,
        **_summary(rows),
        "rows_sha256": _rows_hash(rows),
        "duplicate_policy": "retain all source rows and repeated titles across and within files",
        "source_placeholder": "source_name '--' is retained and flagged; source identity unknown",
        "integrity_note": "local byte and manifest checks, not signed provenance or commit membership proof",
        "time_status": "retrospectively downloaded; historical availability and revisions not verified",
    }
    audit["audit_sha256"] = _json_hash(audit)
    return {"rows": rows, "audit": audit}


def _checked_archive(archive: dict) -> tuple[pd.DataFrame, dict]:
    if not isinstance(archive, dict) or not isinstance(archive.get("audit"), dict):
        raise ValueError("archive 必须来自 read_cmin_titles，含 rows 与 audit")
    rows, audit = archive.get("rows"), deepcopy(archive["audit"])
    check_temporal_integrity(audit, location="title_archive.audit")
    if (
        not isinstance(rows, pd.DataFrame)
        or rows.empty
        or list(rows.columns) != _ROW_COLUMNS
        or audit.get("kind") != "cmin_title_archive"
        or audit.get("declared_calendar") != {"start": _START, "end": _END}
        or not isinstance(audit.get("files"), list)
        or not audit["files"]
    ):
        raise ValueError("archive 不符合 read_cmin_titles 的行/审计契约")
    fingerprint = audit.pop("audit_sha256", None)
    if fingerprint != _json_hash(audit) or audit.get("rows_sha256") != _rows_hash(rows):
        raise ValueError("archive rows 或 audit 已修改，与读取时的摘要不一致")
    _dates(rows["source_date"])
    if any(audit.get(key) != value for key, value in _summary(rows).items()):
        raise ValueError("archive 行内容与审计统计不一致")
    audit["audit_sha256"] = fingerprint
    return rows.copy(deep=True), audit


def prepare_title_features(
    archive: dict,
    keys_dataframe: pd.DataFrame,
    *,
    lag_calendar_days: int = 1,
    available_hour: int = 12,
) -> dict[str, Any]:
    """把固定五词的字面标题出现率关联到全部基金日期键；不做语义或训练。"""
    if (
        isinstance(lag_calendar_days, bool)
        or not isinstance(lag_calendar_days, int)
        or lag_calendar_days < 1
    ):
        raise ValueError("lag_calendar_days 必须为正整数")
    if (
        isinstance(available_hour, bool)
        or not isinstance(available_hour, int)
        or not 0 <= available_hour <= 23
    ):
        raise ValueError("available_hour 必须为 0..23 的整数")
    rows, audit = _checked_archive(archive)
    keys = _keys(keys_dataframe)
    keys["source_date"] = keys["base_nav_date"].to_numpy() - np.timedelta64(lag_calendar_days, "D")
    if not keys["source_date"].between(_START, _END).all():
        raise ValueError("请求的 source_date 超出声明的 2018–2021 日历，不补零或丢弃基金日期键")
    word_columns = TITLE_FEATURES[1:]
    for word, column in zip(TITLE_WORDS, word_columns, strict=True):
        rows[column] = rows["title"].str.contains(word, regex=False).astype(int)
    groups = rows.groupby("source_date", sort=True)
    counts = groups.size().reindex(pd.date_range(_START, _END, freq="D"), fill_value=0)
    daily = groups[word_columns].mean().reindex(counts.index)
    daily["title_log_count"] = np.log1p(counts)
    daily.index.name = "source_date"
    features = keys.merge(daily, on="source_date", how="left", validate="many_to_one", sort=False)
    local = features["base_nav_date"].dt.tz_localize(_TIMEZONE)
    features["assumed_available_at"] = local + np.timedelta64(available_hour, "h")
    features["cutoff_at"] = local + np.timedelta64(23, "h")
    features = features[
        ["fund_code", "base_nav_date", "source_date", "assumed_available_at", "cutoff_at"]
        + TITLE_FEATURES
    ]
    retrieved = max(pd.Timestamp(item["source"]["retrieved_at"]) for item in audit["files"])
    provenance = {
        "kind": "historical_archive",
        "retrieved_at": retrieved.isoformat(),
        "availability_assumption": {
            "lag_calendar_days": lag_calendar_days,
            "available_hour": available_hour,
            "timezone": _TIMEZONE,
        },
        "manifest": {
            "title_archive_audit": audit,
            "method": {
                "feature_columns": TITLE_FEATURES.copy(),
                "literal_words": list(TITLE_WORDS),
                "numerator": "pandas str.contains(regex=False), at most one hit per title per word",
                "denominator": "all retained title rows on source_date, including duplicate rows",
                "count": "numpy.log1p(all retained title rows on source_date)",
                "scope": "same all-market title proxy for every fund; no semantic sentiment inference",
                "empty_day": "zero archived rows gives log_count=0 and all shares=NaN; not no news on the web",
                "join": "exact source_date = base_nav_date - lag_calendar_days; preserve every input key",
                "cutoff": "base_nav_date 23:00 Asia/Shanghai",
                "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            },
            "time_status": audit["time_status"],
        },
    }
    return {"features": features, "provenance": provenance}
