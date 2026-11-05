# 功能概述：解析已保存的基金分红/份额折算页，并审计这些事件与原始单位净值跳变的关系。
# 主要职责：parse_event_page 核验字节、下载清单和基金身份，用 BeautifulSoup 定位表头与
# 明确空占位，再用 pandas.read_html 解析数据行；仅输出指定事件日期窗口，保留原文与重复。
# window_basis=lifecycle_overlap 另以登记日至发放日的闭区间选分红（拆分仍按折算日），
# 核验全表日期顺序并标注窗口内节点；使用独立输出格式，不能传入旧净值审计或自动结算。
# audit_nav_events 用 pandas 关联既有净值，列出事件相邻记录、原始收益、未匹配事件的
# 大幅变化及保守的特征影响窗口；不修改净值、标签、样本，也不推导含分红总收益。
# 代码库关系：复用 experiment._validate_history 与 PRICE_FEATURES 的基础行情契约；
# CLI 负责读写文件，market 负责下载，本模块两个公开入口均不联网、不调用 AKShare 或 LLM。
# 输入输出与副作用：输入原始 HTML bytes、单条下载清单及 DataFrame，返回 JSON 可序列化
# 字典；异常拒绝输出。retrieved_at 只证明调用方声明的获取时间，不能伪造历史 observed_at。
# 日期间隔与周末净值只标 needs_calendar_verification，来源事件仍待管理人公告复核。

from __future__ import annotations

import hashlib
import io
import re
from copy import deepcopy
from decimal import Decimal
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

from .experiment import PRICE_FEATURES, _validate_history

_DIVIDEND_HEADERS = {"年份", "权益登记日", "除息日", "分红发放日"}
_SPLIT_HEADERS = {"年份", "拆分折算日", "拆分类型", "拆分折算比例"}
_EMPTY_MARKERS = {"dividend": "暂无分红信息!", "share_conversion": "暂无拆分信息!"}
_OBSERVED_FEATURE_WINDOW = 5


def _day(value: Any, name: str) -> pd.Timestamp:
    if not isinstance(value, (str, pd.Timestamp)):
        raise ValueError(f"{name} 必须是 YYYY-MM-DD 日期")
    if isinstance(value, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value) is None:
        raise ValueError(f"{name} 必须是 YYYY-MM-DD 日期")
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is not None or stamp != stamp.normalize():
        raise ValueError(f"{name} 必须是无时区、非空日期")
    return stamp


def _fund_code(value: str) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[0-9]{6}", value) is None:
        raise ValueError("fund_code 必须是六位数字字符串")


def _manifest(raw: bytes, code: str, source: dict) -> dict:
    if not isinstance(raw, bytes) or not raw:
        raise ValueError("html_bytes 必须是非空原始 bytes")
    if not isinstance(source, dict):
        raise ValueError("source_manifest 必须是单条下载清单")
    if source.get("fund_code") != code:
        raise ValueError("下载清单 fund_code 与请求代码不一致")
    if source.get("status") != "downloaded_unparsed":
        raise ValueError("只接受 status=downloaded_unparsed 的完整下载清单")
    if source.get("url") != f"https://fundf10.eastmoney.com/fhsp_{code}.html":
        raise ValueError("下载清单 URL 必须是该基金指定的 HTTPS 分红送配页面")
    if type(source.get("http_status")) is not int or source["http_status"] != 200:
        raise ValueError("下载清单必须记录 HTTP 200")
    if type(source.get("bytes")) is not int or source["bytes"] != len(raw):
        raise ValueError("HTML 字节数与下载清单 bytes 不符")
    digest = hashlib.sha256(raw).hexdigest()
    expected = source.get("sha256")
    if not isinstance(expected, str) or expected.lower() != digest:
        raise ValueError("HTML SHA256 与下载清单不符")
    try:
        retrieved = pd.Timestamp(source.get("retrieved_at"))
    except (TypeError, ValueError) as error:
        raise ValueError("retrieved_at 必须是带时区的实际获取时间") from error
    if pd.isna(retrieved) or retrieved.tzinfo is None:
        raise ValueError("retrieved_at 必须是带时区的实际获取时间")
    if retrieved > pd.Timestamp.now(tz="UTC"):
        raise ValueError("retrieved_at 不能晚于当前时间")
    return deepcopy(source)


def _event_tables(soup: BeautifulSoup) -> dict[str, tuple[Any, list[str], int | None]]:
    found = {}
    for table in soup.find_all("table"):
        first_row = table.find("tr")
        if first_row is None:
            continue
        headers = [cell.get_text(" ", strip=True) for cell in first_row.find_all(["th", "td"])]
        if "除息日" in headers or "权益登记日" in headers:
            amount_headers = [
                name for name in headers if re.fullmatch(r"每(?:[1-9][0-9]*)?份分红", name)
            ]
            if (
                len(headers) != 5
                or len(set(headers)) != 5
                or len(amount_headers) != 1
                or set(headers) != _DIVIDEND_HEADERS | set(amount_headers)
            ):
                raise ValueError("分红表头不符合已知字段契约")
            base_match = re.fullmatch(r"每([1-9][0-9]*)?份分红", amount_headers[0])
            kind, base = "dividend", int(base_match.group(1) or 1)
        elif "拆分折算日" in headers or "拆分折算比例" in headers:
            if len(headers) != 4 or set(headers) != _SPLIT_HEADERS:
                raise ValueError("拆分表头不符合已知字段契约")
            kind, base = "share_conversion", None
        else:
            continue
        if kind in found:
            raise ValueError(f"同页出现多个 {kind} 事件表，不能静默选择")
        found[kind] = (table, headers, base)
    if set(found) != set(_EMPTY_MARKERS):
        raise ValueError("页面缺少完整的分红和拆分事件表")
    return found


def parse_event_page(
    html_bytes: bytes,
    *,
    fund_code: str,
    source_manifest: dict,
    start_date: str,
    end_date: str,
    window_basis: str = "event_date",
) -> dict[str, Any]:
    """默认按事件日；显式生命周期模式包含与窗口相交的登记至发放区间。"""
    if window_basis not in {"event_date", "lifecycle_overlap"}:
        raise ValueError("window_basis 必须为 event_date 或 lifecycle_overlap")
    _fund_code(fund_code)
    start, end = _day(start_date, "start_date"), _day(end_date, "end_date")
    if start > end:
        raise ValueError("start_date 不能晚于 end_date")
    source = _manifest(html_bytes, fund_code, source_manifest)
    soup = BeautifulSoup(html_bytes, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    if re.findall(r"[（(]([0-9]{6})[)）]", title) != [fund_code] or "分红送配" not in title:
        raise ValueError("页面 title 的基金代码或分红送配身份不匹配")
    tables, events = {}, []
    for kind, (table, headers, header_base) in _event_tables(soup).items():
        body_rows = table.find_all("tr")[1:]
        raw_rows = [
            [cell.get_text(" ", strip=True) for cell in row.find_all(["th", "td"])]
            for row in body_rows
        ]
        marker = _EMPTY_MARKERS[kind]
        info = {
            "source_status": "events_present",
            "columns": headers,
            "total_rows": len(raw_rows),
            "included_rows": 0,
            "excluded_before": 0,
            "excluded_after": 0,
            "empty_marker": None,
        }
        tables[kind] = info
        # 上游空拆分表有 colspan=5，但表头只有四列；先核对唯一明确占位，避免误判成数据。
        if any("暂无" in cell for row in raw_rows for cell in row):
            if len(raw_rows) != 1 or not raw_rows[0] or set(raw_rows[0]) != {marker}:
                raise ValueError(f"{kind} 含错误占位或混合占位与数据")
            info.update(source_status="confirmed_empty", total_rows=0, empty_marker=marker)
            continue
        if not raw_rows:
            raise ValueError(f"{kind} 表无数据且无明确空占位")
        frames = pd.read_html(
            io.StringIO(str(table)),
            header=0,
            keep_default_na=False,
            converters={name: str for name in headers},
        )
        if (
            len(frames) != 1
            or list(frames[0].columns) != headers
            or len(frames[0]) != len(raw_rows)
        ):
            raise ValueError(f"{kind} 数据行结构与表头不一致")
        event_date_field = "除息日" if kind == "dividend" else "拆分折算日"
        for position, row in enumerate(frames[0].to_dict(orient="records")):
            event_day = _day(row[event_date_field], event_date_field)
            lifecycle_start = lifecycle_end = event_day
            milestones = {"event_date": event_day}
            if window_basis == "lifecycle_overlap" and kind == "dividend":
                lifecycle_start = _day(row["权益登记日"], "权益登记日")
                lifecycle_end = _day(row["分红发放日"], "分红发放日")
                if not lifecycle_start <= event_day <= lifecycle_end:
                    raise ValueError("分红日期必须满足登记日 <= 除息日 <= 发放日")
                milestones = {
                    "record_date": lifecycle_start,
                    "ex_date": event_day,
                    "payment_date": lifecycle_end,
                }
            if lifecycle_end < start:
                info["excluded_before"] += 1
                continue
            if lifecycle_start > end:
                info["excluded_after"] += 1
                continue
            event = {
                "fund_code": fund_code,
                "event_type": kind,
                "event_date": event_day.date().isoformat(),
                "source_row_number": position + 2,
                "source_sha256": source["sha256"].lower(),
                "raw_row": row,
                "raw_cells": raw_rows[position],
            }
            if kind == "dividend":
                amount_header = next(name for name in headers if name not in _DIVIDEND_HEADERS)
                raw_amount = row[amount_header]
                match = re.fullmatch(r"每([1-9][0-9]*)?份派现金([0-9]+(?:\.[0-9]+)?)元", raw_amount)
                if match is None:
                    raise ValueError("分红原文缺少明确的每份基数、现金金额或元单位")
                base = int(match.group(1) or 1)
                if base != header_base:
                    raise ValueError("分红原文基数与表头基数不一致")
                amount = Decimal(match.group(2))
                if not np.isfinite(float(amount)):
                    raise ValueError("分红现金金额必须有限")
                event.update(
                    record_date=_day(row["权益登记日"], "权益登记日").date().isoformat(),
                    payment_date=_day(row["分红发放日"], "分红发放日").date().isoformat(),
                    distribution_raw=raw_amount,
                    distribution_base=base,
                    amount_per_base=float(amount),
                    amount_per_unit=float(amount / base),
                )
            else:
                raw_ratio = row["拆分折算比例"]
                match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)[:：]([0-9]+(?:\.[0-9]+)?)", raw_ratio)
                if match is None:
                    raise ValueError("拆分比例必须是明确的 左值:右值，不能按百分比解析")
                left, right = (Decimal(value) for value in match.groups())
                if (
                    left <= 0
                    or right <= 0
                    or not all(np.isfinite(float(v)) for v in (left, right, right / left))
                ):
                    raise ValueError("拆分比例两端及换算因子必须是有限正数")
                if not row["拆分类型"]:
                    raise ValueError("拆分类型不能为空")
                event.update(
                    conversion_type=row["拆分类型"],
                    ratio_raw=raw_ratio,
                    ratio_left=float(left),
                    ratio_right=float(right),
                    factor=float(right / left),
                )
            if window_basis == "lifecycle_overlap":
                event.update(
                    lifecycle_start=lifecycle_start.date().isoformat(),
                    lifecycle_end=lifecycle_end.date().isoformat(),
                    milestones_in_window=[
                        name for name, day in milestones.items() if start <= day <= end
                    ],
                )
            events.append(event)
            info["included_rows"] += 1
    result = {
        "format": "fund-research-nav-events"
        if window_basis == "event_date"
        else "fund-research-event-lifecycles",
        "schema_version": 1,
        "status": "parsed",
        "fund_code": fund_code,
        "window": {"start_date": start.date().isoformat(), "end_date": end.date().isoformat()},
        "title": title,
        "source_manifest": source,
        "tables": tables,
        "events": events,
        "duplicates_retained": True,
        "point_in_time_status": "historical_publication_unverified",
        "event_verification": "source_table_only_requires_manager_announcement",
    }
    if window_basis == "lifecycle_overlap":
        result.update(
            window_basis=window_basis,
            selection_rule="record_date <= window_end and payment_date >= window_start; splits use event_date",
            purpose="event_discovery_only",
            automatic_settlement=False,
        )
    return result


def audit_nav_events(
    history: pd.DataFrame, event_sources: list[dict], *, jump_threshold: float = 0.20
) -> dict[str, Any]:
    """关联原始净值与来源事件；返回审计证据，禁止据此自动修正或剔除数据。"""
    if (
        not isinstance(jump_threshold, Real)
        or isinstance(jump_threshold, bool)
        or not np.isfinite(jump_threshold)
        or jump_threshold <= 0
    ):
        raise ValueError("jump_threshold 必须为有限正数")
    nav = _validate_history(history)
    if not isinstance(event_sources, list) or not event_sources:
        raise ValueError("event_sources 必须是非空的 parse_event_page 结果列表")
    parsed_events = []
    for source_id, source in enumerate(event_sources):
        if (
            not isinstance(source, dict)
            or source.get("format") != "fund-research-nav-events"
            or source.get("schema_version") != 1
            or source.get("status") != "parsed"
            or not isinstance(source.get("events"), list)
        ):
            raise ValueError("event_sources 包含非本模块解析结果")
        _fund_code(source.get("fund_code"))
        start = _day(source["window"]["start_date"], "来源窗口开始")
        end = _day(source["window"]["end_date"], "来源窗口结束")
        for event in source["events"]:
            day = _day(event["event_date"], "event_date")
            if event["fund_code"] != source["fund_code"] or not start <= day <= end:
                raise ValueError("事件代码或日期超出其来源窗口")
            parsed_events.append({"source_index": source_id, "event": deepcopy(event), "day": day})
    for code, group in nav.groupby("fund_code", sort=False):
        if not any(
            source["fund_code"] == code
            and _day(source["window"]["start_date"], "来源窗口开始") <= group.nav_date.min()
            and _day(source["window"]["end_date"], "来源窗口结束") >= group.nav_date.max()
            for source in event_sources
        ):
            raise ValueError(f"基金 {code} 缺少覆盖输入净值区间的事件来源")
    nav["previous_nav_date"] = nav.groupby("fund_code")["nav_date"].shift(1)
    nav["raw_return"] = nav.groupby("fund_code")["unit_nav"].pct_change(fill_method=None)
    if not np.isfinite(nav.loc[nav.previous_nav_date.notna(), "raw_return"]).all():
        raise ValueError("原始单位净值比值产生非有限收益率")
    event_keys = pd.DataFrame(
        [
            {"event_index": index, "fund_code": item["event"]["fund_code"], "nav_date": item["day"]}
            for index, item in enumerate(parsed_events)
        ],
        columns=["event_index", "fund_code", "nav_date"],
    )
    event_keys["nav_date"] = pd.to_datetime(event_keys["nav_date"])
    linked = event_keys.merge(
        nav[["fund_code", "nav_date", "previous_nav_date", "raw_return"]],
        on=["fund_code", "nav_date"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    event_by_nav = (
        linked.loc[linked["_merge"] == "both"]
        .groupby(["fund_code", "nav_date"])["event_index"]
        .agg(list)
        .to_dict()
    )
    intervals, unexplained, matches = [], [], []
    for row in nav.loc[nav.previous_nav_date.notna()].itertuples(index=False):
        matching = event_by_nav.get((row.fund_code, row.nav_date), [])
        interval = {
            "fund_code": row.fund_code,
            "base_nav_date": row.previous_nav_date.date().isoformat(),
            "target_nav_date": row.nav_date.date().isoformat(),
            "calendar_days": (row.nav_date - row.previous_nav_date).days,
            "raw_return": float(row.raw_return),
            "matched_event_indices": matching,
            "calendar_status": "needs_calendar_verification",
        }
        intervals.append(interval)
        if abs(row.raw_return) > jump_threshold and not matching:
            unexplained.append(
                {**interval, "event_match_status": "no_matching_event_in_supplied_sources"}
            )
    for index, item in enumerate(parsed_events):
        event, day = item["event"], item["day"]
        group = nav.loc[nav.fund_code == event["fund_code"]].reset_index(drop=True)
        before, after = group.loc[group.nav_date < day], group.loc[group.nav_date > day]
        on_date = group.loc[group.nav_date == day]
        matched = next((row for row in intervals if index in row["matched_event_indices"]), None)
        affected = []
        if not on_date.empty:
            first_index = int(on_date.index[0])
            affected = (
                group.iloc[first_index : first_index + _OBSERVED_FEATURE_WINDOW]
                .nav_date.dt.strftime("%Y-%m-%d")
                .tolist()
            )
        matches.append(
            {
                "source_index": item["source_index"],
                "event": event,
                "has_nav_on_event_date": not on_date.empty,
                "event_date_status": "matched_observed_nav_date"
                if not on_date.empty
                else "not_matched_needs_calendar_verification",
                "previous_nav_date": before.nav_date.iloc[-1].date().isoformat()
                if not before.empty
                else None,
                "following_nav_date": after.nav_date.iloc[0].date().isoformat()
                if not after.empty
                else None,
                "raw_return": matched["raw_return"] if matched else None,
                "return_interval": matched,
                "affected_feature_base_dates": affected,
            }
        )
    weekend = nav.loc[nav.nav_date.dt.dayofweek >= 5, ["fund_code", "nav_date"]].copy()
    weekend["nav_date"] = weekend.nav_date.dt.strftime("%Y-%m-%d")
    return {
        "status": "completed",
        "purpose": "raw_unit_nav_event_audit",
        "source_summaries": [
            {
                key: deepcopy(source[key])
                for key in ("fund_code", "window", "source_manifest", "tables")
            }
            for source in event_sources
        ],
        "jump_threshold": float(jump_threshold),
        "event_matches": matches,
        "nav_intervals": intervals,
        "unexplained_jumps": unexplained,
        "weekend_nav_dates": weekend.to_dict(orient="records"),
        "calendar_status": "needs_calendar_verification",
        "feature_impact": {
            "features": PRICE_FEATURES.copy(),
            "rule": "exact_event_nav_row_and_next_4_observed_nav_base_rows",
            "total_observed_nav_bases": _OBSERVED_FEATURE_WINDOW,
            "calendar_interpretation": "observed_rows_not_verified_trading_days",
            "scope": "PRICE_FEATURES_only_not_longer_technical_indicators",
            "automatic_exclusion": False,
        },
        "nav_modified": False,
        "total_return_computed": False,
        "event_verification": "source_table_only_requires_manager_announcement",
        "point_in_time_status": "historical_publication_unverified",
    }
