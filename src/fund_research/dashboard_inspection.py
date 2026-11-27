# 功能概述：提供专用历史走势与逐日预测、模拟交易检视页面。
# 主要职责：保存基金和日期筛选上下文，展示净值缺口、方向成绩、批次盈利和追溯详情。
# 代码库关系：复用 dashboard_history 与 dashboard_daily 的纯投影，接收主页面已读取报告。
# 输入输出与副作用：只读已保存 JSON，通过 Streamlit 渲染；不写账本或获取新行情。

from datetime import date, datetime, timedelta, timezone

import pandas as pd
import streamlit as st

from fund_research.dashboard_daily import (
    GROUP_NAMES,
    daily_rows,
    direction_summary,
    selected_cases,
    trade_batches,
    trade_summary,
)
from fund_research.dashboard_history import WATCHED_FUNDS, history_window


def _rate(value):
    return f"{value:.2%}" if value is not None else "待结算"


def render_inspection(report, beijing):
    """同一筛选范围内比较历史净值、预测及买入批次结果。"""
    st.caption(f"报告更新时间：{beijing(report.get('generated_at'))}")
    st.caption("按基金和目标净值日检视历史记录。页面每30秒重读已保存报告。")
    try:
        generated = datetime.fromisoformat(report["generated_at"].replace("Z", "+00:00"))
        age = (datetime.now(timezone.utc) - generated).total_seconds() / 3600
    except (KeyError, ValueError, TypeError, AttributeError):
        age = None
    if age is not None and age > 24:
        st.warning("报告已超过24小时未更新，结果截至上方报告时间。下一次运行生成报告后更新。")
    if report.get("status") == "data_error":
        st.warning(
            "本报告包含数据核验问题：" + str(report.get("error") or "请查看账户总览的运行提示。")
        )
    market = report.get("market_history")
    market = market if isinstance(market, dict) else {}
    names = {
        row.get("fund_code"): row.get("name")
        for row in report.get("market_data", [])
        if isinstance(row, dict)
    }
    code = st.radio(
        "关注基金",
        WATCHED_FUNDS,
        format_func=lambda value: f"{names[value]}（{value}）" if names.get(value) else value,
        horizontal=True,
        key="inspection_fund",
    )
    points = (
        [
            row
            for row in market.get("points", [])
            if isinstance(row, dict) and row.get("fund_code") == code
        ]
        if isinstance(market.get("points", []), list)
        else []
    )
    cases = (
        [
            row
            for row in report.get("forecast_cases", [])
            if isinstance(row, dict)
            and isinstance(row.get("forecast"), dict)
            and row["forecast"].get("fund_code") == code
        ]
        if isinstance(report.get("forecast_cases", []), list)
        else []
    )
    dates = []
    for value in [row.get("nav_date") for row in points] + [
        row["forecast"].get("target_nav_date") for row in cases
    ]:
        try:
            dates.append(date.fromisoformat(value))
        except (TypeError, ValueError):
            pass
    if dates:
        first, last = min(dates), max(dates)
    else:
        try:
            last = date.fromisoformat(str(report.get("generated_at", ""))[:10])
        except ValueError:
            last = date.today()
        first = last - timedelta(days=29)
    interval = st.date_input(
        "净值日 / 预测目标日区间",
        value=(max(first, last - timedelta(days=29)), last),
        key=f"inspection_dates_{code}",
        format="YYYY-MM-DD",
    )
    if not isinstance(interval, tuple) or len(interval) != 2:
        st.info("请选择区间的结束日期。")
        return
    start, end = interval
    st.caption(f"当前范围：{code} · {start.isoformat()} 至 {end.isoformat()}")
    st.subheader("历史净值与每日涨跌")
    st.caption(
        "单位净值：元／份。涨跌 = 本条单位净值 ÷ 前一条已保存单位净值 − 1；比较基准日逐行列出。自然日缺口显示空值，开放状态由数据源确认。"
    )
    history = []
    if not market:
        st.info("报告正在等待历史净值数据。下一次运行更新报告后，可在此查看走势。")
    else:
        if market.get("status") == "partial":
            st.warning("部分历史快照读取失败，可用记录已保留。")
        try:
            history = history_window(market, code, start, end)
        except (ValueError, KeyError, TypeError) as exc:
            st.warning(f"历史净值暂时无法核验：{exc}")
    if history:
        valid = [row for row in history if row.get("unit_nav") is not None]
        if valid:
            chart = pd.DataFrame(
                [
                    {
                        "净值所属日": row["nav_date"],
                        "单位净值（元／份）": row["unit_nav"],
                        "每日涨跌（%）": row["daily_return"] * 100
                        if row.get("daily_return") is not None
                        else None,
                    }
                    for row in history
                ]
            )
            left, right = st.columns(2)
            with left:
                st.vega_lite_chart(
                    chart,
                    {
                        "mark": {
                            "type": "line",
                            "point": True,
                            "invalid": "break-paths-show-domains",
                        },
                        "encoding": {
                            "x": {
                                "field": "净值所属日",
                                "type": "ordinal",
                                "title": "净值所属日",
                                "sort": None,
                                "axis": {"labelAngle": -45, "labelOverlap": True},
                            },
                            "y": {
                                "field": "单位净值（元／份）",
                                "type": "quantitative",
                                "scale": {"zero": False},
                            },
                            "tooltip": [
                                {"field": "净值所属日", "type": "nominal"},
                                {"field": "单位净值（元／份）", "type": "quantitative"},
                            ],
                        },
                        "height": 220,
                    },
                    width="stretch",
                )
            with right:
                st.bar_chart(chart, x="净值所属日", y="每日涨跌（%）", height=220)
        else:
            st.info("本区间等待可用净值记录。")
        st.dataframe(
            [
                {
                    "净值所属日": row["nav_date"],
                    "单位净值（元／份）": str(row["unit_nav"])
                    if row.get("unit_nav") is not None
                    else "待取得",
                    "每日涨跌": _rate(row.get("daily_return"))
                    if row.get("daily_return") is not None
                    else "待比较",
                    "比较基准日": row.get("previous_nav_date") or "待取得",
                    "记录状态": {
                        "available": "已取得",
                        "missing": "本报告无记录",
                        "conflict": "同刻版本冲突",
                    }.get(row.get("status"), "待核验"),
                    "数据取得时间": beijing(row.get("observed_at")),
                }
                for row in history
            ],
            hide_index=True,
            width="stretch",
        )
        with st.expander("查看净值来源与版本"):
            st.dataframe(
                [
                    {"净值所属日": row["nav_date"], **version}
                    for row in history
                    for version in row.get("versions", [])
                ],
                hide_index=True,
                width="stretch",
            )
            if market.get("input_representation") == "normalized_csv":
                st.caption(
                    "快照哈希对应报告生成时的规范化 CSV 字节，来源与数据取得时间沿用原记录。"
                )
            for error in market.get("errors", []):
                st.caption(str(error))
    st.subheader("逐日预测与模拟交易")
    if report.get("forecast_cases_status") == "unknown":
        st.warning("本次预测案例核验失败，等待下一次报告更新。")
        return
    if "forecast_cases" not in report:
        st.info("报告正在等待逐条预测案例。下一次运行更新报告后，可在此追溯结算。")
        return
    method_ids = sorted(
        {
            row["forecast"].get("method_id")
            for row in cases
            if isinstance(row["forecast"].get("method_id"), str)
        }
    )
    methods = (
        st.multiselect("预测方法", method_ids, default=method_ids, key=f"inspection_methods_{code}")
        if method_ids
        else []
    )
    try:
        selected = selected_cases(report, code, start, end, methods)
        batches = trade_batches(report, selected)
        rows = daily_rows(report, selected)
    except (ValueError, TypeError, KeyError) as exc:
        st.warning(f"逐日记录暂时无法核验：{exc}")
        return
    if not selected:
        st.info("当前基金、日期和方法条件下，等待预测记录。")
        return
    st.write("预测方向准确率")
    st.caption(
        "按目标净值日期等权统计；每个日期先汇总该组预测。上涨阈值为概率 ≥ 0.5，实际上涨指单位净值收益 > 0。准时、迟到和回放各组分别统计。"
    )
    st.dataframe(
        [
            {
                "记录类型": GROUP_NAMES.get(row["group"], "待核验"),
                "策略版本": row["method_id"],
                "方向准确率（日期等权）": _rate(row["accuracy"]),
                "命中／已结算预测": f"{row['correct']}／{row['settled']}",
                "已结算目标日数": row["dates"],
                "待结算预测": row["pending"],
                "待核验预测": row["unknown"],
                "目标日范围": f"{row['start']} 至 {row['end']}",
            }
            for row in direction_summary(selected)
        ],
        hide_index=True,
        width="stretch",
    )
    st.write("已结清交易盈利比例")
    st.caption(
        "按买入预测的目标净值日筛选；每个买入批次全部卖出、相关赎回和已登记分红到账，且流程身份核对后计一笔。净利按含申购费成本、扣赎回费净额及已登记现金分红计算。公司行为覆盖待核验。"
    )
    stats = trade_summary(batches)
    if stats:
        st.dataframe(
            [
                {
                    "账户": row["account_id"],
                    "净盈利／已结清批次": f"{row['profitable']}／{row['completed']}",
                    "交易盈利比例": _rate(row["rate"]),
                    "待到账批次": row["pending"],
                    "持有中批次": row["holding"],
                    "待核验批次": row["unknown"],
                    "买入预测目标日范围": f"{row['start']} 至 {row['end']}",
                }
                for row in stats
            ],
            hide_index=True,
            width="stretch",
        )
    else:
        st.caption("当前范围等待可关联的交易批次审计。")
    for account, audit in (report.get("trade_audits") or {}).items():
        if isinstance(audit, dict) and audit.get("status") == "unknown":
            st.warning(f"{account} 交易审计待核验：{audit.get('error') or '等待报告更新'}")
    st.dataframe(
        [
            {
                key: row[key]
                for key in (
                    "目标净值日",
                    "方法",
                    "记录类型",
                    "预测方向",
                    "上涨概率",
                    "实际涨跌",
                    "命中",
                    "建议",
                    "订单状态",
                    "批次扣费净利（元）",
                )
            }
            for row in rows
        ],
        hide_index=True,
        width="stretch",
        column_config={
            "上涨概率": st.column_config.NumberColumn(format="percent"),
            "实际涨跌": st.column_config.NumberColumn(format="percent"),
        },
    )
    index = st.selectbox(
        "查看预测与申请详情",
        list(range(len(rows))),
        format_func=lambda i: (
            f"{rows[i]['目标净值日']} · {rows[i]['方法']} · {rows[i]['记录类型']} · {rows[i]['申请编号']}"
        ),
        key="inspection_detail",
    )
    detail = dict(rows[index])
    for key in ("信息截止", "结算记录时间", "实际到账记录"):
        detail[key] = beijing(detail[key])
    st.dataframe(
        [
            {"字段": key, "记录": "待记录" if value is None else str(value)}
            for key, value in detail.items()
        ],
        hide_index=True,
        width="stretch",
        height=440,
    )
