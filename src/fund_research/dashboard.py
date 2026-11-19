# 功能概述：只读展示前向模拟账户报告，比较收益、风险与订单。
# 主要职责：load_report 校验本地 JSON；render 展示账户、收益曲线和预测。
# 账户资金分别展示现金、交易待结算资金和已登记现金分红的应收款；不据页面计算派息。
# 预测验证展示报告内原账本评分，准时/迟到/回放分开，显示已结算日期与待验证数。
# 每条预测展示报告内保存的理由与信息截止；旧报告缺字段时显示未记录。
# 收益对照前逐基金展示最新净值所属日；获取时刻在行情时效表中单独显示。
# 最近预测周期显示目标日、截止及报告生成时的应用状态；旧报告保留未知或无记录，
# v2 周期按基金显示申请状态，校验错误时逐基金显示未知；v1 沿用整体状态。
# 逐建议反馈展示各估值日价格观察、影子假设及未知原因，最终净收益以证据核验为准。
# 数据错误优先显示未能核验，不推断计划任务状态或将净值刷新解释成新预测。
# 不从页面预测明细重算分数；旧报告未附评分与没有预测分别提示，金额和方向成绩不混合。
# 报告生成时间超过24小时则提示陈旧；此阈值只判断文件更新，不推断基金净值发布日历。
# 代码库关系：由 Streamlit 命令启动，--report 指向其他流程生成的报告。
# 输入输出与副作用：每 30 秒重读文件；不写文件、不下单、不请求网络或调用模型。
import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st


def load_report(path):
    try:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            raise ValueError("报告必须是对象")
        for key in ("accounts", "warnings", "forecasts"):
            if key in report and not isinstance(report[key], list):
                raise ValueError(f"{key} 必须是列表")
        for item in report.get("forecasts", []):
            if not isinstance(item, dict):
                raise ValueError("forecasts 的条目必须是对象")
        scores = report.get("prediction_scores")
        if "prediction_scores" in report:
            if (
                not isinstance(scores, dict)
                or not isinstance(scores.get("groups"), dict)
                or not isinstance(scores.get("method_names", {}), dict)
                or any(not isinstance(x, dict) for x in scores["groups"].values())
                or any(not isinstance(x, str) for x in scores.get("method_names", {}).values())
            ):
                raise ValueError("prediction_scores 必须包含分组评分及方法名称映射")
            for values in scores["groups"].values():
                for key in ("brier_score", "direction_accuracy"):
                    value = values.get(key)
                    if value is not None and (
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(value)
                        or not 0 <= value <= 1
                    ):
                        raise ValueError(f"预测评分 {key} 必须为0至1的数值或空值")
                for key in (
                    "settled",
                    "pending",
                    "target_dates",
                    "event_flagged",
                    "events_not_checked",
                ):
                    if key in values and (type(values[key]) is not int or values[key] < 0):
                        raise ValueError(f"预测计数 {key} 必须为非负整数")
        for account in report.get("accounts", []):
            if not isinstance(account, dict):
                raise ValueError("accounts 的条目必须是对象")
            for key in ("positions", "orders", "equity_curve"):
                value = account.get(key, [])
                if not isinstance(value, list) or any(not isinstance(x, dict) for x in value):
                    raise ValueError(f"{key} 必须是对象列表")
            for point in account.get("equity_curve", []):
                value = point.get("total_return")
                if value is not None and (
                    isinstance(value, bool) or not isinstance(value, (int, float))
                ):
                    raise ValueError("收益曲线的 total_return 必须是数字或空值")
                if point.get("observed_at") is not None and not isinstance(
                    point["observed_at"], str
                ):
                    raise ValueError("收益曲线的 observed_at 必须是字符串")
        return report, None
    except FileNotFoundError:
        return None, "报告尚未生成，请等待前向运行产生报告。"
    except (OSError, ValueError, UnicodeError) as exc:
        return None, f"无法读取报告：{exc}"


def amount(value):
    return (
        f"¥{value:,.2f}"
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        else "等待 NAV"
    )


def percent(value):
    return (
        f"{value:.2%}"
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        else "等待 NAV"
    )


def beijing(value):
    if not value:
        return "未知"
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return (
            dt.astimezone(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S 北京时间")
            if dt.tzinfo
            else value
        )
    except (ValueError, AttributeError):
        return str(value)


def started(account, market):
    curve = account.get("equity_curve", [])
    dates = [m.get("latest_nav_date") for m in market if isinstance(m, dict)]
    try:
        start = datetime.fromisoformat(curve[0]["observed_at"].replace("Z", "+00:00"))
        start_day = (
            start.astimezone(ZoneInfo("Asia/Shanghai")).date() if start.tzinfo else start.date()
        )
        elapsed = (
            bool(dates)
            and all(dates)
            and min(datetime.fromisoformat(d).date() for d in dates) > start_day
        )
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        elapsed = False
    return (
        elapsed
        or bool(account.get("positions"))
        or any(
            o.get("status") in ("executed", "confirmed", "awaiting_payment", "paid")
            for o in account.get("orders", [])
        )
    )


def advice_daily_rows(items):
    """把报告中的每条建议与逐日观察展开为可比较的表格行。"""
    action_names = {"buy": "买入", "sell": "卖出", "hold": "持有"}
    status_names = {
        "pending": "待成交",
        "executed": "已成交",
        "confirmed": "已确认",
        "awaiting_payment": "待到账",
        "paid": "已到账",
        "submitted": "已提交",
        "blocked": "受阻",
        "skipped": "未下单",
        "unknown": "未知",
    }
    reasons = {
        "daily_feedback_unavailable": "暂无日度观察",
        "coverage_verification_unavailable": "公司行为覆盖待核验",
        "event_coverage_unknown": "公司行为覆盖待核验",
        "snapshot_unverified": "来源或计算未能核验",
        "sell_allocation_unknown": "卖出批次分配待核验",
        "order_identity_mismatch": "订单身份未能核验",
    }
    rows = []
    for item in items:
        if not isinstance(item, dict):
            continue
        observations = item.get("observations") or [None]
        for observation in observations:
            observation = observation if isinstance(observation, dict) else {}
            result = observation.get("result") or {}
            if not isinstance(result, dict):
                result = {}
            nav = result.get("nav") if isinstance(result.get("nav"), dict) else {}
            raw_reasons = []
            for value in (item.get("reasons"), result.get("reasons"), result.get("price_reasons")):
                if isinstance(value, list):
                    raw_reasons.extend(value)
            if item.get("advice_reason"):
                raw_reasons.append(item["advice_reason"])
            reason_text = "；".join(dict.fromkeys(reasons.get(str(x), str(x)) for x in raw_reasons))
            amount_value = result.get(
                "provisional_price_profit_before_distributions_conversions_future_exit_fees_exact"
            )
            action = item.get("action")
            rows.append(
                {
                    "账户": item.get("account_id") or "未知",
                    "基金": item.get("fund_code") or "未知",
                    "建议": action_names.get(action, action or "未知"),
                    "建议编号": item.get("request_id") or "未知",
                    "状态": status_names.get(item.get("status"), item.get("status") or "未知"),
                    "关联批次": result.get("buy_order_id")
                    or result.get("initial_holding_id")
                    or "待关联",
                    "估值日": result.get("valuation_date") or "待观察",
                    "最近观察估值日": item.get("latest_observation_date") or "未知",
                    "本次观察": {
                        "updated": "有新观察",
                        "not_updated": "未更新",
                        "unknown": "未知",
                        "not_run": "未运行",
                    }.get(item.get("observation_update_status"), "未知"),
                    "净值获取时间": beijing(nav.get("observed_at")),
                    "关联批次价格变化（元）": str(amount_value)
                    if amount_value is not None
                    else "未知",
                    "说明": reason_text or "—",
                }
            )
    return rows


def render(path):
    st.set_page_config(layout="wide")
    st.title("基金模拟收益")
    st.caption("模拟订单与收益按数据源的日频净值更新。")
    report, error = load_report(path)
    if error:
        st.warning(error)
        return
    st.caption(
        f"报告更新时间：{beijing(report.get('generated_at'))} · 状态：{ {'provisional': '暂定', 'data_error': '数据错误'}.get(report.get('status'), report.get('status') or '未知') }"
    )
    cycle = report.get("cycle_status")
    if "cycle_status" not in report:
        st.caption("最近预测周期：报告未提供周期信息。")
    elif cycle is None:
        st.caption("最近预测周期：尚无周期记录。")
    elif not isinstance(cycle, dict):
        st.warning("最近预测周期：报告中的周期信息无法读取。")
    else:
        states = {
            "baseline_preparing": "基线准备中",
            "awaiting_codex_forecasts": "等待舆情预测",
            "planned": "模拟申请已计划",
            "applied": "模拟申请已应用",
            "partial": "逐基金申请未全部应用",
            "unknown": "状态未知",
        }
        raw_state = cycle.get("sentiment_status")
        state = states.get(raw_state, "状态未知") if isinstance(raw_state, str) else "状态未知"
        application = cycle.get("application")
        fund_states = application.get("funds") if isinstance(application, dict) else None
        if (
            raw_state == "partial"
            and isinstance(fund_states, dict)
            and any(
                isinstance(item, dict) and item.get("status") == "applied"
                for item in fund_states.values()
            )
        ):
            state = "部分基金申请已处理"
        if cycle.get("error"):
            state = "状态未能核验"
        target = cycle.get("target_nav_date") or "未知"
        st.caption(
            f"最近预测周期（截至报告时间）：目标净值日 {target} · {state}"
            f" · 提交截止 {beijing(cycle.get('deadline'))}"
        )
        if isinstance(application, dict) and "funds" in application:
            labels = {
                "planned": "已计划",
                "applied": "已应用",
                "expired": "已过期",
                "missing": "未登记",
                "unknown": "未知",
            }
            if isinstance(fund_states, dict) and fund_states:
                items = []
                for code, item in fund_states.items():
                    status = item.get("status") if isinstance(item, dict) else None
                    label = labels.get(status, "未知") if isinstance(status, str) else "未知"
                    if cycle.get("error"):
                        label = "未知"
                    items.append(f"{code}：{label}")
                st.caption("逐基金申请：" + " · ".join(items))
            else:
                st.caption("逐基金申请状态：未知")
    try:
        generated = datetime.fromisoformat(report["generated_at"].replace("Z", "+00:00"))
        age = (datetime.now(timezone.utc) - generated).total_seconds() / 3600
    except (KeyError, TypeError, ValueError, AttributeError):
        age = None
    if age is not None and age > 24:
        st.warning(
            "报告已超过24小时未更新，以下收益和预测结果截至上方报告时间。页面刷新不会获取新净值。"
        )
    elif age is not None and age < 0:
        st.warning("报告更新时间晚于本机时间，暂时无法判断报告时效。")
    warnings = report.get("warnings", [])
    if report.get("status") == "data_error":
        detail = report.get("error")
        st.error(
            "数据错误："
            + (str(detail) if detail else "；".join(map(str, warnings)) or "未提供错误详情")
        )
    if warnings and report.get("status") != "data_error":
        st.warning("模拟结果为暂定值，请留意净值时效及交易规则。")
        with st.expander("查看模拟假设与限制"):
            for warning in warnings:
                st.write(str(warning))
    market = report.get("market_data", [])
    names = (
        {item.get("fund_code"): item.get("name") for item in market if isinstance(item, dict)}
        if isinstance(market, list)
        else {}
    )

    def fund(code):
        return f"{names[code]}（{code}）" if names.get(code) else (code or "未知")

    statuses = {
        "pending": "待成交",
        "executed": "已成交",
        "awaiting_payment": "待到账",
        "paid": "已到账",
        "confirmed": "已确认",
        "cancelled": "已取消",
    }
    methods = {
        "pooled_recent_up_frequency": "近期上涨频率",
        "codex_context_bounded_adjustment": "舆情调整",
    }
    accounts = report.get("accounts", [])
    if not accounts:
        st.info("暂无模拟账户数据。")
    else:
        st.subheader("账户收益对照")
        if isinstance(market, list) and market:
            dates = [
                f"{fund(item.get('fund_code'))}：{item.get('latest_nav_date') or '未知'}"
                for item in market
                if isinstance(item, dict)
            ]
            if dates:
                st.caption("最新净值所属日：" + "；".join(dates))
            else:
                st.caption("最新净值所属日：未知")
        else:
            st.caption("最新净值所属日：未知")
        rows, points = [], []
        if not any(started(a, market) for a in accounts):
            st.info("尚未成交，收益验证尚未开始；当前零收益不是验证结果。")
        for account in accounts:
            name = account.get("name") or account.get("account_id") or "账户"
            rows.append(
                {
                    "账户": name,
                    "初始资金": amount(account.get("initial_cash")),
                    "账户权益": amount(account.get("equity")),
                    "累计收益率": percent(account.get("total_return"))
                    if started(account, market)
                    else "尚未开始",
                    "最大回撤": percent(account.get("max_drawdown")),
                    "已付费用": amount(account.get("fees_paid")),
                    "现金": amount(account.get("cash")),
                    "待结算资金": amount(account.get("pending_cash")),
                    "应收分红": amount(account.get("dividend_receivable", 0)),
                }
            )
            for point in account.get("equity_curve", []):
                if (
                    started(account, market)
                    and point.get("observed_at")
                    and point.get("total_return") is not None
                ):
                    points.append(
                        {
                            "时间": beijing(point["observed_at"]),
                            "账户": name,
                            "累计收益率 (%)": point["total_return"] * 100,
                        }
                    )
        st.dataframe(rows, hide_index=True, width="stretch")
        if points:
            st.write("累计收益率对照")
            st.line_chart(pd.DataFrame(points), x="时间", y="累计收益率 (%)", color="账户")
        else:
            st.info("尚无可绘制的收益记录，等待净值。")
        for account in accounts:
            st.subheader(account.get("name") or account.get("account_id") or "账户")
            st.write("持仓与日频净值")
            positions = account.get("positions", [])
            if positions:
                st.dataframe(
                    [
                        {
                            "基金": fund(p.get("fund_code")),
                            "持有份额": p.get("units_exact", p.get("units")),
                            "可赎回份额": p.get("available_units_exact"),
                            "单位净值": p.get("nav"),
                            "净值日期": p.get("nav_date") or "未知",
                            "持仓市值": amount(p.get("market_value")),
                        }
                        for p in positions
                    ],
                    hide_index=True,
                    width="stretch",
                )
            else:
                st.caption("暂无持仓。")
            st.write("订单（含待成交）")
            orders = account.get("orders", [])
            if orders:
                st.dataframe(
                    [
                        {
                            "基金": fund(o.get("fund_code")),
                            "方向": {"buy": "买入", "sell": "卖出"}.get(
                                o.get("side"), o.get("side") or "未知"
                            ),
                            "状态": statuses.get(o.get("status"), o.get("status") or "未知"),
                            "预计执行日期": o.get("execution_date") or "待定",
                            "金额": o.get("amount") or "待定",
                            "确认日期": o.get("confirm_date") or "待确认",
                        }
                        for o in orders
                    ],
                    hide_index=True,
                    width="stretch",
                )
            else:
                st.caption("暂无订单。")
    st.subheader("逐建议每日反馈")
    advice_view = report.get("advice_view")
    if not isinstance(advice_view, dict):
        st.info("报告尚未包含逐建议反馈；等待下一次报告更新。")
    elif advice_view.get("status") not in ("available", "partial") or any(
        not isinstance(advice_view.get(key, []), list)
        or any(not isinstance(item, dict) for item in advice_view.get(key, []))
        for key in ("strategy", "shadow")
    ):
        st.warning("逐建议反馈暂时无法核验。")
        for error in (
            advice_view.get("errors", []) if isinstance(advice_view.get("errors", []), list) else []
        ):
            st.caption(str(error))
    else:
        if advice_view.get("status") == "partial":
            st.warning("影子模拟数据暂时无法核验，策略建议已保留。")
        st.caption(
            "价格变化为暂定观察；公司行为及未来退出费用仍需核验。卖出行展示关联买入批次的观察。"
        )
        run_status = {
            "failed": "本次监督失败",
            "partial": "本次监督部分完成",
            "attempted": "本次监督已尝试",
            "not_run": "本次监督未运行",
        }.get(advice_view.get("supervision_status"), "本次监督状态未知")
        st.caption(f"报告生成：{beijing(advice_view.get('report_generated_at'))} · {run_status}")
        if not advice_view.get("supervision_enabled"):
            st.info("日度监督尚未启用，现有建议状态仍可查看。")
        strategy_rows = advice_daily_rows(advice_view.get("strategy", []))
        if strategy_rows:
            for item in advice_view.get("strategy", []):
                rows = advice_daily_rows([item])
                if not rows:
                    continue
                latest = max(
                    rows, key=lambda row: row["估值日"] if row["估值日"] != "待观察" else ""
                )
                price = latest["关联批次价格变化（元）"]
                account = {"frequency": "频率策略", "sentiment": "舆情策略"}.get(
                    latest["账户"], latest["账户"]
                )
                st.write(
                    f"{account} · {latest['基金']} · {latest['建议']} · {latest['状态']} · "
                    f"关联批次价格变化 {price}{' 元' if price != '未知' else ''}"
                )
                freshness = {
                    "updated": "本次有新观察",
                    "not_updated": "本次未更新",
                    "unknown": "本次更新未知",
                    "not_run": "本次未运行",
                }.get(item.get("observation_update_status"), "本次更新未知")
                st.caption(
                    f"最近观察估值日：{item.get('latest_observation_date') or latest['估值日']} · {freshness} · {latest['说明']}"
                )
                for reason in item.get("observation_update_reasons", []):
                    st.caption(f"本次观察核验：{reason}")
                for shadow_status in item.get("shadow_statuses", []):
                    label = (
                        "未知"
                        if shadow_status.get("status") == "unknown"
                        else shadow_status.get("status", "未知")
                    )
                    reason = (
                        "影子数据库不可用"
                        if shadow_status.get("detail") == "shadow_database_unavailable"
                        else shadow_status.get("detail")
                    )
                    order_labels = {
                        "pending": "待成交",
                        "executed": "已成交",
                        "confirmed": "已确认",
                        "awaiting_payment": "待到账",
                        "paid": "已到账",
                    }
                    order_status = order_labels.get(shadow_status.get("order_status"), "未知")
                    st.caption(
                        f"影子建议：{label} · 模拟订单：{order_status}"
                        + (f" · {reason}" if reason else "")
                    )
            with st.expander("查看策略建议每日明细"):
                st.dataframe(strategy_rows, hide_index=True, width="stretch")
        else:
            st.caption("暂无策略建议。")
        shadow_items = advice_view.get("shadow", [])
        if shadow_items:
            with st.expander("查看影子模拟与持仓假设"):
                st.caption("影子场景独立展示；卖出场景采用假设持仓。")
                st.dataframe(advice_daily_rows(shadow_items), hide_index=True, width="stretch")
                for item in shadow_items:
                    assumptions = item.get("assumptions") or {}
                    holding = assumptions.get("sell_assumption") or {}
                    if holding:
                        st.write(
                            f"{item.get('fund_code') or '未知基金'} · 假设份额 {holding.get('units', '未知')} · "
                            f"假设成本 {holding.get('cost', '未知')}"
                        )
        for error in advice_view.get("errors", []):
            st.caption(f"反馈核验：{error}")
    st.subheader("前向预测")
    scores = report.get("prediction_scores")
    if scores is None:
        st.caption("此报告未附预测评分；下一次运行生成新报告后显示。")
    elif scores["groups"]:
        score_rows = []
        groups = {"forward_on_time": "前向准时", "forward_late": "前向迟到", "replay": "历史回放"}
        for identity, values in scores["groups"].items():
            group, _, method_id = identity.partition("/")
            name = scores.get("method_names", {}).get(method_id, method_id)
            accuracy, brier = values.get("direction_accuracy"), values.get("brier_score")
            score_rows.append(
                {
                    "方法": methods.get(name, name),
                    "记录类型": groups.get(group, group),
                    "已验证日期": values.get("target_dates", 0)
                    if values.get("settled") == 0
                    else values.get("target_dates"),
                    "已验证预测": values.get("settled"),
                    "待验证预测": values.get("pending"),
                    "涨跌准确率": f"{accuracy:.2%}" if accuracy is not None else "待验证",
                    "概率误差（Brier）": f"{brier:.4f}" if brier is not None else "待验证",
                }
            )
        st.dataframe(score_rows, hide_index=True, width="stretch")
        st.caption(
            "按目标净值日期等权评分，Brier越低越好。多只基金共用一天不是多个独立日期；覆盖日期不同的方法不能直接排名。预测成绩不等于账户收益。"
        )
        unchecked = sum(v.get("events_not_checked", 0) for v in scores["groups"].values())
        flagged = sum(v.get("event_flagged", 0) for v in scores["groups"].values())
        if unchecked or flagged:
            st.caption(
                f"结算事件核验：{unchecked} 条尚未检查分红拆分，{flagged} 条带事件标记；评分目标仍是单位净值涨跌。"
            )
    forecasts = report.get("forecasts", [])
    if forecasts:
        st.dataframe(
            [
                {
                    "基金": fund(f.get("fund_code")),
                    "目标净值日期": f.get("target_nav_date") or "未知",
                    "上涨概率": percent(f.get("p_up")),
                    "方法": methods.get(f.get("method"), f.get("method") or "未知"),
                    "信息截止": beijing(f.get("information_cutoff"))
                    if f.get("information_cutoff")
                    else "未记录",
                    "预测依据": f.get("rationale") or "未记录",
                    "状态": {"pending": "待验证"}.get(f.get("status"), f.get("status") or "未知"),
                }
                for f in forecasts
            ],
            hide_index=True,
            width="stretch",
        )
    else:
        st.info("暂无前向预测。")
    if isinstance(market, list) and market:
        st.subheader("行情时效")
        st.dataframe(
            [
                {
                    "基金": fund(m.get("fund_code")),
                    "最新净值日期": m.get("latest_nav_date") or "未知",
                    "获取时间": beijing(m.get("observed_at")),
                }
                for m in market
                if isinstance(m, dict)
            ],
            hide_index=True,
            width="stretch",
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", default="data/forward/report.json")
    args, _ = parser.parse_known_args()

    @st.fragment(run_every=30)
    def refreshed():
        render(args.report)

    refreshed()


if __name__ == "__main__":
    main()
