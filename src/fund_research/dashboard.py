# 功能概述：只读展示前向模拟账户报告，比较收益、风险与订单。
# 主要职责：load_report 校验本地 JSON；render 展示账户、收益曲线和预测。
# 账户资金分别展示现金、交易待结算资金和已登记现金分红的应收款；不据页面计算派息。
# 预测验证展示报告内原账本评分，准时/迟到/回放分开，显示已结算日期与待验证数。
# 每条预测展示报告内保存的理由与信息截止；旧报告缺字段时显示未记录。
# 收益对照前逐基金展示最新净值所属日；获取时刻在行情时效表中单独显示。
# 最近预测周期显示目标日、截止及报告生成时的应用状态；旧报告保留未知或无记录，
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


def render(path):
    st.set_page_config(layout="wide")
    st.title("基金模拟收益")
    st.caption("模拟订单，不是实盘交易。收益按官方日频净值更新，不是盘中报价。")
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
            "unknown": "状态未知",
        }
        raw_state = cycle.get("sentiment_status")
        state = states.get(raw_state, "状态未知") if isinstance(raw_state, str) else "状态未知"
        if cycle.get("error"):
            state = "状态未能核验"
        target = cycle.get("target_nav_date") or "未知"
        st.caption(
            f"最近预测周期（截至报告时间）：目标净值日 {target} · {state}"
            f" · 提交截止 {beijing(cycle.get('deadline'))}"
        )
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
            st.info("尚无可绘制的收益记录，等待官方净值。")
        for account in accounts:
            st.subheader(account.get("name") or account.get("account_id") or "账户")
            st.write("持仓与官方净值")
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
