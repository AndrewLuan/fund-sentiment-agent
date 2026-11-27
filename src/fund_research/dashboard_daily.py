# 功能概述：将已保存预测案例、逐建议反馈和逐批审计连接成日度检视记录。
# 主要职责：按 prediction_id、账户及 order_id 精确关联，独立统计日期等权方向成绩
# 和已结清买入批次的盈利比例；迟到、回放、更正和未知结果保留原报告状态。
# 代码库关系：消费 Ledger.forecast_report、advice_daily_view 与 workflow_trade_audit
# 的报告，由 dashboard 页面调用；所有评分、账务核验仍由既有领域模块完成。
# 输入输出与副作用：纯 JSON 投影，不读写账本、不提交申请、不重新结算。

from collections import defaultdict
from decimal import Decimal, InvalidOperation

GROUP_NAMES = {"forward_on_time": "前向准时", "forward_late": "前向迟到", "replay": "历史回放"}
STATUS_NAMES = {
    "pending": "待成交",
    "executed": "已成交",
    "confirmed": "已确认",
    "awaiting_payment": "待到账",
    "paid": "已到账",
    "submitted": "已提交",
    "blocked": "受阻",
    "skipped": "未下单",
    "unknown": "待核验",
    "holding": "持有中",
    "pending_payment": "待到账",
    "completed": "已结清",
    "unresolved": "待核验",
}


def _objects(value):
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


def selected_cases(report, fund_code, start, end, methods=None):
    """按基金和目标净值日筛选，保留同日各方法与独立模式。"""
    cases = []
    seen = set()
    for case in _objects(report.get("forecast_cases")):
        forecast = case.get("forecast")
        if not isinstance(forecast, dict):
            continue
        if forecast.get("fund_code") != fund_code or not (
            start.isoformat() <= str(forecast.get("target_nav_date") or "") <= end.isoformat()
        ):
            continue
        if methods is not None and forecast.get("method_id") not in methods:
            continue
        identity = forecast.get("prediction_id")
        if not isinstance(identity, str) or not identity or identity in seen:
            raise ValueError("预测身份缺失或重复，逐日关联待核验")
        seen.add(identity)
        cases.append(case)
    return sorted(cases, key=lambda row: (row["forecast"]["target_nav_date"], row.get("group", "")))


def direction_summary(cases):
    """沿用账本的逐日等权口径，先筛选预测，后展开建议关联。"""
    groups = defaultdict(list)
    for case in cases:
        groups[case.get("group") or "unknown"].append(case)
    output = []
    for identity, rows in sorted(groups.items()):
        by_day = defaultdict(list)
        valid = [
            r
            for r in rows
            if type(r.get("correct")) is bool
            and r.get("feedback_status") in {"correct", "incorrect"}
        ]
        for row in valid:
            by_day[row["forecast"]["target_nav_date"]].append(row["correct"])
        group, _, method = identity.partition("/")
        output.append(
            {
                "group": group,
                "method_id": method,
                "issued": len(rows),
                "settled": len(valid),
                "correct": sum(r["correct"] for r in valid),
                "dates": len(by_day),
                "pending": sum(r.get("feedback_status") == "pending" for r in rows),
                "unknown": len(rows)
                - len(valid)
                - sum(r.get("feedback_status") == "pending" for r in rows),
                "accuracy": sum(sum(v) / len(v) for v in by_day.values()) / len(by_day)
                if by_day
                else None,
                "start": min(r["forecast"]["target_nav_date"] for r in rows),
                "end": max(r["forecast"]["target_nav_date"] for r in rows),
            }
        )
    return output


def _profit(batch):
    if batch.get("status") != "completed" or batch.get("workflow_status") != "associated":
        return None
    try:
        value = batch.get("ledger_profit_exact")
        if not isinstance(value, str):
            return None
        number = Decimal(value)
        return value if number.is_finite() else None
    except InvalidOperation:
        return None


def trade_batches(report, cases):
    """用买入预测目标日确定批次样本，单个买入批次在一个账户计一笔。"""
    selected = {row["forecast"]["prediction_id"]: row for row in cases}
    accounts = {row.get("account_id"): row for row in _objects(report.get("accounts"))}
    audits = report.get("trade_audits")
    output = []
    if not isinstance(audits, dict):
        return output
    for account_id, audit in audits.items():
        if not isinstance(audit, dict) or audit.get("account_id") != account_id:
            continue
        orders = _objects(accounts.get(account_id, {}).get("orders"))
        seen = set()
        for batch in _objects(audit.get("batches")):
            buy_id = batch.get("buy_order_id")
            if buy_id in seen:
                raise ValueError("审计买入批次重复")
            seen.add(buy_id)
            buys = [o for o in orders if o.get("order_id") == buy_id and o.get("side") == "buy"]
            if len(buys) != 1:
                continue
            buy = buys[0]
            case = selected.get(buy.get("prediction_id"))
            if (
                case is None
                or batch.get("fund_code") != case["forecast"].get("fund_code")
                or buy.get("fund_code") != batch.get("fund_code")
            ):
                continue
            sales = [
                o
                for o in orders
                if o.get("side") == "sell"
                and o.get("fund_code") == batch.get("fund_code")
                and any(a.get("buy_order_id") == buy_id for a in _objects(o.get("allocations")))
            ]
            profit = _profit(batch)
            output.append(
                {
                    **batch,
                    "account_id": account_id,
                    "prediction_id": buy.get("prediction_id"),
                    "target_nav_date": case["forecast"]["target_nav_date"],
                    "net_profit_exact": profit,
                    "paid_at": max(
                        (str(o.get("paid_recorded_at") or "") for o in sales), default=""
                    )
                    or None,
                    "execution_date": buy.get("execution_date"),
                    "sale_order_ids": [o.get("order_id") for o in sales],
                    "observed_at": audit.get("observed_at"),
                }
            )
    return output


def trade_summary(batches):
    groups = defaultdict(list)
    for row in batches:
        groups[row["account_id"]].append(row)
    result = []
    for account, rows in sorted(groups.items()):
        completed = [r for r in rows if r.get("net_profit_exact") is not None]
        wins = sum(Decimal(r["net_profit_exact"]) > 0 for r in completed)
        result.append(
            {
                "account_id": account,
                "completed": len(completed),
                "profitable": wins,
                "rate": wins / len(completed) if completed else None,
                "holding": sum(r.get("status") == "holding" for r in rows),
                "pending": sum(r.get("status") == "pending_payment" for r in rows),
                "unknown": sum(
                    r.get("net_profit_exact") is None
                    and r.get("status") not in {"holding", "pending_payment"}
                    for r in rows
                ),
                "start": min(r["target_nav_date"] for r in rows),
                "end": max(r["target_nav_date"] for r in rows),
            }
        )
    return result


def daily_rows(report, cases):
    """只采用 advice_daily 已核对的订单；一个预测的多条建议各占一行。"""
    advice_view = report.get("advice_view")
    advice_view = advice_view if isinstance(advice_view, dict) else {}
    advice = (
        _objects(advice_view.get("strategy"))
        if advice_view.get("status") in {"available", "partial"}
        else []
    )
    batches = trade_batches(report, _objects(report.get("forecast_cases")))
    names = (report.get("prediction_scores") or {}).get("method_names", {})
    result = []
    for case in cases:
        forecast = case["forecast"]
        prediction_id = forecast["prediction_id"]
        outcome = case.get("latest_outcome") or {}
        known = (
            case.get("feedback_status") in {"correct", "incorrect"}
            and type(case.get("correct")) is bool
        )
        matches = [
            row
            for row in advice
            if row.get("prediction_id") == prediction_id
            and row.get("fund_code") == forecast.get("fund_code")
        ]
        for item in matches or [{}]:
            order = item.get("order") or {}
            identity_ok = (
                bool(order)
                and order.get("prediction_id") == prediction_id
                and order.get("fund_code") == forecast.get("fund_code")
                and order.get("side") == item.get("action")
            )
            if not identity_ok:
                order = {}
            relevant = [
                b
                for b in batches
                if b["account_id"] == item.get("account_id")
                and (
                    b["buy_order_id"] == order.get("order_id")
                    or order.get("order_id") in b["sale_order_ids"]
                )
            ]
            actual = outcome.get("actual_return") if known else None
            group = case.get("group", "unknown").partition("/")[0]
            result.append(
                {
                    "基金": forecast.get("fund_code"),
                    "目标净值日": forecast.get("target_nav_date"),
                    "记录类型": GROUP_NAMES.get(group, "待核验"),
                    "策略版本": forecast.get("method_id"),
                    "方法": names.get(forecast.get("method_id"), forecast.get("method_id")),
                    "预测方向": "上涨"
                    if case.get("predicted_direction") == "up"
                    else "持平或下跌"
                    if case.get("predicted_direction") == "not_up"
                    else "待核验",
                    "上涨概率": forecast.get("p_up"),
                    "实际涨跌": actual,
                    "命中": "命中"
                    if known and case["correct"]
                    else "未命中"
                    if known
                    else "待结算"
                    if case.get("feedback_status") == "pending"
                    else "待核验",
                    "基准净值日": forecast.get("base_nav_date"),
                    "基准净值": outcome.get("base_nav") if known else None,
                    "目标净值": outcome.get("target_nav") if known else None,
                    "结算编号": outcome.get("outcome_id"),
                    "更正前结算": outcome.get("previous_outcome_id"),
                    "结算记录时间": outcome.get("recorded_at"),
                    "信息截止": forecast.get("information_cutoff"),
                    "预测编号": prediction_id,
                    "账户": item.get("account_id") or "待关联",
                    "建议": {"buy": "买入", "sell": "卖出", "hold": "持有"}.get(
                        item.get("action"), "待关联"
                    ),
                    "建议状态": STATUS_NAMES.get(
                        item.get("advice_status"), item.get("advice_status") or "待关联"
                    ),
                    "申请编号": item.get("request_id") or "待关联",
                    "订单编号": order.get("order_id") or "待关联",
                    "订单状态": STATUS_NAMES.get(
                        order.get("status"), "待核验" if item else "待关联"
                    ),
                    "成交净值日": order.get("execution_date"),
                    "确认日": order.get("confirm_date"),
                    "预计到账日": order.get("payment_date"),
                    "实际到账记录": order.get("paid_recorded_at"),
                    "订单费用（元）": order.get("fee"),
                    "赎回到账金额（元）": order.get("proceeds")
                    if order.get("status") == "paid"
                    else None,
                    "关联批次": "；".join(b["buy_order_id"] for b in relevant) or "待关联",
                    "批次扣费净利（元）": "；".join(
                        b["net_profit_exact"]
                        if b["net_profit_exact"] is not None
                        else STATUS_NAMES.get(b.get("status"), "待核验")
                        for b in relevant
                    )
                    or "待核验",
                    "关联说明": "；".join(str(v) for v in item.get("reasons", []))
                    or ("已核对订单身份" if order else "等待建议或订单关联"),
                    "预测依据": forecast.get("rationale"),
                }
            )
    return result
