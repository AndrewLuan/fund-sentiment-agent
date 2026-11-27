# 功能概述：核验逐日预测与建议、订单、审计批次的身份连接及统计分母。
# 主要职责：复用真实 Ledger 和模拟订单 fixture，覆盖迟到、回放、更正、多方法、
# 多建议、缺失关联和已结清扣费结果，确认读取过程保留账本原字节。
# 代码库关系：测试 dashboard_daily，依赖已有 forecast_report 与交易审计测试 fixture。
# 输入输出与副作用：只在 pytest 临时目录运行合成流程。

from copy import deepcopy
from datetime import date, timedelta
from pathlib import Path

import pytest
from test_forecast_report import sample as sample
from test_live import rig as rig
from test_workflow_trade_audit import completed as completed
from test_workflow_trade_audit import verifier

from fund_research.dashboard_daily import (
    daily_rows,
    direction_summary,
    selected_cases,
    trade_batches,
    trade_summary,
)
from fund_research.workflow_trade_audit import audit_workflow


def test_real_ledger_groups_pending_and_latest_correction(sample):
    ledger, clock, predictions, later = sample
    original = ledger.forecast_report()
    report = {"forecast_cases": original["cases"]}
    selected = selected_cases(report, "000001", date(2020, 1, 7), date(2020, 1, 8))
    assert len(selected) == 2
    summary = direction_summary(selected)
    assert summary[0]["settled"] == 2 and summary[0]["accuracy"] == 0.5
    assert direction_summary(original["cases"])[0]["group"] in {
        "forward_on_time",
        "forward_late",
        "replay",
    }
    pending = selected_cases(report, "000003", date(2020, 1, 7), date(2020, 1, 7))
    assert direction_summary(pending)[0]["pending"] == 1
    assert daily_rows(report, pending)[0]["命中"] == "待结算"
    old = daily_rows(report, selected)[0]
    later.loc[(later.fund_code == "000001") & (later.nav_date == "2020-01-07"), "unit_nav"] = 0.9
    clock[0] += timedelta(days=1)
    corrected = ledger.settle(predictions["correct"].prediction_id, later)
    report["forecast_cases"] = ledger.forecast_report()["cases"]
    before = {p: p.read_bytes() for p in ledger.root.rglob("*") if p.is_file()}
    new = daily_rows(report, selected_cases(report, "000001", date(2020, 1, 7), date(2020, 1, 8)))[
        0
    ]
    assert old["命中"] == "命中" and new["命中"] == "未命中"
    assert new["结算编号"] == corrected.outcome_id
    assert new["更正前结算"] == old["结算编号"]
    assert new["预测编号"] == old["预测编号"]
    assert before == {p: p.read_bytes() for p in ledger.root.rglob("*") if p.is_file()}


def test_date_equal_scores_and_advice_expansion_keep_prediction_denominator(sample):
    ledger, *_ = sample
    report = {"forecast_cases": ledger.forecast_report()["cases"]}
    # 按包含三个已结算案例的真实分组取样，核对日等权与逐行均值的差异。
    grouped = {}
    for row in report["forecast_cases"]:
        grouped.setdefault(row["group"], []).append(row)
    selected = next(
        rows
        for group, rows in grouped.items()
        if group.startswith("forward_on_time/") and sum(r["correct"] is not None for r in rows) == 3
    )
    stats = direction_summary(selected)[0]
    assert stats["accuracy"] == 0.25 and stats["settled"] == 3 and stats["dates"] == 2
    prediction = selected[0]["forecast"]
    report["advice_view"] = {
        "status": "available",
        "strategy": [
            dict(
                prediction_id=prediction["prediction_id"],
                fund_code=prediction["fund_code"],
                request_id=f"r{i}",
                action="hold",
            )
            for i in range(2)
        ],
    }
    assert len(daily_rows(report, selected)) == len(selected) + 1
    assert direction_summary(selected)[0] == stats


def test_real_trade_audit_and_advice_join(completed):
    live, buy, proof = completed
    audit = audit_workflow(live, "frequency", cycle_verifier=verifier(proof))
    report = {
        "forecast_cases": live.ledger.forecast_report()["cases"],
        "accounts": [live.paper.report("frequency", [])],
        "advice_view": live._advice_daily_report([]),
        "trade_audits": {"frequency": audit},
    }
    before = Path(live.paper.path).read_bytes()
    selected = selected_cases(report, "000001", date(2025, 3, 1), date(2025, 3, 10))
    batches = trade_batches(report, selected)
    completed_batch = next(row for row in batches if row["buy_order_id"] == buy["order_id"])
    assert completed_batch["net_profit_exact"] == next(
        row["ledger_profit_exact"]
        for row in audit["batches"]
        if row["buy_order_id"] == buy["order_id"]
    )
    assert trade_summary(batches)[0]["completed"] == 1
    assert trade_summary(batches)[0]["rate"] == 1
    rows = daily_rows(report, selected)
    assert any(
        row["订单状态"] == "已到账"
        and row["批次扣费净利（元）"] == completed_batch["net_profit_exact"]
        for row in rows
    )
    assert any(row["订单状态"] == "已确认" for row in rows)
    assert Path(live.paper.path).read_bytes() == before
    sale_only = [c for c in selected if c["forecast"]["target_nav_date"] == "2025-03-06"]
    assert trade_batches(report, sale_only) == []
    assert (
        daily_rows(report, sale_only)[0]["批次扣费净利（元）"]
        == completed_batch["net_profit_exact"]
    )
    report["trade_audits"]["frequency"] = deepcopy(audit)
    for batch in report["trade_audits"]["frequency"]["batches"]:
        batch["workflow_status"] = "unknown"
    stats = trade_summary(trade_batches(report, selected))[0]
    assert stats["completed"] == 0 and stats["rate"] is None


def test_duplicate_prediction_and_order_identity_mismatch(sample):
    ledger, *_ = sample
    case = ledger.forecast_report()["cases"][0]
    report = {"forecast_cases": [case, case]}
    forecast = case["forecast"]
    with pytest.raises(ValueError, match="预测身份"):
        selected_cases(report, forecast["fund_code"], date(2020, 1, 1), date(2020, 1, 31))
    report["forecast_cases"] = [case]
    report["advice_view"] = {
        "status": "available",
        "strategy": [
            {
                "prediction_id": forecast["prediction_id"],
                "fund_code": forecast["fund_code"],
                "action": "buy",
                "order": {
                    "order_id": "wrong",
                    "prediction_id": "other",
                    "fund_code": forecast["fund_code"],
                    "side": "buy",
                    "status": "paid",
                    "proceeds": "100",
                },
            }
        ],
    }
    row = daily_rows(report, [case])[0]
    assert row["订单状态"] == "待核验"
    assert row["赎回到账金额（元）"] is None and row["订单编号"] == "待关联"
