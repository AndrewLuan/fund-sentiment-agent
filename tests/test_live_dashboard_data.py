"""核对 LiveSession 给看板的历史与逐例预测交接。

复用 test_live.rig 的合成行情、临时账户和固定时钟，检查 report.json 保存规范历史行、
同次 Ledger.forecast_report 的身份及结算更正；账本核验失败时逐例状态保持 unknown。
测试只读取或写入 pytest 临时目录，通过既有 cycle/refresh 推进合成订单。
"""

from datetime import timedelta

import test_live
from test_workflow_proof_audit import frozen_trades as frozen_trades

rig = test_live.rig


def test_report_preserves_history_sources_and_forecast_identities(rig):
    live, _, _ = rig
    report = live.cycle()
    _, history = live._history()
    assert len(report["market_history"]["points"]) == len(history)
    assert report["market_history"]["input_representation"] == "normalized_csv"
    assert report["forecast_cases_status"] == "available"
    assert report["forecast_cases"] == live.ledger.forecast_report()["cases"]
    first = report["market_history"]["points"][0]
    original = history.sort_values(["fund_code", "nav_date"]).iloc[0]
    assert {
        key: first[key] for key in ("fund_code", "nav_date", "unit_nav", "observed_at", "source")
    } == {
        "fund_code": original.fund_code,
        "nav_date": str(original.nav_date),
        "unit_nav": original.unit_nav,
        "observed_at": original.observed_at.isoformat(),
        "source": original.source,
    }
    assert first["snapshot_sha256"] == report["market_history"]["sources"][0]["snapshot_sha256"]
    assert [row["prediction_id"] for row in report["forecasts"]] == [
        row["prediction_id"] for row in live.ledger.records("predictions")
    ]
    assert all(row["correct"] is None for row in report["forecasts"])


def test_report_uses_current_settlement_cases(rig):
    live, clock, state = rig
    live.cycle()
    clock[0] += timedelta(days=1)
    state["last"] += timedelta(days=1)
    report = live.refresh()
    current = {case["forecast"]["prediction_id"]: case for case in report["forecast_cases"]}
    for row in report["forecasts"]:
        case = current[row["prediction_id"]]
        assert row["latest_outcome"] == case["latest_outcome"]
        assert row["correct"] == case["correct"]
        assert row["method_id"] == case["forecast"]["method_id"]
        assert row["group"] == case["group"]


def test_report_clears_cases_when_ledger_verification_fails(rig, monkeypatch):
    live, _, _ = rig
    live.cycle()

    def failed():
        raise ValueError("fixture verification error")

    monkeypatch.setattr(live.ledger, "forecast_report", failed)
    report = live.write_report(None)
    assert report["forecast_cases_status"] == "unknown"
    assert report["forecast_cases"] == []
    assert report["market_history"]
    assert all(row["latest_outcome"] is None for row in report["forecasts"])
    assert all(row["correct"] is None for row in report["forecasts"])
    assert all(row["status"] == "unknown" for row in report["forecasts"])


def test_report_proves_completed_sentiment_trade(frozen_trades):
    live, pairs = frozen_trades
    report = live.write_report(None)
    batch = next(
        item
        for item in report["trade_audits"]["sentiment"]["batches"]
        if item["status"] == "completed"
    )
    assert batch["status"] == "completed"
    assert batch["workflow_status"] == "associated"
    assert batch["identity"]["buy"]["prediction_id"] == pairs["buy"][1].prediction_id
    assert batch["ledger_profit_exact"] is not None
