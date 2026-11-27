# 功能概述：执行完整 Streamlit 检视页面，验证基金、日期、方法和详情交互。
# 主要职责：用明确标注的合成报告覆盖缺失、更正、迟到、多方法、订单和扣费批次。
# 代码库关系：复用 dashboard 入口与规范历史构建器，报告形状沿用领域报告契约。
# 输入输出与副作用：临时报告只读；测试前后比对字节，不访问外部金融接口。

import json
from copy import deepcopy
from datetime import date
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest
from test_dashboard_history import NOW, snapshot

from fund_research.dashboard_history import build_market_history

SCRIPT = str(Path(__file__).resolve().parents[1] / "src/fund_research/dashboard.py")


def demo_report():
    """仅用于离线页面展示的合成资料，全部订单和金额均为示例。"""

    def case(identity, method, day, probability, actual, group="forward_on_time", previous=None):
        return dict(
            group=f"{group}/{method}",
            forecast=dict(
                prediction_id=identity,
                method_id=method,
                fund_code="003096",
                base_nav_date="2026-11-23",
                target_nav_date=day,
                p_up=probability,
                information_cutoff="2026-11-24T13:00:00+00:00",
                rationale="合成页面验证：依据已保存的价格与证据。",
            ),
            latest_outcome=None
            if actual is None
            else dict(
                outcome_id=f"outcome-{identity}",
                previous_outcome_id=previous,
                actual_return=actual,
                base_nav=1,
                target_nav=1 + actual,
                recorded_at="2026-11-27T13:00:00+00:00",
            ),
            predicted_direction="up" if probability >= 0.5 else "not_up",
            feedback_status="pending"
            if actual is None
            else "correct"
            if (probability >= 0.5) == (actual > 0)
            else "incorrect",
            correct=None if actual is None else (probability >= 0.5) == (actual > 0),
        )

    cases = [
        case("p1", "method-v1", "2026-11-25", 0.8, 0.1),
        case("p2", "method-v2", "2026-11-25", 0.2, 0.1),
        case("p3", "method-v1", "2026-11-26", 0.7, None, "forward_late"),
        case("p4", "method-v2", "2026-11-26", 0.8, -0.05, "replay", "old-outcome"),
    ]
    buy = dict(
        order_id="buy-1",
        prediction_id="p1",
        fund_code="003096",
        side="buy",
        status="confirmed",
        execution_date="2026-11-25",
        confirm_date="2026-11-26",
        fee="1.00",
    )
    sale = dict(
        order_id="sale-1",
        prediction_id="p4",
        fund_code="003096",
        side="sell",
        status="paid",
        execution_date="2026-11-26",
        confirm_date="2026-11-27",
        payment_date="2026-11-27",
        paid_recorded_at="2026-11-27T13:00:00+00:00",
        fee="0.50",
        proceeds="109.50",
        allocations=[dict(buy_order_id="buy-1")],
    )
    waiting = dict(
        order_id="buy-2",
        prediction_id="p3",
        fund_code="003096",
        side="buy",
        status="pending",
        execution_date="2026-11-27",
    )
    return dict(
        generated_at=NOW.isoformat(),
        status="provisional",
        warnings=["合成页面展示数据"],
        market_data=[
            dict(fund_code=c, name=n)
            for c, n in [
                ("003096", "合成基金 A"),
                ("022653", "合成基金 B"),
                ("023520", "合成基金 C"),
            ]
        ],
        market_history=build_market_history(
            [
                (
                    snapshot(
                        [
                            (c, d, v * scale)
                            for c, scale in [("003096", 1), ("022653", 2), ("023520", 0.8)]
                            for d, v in [
                                ("2026-11-23", 1),
                                ("2026-11-25", 1.1),
                                ("2026-11-26", 1.045),
                            ]
                        ]
                    ),
                    "synthetic/demo.csv",
                )
            ],
            now=NOW,
        ),
        forecast_cases=cases,
        forecast_cases_status="available",
        forecasts=[],
        prediction_scores=dict(
            groups={}, method_names={"method-v1": "合成价格策略 v1", "method-v2": "合成舆情策略 v2"}
        ),
        accounts=[dict(account_id="sentiment", orders=[buy, sale, waiting])],
        advice_view=dict(
            status="available",
            strategy=[
                dict(
                    account_id="sentiment",
                    prediction_id=o["prediction_id"],
                    fund_code="003096",
                    action=o["side"],
                    advice_status="submitted",
                    status=o["status"],
                    request_id="request-" + o["order_id"],
                    order=o,
                    observations=[],
                )
                for o in [buy, sale, waiting]
            ],
        ),
        trade_audits={
            "sentiment": dict(
                account_id="sentiment",
                observed_at=NOW.isoformat(),
                batches=[
                    dict(
                        buy_order_id="buy-1",
                        fund_code="003096",
                        status="completed",
                        workflow_status="associated",
                        ledger_profit_exact="8.50",
                    ),
                    dict(
                        buy_order_id="buy-2",
                        fund_code="003096",
                        status="holding",
                        workflow_status="not_completed",
                        ledger_profit_exact=None,
                    ),
                ],
            )
        },
    )


def open_inspection(monkeypatch, path):
    monkeypatch.setattr("sys.argv", [SCRIPT, "--report", str(path)])
    app = AppTest.from_file(SCRIPT)
    app.query_params["view"] = "history"
    return app.run()


def test_inspection_filters_and_trace_details(monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    path.write_text(json.dumps(demo_report(), ensure_ascii=False))
    before = path.read_bytes()
    app = open_inspection(monkeypatch, path)
    assert not app.exception
    assert app.title[0].value == "基金历史与逐日检视"
    nav = next(f.value for f in app.dataframe if "比较基准日" in f.value.columns)
    assert "本报告无记录" in nav["记录状态"].tolist()
    assert nav.loc[2, "每日涨跌"] == "10.00%"
    profits = next(f.value for f in app.dataframe if "交易盈利比例" in f.value.columns)
    assert profits.loc[0, "净盈利／已结清批次"] == "1／1"
    assert profits.loc[0, "持有中批次"] == 1
    daily = next(f.value for f in app.dataframe if "命中" in f.value.columns)
    assert set(daily["记录类型"]) == {"前向准时", "前向迟到", "历史回放"}
    assert "待结算" in daily["命中"].tolist()
    app.selectbox[0].set_value(3).run()
    assert not app.exception
    detail = next(f.value for f in app.dataframe if "字段" in f.value.columns)
    values = dict(zip(detail["字段"], detail["记录"], strict=True))
    assert values["更正前结算"] == "old-outcome" and values["订单状态"] == "已到账"
    assert values["批次扣费净利（元）"] == "8.50"
    app.multiselect[0].set_value(["method-v1"]).run()
    assert not app.exception
    daily = next(f.value for f in app.dataframe if "命中" in f.value.columns)
    assert len(daily) == 2
    app.date_input[0].set_value((date(2026, 11, 26), date(2026, 11, 26))).run()
    assert not app.exception
    nav = next(f.value for f in app.dataframe if "比较基准日" in f.value.columns)
    assert len(nav) == 1 and nav.loc[0, "每日涨跌"] == "-5.00%"
    app.radio(key="inspection_fund").set_value("022653").run()
    assert not app.exception
    assert any("等待预测记录" in item.value for item in app.info)
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "changes,expected",
    [
        ({"market_history": None}, "market_history"),
        ({"forecast_cases": [{"forecast": "bad"}]}, "forecast_cases"),
        ({"trade_audits": []}, "trade_audits"),
        ({"trade_audits": {"sentiment": {"batches": ["bad"]}}}, "trade_audits"),
    ],
)
def test_bad_inspection_report_visible(monkeypatch, tmp_path, changes, expected):
    report = demo_report()
    report.update(changes)
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(report))
    app = open_inspection(monkeypatch, path)
    assert not app.exception
    assert any(expected in item.value for item in app.warning)


def test_legacy_empty_and_failed_cases(monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    path.write_text("{}")
    app = open_inspection(monkeypatch, path)
    assert not app.exception and any("等待历史净值" in item.value for item in app.info)
    report = deepcopy(demo_report())
    report["forecast_cases_status"] = "unknown"
    path.write_text(json.dumps(report))
    app.run()
    assert not app.exception and any("预测案例核验失败" in item.value for item in app.warning)
