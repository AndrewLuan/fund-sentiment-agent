# 功能概述：离线核验模拟收益看板的空报告、有效报告和损坏报告。
# 主要职责：使用 Streamlit AppTest 执行页面并检查用户可见状态与只读行为。
# 预测评分核对分组、已结算日期与待验证数；缺失旧格式不伪造零分，坏评分拒绝展示。
# 预测表保留原理由和信息截止；旧报告缺字段明确显示未记录。
# 收益对照前按基金展示已取得净值所属日，日期缺失保持未知。
# 最近周期信息按报告生成时的状态与目标日展示，旧报告、未记录及异常分别提示。
# 逐基金 v2 申请显示处理、过期、缺失和未知状态；校验错误时保持未知。
# 代码库关系：对应 src/fund_research/dashboard.py，不启动网络或交易流程。
# 输入输出与副作用：在临时目录创建报告，测试结束后由 pytest 清理。
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from filelock import FileLock
from streamlit.testing.v1 import AppTest

SCRIPT = str(Path(__file__).resolve().parents[1] / "src/fund_research/dashboard.py")


def run_app(monkeypatch, path):
    monkeypatch.setattr("sys.argv", [SCRIPT, "--report", str(path)])
    return AppTest.from_file(SCRIPT).run()


def test_missing_report(monkeypatch, tmp_path):
    app = run_app(monkeypatch, tmp_path / "missing.json")
    assert not app.exception
    assert "尚未生成" in app.warning[0].value


@pytest.mark.parametrize(
    ("profits", "threshold_text"),
    [
        ([], "当前还需 20 笔"),
        (["1"] * 19, "当前还需 1 笔"),
        (["1"] * 10 + ["-1"] * 10, "尚未超过一半"),
        (["1"] * 11 + ["0"] + ["-1"] * 8, "已达到暂定条件"),
    ],
)
def test_saved_main_account_win_rate_is_separate_and_read_only(
    monkeypatch, tmp_path, profits, threshold_text
):
    from test_provisional_workflow_win_rate import audit, batch

    from fund_research.provisional_alert_outbox import record_observation

    path = tmp_path / "report.json"
    path.write_text("{}")
    alert = tmp_path / "provisional-alerts.sqlite3"
    source = audit(profits)
    pending = batch(90)
    pending.update(
        status="pending_payment",
        reasons=[],
        ledger_profit_exact=None,
        workflow_status="not_completed",
        identity=None,
    )
    source["batches"].append(pending)
    record_observation(alert, source)
    before = alert.read_bytes()
    app = run_app(monkeypatch, path)
    assert not app.exception
    table = next(frame.value for frame in app.dataframe if "暂定胜率" in frame.value.columns)
    assert table.loc[0, "已完成（笔）"] == len(profits)
    assert table.loc[0, "净盈利（笔）"] == profits.count("1")
    assert table.loc[0, "待到账（笔）"] == 1
    assert table.loc[0, "暂定胜率"] == (
        f"{100 * profits.count('1') / len(profits):.2f}%" if profits else "待结算"
    )
    assert any(threshold_text in item.value for item in app.caption)
    assert any("公司行为覆盖待核验" in item.value for item in app.caption)
    assert not any("提醒已送达" in item.value for item in app.caption)
    assert alert.read_bytes() == before


def test_saved_main_account_win_rate_missing_or_corrupt(monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    path.write_text("{}")
    alert = tmp_path / "provisional-alerts.sqlite3"
    app = run_app(monkeypatch, path)
    assert not app.exception
    assert any("尚无保存的主账户胜率观察" in item.value for item in app.caption)
    assert not alert.exists()
    alert.write_bytes(b"bad sqlite")
    app = run_app(monkeypatch, path)
    assert not app.exception
    assert any("主账户胜率观察暂时无法核验" in item.value for item in app.warning)


def test_shadow_horizon_shows_verified_daily_and_paid_results(monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    path.write_text("{}")
    sidecar = tmp_path / "shadow-horizon-report.json"

    def recorded(value):
        return {
            "status": "observed",
            "event": {"identity": {"case": {"content": {"result": value}}}},
        }

    report = {
        "report_schema": "shadow_advice_horizon_report_v1",
        "report_observed_at": "2026-11-20T14:30:00+00:00",
        "status": "observed",
        "items": [
            {
                "fund_code": "003096",
                "action": "buy",
                "origin": "sentiment",
                "scenario_id": "shadow-buy",
                "status": "observed",
                "daily_freshness": {"status": "current", "reason": None},
                "daily_coverage": {"status": "observed"},
                "daily_supervision": {
                    "observations": [
                        {
                            "valuation_date": "2026-11-20",
                            "captured_at": "2026-11-20T14:29:00Z",
                            "calculation_verified": True,
                            "result": {
                                "provisional_price_profit_before_distributions_conversions_future_exit_fees_exact": "3.25"
                            },
                        }
                    ]
                },
                "archive": recorded({"status": "observed", "label": {"net_profit_exact": "2.50"}}),
            },
            {
                "fund_code": "022653",
                "action": "sell",
                "origin": "main_strategy_v3",
                "scenario_id": "shadow-sell",
                "status": "observed",
                "daily_freshness": {
                    "status": "ended",
                    "reason": "simulation_payments_completed_with_final_snapshot",
                },
                "archive": recorded(
                    {
                        "status": "observed",
                        "comparison": {
                            "sell_now_net_profit_exact": "5.00",
                            "hold_then_sell_net_profit_exact": "2.00",
                            "sell_minus_hold_exact": "3.00",
                        },
                    }
                ),
            },
            {
                "fund_code": "023520",
                "action": "buy",
                "scenario_id": "pending",
                "status": "waiting",
                "daily_freshness": {"status": "waiting", "reason": "latest_nav_snapshot_missing"},
                "daily_coverage": {"status": "waiting"},
                "reason": "exit_payment_pending",
            },
            {
                "fund_code": "003096",
                "action": "sell",
                "scenario_id": "unknown",
                "status": "unknown",
                "reason": "binding_unavailable",
                "daily_freshness": {"status": "unknown", "reason": "daily_source_unavailable"},
                "daily_coverage": {"status": "unknown"},
            },
            {
                "fund_code": "022653",
                "action": "buy",
                "scenario_id": "old-report",
                "status": "waiting",
            },
        ],
    }
    from fund_research.shadow_advice_horizon_run import _publish_report

    session = SimpleNamespace(
        root=tmp_path,
        lock=FileLock(str(tmp_path / "cycle.lock")),
        clock=lambda: datetime(2026, 11, 20, 14, 30, tzinfo=timezone.utc),
    )
    published = _publish_report(
        session, {key: value for key, value in report.items() if not key.startswith("report_")}
    )
    assert published == report
    app = run_app(monkeypatch, path)
    assert not app.exception
    assert any("影子建议退出与到账" in item.value for item in app.subheader)
    summary = next(
        frame.value for frame in app.dataframe if "到账净利（元）" in frame.value.columns
    )
    assert list(summary.columns) == [
        "基金",
        "建议",
        "状态",
        "净值进度",
        "观察净值日",
        "暂定价格盈亏（元）",
        "到账净利（元）",
        "卖出减持有（元）",
        "等待原因",
    ]
    assert summary.loc[0, "到账净利（元）"] == "2.50"
    assert summary.loc[1, "到账净利（元）"] == "5.00"
    assert summary.loc[2, "到账净利（元）"] == "待到账"
    assert summary.loc[3, "到账净利（元）"] == "待核验"
    assert summary.loc[0, "净值进度"] == "与最近批次一致"
    assert summary.loc[1, "净值进度"] == "退出日已观察"
    assert summary.loc[2, "净值进度"] == "等待最新净值观察"
    assert summary.loc[3, "净值进度"] == "观察来源待核验"
    assert summary.loc[4, "净值进度"] == "未评估"
    table = next(
        frame.value for frame in app.dataframe if "买入到账净利（元）" in frame.value.columns
    )
    assert table.loc[0, "暂定价格盈亏（元）"] == "3.25"
    assert table.loc[0, "买入到账净利（元）"] == "2.50"
    assert table.loc[1, "卖出减持有（元）"] == "3.00"
    assert table.loc[1, "来源"] == "新主策略"
    assert table.loc[2, "等待原因"] == "退出款待到账"
    assert table.loc[0, "场景"] == "shadow-buy"
    assert table["逐日覆盖"].tolist() == [
        "批次内日期已核对",
        "未评估",
        "批次内日期待处理",
        "批次内日期待核验",
        "未评估",
    ]
    assert any("查看影子场景核验明细" in item.label for item in app.expander)
    assert json.loads(sidecar.read_text()) == report


def test_shadow_horizon_cache_and_bad_sidecar(monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    path.write_text("{}")
    sidecar = tmp_path / "shadow-horizon-report.json"
    sidecar.write_text(
        json.dumps(
            {
                "report_schema": "shadow_advice_horizon_report_v1",
                "report_observed_at": "2026-11-20T14:30:00Z",
                "status": "observed",
                "items": [
                    {
                        "fund_code": "003096",
                        "action": "buy",
                        "status": "archived_unchanged",
                        "archive": {
                            "status": "archived_unchanged",
                            "previously_recorded_result": {
                                "status": "observed",
                                "label": {"net_profit_exact": "1.20"},
                            },
                        },
                    }
                ],
            }
        )
    )
    app = run_app(monkeypatch, path)
    assert not app.exception
    table = next(
        frame.value for frame in app.dataframe if "买入到账净利（元）" in frame.value.columns
    )
    assert table.loc[0, "结果认证"] == "历史记录待复核"
    sidecar.write_text("{bad")
    app = run_app(monkeypatch, path)
    assert not app.exception
    assert any("影子期限报告读取失败" in x.value for x in app.warning)


def test_shadow_horizon_rejects_invalid_item_and_marks_unverified_latest(monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    path.write_text("{}")
    sidecar = tmp_path / "shadow-horizon-report.json"
    report = {
        "report_schema": "shadow_advice_horizon_report_v1",
        "report_observed_at": "2026-11-20T14:30:00Z",
        "status": "observed",
        "items": [{"action": [], "status": "waiting"}],
    }
    sidecar.write_text(json.dumps(report))
    app = run_app(monkeypatch, path)
    assert not app.exception
    assert any("影子期限报告读取失败" in x.value for x in app.warning)
    report["items"] = [
        {
            "fund_code": "003096",
            "action": "buy",
            "status": "waiting",
            "daily_supervision": {
                "observations": [
                    {"valuation_date": "2026-11-19", "calculation_verified": True, "result": {}},
                    {"valuation_date": "2026-11-20", "calculation_verified": False, "result": {}},
                ]
            },
        }
    ]
    sidecar.write_text(json.dumps(report))
    app = run_app(monkeypatch, path)
    assert not app.exception
    table = next(frame.value for frame in app.dataframe if "最新观察" in frame.value.columns)
    assert table.loc[0, "观察净值日"] == "2026-11-19"
    assert table.loc[0, "最新观察"] == "待核验"
    summary = next(
        frame.value for frame in app.dataframe if "到账净利（元）" in frame.value.columns
    )
    assert "最新观察待核验" in summary.loc[0, "状态"]


@pytest.mark.parametrize(
    ("cycle", "expected"),
    [
        (None, "尚无周期记录"),
        (
            {
                "target_nav_date": "2026-11-04",
                "deadline": "2026-11-03T12:45:00Z",
                "sentiment_status": "applied",
            },
            "目标净值日 2026-11-04 · 模拟申请已应用",
        ),
        (
            {"target_nav_date": "2026-11-04", "sentiment_status": "awaiting_codex_forecasts"},
            "目标净值日 2026-11-04 · 等待舆情预测",
        ),
        ({"sentiment_status": "applied", "error": "invalid"}, "状态未能核验"),
        ({"sentiment_status": []}, "状态未知"),
    ],
)
def test_latest_cycle_is_scoped_to_report_time(monkeypatch, tmp_path, cycle, expected):
    path = tmp_path / "report.json"
    content = json.dumps({"generated_at": "2026-11-16T08:25:00Z", "cycle_status": cycle})
    path.write_text(content)
    app = run_app(monkeypatch, path)
    assert not app.exception
    assert any(expected in item.value for item in app.caption)
    if isinstance(cycle, dict) and cycle.get("deadline"):
        assert any("2026-11-03 20:45:00 北京时间" in item.value for item in app.caption)
    assert path.read_text() == content


def test_legacy_report_does_not_invent_cycle(monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    path.write_text("{}")
    app = run_app(monkeypatch, path)
    assert not app.exception
    assert any("报告未提供周期信息" in item.value for item in app.caption)
    assert any("影子期限监督尚无报告" in item.value for item in app.caption)


def test_partial_cycle_displays_each_fund_state(monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    content = json.dumps(
        {
            "cycle_status": {
                "target_nav_date": "2026-11-20",
                "sentiment_status": "partial",
                "application": {
                    "method_id": "method",
                    "funds": {
                        "003096": {"status": "applied", "prediction_id": "1"},
                        "022653": {"status": "planned", "prediction_id": "2"},
                        "023520": {"status": "expired", "prediction_id": "3"},
                        "000001": {"status": "missing", "prediction_id": None},
                        "000002": {"status": "unknown", "prediction_id": None},
                        "000003": {"status": [], "prediction_id": None},
                    },
                },
            }
        }
    )
    path.write_text(content)
    app = run_app(monkeypatch, path)
    assert not app.exception
    assert any("部分基金申请已处理" in x.value for x in app.caption)
    states = next(x.value for x in app.caption if x.value.startswith("逐基金申请："))
    for expected in (
        "003096：已应用",
        "022653：已计划",
        "023520：已过期",
        "000001：未登记",
        "000002：未知",
        "000003：未知",
    ):
        assert expected in states
    assert path.read_text() == content


def test_partial_supervision_is_shown(monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps(
            {
                "advice_view": {
                    "status": "available",
                    "supervision_enabled": True,
                    "supervision_status": "partial",
                    "strategy": [],
                    "shadow": [],
                }
            }
        )
    )
    app = run_app(monkeypatch, path)
    assert not app.exception
    assert any("本次监督部分完成" in item.value for item in app.caption)


def test_partial_cycle_without_applied_funds_and_invalid_funds(monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps({"cycle_status": {"sentiment_status": "partial", "application": {"funds": []}}})
    )
    app = run_app(monkeypatch, path)
    assert not app.exception
    assert any("逐基金申请未全部应用" in x.value for x in app.caption)
    assert any("逐基金申请状态：未知" in x.value for x in app.caption)
    assert not any("部分基金申请已处理" in x.value for x in app.caption)


def test_cycle_error_masks_per_fund_status(monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps(
            {
                "cycle_status": {
                    "sentiment_status": "partial",
                    "error": "bad",
                    "application": {"funds": {"003096": {"status": "applied"}}},
                }
            }
        )
    )
    app = run_app(monkeypatch, path)
    assert not app.exception
    assert any("状态未能核验" in x.value for x in app.caption)
    assert any("003096：未知" in x.value for x in app.caption)
    assert not any("003096：已应用" in x.value for x in app.caption)


def test_v1_applied_cycle_keeps_existing_status(monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps(
            {
                "cycle_status": {
                    "sentiment_status": "applied",
                    "application": {"method_id": "old", "prediction_ids": ["1"]},
                }
            }
        )
    )
    app = run_app(monkeypatch, path)
    assert not app.exception
    assert any("模拟申请已应用" in x.value for x in app.caption)
    assert not any(x.value.startswith("逐基金申请") for x in app.caption)


def test_v2_complete_cycle_keeps_fund_details(monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps(
            {
                "cycle_status": {
                    "sentiment_status": "applied",
                    "application": {"funds": {"003096": {"status": "applied"}}},
                }
            }
        )
    )
    app = run_app(monkeypatch, path)
    assert not app.exception
    assert any("模拟申请已应用" in x.value for x in app.caption)
    assert any("003096：已应用" in x.value for x in app.caption)


def test_advice_daily_feedback_distinguishes_lot_and_shadow(monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    observation = {
        "result": {
            "buy_order_id": "buy-1",
            "valuation_date": "2026-11-16",
            "nav": {"observed_at": "2026-11-16T09:00:00Z"},
            "provisional_price_profit_before_distributions_conversions_future_exit_fees_exact": "12.50",
            "reasons": ["coverage_verification_unavailable"],
        }
    }
    report = {
        "advice_view": {
            "status": "available",
            "supervision_enabled": True,
            "strategy": [
                {
                    "account_id": "frequency",
                    "fund_code": "003096",
                    "request_id": "sale-1",
                    "action": "sell",
                    "status": "paid",
                    "observations": [observation],
                    "reasons": [],
                }
            ],
            "shadow": [
                {
                    "account_id": "sentiment",
                    "fund_code": "003096",
                    "request_id": "shadow-1",
                    "action": "sell",
                    "status": "submitted",
                    "observations": [],
                    "assumptions": {"sell_assumption": {"units": "5", "cost": "10"}},
                }
            ],
            "errors": [],
        }
    }
    content = json.dumps(report)
    path.write_text(content)
    app = run_app(monkeypatch, path)
    assert not app.exception
    table = app.dataframe[0].value
    assert table.iloc[0]["关联批次"] == "buy-1"
    assert table.iloc[0]["关联批次价格变化（元）"] == "12.50"
    assert "公司行为覆盖待核验" in table.iloc[0]["说明"]
    assert any("卖出行展示关联买入批次" in text.value for text in app.caption)
    assert any("频率策略" in text.value and "12.50" in text.value for text in app.markdown)
    assert any("假设份额 5" in text.value for text in app.markdown)
    assert path.read_text() == content


def test_invalid_advice_rows_show_warning(monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps({"advice_view": {"status": "available", "strategy": [], "shadow": ["invalid"]}})
    )
    app = run_app(monkeypatch, path)
    assert not app.exception
    assert any("逐建议反馈暂时无法核验" in warning.value for warning in app.warning)


def test_prediction_scores_keep_groups_missing_values_and_one_shared_day(monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    groups = {
        "forward_on_time/a": {
            "settled": 3,
            "target_dates": 1,
            "pending": 1,
            "direction_accuracy": 0,
            "brier_score": 0.288409,
            "events_not_checked": 3,
        },
        "forward_late/a": {
            "settled": 1,
            "target_dates": 1,
            "pending": 0,
            "direction_accuracy": 1,
            "brier_score": 0.1,
        },
        "replay/a": {"settled": 0, "pending": 2, "direction_accuracy": None, "brier_score": None},
    }
    content = json.dumps(
        {
            "prediction_scores": {
                "groups": groups,
                "method_names": {"a": "pooled_recent_up_frequency"},
            }
        }
    )
    path.write_text(content)
    app = run_app(monkeypatch, path)
    assert not app.exception
    scores = app.dataframe[0].value
    assert scores["记录类型"].tolist() == ["前向准时", "前向迟到", "历史回放"]
    assert scores["已验证日期"].tolist() == [1, 1, 0]
    assert scores["待验证预测"].tolist() == [1, 0, 2]
    assert scores["涨跌准确率"].tolist() == ["0.00%", "100.00%", "待验证"]
    assert scores["概率误差（Brier）"].tolist() == ["0.2884", "0.1000", "待验证"]
    assert any("3 条尚未检查" in item.value for item in app.caption)
    assert path.read_text() == content


def test_old_report_does_not_invent_prediction_scores(monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    path.write_text('{"forecasts": [{"p_up": 0.6, "actual_return": 0.1}]}')
    app = run_app(monkeypatch, path)
    assert not app.exception
    assert any("未附预测评分" in item.value for item in app.caption)
    assert not any("涨跌准确率" in item.value.columns for item in app.dataframe)
    row = next(item.value for item in app.dataframe if "预测依据" in item.value.columns).iloc[0]
    assert row["预测依据"] == "未记录" and row["信息截止"] == "未记录"


def test_forecast_reason_and_cutoff_are_visible(monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps(
            {
                "forecasts": [
                    {
                        "fund_code": "003096",
                        "p_up": 0.45,
                        "rationale": "近期频率基线；材料不足",
                        "information_cutoff": "2026-11-16T12:30:00Z",
                    }
                ]
            }
        )
    )
    app = run_app(monkeypatch, path)
    assert not app.exception
    row = next(item.value for item in app.dataframe if "预测依据" in item.value.columns).iloc[0]
    assert row["预测依据"] == "近期频率基线；材料不足"
    assert "2026-11-16 20:30" in row["信息截止"]


def test_old_timestamp_warns_without_changing_report_or_hiding_returns(monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    content = json.dumps(
        {
            "generated_at": "2000-01-01T00:00:00+00:00",
            "accounts": [
                {
                    "name": "旧账户",
                    "equity": 102000,
                    "total_return": 0.02,
                    "orders": [{"status": "confirmed"}],
                }
            ],
        }
    )
    path.write_text(content)
    app = run_app(monkeypatch, path)
    assert not app.exception
    assert any("超过24小时未更新" in item.value for item in app.warning)
    assert app.dataframe[0].value.iloc[0]["累计收益率"] == "2.00%"
    assert any(x.value == "最新净值所属日：未知" for x in app.caption)
    assert path.read_text() == content


def test_account_comparison_exposes_each_nav_date(monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps(
            {
                "accounts": [{"name": "账户"}],
                "market_data": [
                    {"fund_code": "003096", "name": "医疗", "latest_nav_date": "2026-11-13"},
                    {"fund_code": "022653", "name": "黄金", "latest_nav_date": "2026-11-12"},
                    {"fund_code": "023520", "name": "AI"},
                ],
            }
        )
    )
    app = run_app(monkeypatch, path)
    assert not app.exception
    caption = next(x.value for x in app.caption if x.value.startswith("最新净值所属日："))
    assert "医疗（003096）：2026-11-13" in caption
    assert "黄金（022653）：2026-11-12" in caption
    assert "AI（023520）：未知" in caption


@pytest.mark.parametrize(
    "payload",
    [
        None,
        {"groups": []},
        {"groups": {"a": {"brier_score": "0.2"}}},
        {"groups": {"a": {"target_dates": -1}}},
        {"groups": {"a": {"direction_accuracy": float("nan")}}},
    ],
)
def test_invalid_score_is_reported_as_bad_data(monkeypatch, tmp_path, payload):
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"prediction_scores": payload}))
    app = run_app(monkeypatch, path)
    assert not app.exception
    assert "无法读取报告" in app.warning[0].value


def test_valid_report(monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    accounts = [
        {
            "name": name,
            "equity": None,
            "equity_curve": [{"observed_at": "2026-01-01", "total_return": value}],
            "positions": [{"fund_code": "000001", "nav_date": "2026-01-01"}],
            "orders": [{"status": "pending"}],
        }
        for name, value in [("策略", 0.1), ("基准", 0.02)]
    ]
    content = json.dumps(
        {"accounts": accounts, "forecasts": [{"fund_code": "000001", "p_up": 0.6}]}
    )
    path.write_text(content, encoding="utf-8")
    app = run_app(monkeypatch, path)
    assert not app.exception
    assert any("策略" in item.value for item in app.subheader)
    assert len(app.dataframe) == 6
    assert path.read_text(encoding="utf-8") == content
    assert any("待成交" in item.value for item in app.markdown)


@pytest.mark.parametrize(
    "payload",
    [
        "{",
        '{"accounts": [1]}',
        '{"warnings": {}}',
        '{"forecasts": [1]}',
        '{"accounts": [{"positions": {}}]}',
        '{"accounts": [{"equity_curve": [1]}]}',
    ],
)
def test_bad_report(monkeypatch, tmp_path, payload):
    path = tmp_path / "bad.json"
    path.write_text(payload, encoding="utf-8")
    app = run_app(monkeypatch, path)
    assert not app.exception
    assert "无法读取报告" in app.warning[0].value


def test_data_error_is_visible(monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"status": "data_error", "error": "行情获取失败"}), encoding="utf-8")
    app = run_app(monkeypatch, path)
    assert not app.exception
    assert "行情获取失败" in app.error[0].value


@pytest.mark.parametrize(("status", "label"), [("executed", "已成交"), ("paid", "已到账")])
def test_completed_order_starts_returns(monkeypatch, tmp_path, status, label):
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps(
            {
                "accounts": [
                    {
                        "name": "策略",
                        "total_return": 0.03,
                        "positions": [],
                        "orders": [{"status": status}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    app = run_app(monkeypatch, path)
    assert not app.exception
    assert app.dataframe[0].value.iloc[0]["累计收益率"] == "3.00%"
    assert app.dataframe[1].value.iloc[0]["状态"] == label
    assert not any("尚未成交" in x.value for x in app.info)


def test_unknown_account_order_status_is_readable(monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps({"accounts": [{"name": "策略", "orders": [{"status": "unknown"}]}]}),
        encoding="utf-8",
    )
    app = run_app(monkeypatch, path)
    assert not app.exception
    assert app.dataframe[1].value.iloc[0]["状态"] == "待核验"


@pytest.mark.parametrize(
    ("nav_date", "expected"), [("2026-11-03", "尚未开始"), ("2026-11-04", "0.00%")]
)
def test_cash_strategy_starts_after_first_nav_day(monkeypatch, tmp_path, nav_date, expected):
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps(
            {
                "accounts": [
                    {
                        "name": "现金策略",
                        "total_return": 0.0,
                        "equity_curve": [
                            {"observed_at": "2026-11-03T13:39:21+00:00", "total_return": 0.0}
                        ],
                    }
                ],
                "market_data": [{"fund_code": "1", "latest_nav_date": nav_date}],
            }
        ),
        encoding="utf-8",
    )
    app = run_app(monkeypatch, path)
    assert not app.exception
    assert app.dataframe[0].value.iloc[0]["累计收益率"] == expected


def test_missing_shadow_status_visible_next_to_advice(monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps(
            {
                "advice_view": {
                    "status": "available",
                    "strategy": [
                        {
                            "account_id": "frequency",
                            "fund_code": "003096",
                            "request_id": "r",
                            "action": "buy",
                            "status": "unknown",
                            "observations": [],
                            "reasons": [],
                            "shadow_statuses": [
                                {"status": "unknown", "detail": "shadow_database_unavailable"}
                            ],
                        }
                    ],
                    "shadow": [],
                    "errors": [],
                }
            }
        )
    )
    app = run_app(monkeypatch, path)
    assert not app.exception
    assert any("影子建议：未知 · 模拟订单：未知 · 影子数据库不可用" in x.value for x in app.caption)


def test_old_observation_and_current_failure_are_both_visible(monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps(
            {
                "advice_view": {
                    "status": "available",
                    "supervision_enabled": True,
                    "report_generated_at": "2025-03-02T12:00:00Z",
                    "supervision_status": "failed",
                    "strategy": [
                        {
                            "account_id": "frequency",
                            "fund_code": "003096",
                            "action": "buy",
                            "status": "confirmed",
                            "latest_observation_date": "2025-02-28",
                            "observation_update_status": "unknown",
                            "observations": [],
                            "reasons": [],
                        }
                    ],
                    "shadow": [],
                    "errors": [],
                }
            }
        )
    )
    app = run_app(monkeypatch, path)
    assert not app.exception
    assert any("本次监督失败" in x.value for x in app.caption)
    assert any("最近观察估值日：2025-02-28 · 本次更新未知" in x.value for x in app.caption)
