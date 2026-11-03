# 功能概述：离线核验模拟收益看板的空报告、有效报告和损坏报告。
# 主要职责：使用 Streamlit AppTest 执行页面并检查用户可见状态与只读行为。
# 代码库关系：对应 src/fund_research/dashboard.py，不启动网络或交易流程。
# 输入输出与副作用：在临时目录创建报告，测试结束后由 pytest 清理。
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

SCRIPT = str(Path(__file__).resolve().parents[1] / "src/fund_research/dashboard.py")


def run_app(monkeypatch, path):
    monkeypatch.setattr("sys.argv", [SCRIPT, "--report", str(path)])
    return AppTest.from_file(SCRIPT).run()


def test_missing_report(monkeypatch, tmp_path):
    app = run_app(monkeypatch, tmp_path / "missing.json")
    assert not app.exception
    assert "尚未生成" in app.warning[0].value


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
