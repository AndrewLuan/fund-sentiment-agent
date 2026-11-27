# 功能概述：用合成原始快照核验历史净值报告的排序、版本、缺口和涨跌口径。
# 主要职责：检查规范解析、哈希追溯、窗口基准、同刻冲突和部分失败。
# 代码库关系：覆盖 dashboard_history 纯投影，测试临时字节提供全部输入。
# 输入输出与副作用：离线执行，不读取真实账户或外部行情。

import json
from datetime import date, datetime, timezone
from hashlib import sha256

import pandas as pd
import pytest

from fund_research.dashboard_history import build_market_history, history_window

NOW = datetime(2026, 11, 27, 13, tzinfo=timezone.utc)


def snapshot(rows, observed="2026-11-26T13:00:00+00:00"):
    return (
        pd.DataFrame(
            [
                dict(
                    fund_code=code,
                    nav_date=day,
                    unit_nav=value,
                    observed_at=observed,
                    source="synthetic",
                )
                for code, day, value in rows
            ]
        )
        .to_csv(index=False)
        .encode()
    )


def test_sort_gaps_and_window_uses_prior_saved_nav():
    payload = snapshot(
        [
            ("003096", "2026-11-25", 1.1),
            ("022653", "2026-11-25", 2),
            ("003096", "2026-11-23", 1),
            ("003096", "2026-11-26", 1.045),
        ]
    )
    report = build_market_history([(payload, "saved.csv")], now=NOW)
    rows = history_window(report, "003096", date(2026, 11, 24), date(2026, 11, 27))
    assert [r["nav_date"] for r in rows] == ["2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27"]
    assert rows[0]["unit_nav"] is None and rows[0]["status"] == "missing"
    assert rows[1]["previous_nav_date"] == "2026-11-23"
    assert rows[1]["daily_return"] == pytest.approx(0.1)
    assert rows[2]["daily_return"] == pytest.approx(-0.05)
    assert rows[3]["daily_return"] is None
    assert rows[1]["snapshot_sha256"] == sha256(payload).hexdigest()
    assert rows[1]["source_path"] == "saved.csv"
    assert rows[1]["observed_at"] == "2026-11-26T13:00:00+00:00"
    json.dumps(report, allow_nan=False)


def test_newer_snapshot_correction_and_same_time_conflict():
    old = snapshot([("003096", "2026-11-25", 1.1)], observed="2026-11-25T13:00:00+00:00")
    new = snapshot([("003096", "2026-11-25", 1.2)])
    report = build_market_history([(new, "new"), (old, "old")], now=NOW)
    assert report["points"][0]["unit_nav"] == 1.2
    assert len(report["points"][0]["versions"]) == 2
    conflict = snapshot([("003096", "2026-11-25", 1.3)])
    report = build_market_history([(old, "old"), (new, "new"), (conflict, "conflict")], now=NOW)
    rows = history_window(report, "003096", date(2026, 11, 25), date(2026, 11, 25))
    assert rows[0]["status"] == "conflict" and rows[0]["unit_nav"] is None
    assert rows[0]["daily_return"] is None and len(rows[0]["versions"]) == 3


def test_partial_failure_and_configured_codes():
    payload = snapshot([("000001", "2026-11-25", 1)])
    result = build_market_history(
        [(b"bad csv", "bad"), (payload, "ok")], now=NOW, fund_codes=("000001",)
    )
    assert result["status"] == "partial"
    assert result["errors"][0]["source_path"] == "bad"
    assert result["points"][0]["fund_code"] == "000001"


def test_conflict_resets_return_baseline():
    left = snapshot(
        [("003096", "2026-11-24", 1), ("003096", "2026-11-25", 1.1), ("003096", "2026-11-26", 1.2)]
    )
    right = snapshot([("003096", "2026-11-25", 1.3)])
    rows = history_window(
        build_market_history([(left, "a"), (right, "b")], now=NOW),
        "003096",
        date(2026, 11, 24),
        date(2026, 11, 26),
    )
    assert rows[-1]["daily_return"] is None


def test_duplicate_report_rows_and_reverse_window_are_rejected():
    report = build_market_history([(snapshot([("003096", "2026-11-25", 1)]), "a")], now=NOW)
    report["points"] *= 2
    with pytest.raises(ValueError, match="重复"):
        history_window(report, "003096", date(2026, 11, 25), date(2026, 11, 25))
    with pytest.raises(ValueError, match="开始"):
        history_window(report, "003096", date(2026, 11, 26), date(2026, 11, 25))
