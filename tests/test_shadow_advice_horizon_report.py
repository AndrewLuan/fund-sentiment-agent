# 功能概述：验证逐建议影子监督报告的原子发布和独立路径。
# 代码库关系：使用日常编排入口和临时目录，不调用净值服务。
# 输入输出与副作用：检查实际观察时间、结果内容和发现失败状态。

import json
from contextlib import nullcontext
from datetime import datetime, timezone
from types import SimpleNamespace

from fund_research import shadow_advice_horizon_run as runner


def test_report_records_actual_step_and_preserves_forward_report(tmp_path, monkeypatch):
    now = datetime(2026, 11, 20, 12, tzinfo=timezone.utc)
    session = SimpleNamespace(root=tmp_path, lock=nullcontext(), clock=lambda: now)
    original = {"latest_nav_date": "2026-11-19"}
    (tmp_path / "report.json").write_text(json.dumps(original))
    monkeypatch.setattr(
        runner.discovery,
        "discover_registered_advice",
        lambda _: {"status": "observed", "items": [{"status": "ready", "binding_id": "b"}]},
    )
    monkeypatch.setattr(runner.batches, "latest_refresh_batch", lambda _: {"status": "available"})
    monkeypatch.setattr(
        runner,
        "_advance_one",
        lambda *_: {
            "status": "observed",
            "binding_id": "b",
            "archive": {"paid_net_profit_exact": "1.23"},
        },
    )
    result = runner.advance_registered_advice(session)
    report = json.loads((tmp_path / "shadow-horizon-report.json").read_text())
    assert report == result
    assert report["report_observed_at"] == now.isoformat()
    assert report["items"][0]["archive"]["paid_net_profit_exact"] == "1.23"
    assert report["main_account_win_rate"] == "excluded"
    assert json.loads((tmp_path / "report.json").read_text()) == original


def test_report_preserves_failure_and_waiting_reason(tmp_path, monkeypatch):
    session = SimpleNamespace(
        root=tmp_path,
        lock=nullcontext(),
        clock=lambda: datetime(2026, 11, 20, 12, tzinfo=timezone.utc),
    )
    monkeypatch.setattr(
        runner.discovery,
        "discover_registered_advice",
        lambda _: {"status": "waiting", "reason": "lock_busy"},
    )
    report = runner.advance_registered_advice(session)
    assert report["status"] == "waiting"
    assert report["reason"] == "lock_busy"
    assert json.loads((tmp_path / "shadow-horizon-report.json").read_text()) == report
