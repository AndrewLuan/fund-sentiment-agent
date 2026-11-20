# 功能概述：离线验证模拟账户最近保存胜率观察的只读展示。
# 主要职责：覆盖二十笔阈值、零收益、待处理事件、缺失及损坏状态。
# 代码库关系：使用现有 outbox 写入合成数据，再由独立报告接口读取。
# 输入输出与副作用：仅操作 pytest 临时 SQLite，不访问用户数据或网络。

import json
import sqlite3
from datetime import datetime, timezone

import pytest
from test_provisional_workflow_win_rate import audit, batch

from fund_research.provisional_alert_outbox import acknowledge_event, record_observation
from fund_research.provisional_win_rate_report import read_saved_win_rate

NOW = datetime(2026, 11, 4, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    ("profits", "eligible"),
    [
        (["1"] * 19, False),
        (["1"] * 10 + ["-1"] * 10, False),
        (["1"] * 11 + ["0"] + ["-1"] * 8, True),
    ],
)
def test_saved_counts_follow_completed_batches_and_net_profit(tmp_path, profits, eligible):
    path = tmp_path / "alerts.sqlite3"
    source = audit(profits)
    for index, status in enumerate(("holding", "pending_payment", "unresolved"), start=50):
        value = batch(index)
        value.update(
            status=status,
            reasons=["unavailable"] if status == "unresolved" else [],
            ledger_profit_exact=None,
            workflow_status="not_completed",
            identity=None,
        )
        source["batches"].append(value)
    event = record_observation(path, source)["event"]
    before = path.read_bytes()
    result = read_saved_win_rate(path, now=NOW)
    assert result["status"] == "observed"
    assert result["sample"]["completed_associated"] == len(profits)
    assert result["sample"]["profitable"] == profits.count("1")
    assert result["sample"]["zero_profit"] == profits.count("0")
    assert result["sample"]["holding"] == result["sample"]["pending_payment"] == 1
    assert result["sample"]["unresolved"] == 1
    assert result["provisional_alert_eligible"] is eligible
    assert result["pending_alert_events"] == int(eligible)
    assert result["limits"]["corporate_action_coverage"] == "unknown"
    assert result["current_account_reverified"] is False
    assert path.read_bytes() == before
    if event:
        acknowledge_event(path, event["event_id"])
        assert read_saved_win_rate(path, now=NOW)["pending_alert_events"] == 0


def test_missing_store_never_created_and_future_observation_unknown(tmp_path):
    path = tmp_path / "alerts.sqlite3"
    assert read_saved_win_rate(path, now=NOW)["status"] == "waiting"
    assert not path.exists()
    record_observation(path, audit(["1"]))
    assert (
        read_saved_win_rate(path, now=datetime(2026, 11, 1, tzinfo=timezone.utc))["status"]
        == "unknown"
    )


@pytest.mark.parametrize("damage", ["count", "profit", "threshold", "excluded"])
def test_inconsistent_saved_observation_is_unknown(tmp_path, damage):
    path = tmp_path / "alerts.sqlite3"
    record_observation(path, audit(["1"] * 11 + ["-1"] * 9))
    with sqlite3.connect(path) as db:
        snapshot, decision = db.execute("SELECT snapshot,decision FROM alert_state").fetchone()
        snapshot, decision = json.loads(snapshot), json.loads(decision)
        if damage == "count":
            decision["sample"]["profitable"] += 1
        elif damage == "profit":
            snapshot["buy-0"]["profit"] = "-10"
        elif damage == "threshold":
            decision["threshold"]["minimum_completed"] = 10
        else:
            decision["sample"]["holding"] = 1
        db.execute(
            "UPDATE alert_state SET snapshot=?, decision=?",
            (json.dumps(snapshot), json.dumps(decision)),
        )
    assert read_saved_win_rate(path, now=NOW)["status"] == "unknown"
