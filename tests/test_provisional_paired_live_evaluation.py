# 功能概述：以临时账本和合成基金净值验证已保存配对批次的只读评价。
# 主要职责：覆盖最新批次选择、开放日缺失、周末与当天、原件损坏及控制绑定失效。
# 代码库关系：复用配对刷新测试的合成采集和初始化 fixture，调用独立评价适配器；
# 所有 SQLite 数据和来源均为测试临时文件，不连接金融接口或运行实际模拟账户。

import json
import sqlite3
from copy import deepcopy
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_policy import policy as policy_template
from test_provisional_paired_daily import setup as setup
from test_provisional_paired_refresh import _capture, _order

from fund_research import provisional_paired_live_evaluation as live_evaluation
from fund_research import provisional_paired_refresh as refresh
from fund_research.paired_portfolio_protocol import _digest


def test_latest_per_day_and_missing_trading_days(setup):
    live, clock, path, *_ = setup
    _order(setup)
    first = refresh.refresh_paired(live, path, _capture(setup, "2026-05-19"))
    second_batch = _capture(setup, "2026-05-19")
    clock[0] += timedelta(minutes=1)
    second = refresh.refresh_paired(live, path, second_batch)
    clock[0] = datetime(2026, 5, 25, 10, tzinfo=ZoneInfo("Asia/Shanghai"))
    result = live_evaluation.evaluate_saved_paired(live, path)
    by_day = {point["valuation_date"]: point for point in result["points"]}
    assert by_day["2026-05-19"]["saved_batch_id"] == second["batch_id"]
    assert first["batch_id"] != second["batch_id"]
    assert by_day["2026-05-19"]["status"] == "comparable"
    assert set(by_day["2026-05-19"]["nav_provenance"]) == set(live.funds)
    assert by_day["2026-05-20"]["status"] == "unknown"
    assert by_day["2026-05-20"]["reasons"] == ["observation_missing"]
    assert "2026-05-23" not in by_day and "2026-05-24" not in by_day
    assert "2026-05-25" not in by_day
    assert result["included_in_account_win_rate"] is False
    assert result["input_authentication"] == "local_controlled_records"


def test_damaged_latest_original_does_not_fall_back(setup):
    live, clock, path, *_ = setup
    _order(setup)
    first = refresh.refresh_paired(live, path, _capture(setup, "2026-05-19"))
    # A new capture at a later time has a distinct hash and version chain.
    clock[0] += timedelta(minutes=1)
    old_fetcher = live.fetcher

    def fetch(code):
        frame = old_fetcher(code).copy()
        frame["observed_at"] = clock[0].isoformat()
        return frame

    live.fetcher = fetch
    batch = live._capture_refresh_history()[3]
    last = refresh.refresh_paired(live, path, batch)
    snapshot = next(
        entry["snapshot"] for entry in batch["results"] if entry["usable_for_settlement"]
    )
    with open(snapshot["path"], "ab") as stream:
        stream.write(b"corrupt")
    result = live_evaluation.evaluate_saved_paired(live, path)
    point = next(point for point in result["points"] if point["valuation_date"] == "2026-05-19")
    assert point["saved_batch_id"] == last["batch_id"] != first["batch_id"]
    assert point["status"] == "unknown"
    assert point["reasons"] == ["saved_batch_verification_failed"]


def test_binding_is_checked_and_pair_connection_is_query_only(setup, monkeypatch):
    live, _, path, *_ = setup
    original = live_evaluation.control.verify_controlled_binding

    def inspect(session, path, protocol_id, *, reserved_account, db):
        assert db.in_transaction
        assert db.execute("PRAGMA query_only").fetchone() == (1,)
        with pytest.raises(Exception, match="readonly"):
            db.execute("DELETE FROM paired_valuation_batches")
        return original(session, path, protocol_id, reserved_account=reserved_account, db=db)

    monkeypatch.setattr(live_evaluation.control, "verify_controlled_binding", inspect)
    result = live_evaluation.evaluate_saved_paired(live, path)
    assert result["comparable_dates"] == 0


def test_closed_dates_and_recorded_weekend(setup):
    live, clock, path, protocol, *_ = setup
    policy = protocol["protocol"]
    clock[0] = datetime(2026, 5, 25, 10, tzinfo=ZoneInfo("Asia/Shanghai"))
    days = live_evaluation.expected_observation_dates(
        policy, as_of=clock[0], recorded_dates=["2026-05-23"]
    )
    assert "2026-05-23" in days
    assert "2026-05-24" not in days
    assert "2026-05-25" not in days


@pytest.mark.parametrize(
    ("start_time", "expected_start"), [("09:00:00", True), ("16:00:00", False)]
)
def test_start_day_requires_observation_only_when_started_before_close(start_time, expected_start):
    policy = deepcopy(policy_template())
    policy["start_at"] = f"2026-04-30T{start_time}+08:00"
    policy["end_date"] = "2026-05-31"
    days = live_evaluation.expected_observation_dates(policy, as_of="2026-05-07T20:30:00+08:00")
    assert ("2026-04-30" in days) is expected_start
    assert "2026-05-06" in days
    assert not set(days) & {"2026-05-01", "2026-05-02", "2026-05-03", "2026-05-04", "2026-05-05"}
    assert "2026-05-07" not in days


def test_holiday_start_is_not_an_expected_trading_date():
    policy = deepcopy(policy_template())
    policy["start_at"] = "2026-05-01T09:00:00+08:00"
    policy["end_date"] = "2026-05-31"
    assert live_evaluation.expected_observation_dates(
        policy, as_of="2026-05-07T20:30:00+08:00"
    ) == ["2026-05-06"]


def test_open_day_stale_nav_is_pending_in_saved_report(setup):
    live, clock, path, *_ = setup
    _order(setup)
    clock[0] = datetime(2026, 5, 19, 20, 30, tzinfo=ZoneInfo("Asia/Shanghai"))

    def fetch(code):
        dates = pd.bdate_range(end="2026-05-18", periods=25)
        return pd.DataFrame(
            dict(
                fund_code=code,
                nav_date=dates,
                unit_nav=[1 + i * 0.01 for i in range(len(dates))],
                observed_at=clock[0].isoformat(),
                source="synthetic",
            )
        )

    live.fetcher = fetch
    batch = live._capture_refresh_history()[3]
    saved = refresh.refresh_paired(live, path, batch)
    assert not saved["coverage_complete"]
    point = next(
        p
        for p in live_evaluation.evaluate_saved_paired(live, path)["points"]
        if p["valuation_date"] == "2026-05-19"
    )
    assert point["status"] == "unknown"
    assert set(point["fund_reasons"].values()) == {"fund_nav_pending"}

    # Earlier records accepted the same stale source as complete. Keep their
    # immutable payload valid while applying the current valuation rule.
    with sqlite3.connect(path) as db:
        raw = db.execute("SELECT payload FROM paired_valuation_batches").fetchone()[0]
        item = json.loads(raw)
        item["coverage_complete"] = True
        item["coverage_reasons"] = {}
        item["record_sha256"] = _digest({k: v for k, v in item.items() if k != "record_sha256"})
        db.execute("UPDATE paired_valuation_batches SET payload = ?", (json.dumps(item),))
    point = next(
        p
        for p in live_evaluation.evaluate_saved_paired(live, path)["points"]
        if p["valuation_date"] == "2026-05-19"
    )
    assert point["status"] == "unknown"
    assert set(point["fund_reasons"].values()) == {"fund_nav_pending"}


def test_post_expiry_settlement_preserves_historical_report(setup):
    live, _, path, protocol, *_ = setup
    _order(setup)
    first = refresh.refresh_paired(live, path, _capture(setup, "2026-05-19"))
    after_end = (
        datetime.fromisoformat(protocol["protocol"]["end_date"]).date() + timedelta(days=1)
    ).isoformat()
    late = refresh.refresh_paired(live, path, _capture(setup, after_end))
    assert late["valuation_date"] == after_end
    assert all(state["orders"][0]["status"] == "confirmed" for state in late["accounts"].values())
    result = live_evaluation.evaluate_saved_paired(live, path)
    point = next(p for p in result["points"] if p["valuation_date"] == "2026-05-19")
    assert point["saved_batch_id"] == first["batch_id"]
    assert point["status"] == "comparable"
    assert all(p["valuation_date"] <= protocol["protocol"]["end_date"] for p in result["points"])


def test_source_mutation_during_evaluation_is_rejected(setup, monkeypatch):
    live, _, path, *_ = setup
    batch = _capture(setup, "2026-05-19")
    refresh.refresh_paired(live, path, batch)
    snapshot = next(
        entry["snapshot"] for entry in batch["results"] if entry["usable_for_settlement"]
    )
    original = live_evaluation.evaluation.evaluate_paired_snapshots

    def mutate(**kwargs):
        with open(snapshot["path"], "ab") as stream:
            stream.write(b"corrupt")
        return original(**kwargs)

    monkeypatch.setattr(live_evaluation.evaluation, "evaluate_paired_snapshots", mutate)
    with pytest.raises(ValueError, match="saved batch changed during evaluation"):
        live_evaluation.evaluate_saved_paired(live, path)


def test_nav_ledger_mutation_during_evaluation_is_rejected(setup, monkeypatch):
    live, _, path, *_ = setup
    batch = _capture(setup, "2026-05-19")
    refresh.refresh_paired(live, path, batch)
    original = live_evaluation.evaluation.evaluate_paired_snapshots

    def mutate(**kwargs):
        result = original(**kwargs)
        with open(live.ledger.root / f"{live_evaluation.versions._RECEIPTS}.jsonl", "ab") as stream:
            stream.write(b"{}\n")
        return result

    monkeypatch.setattr(live_evaluation.evaluation, "evaluate_paired_snapshots", mutate)
    with pytest.raises(
        ValueError, match="saved batch changed during evaluation|NAV version ledger changed"
    ):
        live_evaluation.evaluate_saved_paired(live, path)
