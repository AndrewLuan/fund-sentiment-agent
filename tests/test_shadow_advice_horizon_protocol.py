"""离线验证逐建议固定期限协议的事前登记和恢复。"""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Barrier

import pytest
import test_live

from fund_research import shadow_advice_horizon_protocol as horizon


@pytest.fixture
def configured(tmp_path):
    live, clock, state = test_live.rig.__wrapped__(tmp_path)
    live._synthetic_fetch_state = state
    codes = list(live.funds)
    sell = {
        code: {
            "units": "10",
            "holding_days": 30,
            "cost_basis": "units_times_latest_nav",
            "assumption_source": "synthetic holding",
            "nav_source": "synthetic nav",
        }
        for code in codes
    }
    live.settings = live.settings.model_copy(
        update={
            "shadow_enabled": True,
            "shadow_buy_amounts": {code: "1000" for code in codes},
            "shadow_buy_sources": {code: "synthetic budget" for code in codes},
            "shadow_sell_policies": sell,
        }
    )
    live.initialize()
    start = (clock[0] + timedelta(days=1)).replace(hour=20, minute=30, second=0, microsecond=0)
    policy = {
        "start_at": start.isoformat(),
        "end_date": (start + timedelta(days=30)).date().isoformat(),
        "exit_submission_cutoff": "20:45:00",
        "funds": {
            code: {
                "rules": live.funds[code].rules.model_dump(mode="json"),
                "rule_sources": live.funds[code].rule_sources,
                "buy_amount": "1000",
                "buy_amount_source": "synthetic budget",
                "sell_holding": sell[code],
            }
            for code in codes
        },
    }
    return live, clock, policy


def test_future_plan_and_idempotent_read_keep_every_order_unchanged(configured):
    live, _, policy = configured
    result = horizon.register_protocol(live, policy)
    assert result["status"] == "ready" and result["created"]
    assert result["execution_authorized"] is False
    assert result["main_account_win_rate"] == "excluded"
    assert result["event"]["identity"]["policy"]["holding_sessions"] == 10
    before = len(live.ledger._read(horizon._EVENTS))
    again = horizon.register_protocol(live, policy)
    assert again["status"] == "ready" and not again["created"]
    assert again["protocol_id"] == result["protocol_id"]
    read = horizon.read_protocol(live, result["protocol_id"])
    assert read["status"] == "ready" and read["final_sync_observation"]
    assert len(live.ledger._read(horizon._EVENTS)) == before == 1
    assert not live.ledger._read("predictions")
    assert all(not live.paper.report(account, [])["orders"] for account in live.paper.accounts())


def test_changed_fund_settings_cannot_reuse_as_ready(configured):
    live, _, policy = configured
    saved = horizon.register_protocol(live, policy)
    live.settings = live.settings.model_copy(update={"shadow_version": "new-version"})
    read = horizon.read_protocol(live, saved["protocol_id"])
    assert read["status"] == "unknown" and read["execution_authorized"] is False
    assert horizon.register_protocol(live, policy)["status"] == "unknown"
    assert len(live.ledger._read(horizon._EVENTS)) == 1


def test_past_start_and_overlapping_windows_do_not_create_plan(configured):
    live, clock, policy = configured
    result = horizon.register_protocol(live, policy)
    assert result["status"] == "ready"
    other = {**policy, "start_at": (clock[0] + timedelta(days=2)).isoformat()}
    with pytest.raises(ValueError, match="overlapping"):
        horizon.register_protocol(live, other)
    assert len(live.ledger._read(horizon._EVENTS)) == 1


def test_start_must_be_future_even_without_prior_plan(configured):
    live, clock, policy = configured
    clock[0] = horizon._instant(policy["start_at"])
    result = horizon.register_protocol(live, policy)
    assert result["status"] == "waiting" and not live.ledger._read(horizon._EVENTS)


def test_final_sync_observation_crossing_start_remains_unknown(configured, monkeypatch):
    live, clock, policy = configured
    append = live.ledger._append

    def crossing(name, row):
        result = append(name, row)
        if name == horizon._FINALS + "_sync_observations":
            clock[0] = horizon._instant(policy["start_at"])
        return result

    monkeypatch.setattr(live.ledger, "_append", crossing)
    result = horizon.register_protocol(live, policy)
    assert result["status"] == "unknown"
    monkeypatch.setattr(live.ledger, "_append", append)
    assert horizon.register_protocol(live, policy)["status"] == "unknown"


@pytest.mark.parametrize(
    "stage", [horizon._EVENTS, horizon._FINALS, horizon._FINALS + "_sync_observations"]
)
def test_interrupted_record_is_unknown_and_never_backfilled(configured, monkeypatch, stage):
    live, _, policy = configured
    append = live.ledger._append

    def interrupted(name, row):
        result = append(name, row)
        if name == stage:
            raise OSError("synthetic interruption")
        return result

    monkeypatch.setattr(live.ledger, "_append", interrupted)
    with pytest.raises(OSError, match="interruption"):
        horizon.register_protocol(live, policy)
    monkeypatch.setattr(live.ledger, "_append", append)
    result = horizon.register_protocol(live, policy)
    assert result["status"] == "unknown" and not result["created"]
    assert len(live.ledger._read(horizon._EVENTS)) == 1
    assert not live.ledger._read("predictions")


def test_alternate_database_connection_is_rejected(configured, tmp_path, monkeypatch):
    live, _, policy = configured
    alternate = tmp_path / "alternate.sqlite"
    with sqlite3.connect(live.paper.path) as source, sqlite3.connect(alternate) as target:
        source.backup(target)
    monkeypatch.setattr(live.paper, "_connect", lambda: sqlite3.connect(alternate))
    with pytest.raises(ValueError, match="database connection differs"):
        horizon.register_protocol(live, policy)
    assert not live.ledger._read(horizon._EVENTS)


def test_simultaneous_calls_share_single_plan(configured):
    live, _, policy = configured
    barrier = Barrier(2)

    def attempt():
        barrier.wait(timeout=5)
        return horizon.register_protocol(live, policy)

    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(attempt), pool.submit(attempt)]
        results = [job.result(timeout=30) for job in jobs]
    assert any(row["status"] == "ready" for row in results)
    assert all(row["status"] in {"ready", "waiting"} for row in results)
    assert len(live.ledger._read(horizon._EVENTS)) == 1
