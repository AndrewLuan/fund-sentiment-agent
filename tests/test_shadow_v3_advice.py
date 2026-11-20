# 功能概述：使用临时模拟库验证 V3 影子来源的场景创建与恢复。
# 主要职责：覆盖买卖、主账户 blocked、重复调用、截止和提交中断。
# 代码库关系：复用真实 ShadowStore 与 PaperStore；V3 证明读取使用显式合成替身。
# 输入输出与副作用：仅访问 pytest 临时目录，无金融网络请求。

import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace

import pytest
from filelock import FileLock

from fund_research import shadow_v3_advice as origin
from fund_research.paper import AdviceIntent, FundRules, PaperStore


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    now = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]
    records = {}
    # 本测试显式隔离 V3 来源实现；源码原件由 writer identity 专项核验。
    monkeypatch.setattr(
        origin.writer_identity,
        "capture_writer",
        lambda session: {"captured_at": session.clock().isoformat(), "fixture": True},
    )
    monkeypatch.setattr(origin.writer_identity, "verify_writer", lambda *_, **__: None)
    session = SimpleNamespace(
        root=tmp_path,
        lock=FileLock(str(tmp_path / "cycle.lock")),
        ledger=SimpleNamespace(
            lock=FileLock(str(tmp_path / "ledger.lock")),
            records=lambda _: [],
            _read=lambda name: records.get(name, []),
            _append=lambda name, row: records.setdefault(name, []).append(row),
        ),
        clock=lambda: now[0],
        paper=PaperStore,
    )
    rules = FundRules.model_validate(
        {
            "calendar": "XSHG",
            "purchase_fee_rate": "0",
            "redemption_fee_bands": [{"fee_rate": "0"}],
            "confirmation_sessions": 1,
            "redemption_available_sessions": 1,
            "redemption_payment_sessions": 1,
        }
    )
    intent = {
        "request_id": "sentiment:001:2026-11-04",
        "fund_code": "001",
        "prediction_id": "prediction",
        "execution_date": "2026-11-04",
        "deadline": "2026-11-03T14:00:00Z",
        "probability": 0.7,
        "action": "buy",
    }
    advice = {"intent": intent, "status": "blocked", "result": {"status": "blocked"}}
    actual = {
        "receipt": {"action_id": "a" * 64, "intent": intent, "receipt_sha256": "d" * 64},
        "advice": advice,
    }
    prediction = SimpleNamespace(
        method_id="method",
        data_snapshot_sha256="b" * 64,
        evidence_ids=[],
        model_dump=lambda **kwargs: {"prediction_id": "prediction"},
    )
    config = {"version": "1", "buy_amounts": {"001": "100"}, "sell_assumptions": {}}
    cycle = {"registry": {"cycle_id": "cycle"}}
    action = {
        "event": {
            "record_id": "a" * 64,
            "event_id": "event",
            "event_sha256": "e" * 64,
            "identity": {
                "action": {
                    "prediction_id": intent["prediction_id"],
                    "fund_code": intent["fund_code"],
                    "action": intent["action"],
                    "deadline": intent["deadline"],
                }
            },
        }
    }
    monkeypatch.setattr(
        origin,
        "_source",
        lambda *_: (action, actual, prediction, cycle, tmp_path / "snapshot", rules, config),
    )
    monkeypatch.setattr(origin, "_horizon", lambda *_: {"event": {"record_id": "horizon"}})
    monkeypatch.setattr(
        origin.executor,
        "inspect_existing_execution",
        lambda *_, **__: {"status": "observed", **actual},
    )
    monkeypatch.setattr(
        origin.rolling,
        "_records",
        lambda *_: ({"event": action["event"]}, {"event": {}}, {"event": {}}),
    )
    return session, now, intent, config


def test_blocked_main_buy_creates_one_independent_shadow(prepared):
    session, _, _, _ = prepared
    first = origin.prepare_v3(session, action_id="a" * 64)
    second = origin.prepare_v3(session, action_id="a" * 64)
    assert first["status"] == second["status"] == "submitted"
    assert first["detail"] == second["detail"]
    assert first["created"] is True and second["created"] is False


def test_retry_recovers_order_after_interrupted_submission(prepared, monkeypatch):
    session, _, _, _ = prepared
    original = origin.ShadowStore.create_buy

    def interrupted(self, *args, **kwargs):
        original(self, *args, **kwargs)
        raise RuntimeError("synthetic interruption")

    monkeypatch.setattr(origin.ShadowStore, "create_buy", interrupted)
    with pytest.raises(RuntimeError, match="interruption"):
        origin.prepare_v3(session, action_id="a" * 64)
    monkeypatch.setattr(origin.ShadowStore, "create_buy", original)
    assert origin.prepare_v3(session, action_id="a" * 64)["created"] is False


@pytest.mark.parametrize("hours", [2, 3])
def test_unsubmitted_advice_at_or_after_cutoff_does_not_create_order(prepared, hours):
    session, now, _, _ = prepared
    now[0] += timedelta(hours=hours)
    result = origin.prepare_v3(session, action_id="a" * 64)
    assert result["status"] == "expired"
    assert result["reason"] == "deadline_passed"
    assert result["observation"]["observed_at"] == now[0].isoformat()
    assert len(session.ledger._read(origin._EXPIRED)) == 1
    assert origin.prepare_v3(session, action_id="a" * 64)["observation"] == result["observation"]
    assert not session.root.joinpath("shadow.sqlite3").exists()


def test_expired_hold_is_skipped_without_creating_order(prepared, monkeypatch):
    session, now, intent, _ = prepared
    intent["action"] = "hold"
    records = origin.rolling._records

    def hold_action(*args):
        events, observations, finals = records(*args)
        events["event"]["identity"]["action"]["action"] = "hold"
        return events, observations, finals

    monkeypatch.setattr(origin.rolling, "_records", hold_action)
    now[0] += timedelta(hours=3)
    assert origin.prepare_v3(session, action_id="a" * 64) == {
        "status": "skipped_hold",
        "reason": "no_trade_advice",
    }
    assert session.ledger._read(origin._EXPIRED) == []
    assert not session.root.joinpath("shadow.sqlite3").exists()


def test_missing_horizon_never_creates_shadow_store(prepared, monkeypatch):
    session, _, _, _ = prepared
    monkeypatch.setattr(origin, "_horizon", lambda *_: None)
    assert origin.prepare_v3(session, action_id="a" * 64) == {
        "status": "waiting",
        "reason": "matching_horizon_protocol_unavailable",
    }
    assert not session.root.joinpath("shadow.sqlite3").exists()


def test_horizon_requires_matching_frozen_budget_and_early_protocol(prepared, monkeypatch):
    session, now, raw_intent, config = prepared
    rules = FundRules.model_validate(
        {
            "calendar": "XSHG",
            "purchase_fee_rate": "0",
            "redemption_fee_bands": [{"fee_rate": "0"}],
            "confirmation_sessions": 1,
            "redemption_available_sessions": 1,
            "redemption_payment_sessions": 1,
        }
    )
    prediction = SimpleNamespace(information_cutoff=now[0] - timedelta(minutes=10))
    fund = SimpleNamespace(rules=rules, buy_amount=Decimal("100"))
    policy = SimpleNamespace(
        start_at=now[0] - timedelta(hours=1), end_date=now[0].date(), funds={"001": fund}
    )
    event = {
        "record_id": "horizon",
        "identity": {"policy": {}, "configuration": {"shadow_version": "1"}},
    }
    proof = {
        "status": "ready",
        "event": event,
        "final_sync_observation": {"observed_at": (now[0] - timedelta(minutes=20)).isoformat()},
    }
    monkeypatch.setattr(origin.horizons, "_records", lambda *_: ({"id": event}, {}, {}))
    monkeypatch.setattr(origin.horizons, "_policy", lambda *_: policy)
    monkeypatch.setattr(origin.horizons, "read_protocol", lambda *_: proof)
    intent = AdviceIntent.model_validate(raw_intent)
    monkeypatch.undo()
    monkeypatch.setattr(origin.horizons, "_records", lambda *_: ({"id": event}, {}, {}))
    monkeypatch.setattr(origin.horizons, "_policy", lambda *_: policy)
    monkeypatch.setattr(origin.horizons, "read_protocol", lambda *_: proof)
    assert origin._horizon(session, prediction, intent, rules, config) == proof
    config["buy_amounts"]["001"] = "101"
    assert origin._horizon(session, prediction, intent, rules, config) is None
    config["buy_amounts"]["001"] = "100"
    proof["final_sync_observation"]["observed_at"] = prediction.information_cutoff.isoformat()
    assert origin._horizon(session, prediction, intent, rules, config) is None
    proof["final_sync_observation"]["observed_at"] = (now[0] - timedelta(minutes=20)).isoformat()
    now[0] += timedelta(hours=2)
    assert origin._horizon(session, prediction, intent, rules, config) is None


def test_sell_scenario_uses_frozen_assumption(prepared):
    session, _, intent, config = prepared
    intent["action"] = "sell"
    config["sell_assumptions"]["001"] = {
        "units": "10",
        "cost": "10",
        "confirm_date": "2026-10-01",
        "available_date": "2026-10-01",
        "nav_source": "synthetic",
        "nav_observation": {
            "fund_code": "001",
            "nav_date": "2026-11-03",
            "nav": "1",
            "observed_at": "2026-11-03T11:00:00Z",
        },
    }
    first = origin.prepare_v3(session, action_id="a" * 64)
    assert first["status"] == "submitted"
    assert origin.prepare_v3(session, action_id="a" * 64)["detail"] == first["detail"]


def test_new_process_recovers_existing_order_after_deadline(prepared):
    session, _, intent, _ = prepared
    first = origin.prepare_v3(session, action_id="a" * 64)
    program = """
import json, sqlite3, sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from filelock import FileLock
from fund_research import shadow_v3_advice as module
from fund_research.paper import PaperStore
root = Path(sys.argv[1])
intent = json.loads(sys.argv[2])
session = SimpleNamespace(root=root, lock=FileLock(str(root / "cycle.lock")),
    ledger=SimpleNamespace(lock=FileLock(str(root / "ledger.lock"))),
    clock=lambda: datetime(2026, 11, 4, 12, tzinfo=timezone.utc), paper=PaperStore)
with sqlite3.connect(root / "shadow.sqlite3") as db:
    proof = json.loads(db.execute("SELECT proof FROM shadow_advice_verified").fetchone()[0])
actual = {"status": "observed", "receipt": proof["v3_receipt"], "advice": proof["original_advice"]}
module.executor.inspect_existing_execution = lambda *args, **kwargs: actual
module.rolling._records = lambda *args: ({"event": proof["v3_action_event"]}, {}, {})
result = module.prepare_v3(session, action_id="a" * 64)
print(json.dumps(result))
"""
    process = subprocess.run(
        [sys.executable, "-c", program, str(session.root), json.dumps(intent)],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    result = json.loads(process.stdout)
    assert result["detail"] == first["detail"]
    assert result["created"] is False
    assert result["historical_completion_authentication"] == "unknown"
