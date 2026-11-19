"""离线验证策略意图、订单关联、受阻原因与中断恢复。

复用 test_live 的合成账户和时钟；测试全部在临时目录，不读取真实净值、调用网络或交易。
提交后记录结果前注入失败，验证幂等请求恢复和整轮意图完整；不以睡眠或重复运行代替断言。
"""

import json
from datetime import date, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from test_live import rig as rig

import fund_research.live as live_module


def test_cycle_records_each_intent_and_idempotent_outcome(rig):
    live, _, _ = rig
    report = live.cycle()
    account = next(item for item in report["accounts"] if item["account_id"] == "frequency")
    assert len(account["advices"]) == 2
    assert all(item["intent"]["action"] == "buy" for item in account["advices"])
    assert all(item["status"] == "submitted" for item in account["advices"])
    assert {item["result"]["order_id"] for item in account["advices"]} == {
        item["order_id"] for item in account["orders"]
    }
    before = account["advices"]
    again = live.cycle()
    after = next(item for item in again["accounts"] if item["account_id"] == "frequency")
    assert after["advices"] == before and len(after["orders"]) == 2


def test_order_saved_before_result_is_reconciled_on_retry(rig, monkeypatch):
    live, _, _ = rig
    original = live.paper.resolve_advice
    failure = [True]

    def interrupt(*args, **kwargs):
        if kwargs["status"] == "submitted" and failure[0]:
            failure[0] = False
            raise RuntimeError("injected after order commit")
        return original(*args, **kwargs)

    monkeypatch.setattr(live.paper, "resolve_advice", interrupt)
    with pytest.raises(RuntimeError, match="after order commit"):
        live.cycle()
    before = live.paper.report("frequency", [])
    assert len(before["orders"]) == 1
    assert len(before["advices"]) == 2
    assert all(item["status"] == "pending" for item in before["advices"])
    monkeypatch.setattr(live.paper, "resolve_advice", original)
    result = live.cycle()
    account = next(item for item in result["accounts"] if item["account_id"] == "frequency")
    assert len(account["orders"]) == 2
    assert len(account["advices"]) == 2
    assert all(item["status"] == "submitted" for item in account["advices"])
    assert {item["result"]["order_id"] for item in account["advices"]} == {
        item["order_id"] for item in account["orders"]
    }


def test_refresh_after_deadline_recovers_existing_and_expires_unsubmitted(rig, monkeypatch):
    live, clock, _ = rig
    original = live.paper.resolve_advice

    def interrupt(*args, **kwargs):
        if kwargs["status"] == "submitted":
            raise RuntimeError("after order commit")
        return original(*args, **kwargs)

    monkeypatch.setattr(live.paper, "resolve_advice", interrupt)
    with pytest.raises(RuntimeError, match="after order commit"):
        live.cycle()
    monkeypatch.setattr(live.paper, "resolve_advice", original)
    clock[0] = clock[0].replace(hour=20, minute=46)
    result = live.refresh()
    account = next(item for item in result["accounts"] if item["account_id"] == "frequency")
    assert len(account["orders"]) == 1
    assert sorted(row["status"] for row in account["advices"]) == ["blocked", "submitted"]
    blocked = next(row for row in account["advices"] if row["status"] == "blocked")
    assert blocked["result"]["reason"] == "deadline_expired"
    before = account["advices"]
    again = live.refresh()
    account = next(item for item in again["accounts"] if item["account_id"] == "frequency")
    assert account["advices"] == before and len(account["orders"]) == 1


def test_local_recovery_precedes_failed_nav_fetch(rig, monkeypatch):
    live, clock, state = rig
    original = live.paper.resolve_advice

    def interrupt(*args, **kwargs):
        if kwargs["status"] == "submitted":
            raise RuntimeError("after order commit")
        return original(*args, **kwargs)

    monkeypatch.setattr(live.paper, "resolve_advice", interrupt)
    with pytest.raises(RuntimeError, match="after order commit"):
        live.cycle()
    monkeypatch.setattr(live.paper, "resolve_advice", original)
    clock[0] = clock[0].replace(hour=20, minute=46)
    state["fail"] = True
    with pytest.raises(ValueError, match="fetch"):
        live.refresh()
    report = json.loads((live.root / "report.json").read_text())
    account = next(item for item in report["accounts"] if item["account_id"] == "frequency")
    assert report["status"] == "data_error"
    assert sorted(row["status"] for row in account["advices"]) == ["blocked", "submitted"]
    assert len(account["orders"]) == 1


def test_existing_order_reconciles_even_if_preparing_snapshot_is_corrupt(rig, monkeypatch):
    live, clock, _ = rig

    def interrupt(*args, **kwargs):
        raise RuntimeError("after order commit")

    monkeypatch.setattr(live.paper, "resolve_advice", interrupt)
    with pytest.raises(RuntimeError, match="after order commit"):
        live.cycle()
    cycle = json.loads((live.root / "cycle-latest.json").read_text())
    snapshot = Path(cycle["snapshot"])
    snapshot.write_bytes(snapshot.read_bytes() + b"corrupt")
    clock[0] = clock[0].replace(hour=20, minute=46)
    report = live.refresh()
    assert report["status"] == "data_error"
    assert "准备周期登记未知" in report["error"]
    account = live.paper.report("frequency", [])
    assert sorted(item["status"] for item in account["advices"]) == ["blocked", "submitted"]
    assert len(account["orders"]) == 1


def test_blocked_advice_and_order_are_mutually_exclusive(rig):
    live, clock, _ = rig
    live.initialize()
    req = "sentiment:000001:2025-03-04"
    payload = {
        "request_id": req,
        "fund_code": "000001",
        "prediction_id": "prediction",
        "execution_date": "2025-03-04",
        "deadline": (clock[0] + timedelta(minutes=5)).isoformat(),
        "probability": 0.8,
        "action": "buy",
    }
    live.paper.record_advice_batch("sentiment", [payload])
    live.paper.resolve_advice("sentiment", req, status="blocked", reason="insufficient_cash")
    with pytest.raises(ValueError, match="resolved advice"):
        live.paper.submit_order(
            "sentiment",
            req,
            "000001",
            "buy",
            "2025-03-04",
            live.funds["000001"].rules,
            amount="100",
            prediction_id="prediction",
        )
    assert not live.paper.report("sentiment", [])["orders"]

    req2 = "sentiment:000002:2025-03-04"
    payload.update(request_id=req2, fund_code="000002", prediction_id="prediction-2")
    live.paper.record_advice_batch("sentiment", [payload])
    order = live.paper.submit_order(
        "sentiment",
        req2,
        "000002",
        "buy",
        "2025-03-04",
        live.funds["000002"].rules,
        amount="100",
        prediction_id="prediction-2",
    )
    with pytest.raises(ValueError, match="has an order"):
        live.paper.resolve_advice("sentiment", req2, status="blocked", reason="pending_order")
    result = live.paper.resolve_advice(
        "sentiment", req2, status="submitted", reason="order_submitted", order_id=order["order_id"]
    )
    assert result["status"] == "submitted"


def test_existing_legacy_order_is_linked_even_after_deadline(rig):
    live, clock, _ = rig
    live.initialize()
    req = "sentiment:000001:2025-03-04"
    deadline = clock[0] + timedelta(minutes=5)
    order = live.paper.submit_order(
        "sentiment",
        req,
        "000001",
        "buy",
        "2025-03-04",
        live.funds["000001"].rules,
        amount="100",
        prediction_id="p",
    )
    clock[0] = deadline + timedelta(seconds=1)
    result = live.paper.record_advice_batch(
        "sentiment",
        [
            {
                "request_id": req,
                "fund_code": "000001",
                "prediction_id": "p",
                "execution_date": "2025-03-04",
                "deadline": deadline.isoformat(),
                "probability": 0.8,
                "action": "buy",
            }
        ],
    )[req]
    assert result["status"] == "submitted" and result["result"]["order_id"] == order["order_id"]


def test_closed_fund_records_reason_and_other_fund_proceeds(rig):
    live, clock, _ = rig
    first = live.funds["000001"]
    live.funds["000001"] = first.model_copy(
        update={"rules": first.rules.model_copy(update={"subscription_allowed": False})}
    )
    live.initialize()
    history = pd.concat([live.fetcher(code) for code in live.funds], ignore_index=True)
    predictions = [
        SimpleNamespace(fund_code=code, p_up=0.8, prediction_id=f"p-{code}") for code in live.funds
    ]
    live._orders(
        "sentiment", predictions, history, date(2025, 3, 4), clock[0] + timedelta(minutes=5)
    )
    account = live.paper.report("sentiment", [])
    decisions = {row["intent"]["fund_code"]: row for row in account["advices"]}
    assert decisions["000001"]["status"] == "blocked"
    assert decisions["000001"]["result"]["reason"] == "transaction_closed"
    assert decisions["000002"]["status"] == "submitted"
    assert [o["fund_code"] for o in account["orders"]] == ["000002"]


@pytest.mark.parametrize("during", ["record", "submit"])
def test_deadline_is_rechecked_after_database_lock(rig, monkeypatch, during):
    live, clock, _ = rig
    live.initialize()
    deadline = clock[0] + timedelta(minutes=5)
    req = "sentiment:000001:2025-03-04"
    intent = {
        "request_id": req,
        "fund_code": "000001",
        "prediction_id": "p",
        "execution_date": "2025-03-04",
        "deadline": deadline.isoformat(),
        "probability": 0.8,
        "action": "buy",
    }
    if during == "submit":
        live.paper.record_advice_batch("sentiment", [intent])
    original_connect = live.paper._connect

    class LockClock:
        def __init__(self):
            self.connection = original_connect()

        def execute(self, sql, *args):
            result = self.connection.execute(sql, *args)
            if sql == "BEGIN IMMEDIATE":
                clock[0] = deadline + timedelta(seconds=1)
            return result

        def __getattr__(self, name):
            return getattr(self.connection, name)

    monkeypatch.setattr(live.paper, "_connect", LockClock)
    if during == "record":
        item = live.paper.record_advice_batch("sentiment", [intent])[req]
        assert item["status"] == "blocked" and item["result"]["reason"] == "deadline_expired"
        assert item["recorded_at"] == clock[0].astimezone(timezone.utc).isoformat()
    else:
        with pytest.raises(ValueError, match="deadline has passed"):
            live.paper.submit_order(
                "sentiment",
                req,
                "000001",
                "buy",
                "2025-03-04",
                live.funds["000001"].rules,
                amount="100",
                prediction_id="p",
            )
    monkeypatch.setattr(live.paper, "_connect", original_connect)
    assert not live.paper.report("sentiment", [])["orders"]


@pytest.mark.parametrize("failure_point", ["after_all_predictions", "during_partial_predictions"])
def test_saved_predictions_become_expired_advice_when_deadline_passes(
    rig, monkeypatch, failure_point
):
    live, clock, _ = rig
    if failure_point == "after_all_predictions":
        original = live_module.issue_frequency

        def cross_deadline(*args, **kwargs):
            result = original(*args, **kwargs)
            clock[0] = clock[0].replace(hour=20, minute=46)
            return result

        monkeypatch.setattr(live_module, "issue_frequency", cross_deadline)
        expected = 2
    else:
        original = live.ledger.add_forecast
        calls = [0]

        def cross_deadline(*args, **kwargs):
            calls[0] += 1
            if calls[0] == 2:
                clock[0] = clock[0].replace(hour=20, minute=46)
            return original(*args, **kwargs)

        monkeypatch.setattr(live.ledger, "add_forecast", cross_deadline)
        expected = 1
    with pytest.raises(ValueError, match="超过"):
        live.cycle()
    assert len(live.ledger.records("predictions")) == expected
    account = live.paper.report("frequency", [])
    assert len(account["advices"]) == expected
    assert all(
        a["status"] == "blocked" and a["result"]["reason"] == "deadline_expired"
        for a in account["advices"]
    )
    assert not account["orders"]


@pytest.mark.parametrize("failure_point", ["partial", "all"])
def test_hard_interruption_restores_saved_predictions_without_fetch(
    rig, monkeypatch, failure_point
):
    live, clock, state = rig
    if failure_point == "partial":
        original = live.ledger.add_forecast
        count = [0]

        def kill(*args, **kwargs):
            count[0] += 1
            if count[0] == 2:
                raise SystemExit("hard interruption")
            return original(*args, **kwargs)

        monkeypatch.setattr(live.ledger, "add_forecast", kill)
        expected = 1
    else:
        original = live._record_strategy_intents
        monkeypatch.setattr(
            live,
            "_record_strategy_intents",
            lambda *a, **k: (_ for _ in ()).throw(SystemExit("hard interruption")),
        )
        expected = 2
    with pytest.raises(SystemExit, match="hard interruption"):
        live.cycle()
    assert len(live.ledger.records("predictions")) == expected
    assert not live.paper.report("frequency", [])["advices"]
    if failure_point == "partial":
        monkeypatch.setattr(live.ledger, "add_forecast", original)
    else:
        monkeypatch.setattr(live, "_record_strategy_intents", original)
    clock[0] = clock[0].replace(hour=20, minute=46)
    state["fail"] = True
    with pytest.raises(ValueError, match="fetch"):
        live.refresh()
    account = live.paper.report("frequency", [])
    assert len(account["advices"]) == expected
    assert all(
        a["status"] == "blocked" and a["result"]["reason"] == "deadline_expired"
        for a in account["advices"]
    )
    assert not account["orders"]


def test_recovery_rejects_changed_forecast_method(rig, monkeypatch):
    live, clock, _ = rig
    monkeypatch.setattr(
        live,
        "_record_strategy_intents",
        lambda *a, **k: (_ for _ in ()).throw(SystemExit("hard interruption")),
    )
    with pytest.raises(SystemExit):
        live.cycle()
    path = live.ledger.root / "methods.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[0]["files"]["tampered"] = "changed"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records))
    clock[0] = clock[0].replace(hour=20, minute=46)
    report = live.refresh()
    assert report["status"] == "data_error"
    assert "准备周期登记未知" in report["error"]
    assert not live.paper.report("frequency", [])["advices"]


def test_hold_and_sell_without_units_are_distinct(rig):
    live, clock, _ = rig
    live.initialize()
    history = pd.concat([live.fetcher(code) for code in live.funds], ignore_index=True)
    predictions = [
        SimpleNamespace(fund_code="000001", p_up=0.5, prediction_id="hold-id"),
        SimpleNamespace(fund_code="000002", p_up=0.1, prediction_id="sell-id"),
    ]
    live._orders(
        "sentiment", predictions, history, date(2025, 3, 4), clock[0] + timedelta(minutes=5)
    )
    account = live.paper.report("sentiment", [])
    decisions = {row["intent"]["fund_code"]: row for row in account["advices"]}
    assert decisions["000001"]["status"] == "hold"
    assert decisions["000002"]["intent"]["action"] == "sell"
    assert decisions["000002"]["status"] == "blocked"
    assert decisions["000002"]["result"]["reason"] == "no_available_units"
    assert not account["orders"]
    changed = [
        predictions[0],
        SimpleNamespace(fund_code="000002", p_up=0.2, prediction_id="sell-id"),
    ]
    with pytest.raises(ValueError, match="different intent"):
        live._orders(
            "sentiment", changed, history, date(2025, 3, 4), clock[0] + timedelta(minutes=5)
        )
    assert live.paper.report("sentiment", [])["advices"] == account["advices"]
