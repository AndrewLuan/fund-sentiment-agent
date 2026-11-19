"""验证 v2 采集证据到模拟买卖、到账及暂定反馈的全离线闭环。

使用 test_collection_input_audit 的临时基金、周期、原件和两条重复表达；净值由
test_live 的合成 fetcher 提供。锁、快照、预测意图、订单和评分均走实际项目入口。
测试禁用 socket 连接，严格推进合成时钟，全部持久化仅写入 pytest 临时目录。
"""

import json
import socket
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from test_collection_input_audit import report, rig

from fund_research import sentiment_forecast_intent as forecasts
from fund_research import sentiment_input_registry as inputs
from fund_research.collection_input_audit import audit_collection_input
from fund_research.collection_input_preflight import preflight_collection_input
from fund_research.models import EvidenceInput, ForecastInput
from fund_research.provisional_workflow_win_rate import decide_provisional_win_rate
from fund_research.workflow_proof_audit import audit_proven_workflow


def _intent(live, cycle, method, evidence_ids, cutoff, probability):
    bundle = inputs.freeze_sentiment_inputs(
        live.ledger,
        live.paper,
        cycle_id=cycle["registry"]["cycle_id"],
        fund_code="000001",
        method_id=method.method_id,
        evidence_ids=evidence_ids,
        information_cutoff=cutoff,
    )
    request = ForecastInput(
        fund_code="000001",
        base_nav_date=cycle["base_nav_date"],
        target_nav_date=cycle["target_nav_date"],
        information_cutoff=cutoff,
        deadline=cycle["deadline"],
        p_up=probability,
        method_id=method.method_id,
        evidence_ids=evidence_ids,
        data_snapshot_sha256=cycle["snapshot_sha256"],
        rationale="synthetic end-to-end test",
    )
    intent = forecasts.freeze_forecast_intent(
        live.ledger, live.paper, bundle_id=bundle["event"]["bundle_id"], request=request
    )
    return bundle["event"]["bundle_id"], intent["event"]["intent_id"]


def _instant(day):
    return datetime.combine(day, datetime.min.time(), tzinfo=ZoneInfo("Asia/Shanghai")).replace(
        hour=20, minute=31
    )


def test_v2_collection_prediction_and_settled_simulated_trade(tmp_path, monkeypatch):
    def blocked_network(*_args, **_kwargs):
        raise AssertionError("the synthetic chain must not use network")

    monkeypatch.setattr(socket.socket, "connect", blocked_network)
    live, now, cycle, method, plan, rows = rig.__wrapped__(tmp_path.resolve())
    market = live._fixture_market_state

    def tick():
        now[0] += timedelta(microseconds=1)
        return now[0]

    live.clock = live.ledger.clock = live.paper.clock = tick
    for row in rows:
        report(live, now, plan, row)
    evidence_ids = [row["evidence"].evidence_id for row in rows]
    preflight = preflight_collection_input(
        live,
        dispatch_id=plan["dispatch_id"],
        cycle_id=cycle["registry"]["cycle_id"],
        fund_code="000001",
        method_id=method.method_id,
        evidence_ids=evidence_ids,
        information_cutoff=plan["information_cutoff"],
    )
    assert preflight["status"] == "ready"
    assert [entry["status"] for entry in preflight["evidence"]] == ["on_time", "on_time"]
    assert rows[0]["run"].search_run_id != rows[1]["run"].search_run_id

    bundle_id, intent_id = _intent(
        live, cycle, method, evidence_ids, plan["information_cutoff"], 0.8
    )
    assert preflight["proposed_bundle_id"] == bundle_id
    linked = audit_collection_input(live, plan["dispatch_id"], bundle_id)
    assert [entry["status"] for entry in linked["evidence"]] == ["on_time", "on_time"]

    now[0] = datetime.fromisoformat(plan["information_cutoff"])
    buy_prediction = forecasts.add_sentiment_forecast(live.ledger, live.paper, intent_id=intent_id)[
        "prediction"
    ]
    application = live.apply_sentiment(method.method_id, "000001")
    assert application["cycle_status"]["application"]["funds"]["000001"]["status"] == "applied"
    orders = live.paper.report("sentiment", [])["orders"]
    assert len(orders) == 1
    assert orders[0]["side"] == "buy"
    assert orders[0]["prediction_id"] == buy_prediction.prediction_id
    buy_order_id = orders[0]["order_id"]

    now[0] = _instant(date(2025, 3, 4))
    market["last"] = date(2025, 3, 4)
    scored = live.refresh()
    assert (
        next(
            item
            for item in scored["forecasts"]
            if item["fund_code"] == "000001" and item["method"] == method.name
        )["raw_status"]
        == "settled"
    )
    now[0] = _instant(date(2025, 3, 5))
    market["last"] = date(2025, 3, 5)
    live.refresh()
    account = live.paper.report("sentiment", [])
    assert (
        next(item for item in account["orders"] if item["order_id"] == buy_order_id)["status"]
        == "confirmed"
    )
    assert any(item["fund_code"] == "000001" for item in account["positions"])

    live.cycle()
    sell_cycle = json.loads((live.root / "cycle-latest.json").read_bytes())
    evidence = live.ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/synthetic-sell",
            content="synthetic sell decision",
            query="synthetic",
            observed_at=tick(),
            related_funds=["000001"],
        )
    )
    sell_cutoff = tick() + timedelta(seconds=2)
    _, sell_intent_id = _intent(live, sell_cycle, method, [evidence.evidence_id], sell_cutoff, 0.2)
    now[0] = sell_cutoff
    sell_prediction = forecasts.add_sentiment_forecast(
        live.ledger, live.paper, intent_id=sell_intent_id
    )["prediction"]
    live.apply_sentiment(method.method_id, "000001")
    orders = live.paper.report("sentiment", [])["orders"]
    sell_order = next(item for item in orders if item["side"] == "sell")
    assert sell_order["prediction_id"] == sell_prediction.prediction_id

    for day in (date(2025, 3, 6), date(2025, 3, 7), date(2025, 3, 10)):
        now[0] = _instant(day)
        market["last"] = day
        live.refresh()
    orders = live.paper.report("sentiment", [])["orders"]
    assert (
        next(item for item in orders if item["order_id"] == sell_order["order_id"])["status"]
        == "paid"
    )
    audit = audit_proven_workflow(live, "sentiment")
    decision = decide_provisional_win_rate(audit)
    assert decision["sample"]["completed_associated"] == 1
    assert decision["provisional_alert_eligible"] is False
    assert (
        decision["sample"]["profitable"]
        + decision["sample"]["zero_profit"]
        + decision["sample"]["negative_profit"]
        == 1
    )
