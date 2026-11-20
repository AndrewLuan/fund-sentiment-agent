"""完整 V3 计划与资格下的模拟买卖、到账和主账户胜率关联。"""

import json
from contextlib import closing
from datetime import datetime, time, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

from test_main_strategy_v3_synthetic_chain import (
    completed_run as completed_run,
)
from test_main_strategy_v3_synthetic_chain import (
    no_network as no_network,
)
from test_main_strategy_v3_synthetic_chain import (
    prepared as prepared,
)
from test_main_strategy_v3_synthetic_chain import (
    prepared_v3_qualified as prepared_v3_qualified,
)
from test_main_strategy_v3_synthetic_chain import synthetic_phase
from test_main_strategy_v3_synthetic_chain import (
    ticking_prepared as ticking_prepared,
)

from fund_research import main_strategy_auto_route as route
from fund_research import main_strategy_policy_v3 as plans
from fund_research import sentiment_forecast_intent as forecasts
from fund_research import sentiment_input_registry as inputs
from fund_research.models import EvidenceInput, Forecast, ForecastInput
from fund_research.paper import _offset
from fund_research.provisional_alert_outbox import record_live_observation
from fund_research.provisional_workflow_win_rate import decide_provisional_win_rate
from fund_research.workflow_proof_audit import audit_proven_workflow


def create_v3_prediction(live, clock, spec, fund, probability, *, existing_cycle=False):
    if not existing_cycle:
        live.cycle()
    cycle = json.loads((live.root / "cycle-latest.json").read_bytes())
    baseline = next(
        Forecast.model_validate(row)
        for row in live.ledger.records("predictions")
        if row["fund_code"] == fund and row["target_nav_date"] == cycle["target_nav_date"]
    )
    evidence = live.ledger.add_evidence(
        EvidenceInput(
            url=f"https://example.org/v3-paid-{cycle['target_nav_date']}",
            content="isolated synthetic evidence",
            query="fixture",
            observed_at=live.clock(),
            related_funds=[fund],
        )
    )
    cutoff = live.clock() + timedelta(seconds=10)
    request = baseline.model_dump(include=set(ForecastInput.model_fields))
    request.update(
        method_id=spec.candidate.nav_method_id,
        evidence_ids=[evidence.evidence_id],
        p_up=probability,
        information_cutoff=cutoff,
        rationale="isolated synthetic prediction",
        context_adjustment=None,
    )
    bundle = inputs.freeze_sentiment_inputs(
        live.ledger,
        live.paper,
        cycle_id=cycle["registry"]["cycle_id"],
        fund_code=fund,
        method_id=spec.candidate.nav_method_id,
        evidence_ids=[evidence.evidence_id],
        information_cutoff=cutoff,
    )
    intent = forecasts.freeze_forecast_intent(
        live.ledger, live.paper, bundle_id=bundle["event"]["bundle_id"], request=request
    )
    assert clock[0] < cutoff
    clock[0] = cutoff + timedelta(seconds=1)
    prediction = forecasts.add_sentiment_forecast(
        live.ledger, live.paper, intent_id=intent["event"]["intent_id"]
    )["prediction"]
    return cycle, prediction


def issue_v3(live, clock, spec, fund, probability, *, existing_cycle=False):
    cycle, prediction = create_v3_prediction(
        live, clock, spec, fund, probability, existing_cycle=existing_cycle
    )
    with live.lock:
        selected = route.select_route(
            live,
            target_date=cycle["target_nav_date"],
            fund_code=fund,
            sentiment_method_id=spec.candidate.nav_method_id,
        )
        assert selected["route"] == "future_strategy", selected
        result = route.apply_selected(live, selected)
    assert result["execution"]["status"] == "recorded", result
    receipt = result["execution"]["receipt"]
    assert receipt["intent"]["prediction_id"] == prediction.prediction_id
    return result, prediction


def test_qualified_v3_paid_trade_enters_win_rate_once(prepared_v3_qualified):
    """真实临时账本和资格；仅 fixture 中显式关闭尚未完成的 READY 门禁。"""
    live, clock, _, plan_id, _, _ = prepared_v3_qualified
    plan = plans.read_main_strategy_plan(live, plan_id)
    assert plan["status"] == "waiting", plan
    spec = plans._parse(plan["event"]["identity"]["plan"])
    fund = sorted(live.funds)[0]
    rules = live.funds[fund].rules
    clock[0] = spec.start_at.astimezone(ZoneInfo("Asia/Shanghai")) + timedelta(minutes=1)

    def ticking_clock():
        clock[0] += timedelta(microseconds=1)
        return clock[0]

    live.clock = ticking_clock
    live.paper.clock = ticking_clock

    with synthetic_phase("v3_main_buy"):
        buy, buy_prediction = issue_v3(live, clock, spec, fund, 0.8)
    assert buy["execution"]["receipt"]["intent"]["action"] == "buy"
    buy_target = buy_prediction.target_nav_date
    for offset in range(rules.redemption_available_sessions + 1):
        day = _offset(buy_target, offset, rules)
        clock[0] = datetime.combine(day, time(20, 31), ZoneInfo("Asia/Shanghai"))
        with synthetic_phase(f"v3_main_buy_refresh_{day}"):
            live.refresh()

    with synthetic_phase("v3_main_sell"):
        sell, sell_prediction = issue_v3(live, clock, spec, fund, 0.2)
    assert sell["execution"]["receipt"]["intent"]["action"] == "sell"
    for offset in range(rules.redemption_payment_sessions + 1):
        day = _offset(sell_prediction.target_nav_date, offset, rules)
        clock[0] = datetime.combine(day, time(20, 31), ZoneInfo("Asia/Shanghai"))
        with synthetic_phase(f"v3_main_sell_refresh_{day}"):
            live.refresh()

    with synthetic_phase("v3_main_proven_audit"):
        audit = audit_proven_workflow(live)
    assert audit["summary"]["associated_completed"] == 1, audit
    batch = next(item for item in audit["batches"] if item["workflow_status"] == "associated")
    assert batch["identity"]["buy"]["prediction_id"] == buy_prediction.prediction_id
    assert batch["identity"]["sales"][0]["prediction_id"] == sell_prediction.prediction_id
    assert batch["identity"]["buy"]["decision_source"] == "nav_baseline"
    assert batch["identity"]["sales"][0]["decision_source"] == "nav_baseline"
    with closing(live.paper._connect()) as db:
        state = live.paper._load(db, "sentiment")
    orders = {order["order_id"]: order for order in state["orders"]}
    buy_order = orders[buy["execution"]["receipt"]["outcome"]["order_id"]]
    sell_order = orders[sell["execution"]["receipt"]["outcome"]["order_id"]]
    assert buy_order["status"] == "confirmed" and sell_order["status"] == "paid"
    assert Decimal(buy_order["fee"]) >= 0 and Decimal(sell_order["fee"]) >= 0
    assert Decimal(batch["ledger_profit_exact"]) == Decimal(sell_order["proceeds"]) - Decimal(
        buy_order["amount"]
    )
    decision = decide_provisional_win_rate(audit)
    assert decision["sample"]["completed_associated"] == 1
    assert decision["provisional_alert_eligible"] is False
    with synthetic_phase("v3_main_outbox_first"):
        first = record_live_observation(live)
    with synthetic_phase("v3_main_outbox_repeat"):
        second = record_live_observation(live)
    assert first["decision"]["sample"]["completed_associated"] == 1
    assert second["decision"]["sample"]["completed_associated"] == 1
    assert first["events"] == second["events"] == []
