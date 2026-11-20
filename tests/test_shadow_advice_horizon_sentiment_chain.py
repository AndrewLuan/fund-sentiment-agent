# 功能概述：用真实舆情预测冻结和本机账本验证逐建议影子监督。
# 代码库关系：复用现有合成数据、预测证明、基金日历与每日编排入口。
# 输入输出与副作用：只写 pytest 临时目录，覆盖买入和假设持仓卖出。

import json
import sqlite3
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from live_proof_fixtures import add_proven_forecast
from test_shadow_advice_horizon_protocol import configured as configured

from fund_research import shadow_advice_horizon_binding as bindings
from fund_research import shadow_advice_horizon_protocol as protocols
from fund_research import shadow_advice_horizon_research as research
from fund_research import shadow_advice_horizon_run as daily
from fund_research.context_adjustment import adjusted_probability, read_policy
from fund_research.models import EvidenceInput, Forecast, ForecastInput
from fund_research.paper import _offset


@pytest.mark.parametrize("action", ["buy", "sell"])
def test_sentiment_forecast_advances_to_paid_shadow_case(configured, action):
    live, clock, policy = configured
    for code in live.funds:
        policy["funds"][code]["sell_holding"]["nav_source"] = "fixture"
    live.settings = live.settings.model_copy(
        update={
            "shadow_sell_policies": {
                code: policy["funds"][code]["sell_holding"] for code in live.funds
            }
        }
    )
    plan = protocols.register_protocol(live, policy)
    assert plan["status"] == "ready"
    clock[0] = protocols._instant(policy["start_at"]) + timedelta(minutes=1)
    live._synthetic_fetch_state["last"] = clock[0].astimezone(protocols._ZONE).date()

    def tick():
        now = clock[0]
        clock[0] += timedelta(microseconds=1)
        return now

    fetch = live.fetcher
    if action == "sell":

        def falling(code):
            frame = fetch(code)
            frame["unit_nav"] = list(reversed(frame["unit_nav"].tolist()))
            return frame

        live.fetcher = falling
    live.cycle()
    cycle = json.loads((live.root / "cycle-latest.json").read_text())
    baseline = Forecast.model_validate(live.ledger.records("predictions")[0])
    evidence = live.ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/synthetic-sentiment",
            content="synthetic sentiment for an offline test",
            observed_at=clock[0],
            query="synthetic",
            related_funds=[baseline.fund_code],
        )
    )
    method = live.ledger.add_method(
        name="synthetic bounded sentiment",
        hypothesis="synthetic",
        files={
            "config/context-adjustment-policy.json": Path(
                "config/context-adjustment-policy.json"
            ).read_text()
        },
    )
    delta = 0.1 if action == "buy" else -0.1
    probability = adjusted_probability(baseline.p_up, delta, read_policy(method))
    request = baseline.model_dump(include=set(ForecastInput.model_fields))
    request.update(
        method_id=method.method_id,
        evidence_ids=[evidence.evidence_id],
        p_up=probability,
        information_cutoff=clock[0],
        rationale="synthetic",
        context_adjustment={
            "baseline_prediction_id": baseline.prediction_id,
            "delta": delta,
            "support": "directional",
        },
    )
    prediction = add_proven_forecast(live, clock, cycle, ForecastInput.model_validate(request))
    live.clock = live.ledger.clock = live.paper.clock = tick
    live.apply_sentiment(method.method_id, baseline.fund_code)
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        rows = db.execute("SELECT id,payload FROM shadow_advice").fetchall()
    scenario = next(
        identity
        for identity, raw in rows
        if json.loads(raw)["strategy_account"] == "sentiment"
        and json.loads(raw)["intent"]["action"] == action
        and json.loads(raw)["intent"]["fund_code"] == baseline.fund_code
    )
    bound = bindings.register_binding(live, protocol_id=plan["protocol_id"], scenario_id=scenario)
    assert bound["status"] == "ready", bound
    item = bound["event"]["identity"]["binding"]
    assert item["origin"] == "sentiment"
    assert item["probability"] == probability
    assert item["prediction_id"] == prediction.prediction_id
    initial = daily.advance_registered_advice(live)
    row = next(
        value for value in initial["items"] if value.get("binding_id") == bound["binding_id"]
    )
    assert row["status"] == "waiting", row
    rules = protocols._policy(plan["event"]["identity"]["policy"]).funds[item["fund_code"]].rules

    def refresh(day):
        clock[0] = datetime.combine(day, time(20, 30), ZoneInfo("Asia/Shanghai"))

        def prices(code):
            dates = pd.bdate_range(end=clock[0].date(), periods=25)
            return pd.DataFrame(
                {
                    "fund_code": code,
                    "nav_date": dates,
                    "unit_nav": [1 + (day.toordinal() % 1000) / 1000 for day in dates],
                    "observed_at": clock[0].isoformat(),
                    "source": "fixture",
                }
            )

        live.fetcher = prices
        live.refresh()

    entry_date = datetime.fromisoformat(item["target_date"]).date()
    refresh(entry_date)
    refresh(_offset(entry_date, rules.redemption_payment_sessions, rules))
    refresh(datetime.fromisoformat(row["schedule"]["first_submission_date"]).date())
    submitted = daily.advance_registered_advice(live)
    exit_row = next(
        value for value in submitted["items"] if value.get("binding_id") == bound["binding_id"]
    )
    assert exit_row["status"] == "submitted", exit_row
    exit_date = datetime.fromisoformat(
        exit_row["exit"]["completion_event"]["identity"]["target_date"]
    ).date()
    refresh(exit_date)
    refresh(_offset(exit_date, rules.redemption_payment_sessions, rules))
    finished = daily.advance_registered_advice(live)
    result = next(
        value for value in finished["items"] if value.get("binding_id") == bound["binding_id"]
    )
    assert result["status"] == "observed", result
    case = result["archive"]["event"]["identity"]["case"]["content"]["result"]
    if action == "buy":
        assert case["label"]["net_profit_exact"] is not None
    else:
        assert case["comparison"]["sell_minus_hold_exact"] is not None
    assert result["archive"]["included_in_main_account_win_rate"] is False
    projected = research.collect_research_cases(
        live, [bound["binding_id"]], training_cutoff=clock[0] + timedelta(hours=1)
    )
    assert projected["status"] == "observed", projected
    case = projected["cases"][0]
    assert case["status"] == "observed", case
    assert case["case"]["prediction_id"] == prediction.prediction_id
    assert case["case"]["origin"] == "sentiment"
    assert case["case"]["local_research_eligible"] is True
    assert case["case"]["main_account_win_rate"] == "excluded"
