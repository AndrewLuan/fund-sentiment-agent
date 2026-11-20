# 功能概述：以真实期限绑定、影子订单和到账审计联测未来信号及配对评分。
# 代码库关系：复用 horizon sentiment 合成 fixture、真实 Forecast/证据/净值与本机账户；
# 已登记模型、模型资格及预测器使用显式替身，结果只证明模块间结构衔接。
# 输入输出与副作用：只写 pytest 临时目录，不访问网络或真实资金。

import json
import sqlite3
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from live_proof_fixtures import add_proven_forecast
from test_shadow_advice_horizon_protocol import configured as configured

from fund_research import paid_shadow_adoption_assessment as adoption_assessment
from fund_research import paid_shadow_adoption_policy as adoption_policy
from fund_research import paid_shadow_future as future
from fund_research import paid_shadow_future_evaluation as evaluation
from fund_research import shadow_advice_horizon_binding as bindings
from fund_research import shadow_advice_horizon_discovery as discovery
from fund_research import shadow_advice_horizon_protocol as horizons
from fund_research import shadow_advice_horizon_run as daily
from fund_research.context_adjustment import adjusted_probability, read_policy
from fund_research.models import EvidenceInput, Forecast, ForecastInput
from fund_research.paper import _offset


def test_actual_horizon_signal_paid_and_score_with_model_standin(configured, monkeypatch):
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
    horizon = horizons.register_protocol(live, policy)
    assert horizon["status"] == "ready", horizon
    model_id = "a" * 64
    model_time = clock[0] - timedelta(seconds=1)
    training_cutoff = clock[0] - timedelta(days=1)
    fake_model = {
        "status": "locally_recorded",
        "event": {
            "event_sha256": "synthetic-model",
            "identity": {
                "target": "paid_buy_net_profit",
                "fund_code": "buy",
                "candidate": "numeric_logistic",
                "target_date": training_cutoff.isoformat(),
                "selection_id": "synthetic-selection",
            },
        },
        "sync_observation": {"observed_at": model_time.isoformat()},
    }
    samples = [
        {
            "case_id": f"training-{index}",
            "target_nav_date": (training_cutoff - timedelta(days=index + 1)).date().isoformat(),
            "label_available_at": (training_cutoff - timedelta(hours=1)).isoformat(),
            "label": index,
            "source_urls": [],
        }
        for index in (0, 1)
    ]
    fake_evaluation = {"event": {"identity": {"evaluation": {"samples": samples}}}}

    class SyntheticModel:
        classes_ = np.array([0, 1])

        def predict_proba(self, features):
            assert list(features.columns) == ["p_up"]
            return np.array([[0.4, 0.6]])

    monkeypatch.setattr(future.models, "read_model", lambda *_: fake_model)
    monkeypatch.setattr(future.models, "_dependencies", lambda *_: (None, None, fake_evaluation))
    monkeypatch.setattr(
        future, "_load_verified_model", lambda *_: (fake_model, SyntheticModel(), samples, None)
    )
    start = horizons._instant(policy["start_at"])
    request = {
        "model_id": model_id,
        "horizon_protocol_id": horizon["protocol_id"],
        "action": "buy",
        "target": "paid_buy_net_profit",
        "fund_codes": ["000001"],
        "forecast_start_time": "20:30",
        "start_at": start.isoformat(),
        "end_at": (start + timedelta(days=1)).isoformat(),
    }
    plan = future.register_plan(live, request)
    assert plan["status"] == "locally_recorded", plan
    clock[0] += timedelta(seconds=1)
    adoption = adoption_policy.register_policy(
        live,
        plan["plan_id"],
        {"threshold": 0.7, "min_cases": 1, "min_dates": 1, "min_net_improvement": 0},
    )
    assert adoption["status"] == "locally_recorded", adoption
    clock[0] = start + timedelta(minutes=1)
    live._synthetic_fetch_state["last"] = clock[0].astimezone(horizons._ZONE).date()
    live.cycle()
    cycle = json.loads((live.root / "cycle-latest.json").read_text())
    baseline = Forecast.model_validate(live.ledger.records("predictions")[0])
    evidence = live.ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/future-synthetic",
            content="offline sentiment",
            observed_at=clock[0],
            query="synthetic",
            related_funds=[baseline.fund_code],
        )
    )
    method = live.ledger.add_method(
        name="synthetic paid future sentiment",
        hypothesis="offline",
        files={
            "config/context-adjustment-policy.json": Path(
                "config/context-adjustment-policy.json"
            ).read_text()
        },
    )
    payload = baseline.model_dump(include=set(ForecastInput.model_fields))
    payload.update(
        method_id=method.method_id,
        evidence_ids=[evidence.evidence_id],
        p_up=adjusted_probability(baseline.p_up, 0.1, read_policy(method)),
        information_cutoff=clock[0],
        rationale="synthetic",
        context_adjustment={
            "baseline_prediction_id": baseline.prediction_id,
            "delta": 0.1,
            "support": "directional",
        },
    )
    prediction = add_proven_forecast(live, clock, cycle, ForecastInput.model_validate(payload))

    def tick():
        value = clock[0]
        clock[0] += timedelta(microseconds=1)
        return value

    live.clock = live.ledger.clock = live.paper.clock = tick
    live.apply_sentiment(method.method_id, baseline.fund_code)
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        rows = db.execute("SELECT id,payload FROM shadow_advice").fetchall()
    scenario = next(
        identity
        for identity, raw in rows
        if json.loads(raw)["strategy_account"] == "sentiment"
        and json.loads(raw)["intent"]["action"] == "buy"
        and json.loads(raw)["intent"]["fund_code"] == baseline.fund_code
    )
    urgent = discovery.discover_registered_advice(live, timely_only=True)
    discovered = next(item for item in urgent["items"] if item["scenario_id"] == scenario)
    assert discovered["status"] == "ready", discovered
    bound = bindings.read_binding(live, discovered["binding_id"])
    assert bound["status"] == "ready", bound
    repeated = discovery.discover_registered_advice(live, timely_only=True)
    assert (
        next(item for item in repeated["items"] if item["scenario_id"] == scenario)["binding_id"]
        == bound["binding_id"]
    )
    item = bound["event"]["identity"]["binding"]
    assert item["prediction_id"] == prediction.prediction_id
    signal = future.record_signal(live, plan_id=plan["plan_id"], binding_id=bound["binding_id"])
    assert signal["status"] == "locally_recorded", signal
    baseline_scenario = next(
        identity
        for identity, raw in rows
        if json.loads(raw)["strategy_account"] == "frequency"
        and json.loads(raw)["intent"]["action"] == "buy"
        and json.loads(raw)["intent"]["fund_code"] == baseline.fund_code
    )
    baseline_binding = bindings.register_binding(
        live, protocol_id=horizon["protocol_id"], scenario_id=baseline_scenario
    )
    assert baseline_binding["status"] == "ready", baseline_binding
    baseline_signal = future.record_signal(
        live, plan_id=plan["plan_id"], binding_id=baseline_binding["binding_id"]
    )
    assert baseline_signal["status"] == "locally_recorded", baseline_signal
    initial = daily.advance_registered_advice(live)
    row = next(
        value for value in initial["items"] if value.get("binding_id") == bound["binding_id"]
    )
    assert row["status"] == "waiting", row
    rules = horizons._policy(horizon["event"]["identity"]["policy"]).funds[item["fund_code"]].rules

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

    entry = datetime.fromisoformat(item["target_date"]).date()
    refresh(entry)
    refresh(_offset(entry, rules.redemption_payment_sessions, rules))
    refresh(datetime.fromisoformat(row["schedule"]["first_submission_date"]).date())
    submitted = daily.advance_registered_advice(live)
    row = next(
        value for value in submitted["items"] if value.get("binding_id") == bound["binding_id"]
    )
    assert row["status"] == "submitted", row
    exit_date = datetime.fromisoformat(
        row["exit"]["completion_event"]["identity"]["target_date"]
    ).date()
    refresh(exit_date)
    refresh(_offset(exit_date, rules.redemption_payment_sessions, rules))
    completed = daily.advance_registered_advice(live)
    final = next(
        value for value in completed["items"] if value.get("binding_id") == bound["binding_id"]
    )
    assert final["status"] == "observed", final
    baseline_final = next(
        value
        for value in completed["items"]
        if value.get("binding_id") == baseline_binding["binding_id"]
    )
    assert baseline_final["status"] == "observed", baseline_final
    score = evaluation.evaluate(live, plan["plan_id"])
    assert score["status"] == "observed", score
    paired = next(
        value for value in score["paired_cases"] if value["binding_id"] == bound["binding_id"]
    )
    assert paired["target"] == "paid_buy_net_profit"
    assert paired["model_probability"] == 0.6
    assert score["main_strategy_promotion"] == "not_established"
    assessed = adoption_assessment.assess_policy(live, adoption["policy_id"])
    assert assessed["status"] == "observed", assessed
    assert assessed["comparison"]["case_count"] >= 1
    assert assessed["main_strategy_authorized"] is False
