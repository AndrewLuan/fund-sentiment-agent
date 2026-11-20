# 功能概述：验证真实 V3 计划事件与期限影子监督的离线关联。
# 代码库关系：计划登记、预测、动作、账户及期限协议使用实际入口；配对资格和 READY 为临时替身。
# 输入输出与副作用：只操作 pytest 临时账户，未启用真实资金或网络。

import json
import sqlite3
from datetime import datetime, time, timedelta
from decimal import Decimal, localcontext
from pathlib import Path

import pandas as pd
import pytest
import test_main_strategy_policy_v2 as base_fixture
import test_main_strategy_v3_plan_contract_fixture as plan_fixture
from live_proof_fixtures import add_proven_forecast

from fund_research import main_strategy_atomic_executor as executor
from fund_research import main_strategy_rolling_action as rolling
from fund_research import sentiment_forecast_intent as forecast_intent
from fund_research import shadow_advice_horizon_binding as bindings
from fund_research import shadow_advice_horizon_protocol as horizons
from fund_research import shadow_advice_horizon_research as research
from fund_research import shadow_advice_horizon_run as daily
from fund_research import shadow_v3_advice as origin
from fund_research.context_adjustment import adjusted_probability, read_policy
from fund_research.models import EvidenceInput, Forecast, ForecastInput
from fund_research.paper import ALLOCATION_CONTEXT, FeeBand, _offset
from fund_research.shadow import holding_control_identity

_SYNTHETIC_QUALIFICATION = {}


def _synthetic_qualification_read(*_args, **_kwargs):
    return _SYNTHETIC_QUALIFICATION


def _synthetic_qualification_inspect(*_args, **_kwargs):
    return {"event": _SYNTHETIC_QUALIFICATION["event"]}


@pytest.mark.parametrize("action", ["buy", "sell"])
def test_real_plan_horizon_blocked_advice_paid_and_research(tmp_path, action):
    with pytest.MonkeyPatch.context() as setup:
        live, clock, request = base_fixture.prepared.__wrapped__(tmp_path, setup)
        codes = list(live.funds)
        sell = {
            code: {
                "units": "10",
                "holding_days": 30,
                "cost_basis": "units_times_latest_nav",
                "assumption_source": "synthetic holding",
                "nav_source": "fixture",
            }
            for code in codes
        }
        for fund in live.funds.values():
            fund.rules.purchase_fee_rate = Decimal("0.01")
            fund.rules.redemption_fee_bands = [FeeBand(max_days=None, fee_rate=Decimal("0.015"))]
        live.settings = live.settings.model_copy(
            update={
                "initial_cash": 0.01,
                "shadow_enabled": True,
                "shadow_buy_amounts": {code: "1000" for code in codes},
                "shadow_buy_sources": {code: "synthetic budget" for code in codes},
                "shadow_sell_policies": sell,
            }
        )
        with sqlite3.connect(live.paper.path) as db:
            for account, raw in db.execute("SELECT id,state FROM accounts").fetchall():
                state = json.loads(raw)
                state["initial_cash"] = state["cash"] = "0.01"
                state["policy"] = live._initial_policy()
                db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), account))
        method = live.ledger.add_method(
            name="synthetic V3 adjusted sentiment",
            hypothesis="offline fixture",
            files={
                "config/context-adjustment-policy.json": Path(
                    "config/context-adjustment-policy.json"
                ).read_text()
            },
        )
        request["candidate"]["nav_method_id"] = method.method_id
        # 计划登记前冻结合成资格函数；配对结果与 READY 是此测试的隔离条件。
        setup.setattr(
            executor.eligibility, "read_main_strategy_eligibility", _synthetic_qualification_read
        )
        setup.setattr(
            executor.eligibility, "inspect_eligibility_locked", _synthetic_qualification_inspect
        )
        _, _, main_plan = plan_fixture.recorded_v3_plan.__wrapped__((live, clock, request), setup)
        plan_id = main_plan["event"]["record_id"]
        start = horizons._instant(request["start_at"])
        horizon_policy = {
            "start_at": request["start_at"],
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
        shadow_plan = horizons.register_protocol(live, horizon_policy)
        assert shadow_plan["status"] == "ready", shadow_plan
        clock[0] = start + timedelta(minutes=1)

        def fetch(code):
            dates = pd.bdate_range(end=clock[0].date(), periods=25)
            prices = [1 + (day.toordinal() % 1000) / 1000 for day in dates]
            if action == "sell":
                prices = [3 - value for value in prices]
            return pd.DataFrame(
                {
                    "fund_code": code,
                    "nav_date": dates,
                    "unit_nav": prices,
                    "observed_at": clock[0].isoformat(),
                    "source": "fixture",
                }
            )

        live.fetcher = fetch
        live.cycle()
        cycle = json.loads((live.root / "cycle-latest.json").read_text())
        baseline = Forecast.model_validate(live.ledger.records("predictions")[0])
        evidence = live.ledger.add_evidence(
            EvidenceInput(
                url="https://example.org/synthetic-v3",
                content="offline",
                observed_at=clock[0],
                query="fixture",
                related_funds=[baseline.fund_code],
            )
        )
        payload = baseline.model_dump(include=set(ForecastInput.model_fields))
        payload.update(
            method_id=method.method_id,
            evidence_ids=[evidence.evidence_id],
            p_up=adjusted_probability(baseline.p_up, -0.1, read_policy(method)),
            information_cutoff=clock[0],
            rationale="synthetic",
            context_adjustment={
                "baseline_prediction_id": baseline.prediction_id,
                "delta": -0.1,
                "support": "directional",
            },
        )
        prediction = add_proven_forecast(live, clock, cycle, ForecastInput.model_validate(payload))
        persistence = forecast_intent._persistence_observations(live.ledger, live.clock())
        intent_id = persistence[prediction.prediction_id]["intent_id"]

        def tick():
            value = clock[0]
            clock[0] += timedelta(microseconds=1)
            return value

        live.clock = live.ledger.clock = live.paper.clock = tick
        frozen = rolling.freeze_rolling_action(
            live, plan_id=plan_id, intent_id=intent_id, prediction_id=prediction.prediction_id
        )
        assert frozen["status"] == "recorded", frozen
        checked = rolling.revalidate_frozen_rolling_action(live, frozen["event"]["record_id"])
        assert checked["status"] == "recorded", checked
        actual_plan = rolling.plans.read_main_strategy_plan(live, plan_id)
        _SYNTHETIC_QUALIFICATION.clear()
        _SYNTHETIC_QUALIFICATION.update(
            {
                "status": "eligible",
                "event": {"identity": {"plan_id": plan_id, "plan_proof": actual_plan}},
            }
        )
        current_plan = rolling.plans.read_main_strategy_plan(live, plan_id)
        assert current_plan["status"] == "waiting", current_plan.get("detail")
        checked = rolling.revalidate_frozen_rolling_action(live, frozen["event"]["record_id"])
        assert checked["status"] == "recorded", checked
        applied = executor.apply_future_strategy(
            live,
            action_id=frozen["event"]["record_id"],
            eligibility_id="synthetic",
            paired_path=tmp_path,
        )
        assert applied["status"] == "recorded", applied
        assert applied["receipt"]["outcome"]["status"] == "blocked"
        assert applied["receipt"]["intent"]["action"] == action
        action_id = frozen["event"]["record_id"]

    # 恢复 READY/配对替身：后续来源、账户和期限核验均使用当前真实函数。
    created = origin.prepare_v3(live, action_id=action_id)
    assert created["status"] == "submitted", created
    bound = bindings.register_binding(
        live, protocol_id=shadow_plan["protocol_id"], scenario_id=created["scenario_id"]
    )
    assert bound["status"] == "ready", bound
    binding_id = bound["binding_id"]
    item = bound["event"]["identity"]["binding"]
    assert item["origin"] == "main_strategy_v3"
    assert item["prediction_id"] == prediction.prediction_id
    first = daily.advance_registered_advice(live)
    row = next(value for value in first["items"] if value.get("binding_id") == binding_id)
    assert row["status"] == "waiting", row
    rules = live.funds[item["fund_code"]].rules

    def refresh(day):
        clock[0] = datetime.combine(day, time(20, 30), horizons._ZONE)
        live.refresh()

    entry = datetime.fromisoformat(item["target_date"]).date()
    refresh(entry)
    refresh(_offset(entry, rules.redemption_payment_sessions, rules))
    refresh(datetime.fromisoformat(row["schedule"]["first_submission_date"]).date())
    submitted = daily.advance_registered_advice(live)
    row = next(value for value in submitted["items"] if value.get("binding_id") == binding_id)
    assert row["status"] == "submitted", row
    exit_order_id = row["exit"]["order_id"]
    target = datetime.fromisoformat(
        row["exit"]["completion_event"]["identity"]["target_date"]
    ).date()
    refresh(target)
    refresh(_offset(target, rules.redemption_payment_sessions, rules))
    finished = daily.advance_registered_advice(live)
    row = next(value for value in finished["items"] if value.get("binding_id") == binding_id)
    assert row["status"] == "observed", row
    account = (
        created["scenario_id"]
        if action == "buy"
        else holding_control_identity(created["scenario_id"], binding_id)
    )
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        state = json.loads(
            db.execute("SELECT state FROM accounts WHERE id=?", (account,)).fetchone()[0]
        )
    paid = next(order for order in state["orders"] if order["order_id"] == exit_order_id)
    assert paid["status"] == "paid"
    with localcontext(ALLOCATION_CONTEXT):
        gross = Decimal(paid["units"]) * Decimal(paid["nav"])
        fee = gross * Decimal("0.015")
        assert Decimal(paid["fee"]) == fee and Decimal(paid["proceeds"]) == gross - fee
        if action == "buy":
            initial = next(order for order in state["orders"] if order["side"] == "buy")
            amount = Decimal(initial["amount"])
            assert Decimal(initial["fee"]) == amount - amount / Decimal("1.01")
    cases = research.collect_research_cases(
        live, [binding_id], training_cutoff=clock[0] + timedelta(hours=1)
    )
    assert cases["cases"][0]["status"] == "observed", cases
    assert cases["cases"][0]["case"]["origin"] == "main_strategy_v3"
    assert cases["cases"][0]["case"]["main_account_win_rate"] == "excluded"
