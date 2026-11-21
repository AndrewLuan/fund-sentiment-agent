"""验证模拟主策略的预测选路、冻结动作恢复和执行结果交接。

复用临时 Ledger、PaperStore 和 V3 资格替身。新机会校验实际预测方法，
已有动作沿用原计划及订单身份，资格变化时保留待处理状态。
"""

import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_live
from live_proof_fixtures import add_proven_forecast
from typer.testing import CliRunner

from fund_research import cli
from fund_research import main_strategy_auto_route as route
from fund_research import main_strategy_policy_v3 as plans
from fund_research import shadow_v3_orchestration as shadow_v3
from fund_research.context_adjustment import adjusted_probability, read_policy
from fund_research.models import EvidenceInput, Forecast, ForecastInput

pytest_plugins = ("test_main_strategy_atomic_executor",)


def test_adjusted_sentiment_keeps_legacy_route_when_paired_contract_is_frequency(
    tmp_path, monkeypatch
):
    live, clock, _ = test_live.rig.__wrapped__(tmp_path)
    live.cycle()
    cycle = json.loads((live.root / "cycle-latest.json").read_bytes())
    baseline = next(
        Forecast.model_validate(row)
        for row in live.ledger.records("predictions")
        if row["fund_code"] == "000001"
    )
    evidence = live.ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/synthetic",
            content="fixture",
            query="fixture",
            observed_at=clock[0],
            related_funds=["000001"],
        )
    )
    method = live.ledger.add_method(
        name="synthetic adjusted sentiment",
        hypothesis="fixture",
        files={
            "config/context-adjustment-policy.json": Path(
                "config/context-adjustment-policy.json"
            ).read_text()
        },
    )
    request = baseline.model_dump(include=set(ForecastInput.model_fields))
    request.update(
        method_id=method.method_id,
        evidence_ids=[evidence.evidence_id],
        p_up=adjusted_probability(baseline.p_up, -0.1, read_policy(method)),
        information_cutoff=clock[0],
        rationale="synthetic sentiment",
        context_adjustment={
            "baseline_prediction_id": baseline.prediction_id,
            "delta": -0.1,
            "support": "directional",
        },
    )
    prediction = add_proven_forecast(live, clock, cycle, request)
    # 计划身份模拟已事前匹配频率方法；预测、意图、证据和账户使用真实本机结构。
    spec = SimpleNamespace(
        start_at=clock[0] - timedelta(hours=1),
        end_at=clock[0] + timedelta(hours=1),
        candidate=SimpleNamespace(nav_method_id=baseline.method_id),
    )
    event = {"record_id": "plan", "identity": {"plan": {}}}
    monkeypatch.setattr(plans, "_LEGACY_INTERLOCK_READY", True)
    monkeypatch.setattr(plans, "_records", lambda *_: ({"event": event}, {}, {"event": {}}))
    monkeypatch.setattr(plans, "_parse", lambda *_: spec)
    monkeypatch.setattr(cli, "_live_session", lambda *_args, **_kwargs: live)
    result = CliRunner().invoke(
        cli.app, ["forward-apply", method.method_id, "--fund-code", "000001"]
    )
    assert result.exit_code == 0, result.output
    response = json.loads(result.stdout)
    assert response["routing"]["000001"] == {
        "route": "legacy_sentiment",
        "reason": "prediction_method_contract_differs",
    }
    with live.lock:
        state = live.paper.report("sentiment", [])
    order = state["orders"][0]
    assert order["prediction_id"] == prediction.prediction_id
    assert prediction.context_adjustment.baseline_prediction_id == baseline.prediction_id
    assert prediction.method_id == method.method_id != baseline.method_id
    assert prediction.p_up == adjusted_probability(baseline.p_up, -0.1, read_policy(method))


def test_missing_v3_qualification_uses_legacy_branch(monkeypatch):
    selection = {
        "route": "future_strategy",
        "plan_id": "plan",
        "paired_path": "paired",
        "eligibility_id": "eligibility",
    }
    monkeypatch.setattr(
        route.eligibility, "read_main_strategy_eligibility", lambda *_: {"status": "unknown"}
    )
    assert route.apply_selected(object(), selection) == {
        "route": "legacy_sentiment",
        "reason": "main_strategy_qualification_unverified",
    }


def test_manual_freeze_requires_completed_qualification(configured, monkeypatch):
    scenario, action_id = configured
    session = scenario.session
    original = session.ledger._read(route.rolling._EVENTS)
    monkeypatch.setattr(route.eligibility, "_records", lambda *_: ({}, {}, {}))
    result = route.freeze_qualified_action(
        session, plan_id="plan", intent_id="other-intent", prediction_id="other-prediction"
    )
    assert result == {"status": "waiting", "reason": "main_strategy_qualification_unverified"}
    assert [event["record_id"] for event in original] == [action_id]
    assert session.ledger._read(route.rolling._EVENTS) == original


def test_manual_freeze_uses_qualified_original_action(configured, monkeypatch):
    scenario, action_id = configured
    qualification = {"record_id": "eligibility", "identity": {"plan_id": "plan"}}
    monkeypatch.setattr(
        route.eligibility, "_records", lambda *_: ({"event": qualification}, {}, {"event": {}})
    )
    result = route.freeze_qualified_action(
        scenario.session,
        plan_id="plan",
        intent_id="intent",
        prediction_id="prediction",
        paired_path="synthetic",
    )
    assert result["status"] == "recorded"
    assert result["event"]["record_id"] == action_id


def test_matching_adjusted_forecast_executes_v3_with_real_prediction_proof(tmp_path, monkeypatch):
    """预测、账户和申请走实际结构；计划及资格由隔离合成替身提供。"""
    from fund_research import main_strategy_atomic_executor as executor

    live, clock, _ = test_live.rig.__wrapped__(tmp_path)
    live.cycle()
    cycle = json.loads((live.root / "cycle-latest.json").read_bytes())
    baseline = next(
        Forecast.model_validate(row)
        for row in live.ledger.records("predictions")
        if row["fund_code"] == "000001"
    )
    evidence = live.ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/real-structure",
            content="synthetic",
            query="fixture",
            observed_at=clock[0],
            related_funds=["000001"],
        )
    )
    method = live.ledger.add_method(
        name="adjusted candidate",
        hypothesis="synthetic",
        files={
            "config/context-adjustment-policy.json": Path(
                "config/context-adjustment-policy.json"
            ).read_text()
        },
    )
    request = baseline.model_dump(include=set(ForecastInput.model_fields))
    request.update(
        method_id=method.method_id,
        evidence_ids=[evidence.evidence_id],
        p_up=adjusted_probability(baseline.p_up, -0.1, read_policy(method)),
        information_cutoff=clock[0],
        rationale="synthetic sentiment",
        context_adjustment={
            "baseline_prediction_id": baseline.prediction_id,
            "delta": -0.1,
            "support": "directional",
        },
    )
    prediction = add_proven_forecast(live, clock, cycle, request)
    spec = SimpleNamespace(
        start_at=clock[0] - timedelta(hours=1),
        end_at=clock[0] + timedelta(hours=1),
        candidate=SimpleNamespace(nav_method_id=method.method_id),
        signal_rule=SimpleNamespace(mode="disabled_baseline"),
        carrier_protocol_id="a" * 64,
        minimum_buy_amount=1,
    )
    policy = {
        "rules": {code: fund.rules.model_dump(mode="json") for code, fund in live.funds.items()},
        **cycle["strategy_thresholds"],
    }
    plan = {"status": "waiting", "event": {"identity": {"plan": {}, "account": {"policy": policy}}}}
    event = {"record_id": "plan", "identity": plan["event"]["identity"]}
    proof = {"identity": {"plan_id": "plan", "plan_proof": plan}}
    qualification = {"record_id": "eligibility", "identity": {"plan_id": "plan"}}
    monkeypatch.setattr(plans, "_LEGACY_INTERLOCK_READY", True)
    monkeypatch.setattr(plans, "_records", lambda *_: ({"event": event}, {}, {"event": {}}))
    monkeypatch.setattr(plans, "_parse", lambda *_: spec)
    monkeypatch.setattr(plans, "read_main_strategy_plan", lambda *_: plan)
    monkeypatch.setattr(plans, "verify_plan_locked", lambda *_: plan)
    monkeypatch.setattr(
        route.eligibility, "_records", lambda *_: ({"event": qualification}, {}, {"event": {}})
    )
    monkeypatch.setattr(
        executor.eligibility,
        "read_main_strategy_eligibility",
        lambda *_: {"status": "eligible", "event": proof},
    )
    monkeypatch.setattr(
        executor.eligibility, "inspect_eligibility_locked", lambda *_: {"event": proof}
    )
    shadow_calls = []
    monkeypatch.setattr(
        shadow_v3,
        "prepare_action",
        lambda session, *, action_id: (
            shadow_calls.append((session, action_id)) or {"status": "submitted"}
        ),
    )
    monkeypatch.setattr(cli, "_live_session", lambda *_args, **_kwargs: live)
    result = CliRunner().invoke(
        cli.app, ["forward-apply", method.method_id, "--fund-code", "000001"]
    )
    assert result.exit_code == 0, result.output
    response = json.loads(result.stdout)
    selected = response["routing"]["000001"]
    assert selected["route"] == "future_strategy", selected
    assert selected["execution"]["status"] == "recorded", selected
    assert selected["execution"]["receipt"]["intent"]["prediction_id"] == prediction.prediction_id
    assert selected["execution"]["receipt"]["intent"]["probability"] == prediction.p_up
    assert prediction.context_adjustment.baseline_prediction_id == baseline.prediction_id
    assert selected["shadow_supervision"]["status"] == "submitted"
    assert shadow_calls == [(live, selected["action"]["event"]["record_id"])]


def test_selected_matching_plan_applies_and_retries_one_order(configured, monkeypatch):
    scenario, action_id = configured
    scenario.spec.carrier_protocol_id = "a" * 64
    monkeypatch.setattr(plans, "_LEGACY_INTERLOCK_READY", True)

    def unexpected_reselection(*_args, **_kwargs):
        pytest.fail("recovery must use the original frozen action")

    monkeypatch.setattr(route, "_select_new", unexpected_reselection)
    monkeypatch.setattr(route.rolling, "freeze_rolling_action", unexpected_reselection)
    qualification = {"record_id": "eligibility", "identity": {"plan_id": "plan"}}
    monkeypatch.setattr(
        route.eligibility, "_records", lambda *_: ({"event": qualification}, {}, {"event": {}})
    )
    with scenario.session.lock:
        selected = route.select_route(
            scenario.session,
            target_date="2026-11-04",
            fund_code="001",
            sentiment_method_id="changed-method",
        )
        assert selected["route"] == "future_strategy", selected
        assert selected["reason"] == "resume_frozen_action"
        assert selected["action_id"] == action_id
        assert selected["intent_id"] == "intent"
        assert selected["prediction_id"] == "prediction"
        first = route.apply_selected(scenario.session, selected)
        assert first["execution"]["status"] == "recorded", first
        second = route.apply_selected(scenario.session, selected)
    assert second["execution"]["status"] == "recorded"
    assert first["action"]["event"]["record_id"] == action_id
    assert first["execution"]["receipt"] == second["execution"]["receipt"]


def test_unverified_frozen_action_qualification_stays_pending(configured, monkeypatch):
    scenario, action_id = configured
    scenario.spec.carrier_protocol_id = "a" * 64
    monkeypatch.setattr(plans, "_LEGACY_INTERLOCK_READY", True)
    qualification = {"record_id": "eligibility", "identity": {"plan_id": "plan"}}
    monkeypatch.setattr(
        route.eligibility, "_records", lambda *_: ({"event": qualification}, {}, {"event": {}})
    )
    monkeypatch.setattr(
        route.eligibility, "read_main_strategy_eligibility", lambda *_: {"status": "unknown"}
    )
    with scenario.session.lock:
        selected = route.select_route(
            scenario.session,
            target_date="2026-11-04",
            fund_code="001",
            sentiment_method_id="changed-method",
        )
        result = route.apply_selected(scenario.session, selected)
    assert result == {
        "route": "future_pending",
        "reason": "main_strategy_qualification_unverified",
        "action_id": action_id,
    }
    assert scenario.session.paper.report("sentiment", [])["orders"] == []


def test_auto_recovery_reads_existing_order_even_if_new_strategy_disabled(configured, monkeypatch):
    from test_main_strategy_atomic_executor import apply

    from fund_research import main_strategy_atomic_executor as executor

    scenario, _ = configured
    assert apply(configured)["status"] == "recorded"
    executor._COMPLETED.clear()
    monkeypatch.setattr(plans, "_LEGACY_INTERLOCK_READY", False)
    scenario.forecast.p_up = 0.2
    with scenario.session.lock:
        selected = route.select_route(
            scenario.session,
            target_date="2026-11-04",
            fund_code="001",
            sentiment_method_id="changed-method",
        )
        result = route.apply_selected(scenario.session, selected)
    assert result["route"] == "existing_strategy"
    assert result["execution"]["status"] == "observed"
    assert result["execution"]["original_completion_authentication"] == "unknown"
    assert result["execution"]["order"]["side"] == "buy"


def test_report_refresh_preserves_actual_batch_and_reports_failure(tmp_path):
    calls = []
    batch = {
        "results": [
            {"fund_code": "001", "usable_for_settlement": True},
            {"fund_code": "002", "usable_for_settlement": False},
        ]
    }

    def write_report(history, **kwargs):
        calls.append((history, kwargs))
        return {
            "status": "provisional",
            "market_data": [
                {"fund_code": "001", "latest_nav_date": "2026-11-04"},
                {"fund_code": "002", "latest_nav_date": None},
            ],
            "warnings": [],
        }

    session = SimpleNamespace(
        write_report=write_report, funds={"001": None, "002": None}, root=tmp_path
    )
    previous = {
        "refresh_batch": batch,
        "market_data": [
            {"fund_code": "001", "latest_nav_date": "2026-11-04"},
            {"fund_code": "002", "latest_nav_date": None},
        ],
    }
    result = route.refresh_local_report(session, previous)
    assert result["status"] == "updated"
    assert result["market_data"][0]["latest_nav_date"] == "2026-11-04"
    assert calls == [(None, {"error": None, "refresh_batch": batch, "unavailable_funds": ["002"]})]

    def fail(*_args, **_kwargs):
        raise OSError("synthetic report failure")

    session.write_report = fail
    result = route.refresh_local_report(session, previous)
    assert result["status"] == "failed" and "synthetic report failure" in result["detail"]


@pytest.mark.parametrize("execution_status", ["observed", "unknown"])
def test_forward_apply_refreshes_report_after_future_order(tmp_path, monkeypatch, execution_status):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.cycle()
    cycle = json.loads((live.root / "cycle-latest.json").read_bytes())
    before = json.loads((live.root / "report.json").read_bytes())
    rules = live.funds["000001"].rules
    order = live.paper.submit_order(
        "sentiment", "fixture", "000001", "buy", cycle["target_nav_date"], rules, amount="5"
    )
    selected = {
        "route": "existing_strategy",
        "reason": "existing_execution_observed",
        "execution": {"status": execution_status, "receipt": {"intent": {"action": "buy"}}},
    }
    monkeypatch.setattr(route, "select_route", lambda *_a, **_k: selected.copy())
    monkeypatch.setattr(cli, "_live_session", lambda *_a, **_k: live)
    result = CliRunner().invoke(cli.app, ["forward-apply", "fixture", "--fund-code", "000001"])
    assert result.exit_code == 0, result.output
    response = json.loads(result.stdout)
    assert response["status"] == "partial"
    assert response["report_update"]["status"] == "unknown"
    assert response["routing"]["000001"]["shadow_supervision"] == {
        "status": "unknown",
        "reason": "v3_action_id_unavailable",
    }
    after = json.loads((live.root / "report.json").read_bytes())
    assert [row["latest_nav_date"] for row in after["market_data"]] == [
        row["latest_nav_date"] for row in before["market_data"]
    ]
    assert all(row["status"] == "unknown" for row in after["market_data"])
    assert after["status"] == "data_error" and after["error"] == "净值刷新来源未知"
    sentiment = next(row for row in after["accounts"] if row["account_id"] == "sentiment")
    assert [row["order_id"] for row in sentiment["orders"]] == [order["order_id"]]


@pytest.mark.parametrize(
    ("routing", "outcome", "action_id_location"),
    [
        ("future_strategy", "submitted", "event"),
        ("future_strategy", "blocked", "event"),
        ("existing_strategy", "submitted", "direct"),
    ],
)
def test_forward_apply_prepares_shadow_for_recorded_advice(
    tmp_path, monkeypatch, routing, outcome, action_id_location
):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.cycle()
    action_id = "a" * 64
    receipt = {
        "intent": {"action": "buy"},
        "outcome": {"status": outcome, "order_id": None if outcome == "blocked" else "order"},
    }
    selected = {"route": routing, "execution": {"status": "observed", "receipt": receipt}}
    if action_id_location == "event":
        selected["action"] = {"event": {"record_id": action_id}}
    else:
        selected["action_id"] = action_id
    calls = []
    monkeypatch.setattr(route, "select_route", lambda *_a, **_k: selected.copy())
    monkeypatch.setattr(route, "apply_selected", lambda _session, item: item)
    monkeypatch.setattr(cli, "_live_session", lambda *_a, **_k: live)
    monkeypatch.setattr(
        shadow_v3,
        "prepare_action",
        lambda session, *, action_id: (
            calls.append((session, action_id)) or {"status": "submitted", "scenario_id": "shadow"}
        ),
    )
    result = CliRunner().invoke(cli.app, ["forward-apply", "fixture", "--fund-code", "000001"])
    assert result.exit_code == 0, result.output
    selected_result = json.loads(result.stdout)["routing"]["000001"]
    assert selected_result["execution"]["receipt"] == receipt
    assert selected_result["shadow_supervision"] == {"status": "submitted", "scenario_id": "shadow"}
    assert calls == [(live, action_id)]


def test_forward_apply_shadow_failure_preserves_main_receipt(tmp_path, monkeypatch):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.cycle()
    receipt = {"intent": {"action": "sell"}, "outcome": {"status": "submitted"}}
    selected = {
        "route": "existing_strategy",
        "action_id": "b" * 64,
        "execution": {"status": "observed", "receipt": receipt},
    }
    monkeypatch.setattr(route, "select_route", lambda *_a, **_k: selected.copy())
    monkeypatch.setattr(route, "apply_selected", lambda _session, item: item)
    monkeypatch.setattr(cli, "_live_session", lambda *_a, **_k: live)

    def fail(*_args, **_kwargs):
        raise OSError("synthetic shadow failure")

    monkeypatch.setattr(shadow_v3, "prepare_action", fail)
    result = CliRunner().invoke(cli.app, ["forward-apply", "fixture", "--fund-code", "000001"])
    assert result.exit_code == 0, result.output
    response = json.loads(result.stdout)
    assert response["status"] == "partial"
    selected_result = response["routing"]["000001"]
    assert selected_result["execution"]["receipt"] == receipt
    assert selected_result["shadow_supervision"]["status"] == "unknown"
    assert "synthetic shadow failure" in selected_result["shadow_supervision"]["detail"]


def test_forward_apply_reports_report_write_failure(tmp_path, monkeypatch):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.cycle()
    selected = {
        "route": "existing_strategy",
        "reason": "existing_execution_observed",
        "execution": {"status": "observed", "receipt": {"intent": {"action": "hold"}}},
    }
    monkeypatch.setattr(route, "select_route", lambda *_a, **_k: selected.copy())
    monkeypatch.setattr(cli, "_live_session", lambda *_a, **_k: live)

    def fail(*_args, **_kwargs):
        raise OSError("synthetic report failure")

    monkeypatch.setattr(live, "write_report", fail)
    result = CliRunner().invoke(cli.app, ["forward-apply", "fixture", "--fund-code", "000001"])
    assert result.exit_code == 0, result.output
    response = json.loads(result.stdout)
    assert response["status"] == "partial"
    assert response["report_update"]["status"] == "failed"
    assert "synthetic report failure" in response["report_update"]["detail"]


@pytest.mark.parametrize("prior_kind", ["failed", "partial", "missing"])
def test_report_preserves_fetch_failure_and_holdings(tmp_path, prior_kind):
    live, clock, _ = test_live.rig.__wrapped__(tmp_path)
    live.cycle()
    cycle = json.loads((live.root / "cycle-latest.json").read_bytes())
    order = live.paper.submit_order(
        "sentiment",
        "seed",
        "000001",
        "buy",
        cycle["target_nav_date"],
        live.funds["000001"].rules,
        amount="5",
    )
    clock[0] += timedelta(days=1)
    nav = [
        {
            "fund_code": "000001",
            "nav_date": cycle["target_nav_date"],
            "nav": "1",
            "observed_at": clock[0].isoformat(),
        }
    ]
    live.paper.advance(nav)
    clock[0] += timedelta(days=1)
    live.paper.advance(nav)
    with live.lock:
        if prior_kind == "partial":
            batch = {
                "results": [
                    {"fund_code": "000001", "usable_for_settlement": True},
                    {
                        "fund_code": "000002",
                        "usable_for_settlement": False,
                        "failure": "synthetic source failure",
                    },
                ]
            }
            previous = live.write_report(
                None,
                error="synthetic partial failure",
                unavailable_funds=["000002"],
                refresh_batch=batch,
            )
        elif prior_kind == "failed":
            previous = live.write_report(
                None, error="synthetic fetch failure", unavailable_funds=list(live.funds)
            )
        else:
            previous = None
        if previous:
            previous["warnings"].append("synthetic prior warning")
        result = route.refresh_local_report(live, previous)
    assert result["status"] == ("updated" if prior_kind == "partial" else "unknown")
    report = json.loads((live.root / "report.json").read_bytes())
    assert report["status"] == "data_error"
    expected = {
        "failed": "synthetic fetch failure",
        "partial": "synthetic partial failure",
        "missing": "净值刷新来源未知",
    }
    assert report["error"] == expected[prior_kind]
    if previous:
        assert "synthetic prior warning" in report["warnings"]
    market = {item["fund_code"]: item for item in report["market_data"]}
    if prior_kind == "partial":
        assert market["000002"]["status"] == "failed"
        assert market["000002"]["latest_nav_date"] is None
    else:
        assert all(item["status"] == "unknown" for item in market.values())
    account = next(item for item in report["accounts"] if item["account_id"] == "sentiment")
    assert any(item["order_id"] == order["order_id"] for item in account["orders"])
    assert account["positions"] and account["positions"][0]["fund_code"] == "000001"
    if prior_kind != "partial":
        assert account["positions"][0]["nav"] is None
        assert account["positions"][0]["market_value"] is None


def test_report_rejects_history_differing_from_previous_batch(tmp_path):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    previous = live.cycle()
    previous["refresh_batch"] = {
        "results": [{"fund_code": code, "usable_for_settlement": True} for code in live.funds]
    }
    previous["market_data"][0]["latest_nav_date"] = "2000-01-01"
    with live.lock:
        result = route.refresh_local_report(live, previous)
    assert result["status"] == "unknown"
    report = json.loads((live.root / "report.json").read_bytes())
    assert report["status"] == "data_error"
    assert report["error"] == "本地行情与上次刷新批次不一致"
    assert all(row["status"] == "unknown" for row in report["market_data"])
