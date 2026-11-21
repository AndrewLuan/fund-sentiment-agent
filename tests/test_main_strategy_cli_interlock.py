"""用临时模拟账户验证主策略与舆情入口的共同周期锁。

先固定占位或逐基金动作，再经 CLI 和会话接口验证互斥、原订单结算及其它基金申请。
并发测试用事件确认竞争方已取得周期锁后检查第二个入口。
"""

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from threading import Event

import pytest
from filelock import FileLock, Timeout
from test_live import rig as rig
from test_main_strategy_atomic_executor import legacy_intent
from test_sentiment_missing_decision import missing_rig as missing_rig
from typer.testing import CliRunner

from fund_research import cli
from fund_research import main_strategy_atomic_guard as guard
from fund_research import main_strategy_cli_interlock as interlock
from fund_research import main_strategy_rolling_action as rolling
from fund_research import sentiment_missing_decision as missing
from fund_research.models import EvidenceInput, Forecast, ForecastInput
from fund_research.paper import PaperStore

pytest_plugins = ("test_main_strategy_atomic_executor",)


def test_forward_apply_keeps_frozen_future_action_out_of_legacy_order(configured, monkeypatch):
    scenario, action_id = configured
    session = scenario.session
    session.funds = {"001": object()}
    session.apply_sentiment = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("unexpected legacy write")
    )
    (session.root / "cycle-latest.json").write_text(json.dumps({"target_nav_date": "2026-11-04"}))
    monkeypatch.setattr(cli, "_live_session", lambda *_args, **_kwargs: session)
    result = CliRunner().invoke(
        cli.app, ["forward-apply", "synthetic-method", "--fund-code", "001"]
    )
    assert result.exit_code == 0, result.output
    route = json.loads(result.stdout)["routing"]["001"]
    assert route["route"] == "future_pending" and route["action_id"] == action_id
    with closing(session.paper._connect()) as db:
        state = session.paper._load(db, "sentiment")
    assert state.get("advices", []) == [] and state["orders"] == []


def test_forward_apply_checks_claim_before_legacy_write(configured, monkeypatch):
    scenario, _ = configured
    session = scenario.session
    session.funds = {"001": object()}
    session.apply_sentiment = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("unexpected legacy write")
    )
    (session.root / "cycle-latest.json").write_text(json.dumps({"target_nav_date": "2026-11-04"}))
    monkeypatch.setattr(cli, "_live_session", lambda *_args, **_kwargs: session)
    monkeypatch.setattr(rolling, "_records", lambda *_: ({}, {}, {}))
    with closing(session.paper._connect()) as db:
        db.execute(guard._DDL)
        db.execute(
            "INSERT INTO main_strategy_atomic_claims_v1 VALUES (?, ?, ?, ?, ?, ?)",
            ("sentiment", "2026-11-04", "a" * 64, "b" * 64, "pending", session.clock().isoformat()),
        )
        db.commit()
    result = CliRunner().invoke(
        cli.app, ["forward-apply", "synthetic-method", "--fund-code", "001"]
    )
    assert result.exit_code != 0
    assert "future strategy claim blocks legacy write" in result.output
    with closing(session.paper._connect()) as db:
        state = session.paper._load(db, "sentiment")
    assert state.get("advices", []) == [] and state["orders"] == []


def test_forward_apply_keeps_other_fund_available_during_future_recovery(configured, monkeypatch):
    scenario, action_id = configured
    session = scenario.session
    session.funds = {"001": object(), "002": object()}
    (session.root / "cycle-latest.json").write_text(json.dumps({"target_nav_date": "2026-11-04"}))

    def apply_legacy(_method, *, fund_code):
        assert fund_code == "002"
        advice = {
            **legacy_intent("hold"),
            "request_id": "sentiment:002:2026-11-04",
            "fund_code": "002",
        }
        session.paper.record_advice_batch("sentiment", [advice])
        return {"status": "ok"}

    session.apply_sentiment = apply_legacy
    monkeypatch.setattr(cli, "_live_session", lambda *_args, **_kwargs: session)
    result = CliRunner().invoke(cli.app, ["forward-apply", "synthetic-method"])
    assert result.exit_code == 0, result.output
    response = json.loads(result.stdout)
    assert response["status"] == "partial"
    assert response["routing"]["001"]["route"] == "future_pending"
    assert response["routing"]["001"]["action_id"] == action_id
    assert response["routing"]["002"]["route"] == "legacy_sentiment"
    with closing(session.paper._connect()) as db:
        state = session.paper._load(db, "sentiment")
    assert [row["intent"]["fund_code"] for row in state["advices"]] == ["002"]
    assert state["orders"] == []


def test_missing_apply_cli_checks_claim_before_new_order(missing_rig, monkeypatch):
    from contextlib import nullcontext
    from datetime import timedelta

    live, clock, _, ids = missing_rig
    clock[0] += timedelta(minutes=5)
    decision = missing.freeze_missing_decision(live, **ids)
    clock[0] += timedelta(microseconds=1)
    identity = decision["event"]["identity"]
    with closing(live.paper._connect()) as db:
        db.execute(guard._DDL)
        db.execute(
            "INSERT INTO main_strategy_atomic_claims_v1 VALUES (?, ?, ?, ?, ?, ?)",
            (
                "sentiment",
                identity["target_date"],
                "a" * 64,
                "b" * 64,
                "pending",
                live.clock().isoformat(),
            ),
        )
        db.commit()
    monkeypatch.setattr(
        cli, "_existing_research_session", lambda *_args, **_kwargs: nullcontext(live)
    )
    result = CliRunner().invoke(cli.app, ["forward-missing-apply", decision["event"]["record_id"]])
    assert result.exit_code != 0
    assert "future strategy claim blocks legacy write" in result.output
    with closing(live.paper._connect()) as db:
        state = live.paper._load(db, "sentiment")
    assert state.get("advices", []) == [] and state["orders"] == []
    with pytest.raises(ValueError, match="future strategy claim blocks legacy write"):
        interlock.apply_missing_under_interlock(live, decision["event"]["record_id"])


def test_missing_decision_cli_checks_claim_before_freeze(missing_rig, monkeypatch, tmp_path):
    from contextlib import nullcontext
    from datetime import timedelta

    live, clock, _, ids = missing_rig
    clock[0] += timedelta(minutes=5)
    cycle, _, _ = missing._cycle_baseline(live, ids["cycle_id"], ids["fund_code"])
    with closing(live.paper._connect()) as db:
        db.execute(guard._DDL)
        db.execute(
            "INSERT INTO main_strategy_atomic_claims_v1 VALUES (?, ?, ?, ?, ?, ?)",
            (
                "sentiment",
                cycle["context"]["target_nav_date"],
                "a" * 64,
                "b" * 64,
                "pending",
                live.clock().isoformat(),
            ),
        )
        db.commit()
    monkeypatch.setattr(
        cli, "_existing_research_session", lambda *_args, **_kwargs: nullcontext(live)
    )
    request = tmp_path / "missing-request.json"
    request.write_text(json.dumps(ids))
    result = CliRunner().invoke(cli.app, ["forward-missing-decision", str(request)])
    assert result.exit_code != 0
    assert "future strategy claim blocks legacy write" in result.output
    assert live.ledger._read(missing._EVENTS) == []
    with pytest.raises(ValueError, match="future strategy claim blocks legacy write"):
        interlock.freeze_missing_under_interlock(live, **ids)
    assert live.ledger._read(missing._EVENTS) == []


def test_future_frozen_first_blocks_only_same_fund_and_target(configured):
    scenario, _ = configured
    session = scenario.session
    with session.lock:
        with pytest.raises(ValueError, match="frozen future action"):
            interlock.require_legacy_cli_clear(
                session, target_date="2026-11-04", fund_codes=["001"]
            )
        interlock.require_legacy_cli_clear(session, target_date="2026-11-04", fund_codes=["002"])
        interlock.require_legacy_cli_clear(session, target_date="2026-11-05", fund_codes=["001"])


def test_old_advice_first_is_preserved_and_blocks_future_order(scenario, tmp_path, monkeypatch):
    from fund_research import main_strategy_atomic_executor as executor

    session = scenario.session
    session.root = tmp_path
    session.lock = FileLock(str(tmp_path / "cycle.lock"), timeout=0)
    session.paper = PaperStore(tmp_path / "paper.sqlite", clock=session.clock)
    session.paper.create_account("sentiment", "Sentiment", "100")
    scenario.rule.mode = "disabled_baseline"
    scenario.spec.minimum_buy_amount = 1
    plan = rolling.plans.read_main_strategy_plan(session, "plan")
    event = {"identity": {"plan_id": "plan", "plan_proof": plan}}
    monkeypatch.setattr(
        executor.eligibility,
        "read_main_strategy_eligibility",
        lambda *_: {"status": "eligible", "event": event},
    )
    monkeypatch.setattr(
        executor.eligibility, "inspect_eligibility_locked", lambda *_: {"event": event}
    )
    monkeypatch.setattr(executor.plans, "verify_plan_locked", lambda *_: plan)
    with session.lock:
        interlock.require_legacy_cli_clear(session, target_date="2026-11-04", fund_codes=["001"])
        session.paper.record_advice_batch("sentiment", [legacy_intent("hold")])
    frozen = rolling.freeze_rolling_action(
        session, plan_id="plan", intent_id="intent", prediction_id="prediction"
    )
    assert frozen["status"] == "recorded"
    result = executor.apply_future_strategy(
        session,
        action_id=frozen["event"]["record_id"],
        eligibility_id="eligibility",
        paired_path="synthetic",
    )
    assert result["status"] == "unknown" and "legacy advice" in result["detail"]
    with closing(session.paper._connect()) as db:
        state = session.paper._load(db, "sentiment")
        assert len(state["advices"]) == 1 and not state["orders"]


def test_shared_lock_rejects_competitor_then_observes_frozen_action(configured):
    scenario, _ = configured
    session = scenario.session
    entered, release = Event(), Event()

    def future_holder():
        with session.lock:
            entered.set()
            if not release.wait(10):
                raise AssertionError("synthetic barrier not released")

    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(future_holder)
        try:
            assert entered.wait(10)
            with pytest.raises(Timeout):
                with FileLock(str(session.root / "cycle.lock"), timeout=0):
                    pass
        finally:
            release.set()
        task.result(timeout=10)
    with session.lock, pytest.raises(ValueError, match="frozen future action"):
        interlock.require_legacy_cli_clear(session, target_date="2026-11-04", fund_codes=["001"])


def test_absent_v3_action_keeps_legacy_route_open(configured, monkeypatch):
    scenario, _ = configured
    monkeypatch.setattr(rolling, "_records", lambda *_: ({}, {}, {}))
    with scenario.session.lock:
        interlock.require_legacy_cli_clear(
            scenario.session, target_date="2026-11-04", fund_codes=["001"]
        )


def test_live_session_checks_frozen_action_before_writing_advice(rig, monkeypatch):
    from live_proof_fixtures import add_proven_forecast

    live, clock, _ = rig
    live.cycle()
    cycle = json.loads((live.root / "cycle-latest.json").read_bytes())
    evidence = live.ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/fixture",
            content="fixture",
            query="fixture",
            observed_at=clock[0],
            related_funds=list(live.funds),
        )
    )
    method = live.ledger.add_method(name="synthetic", hypothesis="fixture", files={"x": "x"})
    for raw in live.ledger.records("predictions"):
        baseline = Forecast.model_validate(raw)
        request = baseline.model_dump(include=set(ForecastInput.model_fields))
        request.update(
            method_id=method.method_id,
            evidence_ids=[evidence.evidence_id],
            p_up=0.8,
            information_cutoff=clock[0],
            rationale="synthetic",
        )
        add_proven_forecast(live, clock, cycle, request)
    frozen = {"identity": {"fund_code": "000001", "target_date": cycle["target_nav_date"]}}
    monkeypatch.setattr(rolling, "_records", lambda *_: ({"event": frozen}, {}, {}))
    with pytest.raises(ValueError, match="frozen future action"):
        live.apply_sentiment(method.method_id, "000001")
    assert not (live.root / "applications" / f"{cycle['target_nav_date']}.json").exists()
    assert live.paper.report("sentiment", [])["orders"] == []
    live.apply_sentiment(method.method_id, "000002")
    assert [row["fund_code"] for row in live.paper.report("sentiment", [])["orders"]] == ["000002"]


@pytest.mark.parametrize("state", ["pending", "active", "uncertain"])
def test_existing_target_claim_blocks_legacy_before_action_or_receipt(
    configured, monkeypatch, state
):
    scenario, _ = configured
    session = scenario.session
    monkeypatch.setattr(rolling, "_records", lambda *_: ({}, {}, {}))
    with closing(session.paper._connect()) as db:
        db.execute(guard._DDL)
        db.execute(
            "INSERT INTO main_strategy_atomic_claims_v1 VALUES (?, ?, ?, ?, ?, ?)",
            ("sentiment", "2026-11-04", "a" * 64, "b" * 64, state, session.clock().isoformat()),
        )
        db.commit()
    with session.lock:
        with pytest.raises(ValueError, match="future strategy claim blocks legacy write"):
            interlock.require_legacy_cli_clear(
                session, target_date="2026-11-04", fund_codes=["001"]
            )
        interlock.require_legacy_cli_clear(session, target_date="2026-11-05", fund_codes=["001"])


def test_prior_same_fund_order_can_settle_after_future_action_is_frozen(scenario, tmp_path):
    session = scenario.session
    session.root = tmp_path
    session.lock = FileLock(str(tmp_path / "cycle.lock"), timeout=0)
    session.paper = PaperStore(tmp_path / "paper.sqlite", clock=session.clock)
    session.paper.create_account("sentiment", "Sentiment", "100")
    rules = rolling.plans.read_main_strategy_plan(session, "plan")["event"]["identity"]["account"][
        "policy"
    ]["rules"]["001"]
    original = session.paper.submit_order(
        "sentiment", "old-request", "001", "buy", "2026-11-04", rules, amount="10"
    )
    scenario.rule.mode = "disabled_baseline"
    frozen = rolling.freeze_rolling_action(
        session, plan_id="plan", intent_id="intent", prediction_id="prediction"
    )
    assert frozen["status"] == "recorded"
    with session.lock, pytest.raises(ValueError, match="frozen future action"):
        interlock.require_legacy_cli_clear(session, target_date="2026-11-04", fund_codes=["001"])
    now = [datetime(2026, 11, 4, 9, tzinfo=timezone.utc)]
    session.paper.clock = lambda: now[0]
    history = [
        {
            "fund_code": "001",
            "nav_date": "2026-11-04",
            "nav": "1",
            "observed_at": now[0].isoformat(),
        }
    ]
    with session.lock:
        session.paper.advance(history)
        now[0] = datetime(2026, 11, 5, 9, tzinfo=timezone.utc)
        session.paper.advance(history)
    with closing(session.paper._connect()) as db:
        orders = session.paper._load(db, "sentiment")["orders"]
    assert len(orders) == 1
    assert orders[0]["order_id"] == original["order_id"] and orders[0]["status"] == "confirmed"
