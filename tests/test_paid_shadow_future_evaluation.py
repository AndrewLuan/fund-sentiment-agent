# 功能概述：验证未来影子机会覆盖、受阻建议、到账标签和同例分数。
# 代码库关系：复用真实未来计划与信号，账户、期限绑定和到账案例使用显式合成替身。
# 输入输出与副作用：只使用 pytest 临时 Ledger 和本地非 LLM sklearn 模型。

from contextlib import closing
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from test_paid_shadow_freeze import rig as rig
from test_paid_shadow_future import setup_future as setup_future

from fund_research import paid_shadow_future as future
from fund_research import paid_shadow_future_evaluation as evaluation
from fund_research.paper import FundRules
from fund_research.shadow import ShadowStore


def test_expected_windows_follow_frozen_fund_calendar():
    spec = future.FuturePlan.model_validate(
        {
            "model_id": "a" * 64,
            "horizon_protocol_id": "b" * 64,
            "action": "buy",
            "target": "paid_buy_net_profit",
            "fund_codes": ["003096"],
            "forecast_start_time": "20:30",
            "start_at": "2025-03-03T12:00:00+00:00",
            "end_at": "2025-03-04T12:00:00+00:00",
        }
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
    rows = evaluation._expected(
        spec, {"funds": {"003096": {"rules": rules.model_dump(mode="json")}}}
    )
    assert rows == [
        {
            "fund_code": "003096",
            "target_date": "2025-03-04",
            "window_start": "2025-03-03T12:30:00+00:00",
            "window_end": "2025-03-03T12:45:00+00:00",
        }
    ]


def test_local_absence_other_action_and_blocked_expired(setup_future, monkeypatch):
    session, now, request, _ = setup_future
    plan = future.register_plan(session, request)
    now[0] = datetime(2027, 1, 2, 13, 1, tzinfo=timezone.utc)
    windows = [
        {
            "fund_code": "003096",
            "target_date": f"2027-01-0{i}",
            "window_start": "2027-01-02T12:00:00+00:00",
            "window_end": "2027-01-02T12:15:00+00:00",
        }
        for i in (3, 4, 5)
    ]
    monkeypatch.setattr(evaluation, "_expected", lambda *_: windows)
    rows = [
        {
            "account_id": "sentiment",
            "recorded_at": "2027-01-02T12:10:00+00:00",
            "status": "blocked",
            "intent": {
                "request_id": "blocked",
                "fund_code": "003096",
                "execution_date": "2027-01-03",
                "action": "buy",
                "deadline": "2027-01-02T13:00:00+00:00",
            },
        },
        {
            "account_id": "frequency",
            "recorded_at": "2027-01-02T12:10:00+00:00",
            "status": "hold",
            "intent": {
                "request_id": "hold",
                "fund_code": "003096",
                "execution_date": "2027-01-04",
                "action": "hold",
                "deadline": "2027-01-02T13:00:00+00:00",
            },
        },
    ]
    monkeypatch.setattr(evaluation, "_account_advices", lambda _: rows)
    result = evaluation.coverage(session, plan["plan_id"])
    assert result["status"] == "observed"
    assert result["blocked_count"] == 1
    assert [row["status"] for row in result["rows"]] == [
        "expired",
        "other_action_observed",
        "no_advice_record_observed",
    ]
    assert result["absence_authentication"] == "unknown"


def test_paid_pair_and_unknown_source_are_separate(setup_future, monkeypatch):
    session, now, request, item = setup_future
    item.update(
        strategy_account="sentiment", request_id="blocked", scenario_id="scene", order_id="order"
    )
    binding_event = {
        "record_id": "binding",
        "event_sha256": "binding-sha",
        "identity": {"binding": item},
    }
    monkeypatch.setattr(
        evaluation.bindings, "_records", lambda *_: ({"event": binding_event}, {}, {})
    )
    prediction = SimpleNamespace(
        prediction_id="synthetic-prediction",
        information_cutoff=datetime(2027, 1, 2, 12, 5, tzinfo=timezone.utc),
        evidence_ids=["evidence"],
    )
    features = {
        "p_up": 0.6,
        "evidence": [{"evidence_id": "evidence", "content": "重复观点", "url": None}],
    }
    monkeypatch.setattr(future, "_prediction", lambda *_: (prediction, features))
    plan = future.register_plan(session, request)
    now[0] = datetime(2027, 1, 2, 12, 10, tzinfo=timezone.utc)
    signal = future.record_signal(session, plan_id=plan["plan_id"], binding_id="binding")
    assert signal["status"] == "locally_recorded", signal
    now[0] += timedelta(days=3)
    window = {
        "fund_code": "003096",
        "target_date": "2027-01-03",
        "window_start": "2027-01-02T12:00:00+00:00",
        "window_end": "2027-01-02T12:15:00+00:00",
    }
    advice = {
        "account_id": "sentiment",
        "recorded_at": "2027-01-02T12:07:00+00:00",
        "status": "blocked",
        "intent": {
            "request_id": "blocked",
            "fund_code": "003096",
            "execution_date": "2027-01-03",
            "action": "buy",
            "deadline": "2027-01-02T13:00:00+00:00",
        },
    }
    monkeypatch.setattr(evaluation, "_expected", lambda *_: [window])
    monkeypatch.setattr(evaluation, "_account_advices", lambda _: [advice])
    monkeypatch.setattr(evaluation, "_settlement", lambda *_: {"status": "paid_unverified"})
    case = {
        "binding_id": "binding",
        "target": "paid_buy_net_profit",
        "action": "buy",
        "prediction_id": "synthetic-prediction",
        "label": 1,
        "net_value_exact": "1.23",
        "label_observed_at": now[0].isoformat(),
    }
    monkeypatch.setattr(
        evaluation.research,
        "collect_research_cases",
        lambda *_a, **_k: {"status": "observed", "cases": [{"status": "observed", "case": case}]},
    )
    result = evaluation.evaluate(session, plan["plan_id"])
    assert result["status"] == "observed", result
    assert result["coverage"]["blocked_count"] == 1
    assert result["paired_cases"][0]["net_value_exact"] == "1.23"
    assert result["source_overlap_counts"] == {"unknown": 1}
    assert result["no_common_url_metrics"] is None
    assert result["paired_metrics"]["model_probability"]["n"] == 1
    assert result["main_strategy_promotion"] == "not_established"


def test_exit_status_distinguishes_absent_pending_and_paid(tmp_path):
    def clock():
        return datetime(2027, 1, 2, tzinfo=timezone.utc)

    store = ShadowStore(tmp_path / "shadow.sqlite3", clock=clock)
    store.paper.create_account("scene", "scene", 100)
    session = SimpleNamespace(root=tmp_path)
    item = {"scenario_id": "scene", "action": "buy"}
    assert evaluation._settlement(session, item, "binding")["status"] == "waiting_exit"
    with closing(store.paper._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        state = store.paper._load(db, "scene")
        state["orders"].append({"order_id": "exit", "status": "confirmed"})
        store.paper._save(db, state)
        db.execute(
            "INSERT INTO requests VALUES (?,?,?,?)", ("scene", "horizon-exit:binding", "{}", "exit")
        )
        db.commit()
    assert evaluation._settlement(session, item, "binding")["status"] == "pending_payment"
    with closing(store.paper._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        state = store.paper._load(db, "scene")
        state["orders"][0]["status"] = "paid"
        store.paper._save(db, state)
        db.commit()
    assert evaluation._settlement(session, item, "binding")["status"] == "paid_unverified"
