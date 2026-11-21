"""用临时账本和合成信号验证主模拟账户的滚动动作。

覆盖评价计划选择、基线回退和冻结时序。清除进程内回执后，读回入口仍按原冻结时间
核验缺信号的动作；测试使用隔离合成记录并拦截网络连接。
"""

import socket
from datetime import date, datetime, timedelta, timezone
from threading import RLock
from types import SimpleNamespace

import pytest

from fund_research import main_strategy_rolling_action as rolling
from fund_research.ledger import Ledger
from fund_research.paper import FundRules


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic rolling action attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    now = datetime(2026, 11, 3, 12, tzinfo=timezone.utc)
    ledger = Ledger(tmp_path)
    session = SimpleNamespace(
        lock=RLock(),
        ledger=ledger,
        paper=object(),
        clock=lambda: now,
        settings=SimpleNamespace(enabled=True),
    )
    rules = FundRules.model_validate(
        {
            "calendar": "XSHG",
            "purchase_fee_rate": "0.01",
            "redemption_fee_bands": [{"fee_rate": "0.01"}],
            "confirmation_sessions": 1,
            "redemption_available_sessions": 1,
            "redemption_payment_sessions": 1,
        }
    )
    candidate = SimpleNamespace(
        nav_method_id="a" * 64,
        model_id="b" * 64,
        model_sha256="c" * 64,
        model_completion_sha256="d" * 64,
        holding_sessions=10,
        minimum_probability=0.6,
    )
    rule = SimpleNamespace(mode="rolling_exact_model_v1", shadow_plan_id="e" * 64)
    spec = SimpleNamespace(
        start_at=now - timedelta(hours=2),
        end_at=now + timedelta(days=5),
        candidate=candidate,
        signal_rule=rule,
    )
    plan = {
        "status": "waiting",
        "event": {
            "identity": {
                "plan": {},
                "account": {
                    "policy": {
                        "rules": {"001": rules.model_dump(mode="json")},
                        "buy_threshold": 0.6,
                        "sell_threshold": 0.4,
                    }
                },
            }
        },
    }
    forecast = SimpleNamespace(
        fund_code="001",
        prediction_id="prediction",
        method_id=candidate.nav_method_id,
        base_nav_date=date(2026, 11, 3),
        target_nav_date=date(2026, 11, 4),
        information_cutoff=now - timedelta(minutes=30),
        issued_at=now - timedelta(minutes=20),
        deadline=now + timedelta(hours=1),
        mode="forward",
        late=False,
        p_up=0.7,
    )
    linked = {
        "prediction": forecast,
        "persistence_observation": {"observed_at": (now - timedelta(minutes=10)).isoformat()},
        "authenticated_timing_score_eligibility": "eligible_if_other_checks_pass",
        "intent": {"event": {"cycle_id": "cycle"}},
    }
    monkeypatch.setattr(rolling.plans, "read_main_strategy_plan", lambda *_: plan)
    monkeypatch.setattr(rolling.plans, "_parse", lambda *_: spec)
    monkeypatch.setattr(rolling.forecasts, "verify_forecast_prediction", lambda *_, **__: linked)
    events, completions, uncertain, reports = {}, {}, set(), []
    monkeypatch.setattr(
        rolling.evaluations, "_records", lambda *_: (events, {}, completions, uncertain)
    )
    monkeypatch.setattr(rolling.evaluations, "_target_keys", lambda *_: {("001", "2026-11-04")})
    shadow = SimpleNamespace(
        holding_sessions=10,
        nav_method_id=candidate.nav_method_id,
        funds={"001": SimpleNamespace(rules=rules)},
    )
    monkeypatch.setattr(rolling.shadows, "parse_protocol", lambda *_: shadow)
    monkeypatch.setattr(rolling.signals, "read_evaluation_signals", lambda *_: list(reports))

    def binding(_session, evaluation_id, _now, _check):
        event = next(item for item in events.values() if item["plan_id"] == evaluation_id)
        sync = next(
            item
            for item in ledger._read(rolling.evaluations._SYNC_OBSERVATIONS)
            if item["event_id"] == event["event_id"]
        )
        return {
            "evaluation_plan_id": evaluation_id,
            "event_sha256": event["event_sha256"],
            "sync_observation_sha256": sync["observation_sha256"],
            "protocol": event["identity"]["protocol"],
            "model_sha256": candidate.model_sha256,
            "model_completion_sha256": candidate.model_completion_sha256,
            "completed_at": sync["observed_at"],
            "model_completed_at": (now - timedelta(hours=2)).isoformat(),
        }

    monkeypatch.setattr(rolling.signals, "_binding", binding)
    return SimpleNamespace(
        session=session,
        now=now,
        spec=spec,
        rule=rule,
        forecast=forecast,
        linked=linked,
        events=events,
        completions=completions,
        uncertain=uncertain,
        reports=reports,
        ledger=ledger,
    )


def add_plan(case, event_id, evaluation_id, observed):
    case.events[event_id] = {
        "event_id": event_id,
        "event_sha256": f"hash-{event_id}",
        "plan_id": evaluation_id,
        "identity": {
            "protocol": {
                "plan_id": case.rule.shadow_plan_id,
                "model_id": case.spec.candidate.model_id,
                "start_at": (case.now - timedelta(hours=2)).isoformat(),
            },
            "dependencies": {"plan_protocol": {"fixture": True}},
        },
    }
    case.completions[event_id] = {"fixture": True}
    case.ledger._append(
        rolling.evaluations._SYNC_OBSERVATIONS,
        {
            "event_id": event_id,
            "observed_at": observed.isoformat(),
            "observation_sha256": f"sync-{event_id}",
        },
    )


def inspect(case):
    return rolling.inspect_rolling_action(
        case.session, plan_id="plan", intent_id="intent", prediction_id="prediction"
    )


def signal_report(evaluation_id, *, status="predicted", probability=0.3, reason=None):
    return {
        "opportunity": {
            "opportunity_id": "signal",
            "identity": {
                "evaluation_plan_id": evaluation_id,
                "intent_id": "intent",
                "prediction_id": "prediction",
            },
        },
        "status": status,
        "reason": reason,
        "opportunity_timing": "within_deadline",
        "result": {"fixed_horizon_net_profit_probability": probability}
        if status == "predicted"
        else None,
        "completion_observation": {"observed_at": "2026-11-03T11:59:00+00:00"},
    }


def test_disabled_or_missing_signal_uses_nav_baseline(scenario):
    scenario.rule.mode = "disabled_baseline"
    disabled = inspect(scenario)
    assert disabled["status"] == "advice" and disabled["action"] == "buy"
    assert disabled["reason"] == "signal_disabled" and disabled["signal_probability"] is None
    scenario.rule.mode = "rolling_exact_model_v1"
    missing = inspect(scenario)
    assert missing["action"] == "buy" and missing["reason"] == "evaluation_plan_unavailable"
    assert missing["execution_authorized"] is False


def test_earliest_valid_plan_gates_buy(scenario):
    add_plan(scenario, "later", "f" * 64, scenario.now - timedelta(minutes=40))
    add_plan(scenario, "earlier", "a" * 64, scenario.now - timedelta(hours=1))
    scenario.reports.append(signal_report("a" * 64))
    result = inspect(scenario)
    assert result["status"] == "advice" and result["action"] == "hold"
    assert result["evaluation_plan_id"] == "a" * 64
    assert result["reason"] == "fixed_horizon_gate_not_met" and result["signal_probability"] == 0.3


@pytest.mark.parametrize(
    "status,reason,expected",
    [
        ("late", "late", "late"),
        ("model_unavailable", "offline", "model_unavailable"),
        ("unknown", "observation_incomplete", "signal_incomplete"),
    ],
)
def test_unavailable_signal_falls_back(scenario, status, reason, expected):
    add_plan(scenario, "event", "a" * 64, scenario.now - timedelta(hours=1))
    scenario.reports.append(signal_report("a" * 64, status=status, reason=reason))
    result = inspect(scenario)
    assert result["status"] == "advice" and result["action"] == "buy"
    assert result["reason"] == expected and result["signal_probability"] is None


def test_contradictory_signal_or_forecast_is_unknown(scenario):
    add_plan(scenario, "event", "a" * 64, scenario.now - timedelta(hours=1))
    scenario.reports.append(signal_report("f" * 64))
    assert inspect(scenario)["status"] == "unknown"
    scenario.reports.clear()
    scenario.linked["authenticated_timing_score_eligibility"] = "unknown"
    assert inspect(scenario)["status"] == "unknown"


def test_equal_observations_choose_lowest_evaluation_id(scenario):
    observed = scenario.now - timedelta(hours=1)
    add_plan(scenario, "first", "f" * 64, observed)
    add_plan(scenario, "second", "a" * 64, observed)
    scenario.reports.append(signal_report("a" * 64, probability=0.8))
    result = inspect(scenario)
    assert result["status"] == "advice" and result["action"] == "buy"
    assert result["evaluation_plan_id"] == "a" * 64
    assert result["reason"] == "fixed_horizon_gate_met"


def test_plan_at_or_after_information_cutoff_is_unavailable(scenario):
    add_plan(scenario, "event", "a" * 64, scenario.forecast.information_cutoff)
    result = inspect(scenario)
    assert result["status"] == "advice" and result["action"] == "buy"
    assert result["reason"] == "evaluation_plan_unavailable"


def test_changed_evaluation_implementation_is_not_treated_as_no_signal(scenario, monkeypatch):
    monkeypatch.setattr(rolling.signals, "_source_identity", lambda: {"changed": True})
    result = inspect(scenario)
    assert result["status"] == "unknown"
    assert "implementation changed" in result["detail"]


def test_first_plan_failure_does_not_select_later_plan(scenario, monkeypatch):
    add_plan(scenario, "earlier", "a" * 64, scenario.now - timedelta(hours=1))
    add_plan(scenario, "later", "f" * 64, scenario.now - timedelta(minutes=40))
    original = rolling.signals._binding
    checked = []

    def binding(*args):
        checked.append(args[1])
        if args[1] == "a" * 64:
            raise ValueError("synthetic corrupted plan")
        return original(*args)

    monkeypatch.setattr(rolling.signals, "_binding", binding)
    result = inspect(scenario)
    assert result["status"] == "unknown"
    assert checked == ["a" * 64]


def test_nav_sell_does_not_require_model_signal(scenario):
    scenario.forecast.p_up = 0.2
    result = inspect(scenario)
    assert result["status"] == "advice" and result["action"] == "sell"
    assert result["reason"] == "nav_action_not_buy"


def test_signal_change_during_inspection_is_unknown(scenario, monkeypatch):
    add_plan(scenario, "event", "a" * 64, scenario.now - timedelta(hours=1))
    calls = 0

    def read(*_args):
        nonlocal calls
        calls += 1
        return [signal_report("a" * 64, probability=0.8 if calls == 1 else 0.2)]

    monkeypatch.setattr(rolling.signals, "read_evaluation_signals", read)
    result = inspect(scenario)
    assert result["status"] == "unknown"
    assert "signal changed" in result["detail"]


def test_baseline_action_is_frozen_and_retried_without_replacement(scenario):
    result = rolling.freeze_rolling_action(
        scenario.session, plan_id="plan", intent_id="intent", prediction_id="prediction"
    )
    assert result["status"] == "recorded"
    assert result["event"]["identity"]["action"]["reason"] == "evaluation_plan_unavailable"
    assert result["event"]["identity"]["action"]["action"] == "buy"
    assert result["legacy_exclusion"] == "ledger_observation_only"
    add_plan(scenario, "later", "a" * 64, scenario.now - timedelta(hours=1))
    scenario.reports.append(signal_report("a" * 64))
    scenario.session.clock = lambda: scenario.now + timedelta(days=1)
    again = rolling.freeze_rolling_action(
        scenario.session, plan_id="plan", intent_id="intent", prediction_id="prediction"
    )
    assert again["status"] == "recorded"
    assert again["event"] == result["event"]
    assert len(scenario.ledger._read(rolling._EVENTS)) == 1


def test_interrupted_action_does_not_create_a_replacement(scenario, monkeypatch):
    original = scenario.ledger._append

    def interrupted(name, row):
        result = original(name, row)
        if name == rolling._EVENTS:
            raise OSError("synthetic interruption")
        return result

    monkeypatch.setattr(scenario.ledger, "_append", interrupted)
    first = rolling.freeze_rolling_action(
        scenario.session, plan_id="plan", intent_id="intent", prediction_id="prediction"
    )
    assert first["status"] == "unknown"
    monkeypatch.setattr(scenario.ledger, "_append", original)
    second = rolling.freeze_rolling_action(
        scenario.session, plan_id="plan", intent_id="intent", prediction_id="prediction"
    )
    assert second["status"] == "unknown"
    assert second["reason"] == "rolling_action_incomplete"
    assert len(scenario.ledger._read(rolling._EVENTS)) == 1


def test_sync_failure_fresh_review_is_current_and_never_backdated(scenario, monkeypatch):
    original_sync = rolling.proofs._sync
    original_append = scenario.ledger._append

    def sync(ledger, name, check):
        original_sync(ledger, name, check)
        if name == rolling._FINALS + "_sync_observations":
            raise OSError("synthetic final sync failure")

    def append(name, row):
        if name == rolling._FINALS + "_uncertainties":
            raise OSError("synthetic uncertainty failure")
        return original_append(name, row)

    monkeypatch.setattr(rolling.proofs, "_sync", sync)
    monkeypatch.setattr(scenario.ledger, "_append", append)
    first = rolling.freeze_rolling_action(
        scenario.session, plan_id="plan", intent_id="intent", prediction_id="prediction"
    )
    assert first["status"] == "unknown"
    assert len(scenario.ledger._read(rolling._FINALS + "_sync_observations")) == 1
    monkeypatch.setattr(rolling.proofs, "_sync", original_sync)
    monkeypatch.setattr(scenario.ledger, "_append", original_append)
    action_id = scenario.ledger._read(rolling._EVENTS)[0]["record_id"]
    reviewed = rolling.read_frozen_rolling_action(scenario.session, action_id)
    assert reviewed["status"] == "recorded"
    assert reviewed["original_completion_authentication"] == "unknown"
    assert reviewed["fresh_reviewed_at"] == scenario.now.isoformat()
    scenario.session.clock = lambda: scenario.now + timedelta(days=1)
    late = rolling.read_frozen_rolling_action(scenario.session, action_id)
    assert late["status"] == "unknown"
    assert late["reason"] == "rolling_action_completion_unverified"
    assert len(scenario.ledger._read(rolling._EVENTS)) == 1


def test_fresh_review_rejects_changed_action(scenario):
    result = rolling.freeze_rolling_action(
        scenario.session, plan_id="plan", intent_id="intent", prediction_id="prediction"
    )
    assert result["status"] == "recorded"
    rolling._COMPLETED.clear()
    scenario.forecast.p_up = 0.2
    reviewed = rolling.read_frozen_rolling_action(scenario.session, result["event"]["record_id"])
    assert reviewed["status"] == "unknown"


def test_legacy_frozen_advice_blocks_new_rolling_action(scenario, monkeypatch):
    legacy = {"event": {"advice": {"fund_code": "001", "execution_date": "2026-11-04"}}}
    monkeypatch.setattr(rolling.old_advice, "_records", lambda *_: (legacy, {}, {}))
    result = rolling.freeze_rolling_action(
        scenario.session, plan_id="plan", intent_id="intent", prediction_id="prediction"
    )
    assert result["status"] == "unknown" and "legacy advice" in result["detail"]
    assert not scenario.ledger._read(rolling._EVENTS)


@pytest.mark.parametrize("restart", [False, True])
def test_later_signal_does_not_rewrite_frozen_baseline(scenario, restart):
    add_plan(scenario, "event", "a" * 64, scenario.now - timedelta(hours=1))
    frozen = rolling.freeze_rolling_action(
        scenario.session, plan_id="plan", intent_id="intent", prediction_id="prediction"
    )
    assert frozen["status"] == "recorded"
    assert frozen["event"]["identity"]["action"]["reason"] == "signal_not_generated"
    later = signal_report("a" * 64, probability=0.2)
    later["opportunity"]["recorded_at"] = (scenario.now + timedelta(minutes=1)).isoformat()
    scenario.reports.append(later)
    scenario.session.clock = lambda: scenario.now + timedelta(minutes=2)
    if restart:
        rolling._COMPLETED.clear()
    verified = rolling.revalidate_frozen_rolling_action(
        scenario.session, frozen["event"]["record_id"]
    )
    assert verified["status"] == "recorded"
    assert verified["event"]["identity"]["action"]["action"] == "buy"


@pytest.mark.parametrize("restart", [False, True])
def test_preexisting_signal_cannot_be_omitted_from_frozen_baseline(scenario, restart):
    add_plan(scenario, "event", "a" * 64, scenario.now - timedelta(hours=1))
    frozen = rolling.freeze_rolling_action(
        scenario.session, plan_id="plan", intent_id="intent", prediction_id="prediction"
    )
    assert frozen["status"] == "recorded"
    prior = signal_report("a" * 64, probability=0.2)
    prior["opportunity"]["recorded_at"] = (scenario.now - timedelta(minutes=1)).isoformat()
    scenario.reports.append(prior)
    if restart:
        rolling._COMPLETED.clear()
    verified = rolling.revalidate_frozen_rolling_action(
        scenario.session, frozen["event"]["record_id"]
    )
    assert verified["status"] == "unknown"
    if not restart:
        assert "preexisting signal" in verified["detail"]
