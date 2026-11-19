"""用临时账本验证固定期限评价的自动冻结、复用与只读发现。"""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import date, datetime, timedelta
from threading import Event
from types import SimpleNamespace

import pytest
from test_shadow_counterfactual_evaluation_plan import registration as registration
from test_shadow_counterfactual_model_registry import prepared as prepared

from fund_research import shadow_counterfactual_evaluation_defaults as automatic
from fund_research import shadow_counterfactual_evaluation_plan as evaluations
from fund_research.live import LiveFund, LiveSettings
from fund_research.paper import FundRules


@pytest.fixture
def setup(registration, monkeypatch):
    session, _, dependencies, model = registration
    rules = FundRules(
        calendar="XSHG",
        purchase_fee_rate=0,
        redemption_fee_bands=[{"max_days": None, "fee_rate": 0}],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=2,
    )
    funds = [
        LiveFund(
            code=code,
            user_code=code,
            name=code,
            rules=rules,
            rule_sources=["fixture"],
            assumptions=[],
        )
        for code in ("000001", "000002")
    ]
    session.settings = LiveSettings(
        enabled=True,
        shadow_enabled=True,
        fund_codes=funds,
        forecast_time="20:30",
        shadow_buy_amounts={fund.code: "1000" for fund in funds},
        shadow_buy_sources={fund.code: "synthetic" for fund in funds},
    )
    session.funds = {fund.code: fund for fund in funds}
    policy = {
        "start_at": "2025-01-31T20:30:00+08:00",
        "end_date": "2025-06-30",
        "observation_cutoff": "20:45:00",
        "funds": {fund.code: {"rules": rules.model_dump(mode="json")} for fund in funds},
    }
    dependencies["plan_protocol"] = policy
    shadow_event = {
        "event_id": "shadow-event-id",
        "event_sha256": "shadow-event-hash",
        "identity": {"policy": policy, "configuration": {}},
    }
    confirmation = {
        "confirmation_sha256": dependencies["plan_confirmation_sha256"],
        "confirmed_at": dependencies["plan_completed_at"],
    }
    shadow = {
        "plan_id": "a" * 64,
        "protocol": policy,
        "timing_status": "before_start",
        "current_configuration_status": "matching",
        "current_source_status": "matching",
    }
    monkeypatch.setattr(
        automatic.shadow_plans,
        "_records",
        lambda *_args, **_kwargs: (
            {"a" * 64: shadow_event},
            {"shadow-event-id": {}},
            {"shadow-event-id": confirmation},
        ),
    )
    monkeypatch.setattr(automatic.shadow_plans, "read_plan", lambda *_args: deepcopy(shadow))
    monkeypatch.setattr(
        automatic.shadow_plans,
        "parse_protocol",
        lambda value: SimpleNamespace(
            start_at=datetime.fromisoformat(value["start_at"]),
            end_date=date.fromisoformat(value["end_date"]),
        ),
    )
    monkeypatch.setattr(
        automatic.loader,
        "inspect_counterfactual_model",
        lambda *_args: {
            "status": "available",
            "event_id": model["event_id"],
            "plan_id": "a" * 64,
            "model_sha256": model["model_sha256"],
            "model_completed_at": dependencies["model_completed_at"],
        },
    )
    return session, dependencies, model, shadow_event


def test_future_window_model_selection_and_active_reuse(setup, monkeypatch):
    session, _, model, _ = setup
    first = automatic.prepare_default_future_evaluation(
        session, defaults={"window_days": 60, "minimum_lead_minutes": 30}
    )
    assert first["status"] == "ready", first
    assert first["selection"] == "latest_completed_available_then_model_id_desc"
    protocol = first["evaluation"]["event"]["identity"]["protocol"]
    assert protocol["start_at"] == "2025-02-05T20:30:00+08:00"
    assert protocol["end_target_date"] == "2025-04-05"
    assert protocol["model_id"] == model["model_id"]
    assert not first["window_truncated_by_shadow_end"]
    assert datetime.fromisoformat(
        first["evaluation"]["finalization_sync_observation"]["observed_at"]
    ) < datetime.fromisoformat(protocol["start_at"])
    monkeypatch.setattr(
        automatic,
        "_model_candidates",
        lambda *_: (_ for _ in ()).throw(AssertionError("active model selection")),
    )
    session.settings = session.settings.model_copy(update={"forecast_time": "21:00"})
    second = automatic.prepare_default_future_evaluation(
        session, defaults={"window_days": 10, "minimum_lead_minutes": 90}
    )
    assert second["status"] == "ready" and second["reused"]
    assert second["evaluation_plan_id"] == first["evaluation_plan_id"]
    assert len(session.ledger._read(evaluations._EVENTS)) == 1


def test_short_remaining_shadow_window_is_explicit(setup):
    session, dependencies, _, shadow_event = setup
    shadow_event["identity"]["policy"]["end_date"] = "2025-02-08"
    dependencies["plan_protocol"]["end_date"] = "2025-02-08"
    result = automatic.prepare_default_future_evaluation(
        session, defaults={"window_days": 60, "minimum_lead_minutes": 30}
    )
    assert result["status"] == "ready", result
    assert result["window_truncated_by_shadow_end"]
    assert result["evaluation"]["event"]["identity"]["protocol"]["end_target_date"] == "2025-02-08"


def test_missing_model_and_disabled_settings_do_not_create_plan(setup, monkeypatch):
    session, _, _, _ = setup
    monkeypatch.setattr(automatic.models, "_records", lambda *_args: ({}, {}, {}, {}, set()))
    assert (
        automatic.prepare_default_future_evaluation(
            session, defaults={"window_days": 60, "minimum_lead_minutes": 30}
        )["reason"]
        == "eligible_model_or_shadow_plan_unavailable"
    )
    session.settings = session.settings.model_copy(update={"enabled": False})
    assert (
        automatic.prepare_default_future_evaluation(
            session, defaults={"window_days": 60, "minimum_lead_minutes": 30}
        )["reason"]
        == "shadow_configuration_disabled"
    )
    assert session.ledger._read(evaluations._EVENTS) == []


def test_missing_shadow_plan_or_no_remaining_open_target_waits(setup, monkeypatch):
    session, dependencies, _, shadow_event = setup
    original = automatic.shadow_plans._records
    monkeypatch.setattr(automatic.shadow_plans, "_records", lambda *_args: ({}, {}, {}))
    missing = automatic.prepare_default_future_evaluation(
        session, defaults={"window_days": 60, "minimum_lead_minutes": 30}
    )
    assert missing["reason"] == "eligible_model_or_shadow_plan_unavailable"
    monkeypatch.setattr(automatic.shadow_plans, "_records", original)
    shadow_event["identity"]["policy"]["end_date"] = "2025-02-05"
    dependencies["plan_protocol"]["end_date"] = "2025-02-05"
    short = automatic.prepare_default_future_evaluation(
        session, defaults={"window_days": 60, "minimum_lead_minutes": 30}
    )
    assert short["reason"] == "shadow_window_too_short"
    assert not session.ledger._read(evaluations._EVENTS)


def test_clock_rollback_before_registration_does_not_freeze_plan(setup):
    session, *_ = setup
    anchor = session.clock()
    ticks = []

    def backward():
        ticks.append(True)
        return anchor if len(ticks) == 1 else anchor - timedelta(seconds=1)

    session.clock = backward
    result = automatic.prepare_default_future_evaluation(
        session, defaults={"window_days": 60, "minimum_lead_minutes": 30}
    )
    assert result == {"status": "unknown", "reason": "automatic_clock_moved_backwards"}
    assert not session.ledger._read(evaluations._EVENTS)


def test_model_selection_uses_latest_completion_then_id(setup, monkeypatch):
    session, _, model, shadow = setup
    now = automatic._instant(session.clock())
    earlier, later = deepcopy(model), deepcopy(model)
    earlier.update(event_id="first", model_id="1" * 64)
    later.update(event_id="second", model_id="2" * 64)
    first_completion = {"observed_at": (now - timedelta(seconds=1)).isoformat()}
    second_completion = {"observed_at": now.isoformat()}
    monkeypatch.setattr(
        automatic.models,
        "_records",
        lambda *_: (
            {"first": earlier, "second": later},
            {"first": {}, "second": {}},
            {"first": {}, "second": {}},
            {"first": first_completion, "second": second_completion},
            set(),
        ),
    )
    monkeypatch.setattr(
        automatic.loader,
        "inspect_counterfactual_model",
        lambda _session, mid: {
            "status": "available",
            "event_id": "first" if mid == earlier["model_id"] else "second",
            "plan_id": "a" * 64,
            "model_sha256": model["model_sha256"],
            "model_completed_at": first_completion["observed_at"]
            if mid == earlier["model_id"]
            else second_completion["observed_at"],
        },
    )
    chosen = automatic._model_candidates(
        session, {"a" * 64: shadow}, {"shadow-event-id": {}}, {"shadow-event-id": {}}, now
    )
    assert chosen[0]["model_id"] == later["model_id"]
    first_completion["observed_at"] = second_completion["observed_at"]
    chosen = automatic._model_candidates(
        session,
        {"a" * 64: shadow},
        {"shadow-event-id": {}},
        {"shadow-event-id": {}},
        now,
    )
    assert chosen[0]["model_id"] == later["model_id"]
    inspect = automatic.loader.inspect_counterfactual_model
    monkeypatch.setattr(
        automatic.loader,
        "inspect_counterfactual_model",
        lambda current, mid: (
            {"status": "unavailable", "reason": "synthetic"}
            if mid == later["model_id"]
            else inspect(current, mid)
        ),
    )
    chosen = automatic._model_candidates(
        session,
        {"a" * 64: shadow},
        {"shadow-event-id": {}},
        {"shadow-event-id": {}},
        now,
    )
    assert chosen[0]["model_id"] == earlier["model_id"]


def test_interrupted_registration_is_discoverable_and_recovers_before_start(setup, monkeypatch):
    session, _, _, _ = setup
    sync = evaluations.registry._sync

    def interrupted(ledger, name, check):
        if name == evaluations._RECEIPTS:
            raise OSError("synthetic receipt interruption")
        return sync(ledger, name, check)

    monkeypatch.setattr(evaluations.registry, "_sync", interrupted)
    result = automatic.prepare_default_future_evaluation(
        session, defaults={"window_days": 60, "minimum_lead_minutes": 30}
    )
    assert result["status"] == "unknown"
    found = automatic.discover_future_evaluation_plans(session)
    assert found["plans"][0]["status"] == "unknown"
    identity = found["plans"][0]["evaluation_plan_id"]
    monkeypatch.setattr(evaluations.registry, "_sync", sync)
    recovered = automatic.prepare_default_future_evaluation(
        session, defaults={"window_days": 10, "minimum_lead_minutes": 30}
    )
    assert recovered["status"] == "ready" and recovered["reused"]
    assert recovered["evaluation_plan_id"] == identity
    assert automatic.discover_future_evaluation_plans(session)["plans"][0]["status"] == "registered"


def test_concurrent_preparation_reuses_one_frozen_plan(setup, monkeypatch):
    session, *_ = setup
    entered, release, second_started = Event(), Event(), Event()
    original = evaluations.register_future_evaluation

    def delayed(*args):
        entered.set()
        assert release.wait(timeout=10)
        return original(*args)

    def prepare(second=False):
        if second:
            second_started.set()
        return automatic.prepare_default_future_evaluation(
            session, defaults={"window_days": 60, "minimum_lead_minutes": 30}
        )

    monkeypatch.setattr(evaluations, "register_future_evaluation", delayed)
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(prepare)
        try:
            assert entered.wait(timeout=10)
            second = executor.submit(prepare, True)
            assert second_started.wait(timeout=10)
        finally:
            release.set()
        first_result, second_result = first.result(timeout=20), second.result(timeout=20)
    assert first_result["status"] == second_result["status"] == "ready"
    assert first_result["evaluation_plan_id"] == second_result["evaluation_plan_id"]
    assert not first_result["reused"] and second_result["reused"]
    assert len(session.ledger._read(evaluations._EVENTS)) == 1


def test_interrupted_registration_cannot_recover_after_start(setup, monkeypatch):
    session, _, _, _ = setup
    sync = evaluations.registry._sync

    def interrupted(ledger, name, check):
        if name == evaluations._RECEIPTS:
            raise OSError("synthetic interruption")
        return sync(ledger, name, check)

    monkeypatch.setattr(evaluations.registry, "_sync", interrupted)
    assert (
        automatic.prepare_default_future_evaluation(
            session, defaults={"window_days": 60, "minimum_lead_minutes": 30}
        )["status"]
        == "unknown"
    )
    event = session.ledger._read(evaluations._EVENTS)[0]
    session.clock = lambda: (
        datetime.fromisoformat(event["identity"]["protocol"]["start_at"]) + timedelta(seconds=1)
    )
    monkeypatch.setattr(evaluations.registry, "_sync", sync)
    result = automatic.prepare_default_future_evaluation(
        session, defaults={"window_days": 60, "minimum_lead_minutes": 30}
    )
    assert result["status"] == "unknown" and result["evaluation_plan_id"] == event["plan_id"]
    assert not session.ledger._read(evaluations._FINALIZATIONS)


def test_read_only_discovery_keeps_ids_when_plan_proofs_corrupt(setup):
    session, *_ = setup
    result = automatic.prepare_default_future_evaluation(
        session, defaults={"window_days": 60, "minimum_lead_minutes": 30}
    )
    assert result["status"] == "ready"
    path = session.ledger.root / f"{evaluations._SYNC_OBSERVATIONS}.jsonl"
    path.write_text("{}\n")
    before = {p.name: p.read_bytes() for p in session.ledger.root.glob("*.jsonl")}
    found = automatic.discover_future_evaluation_plans(session)
    assert found["status"] == "unknown"
    assert found["plans"][0]["evaluation_plan_id"] == result["evaluation_plan_id"]
    assert found["plans"][0]["status"] == "unknown"
    assert {p.name: p.read_bytes() for p in session.ledger.root.glob("*.jsonl")} == before


def test_automatic_rotates_after_last_eligible_target_before_calendar_end(setup):
    from zoneinfo import ZoneInfo

    session, _, _, _ = setup
    defaults = {"window_days": 60, "minimum_lead_minutes": 30}
    first = automatic.prepare_default_future_evaluation(session, defaults=defaults)
    assert first["status"] == "ready", first
    assert first["evaluation"]["event"]["identity"]["protocol"]["end_target_date"] == "2025-04-05"
    session.clock = lambda: datetime(2025, 4, 3, 19, 0, tzinfo=ZoneInfo("Asia/Shanghai"))
    second = automatic.prepare_default_future_evaluation(session, defaults=defaults)
    assert second["status"] == "ready", second
    assert second["reused"] is False
    assert second["evaluation_plan_id"] != first["evaluation_plan_id"]
    records = session.ledger._read(evaluations._EVENTS)
    assert len(records) == 2
    first_window = records[0]["identity"]["protocol"]
    second_window = records[1]["identity"]["protocol"]
    first_rules = records[0]["identity"]["dependencies"]["plan_protocol"]
    second_rules = records[1]["identity"]["dependencies"]["plan_protocol"]
    assert not evaluations._overlap(first_window, second_window, first_rules, second_rules)
    history = automatic.discover_future_evaluation_plans(session)
    by_id = {row["evaluation_plan_id"]: row for row in history["plans"]}
    assert by_id[first["evaluation_plan_id"]]["window_status"] == "ended"
    assert by_id[second["evaluation_plan_id"]]["window_status"] == "scheduled"
