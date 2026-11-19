"""固定期限未来评价协议的离线事前登记测试。"""

import json
from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
from test_shadow_counterfactual_model_registry import prepared as prepared
from test_shadow_counterfactual_model_registry import publish

from fund_research import paired_portfolio_protocol as directories
from fund_research import shadow_counterfactual_evaluation_plan as evaluation

_DEPENDENCIES = evaluation._dependencies


@pytest.fixture
def registration(prepared, monkeypatch):
    session, _ = prepared
    published = publish(prepared)
    model = published["event"]
    complete = published["completion"]
    shadow_event = {
        "event_id": "shadow-event-id",
        "event_sha256": "shadow-event-hash",
        "identity": {"policy": {}, "configuration": {}},
    }
    shadow_confirmation = {
        "confirmation_sha256": "shadow-confirmation-hash",
        "confirmed_at": complete["observed_at"],
    }
    dependency = {
        "plan_event_sha256": shadow_event["event_sha256"],
        "plan_confirmation_sha256": shadow_confirmation["confirmation_sha256"],
        "plan_completion_sha256": shadow_confirmation["confirmation_sha256"],
        "plan_completed_at": shadow_confirmation["confirmed_at"],
        "model_event_id": model["event_id"],
        "model_sha256": model["model_sha256"],
        "model_completion_sha256": complete["completion_sha256"],
        "model_completed_at": complete["observed_at"],
        "baseline": {"probability": 0.5},
    }
    request = {
        "plan_id": "a" * 64,
        "model_id": model["model_id"],
        "start_at": "2025-02-03T00:00:00+08:00",
        "end_target_date": "2025-02-20",
    }
    monkeypatch.setattr(evaluation, "_dependencies", lambda *_: deepcopy(dependency))
    monkeypatch.setattr(
        evaluation.plans,
        "_records",
        lambda *args, **kwargs: (
            {"a" * 64: shadow_event},
            {},
            {shadow_event["event_id"]: shadow_confirmation},
        ),
    )
    monkeypatch.setattr(evaluation.plans, "_verify_bound_records", lambda *args: None)
    monkeypatch.setattr(evaluation.plans, "_configuration", lambda *args: {})
    monkeypatch.setattr(evaluation.plans, "_automatic", lambda *args: False)
    return session, request, dependency, model


def test_baseline_weights_dates_and_cutoff_strictly():
    rows = [
        dict(
            case_id="a",
            target_nav_date="2024-01-01",
            label=1,
            label_available_at="2024-01-03T00:00:00Z",
        ),
        dict(
            case_id="b",
            target_nav_date="2024-01-01",
            label=0,
            label_available_at="2024-01-03T00:00:00Z",
        ),
        dict(
            case_id="c",
            target_nav_date="2024-01-02",
            label=1,
            label_available_at="2024-01-03T00:00:00Z",
        ),
    ]
    assert evaluation._baseline(rows, datetime(2024, 1, 4, tzinfo=timezone.utc))[
        "probability"
    ] == pytest.approx(0.75)
    with pytest.raises(ValueError):
        evaluation._baseline(rows, datetime(2024, 1, 3, tzinfo=timezone.utc))


def test_register_idempotent_with_future_completion(registration):
    session, request, _, _ = registration
    first = evaluation.register_future_evaluation(session, request)
    assert first["status"] == "registered", first
    assert first["completion"]["receipt_sha256"] == first["receipt"]["receipt_sha256"]
    assert first["completion"]["observed_at"] < first["event"]["identity"]["protocol"]["start_at"]
    again = evaluation.register_future_evaluation(session, request)
    assert again["status"] == "registered"
    assert again["created"] is False
    assert again["event"] == first["event"]
    assert len(session.ledger._read(evaluation._EVENTS)) == 1
    replayed = evaluation.read_future_evaluation(session, first["event"]["plan_id"])
    assert replayed["status"] == "registered"
    assert replayed["completion"] == first["completion"]


def test_missing_model_and_past_start_are_waiting(registration, monkeypatch):
    session, request, _, _ = registration
    monkeypatch.setattr(
        evaluation,
        "_dependencies",
        lambda *_: (_ for _ in ()).throw(ValueError("model unavailable")),
    )
    result = evaluation.register_future_evaluation(session, request)
    assert result["status"] == "waiting"
    assert session.ledger._read(evaluation._EVENTS) == []


def test_original_plan_rules_and_model_samples_form_baseline(registration, monkeypatch):
    session, request, _, model = registration
    policy = SimpleNamespace(
        start_at=datetime(2025, 2, 1, tzinfo=timezone.utc),
        end_date=date(2025, 2, 20),
        observation_cutoff=datetime.strptime("20:30", "%H:%M").time(),
        funds={"003096": SimpleNamespace(rules=SimpleNamespace(subscription_allowed=True))},
    )
    frozen_policy = {"fund_rules": "frozen"}
    monkeypatch.setattr(
        evaluation.plans,
        "read_plan",
        lambda *_: {
            "timing_status": "before_start",
            "current_configuration_status": "matching",
            "current_source_status": "matching",
            "protocol": frozen_policy,
            "event_sha256": "plan-hash",
            "confirmation": {
                "confirmation_sha256": "confirmation-hash",
                "confirmed_at": "2025-02-01T00:00:00Z",
            },
        },
    )
    monkeypatch.setattr(evaluation.plans, "parse_protocol", lambda *_: policy)
    monkeypatch.setattr(
        evaluation.model_load,
        "inspect_counterfactual_model",
        lambda *_: {
            "status": "available",
            "plan_id": "a" * 64,
            "model_completed_at": "2025-02-01T00:00:00Z",
            "model_sha256": model["model_sha256"],
        },
    )
    monkeypatch.setattr(evaluation, "_session", lambda day, rules: day.weekday() < 5)
    monkeypatch.setattr(
        evaluation, "_offset", lambda day, count, rules: day + timedelta(days=count)
    )
    dependency = _DEPENDENCIES(session, evaluation.FutureEvaluationProtocol.model_validate(request))
    assert dependency["plan_protocol"] == frozen_policy
    assert dependency["first_target_date"] == "2025-02-04"
    assert dependency["baseline"]["probability"] == pytest.approx(0.5)
    assert dependency["model_event_id"] == model["event_id"]


def test_changed_frozen_dependency_never_creates_parallel_plan(registration, monkeypatch):
    session, request, dependency, _ = registration
    assert evaluation.register_future_evaluation(session, request)["status"] == "registered"
    changed = deepcopy(dependency)
    changed["baseline"]["probability"] = 0.4
    monkeypatch.setattr(evaluation, "_dependencies", lambda *_: changed)
    assert evaluation.register_future_evaluation(session, request) == {
        "status": "unknown",
        "reason": "frozen_evaluation_dependencies_changed",
    }
    assert len(session.ledger._read(evaluation._EVENTS)) == 1
    plan_id = session.ledger._read(evaluation._EVENTS)[0]["plan_id"]
    assert (
        evaluation.read_future_evaluation(session, plan_id)["reason"]
        == "evaluation_dependencies_changed"
    )


def test_confirmation_interrupted_has_no_completion(registration, monkeypatch):
    session, request, _, _ = registration
    original = evaluation.registry._sync

    def interrupted(ledger, name, check):
        if name == evaluation._RECEIPTS:
            raise OSError("synthetic receipt failure")
        return original(ledger, name, check)

    monkeypatch.setattr(evaluation.registry, "_sync", interrupted)
    result = evaluation.register_future_evaluation(session, request)
    assert result["status"] == "unknown"
    assert session.ledger._read(evaluation._COMPLETIONS) == []
    monkeypatch.setattr(evaluation.registry, "_sync", original)
    recovered = evaluation.register_future_evaluation(session, request)
    assert recovered["status"] == "registered" and recovered["created"] is False


def test_dependency_change_before_completion_is_unknown(registration, monkeypatch):
    session, request, _, _ = registration
    original = evaluation.registry._sync

    def changed(ledger, name, check):
        original(ledger, name, check)
        if name == evaluation._RECEIPTS:
            monkeypatch.setattr(evaluation.plans, "_configuration", lambda *args: {"changed": True})

    monkeypatch.setattr(evaluation.registry, "_sync", changed)
    assert evaluation.register_future_evaluation(session, request)["status"] == "unknown"
    assert session.ledger._read(evaluation._COMPLETIONS) == []


def test_start_crossed_after_completion_stays_unknown(registration, monkeypatch):
    session, request, _, _ = registration
    old_clock, original = session.clock, evaluation.registry._sync

    def cross(ledger, name, check):
        original(ledger, name, check)
        if name == evaluation._COMPLETIONS:
            session.clock = lambda: datetime(2025, 2, 3, tzinfo=timezone(timedelta(hours=8)))

    monkeypatch.setattr(evaluation.registry, "_sync", cross)
    assert evaluation.register_future_evaluation(session, request)["status"] == "unknown"
    monkeypatch.setattr(evaluation.registry, "_sync", original)
    assert evaluation.register_future_evaluation(session, request)["status"] == "unknown"
    assert (
        evaluation.read_future_evaluation(
            session, session.ledger._read(evaluation._EVENTS)[0]["plan_id"]
        )["status"]
        == "unknown"
    )
    session.clock = old_clock


def test_completion_sync_failure_cannot_be_read_as_registered(registration, monkeypatch):
    session, request, _, _ = registration
    original = evaluation.registry._sync

    def interrupted(ledger, name, check):
        if name == evaluation._COMPLETIONS:
            raise OSError("synthetic completion sync failure")
        return original(ledger, name, check)

    monkeypatch.setattr(evaluation.registry, "_sync", interrupted)
    assert evaluation.register_future_evaluation(session, request)["status"] == "unknown"
    event = session.ledger._read(evaluation._EVENTS)[0]
    assert session.ledger._read(evaluation._COMPLETIONS)
    assert not session.ledger._read(evaluation._FINALIZATIONS)
    monkeypatch.setattr(evaluation.registry, "_sync", original)
    assert evaluation.read_future_evaluation(session, event["plan_id"])["status"] == "unknown"
    recovered = evaluation.register_future_evaluation(session, request)
    assert recovered["status"] == "registered" and not recovered["created"]
    assert recovered["completion_durability_authentication"] == "unknown"
    assert recovered["independent_time_authentication"] == "unknown"


def test_interrupted_plan_cannot_be_recovered_after_start(registration, monkeypatch):
    session, request, _, _ = registration
    original = evaluation.registry._sync

    def interrupted(ledger, name, check):
        if name == evaluation._RECEIPTS:
            raise OSError("synthetic receipt interruption")
        return original(ledger, name, check)

    monkeypatch.setattr(evaluation.registry, "_sync", interrupted)
    assert evaluation.register_future_evaluation(session, request)["status"] == "unknown"
    monkeypatch.setattr(evaluation.registry, "_sync", original)
    session.clock = lambda: datetime(2025, 2, 3, tzinfo=timezone(timedelta(hours=8)))
    assert evaluation.register_future_evaluation(session, request) == {
        "status": "unknown",
        "reason": "evaluation_start_not_future",
    }
    assert not session.ledger._read(evaluation._FINALIZATIONS)


def test_finalization_persistence_is_explicitly_unknown(registration, monkeypatch):
    session, request, _, _ = registration
    original = evaluation.registry._sync

    def interrupted(ledger, name, check):
        if name == evaluation._FINALIZATIONS:
            raise OSError("synthetic final sync failure")
        return original(ledger, name, check)

    monkeypatch.setattr(evaluation.registry, "_sync", interrupted)
    assert evaluation.register_future_evaluation(session, request)["status"] == "unknown"
    event = session.ledger._read(evaluation._EVENTS)[0]
    monkeypatch.setattr(evaluation.registry, "_sync", original)
    status = evaluation.read_future_evaluation(session, event["plan_id"])
    assert status["status"] == "unknown"
    assert not session.ledger._read(evaluation._SYNC_OBSERVATIONS)
    status = evaluation.register_future_evaluation(session, request)
    assert status["status"] == "registered"
    assert status["completion_durability_authentication"] == "unknown"
    assert status["independent_time_authentication"] == "unknown"


def test_finalization_sync_crossing_start_cannot_be_recovered(registration, monkeypatch):
    session, request, _, _ = registration
    original = evaluation.registry._sync

    def slow_sync(ledger, name, check):
        original(ledger, name, check)
        if name == evaluation._FINALIZATIONS:
            session.clock = lambda: datetime(2025, 2, 3, tzinfo=timezone(timedelta(hours=8)))

    monkeypatch.setattr(evaluation.registry, "_sync", slow_sync)
    result = evaluation.register_future_evaluation(session, request)
    assert result == {"status": "unknown", "reason": "finalization_sync_not_before_start"}
    event = session.ledger._read(evaluation._EVENTS)[0]
    assert session.ledger._read(evaluation._FINALIZATIONS)
    assert not session.ledger._read(evaluation._SYNC_OBSERVATIONS)
    monkeypatch.setattr(evaluation.registry, "_sync", original)
    assert evaluation.read_future_evaluation(session, event["plan_id"])["status"] == "unknown"
    assert evaluation.register_future_evaluation(session, request)["status"] == "unknown"
    assert not session.ledger._read(evaluation._SYNC_OBSERVATIONS)


def test_registration_rejects_backwards_clock_before_event(registration):
    session, request, _, _ = registration
    original = session.clock
    anchor = original()
    ticks = []

    def clock():
        ticks.append(True)
        return anchor + timedelta(seconds=1) if len(ticks) == 1 else anchor

    session.clock = clock
    result = evaluation.register_future_evaluation(session, request)
    assert result == {"status": "waiting", "reason": "evaluation_dependency_time_invalid"}
    assert not session.ledger._read(evaluation._EVENTS)


def test_read_rejects_rehashed_event_earlier_than_dependency_completion(registration):
    session, request, _, _ = registration
    registered = evaluation.register_future_evaluation(session, request)
    event = deepcopy(registered["event"])
    receipt = deepcopy(registered["receipt"])
    completion = deepcopy(registered["completion"])
    finalization = deepcopy(registered["finalization"])
    sync = deepcopy(registered["finalization_sync_observation"])
    event["identity"]["dependencies"]["model_completed_at"] = (
        evaluation._instant(event["recorded_at"]) + timedelta(seconds=1)
    ).isoformat()
    event["plan_id"] = directories._digest(event["identity"])
    event["event_sha256"] = directories._digest(
        {k: v for k, v in event.items() if k != "event_sha256"}
    )
    receipt["event_sha256"] = event["event_sha256"]
    receipt["receipt_sha256"] = directories._digest(
        {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    )
    completion["event_sha256"] = event["event_sha256"]
    completion["receipt_sha256"] = receipt["receipt_sha256"]
    completion["completion_sha256"] = directories._digest(
        {k: v for k, v in completion.items() if k != "completion_sha256"}
    )
    finalization["event_sha256"] = event["event_sha256"]
    finalization["completion_sha256"] = completion["completion_sha256"]
    finalization["finalization_sha256"] = directories._digest(
        {k: v for k, v in finalization.items() if k != "finalization_sha256"}
    )
    sync["event_sha256"] = event["event_sha256"]
    sync["finalization_sha256"] = finalization["finalization_sha256"]
    sync["observation_sha256"] = directories._digest(
        {k: v for k, v in sync.items() if k != "observation_sha256"}
    )
    for name, value in (
        (evaluation._EVENTS, event),
        (evaluation._RECEIPTS, receipt),
        (evaluation._COMPLETIONS, completion),
        (evaluation._FINALIZATIONS, finalization),
        (evaluation._SYNC_OBSERVATIONS, sync),
    ):
        (session.ledger.root / f"{name}.jsonl").write_text(json.dumps(value) + "\n")
    status = evaluation.read_future_evaluation(session, event["plan_id"])
    assert status["status"] == "unknown"


def test_changed_full_dependencies_after_event_never_finalizes(registration, monkeypatch):
    session, request, dependency, _ = registration
    current = [deepcopy(dependency)]
    original = evaluation.registry._sync
    monkeypatch.setattr(evaluation, "_dependencies", lambda *_: deepcopy(current[0]))

    def changed(ledger, name, check):
        original(ledger, name, check)
        if name == evaluation._EVENTS:
            current[0]["baseline"]["probability"] = 0.4

    monkeypatch.setattr(evaluation.registry, "_sync", changed)
    result = evaluation.register_future_evaluation(session, request)
    assert result == {"status": "unknown", "reason": "evaluation_dependencies_changed"}
    assert not session.ledger._read(evaluation._FINALIZATIONS)


def test_overlapping_window_blocked_and_history_conflicts_unknown(registration):
    session, request, _, _ = registration
    first = evaluation.register_future_evaluation(session, request)
    overlapping = {**request, "start_at": "2025-02-04T00:00:00+08:00"}
    second = evaluation.register_future_evaluation(session, overlapping)
    assert second == {"status": "waiting", "reason": "overlapping_evaluation_window"}
    assert len(session.ledger._read(evaluation._EVENTS)) == 1

    historical = deepcopy(first["event"])
    historical["event_id"] = str(uuid4())
    historical["identity"]["protocol"] = overlapping
    historical["plan_id"] = directories._digest(historical["identity"])
    historical["event_sha256"] = directories._digest(
        {k: v for k, v in historical.items() if k != "event_sha256"}
    )
    session.ledger._append(evaluation._EVENTS, historical)
    assert evaluation.read_future_evaluation(session, first["event"]["plan_id"]) == {
        "status": "unknown",
        "reason": "overlapping_evaluation_window",
    }
    assert evaluation.read_future_evaluation(session, historical["plan_id"]) == {
        "status": "unknown",
        "reason": "overlapping_evaluation_window",
    }
    assert evaluation.register_future_evaluation(session, request)["status"] == "unknown"


def test_target_overlap_uses_open_days_and_holiday_calendar():
    from fund_research.paper import FundRules

    rules = FundRules(
        calendar="XSHG",
        purchase_fee_rate=0,
        redemption_fee_bands=[{"max_days": None, "fee_rate": 0}],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=2,
    )
    shadow = {
        "observation_cutoff": "20:45:00",
        "funds": {"000001": {"rules": rules.model_dump(mode="json")}},
    }
    old = {
        "plan_id": "plan",
        "model_id": "model",
        "start_at": "2025-02-05T20:30:00+08:00",
        "end_target_date": "2025-04-05",
    }
    new = {**old, "start_at": "2025-04-03T20:30:00+08:00", "end_target_date": "2025-06-01"}
    assert not evaluation._overlap(old, new, shadow, shadow)
    assert evaluation._overlap(
        old, {**new, "start_at": "2025-04-02T20:30:00+08:00"}, shadow, shadow
    )
    # 没有历史冻结规则的旧记录保持保守判重。
    assert evaluation._overlap(old, new)
    bad_calendar = deepcopy(shadow)
    bad_calendar["funds"]["000001"]["rules"]["calendar"] = "unknown-calendar"
    assert evaluation._overlap(old, new, bad_calendar, bad_calendar)


def test_mixed_exchange_calendars_preserve_actual_overlapping_fund():
    from fund_research.paper import FundRules

    def rules(calendar):
        return FundRules(
            calendar=calendar,
            purchase_fee_rate=0,
            redemption_fee_bands=[{"max_days": None, "fee_rate": 0}],
            confirmation_sessions=1,
            redemption_available_sessions=1,
            redemption_payment_sessions=2,
        ).model_dump(mode="json")

    china_only = {"observation_cutoff": "20:45:00", "funds": {"000001": {"rules": rules("XSHG")}}}
    mixed = {
        "observation_cutoff": "20:45:00",
        "funds": {"000001": {"rules": rules("XSHG")}, "000002": {"rules": rules("XNYS")}},
    }
    old = {
        "plan_id": "p",
        "model_id": "m",
        "start_at": "2025-02-05T20:30:00+08:00",
        "end_target_date": "2025-04-05",
    }
    new = {**old, "start_at": "2025-04-03T20:30:00+08:00", "end_target_date": "2025-06-01"}
    assert not evaluation._overlap(old, new, china_only, china_only)
    assert evaluation._overlap(old, new, mixed, mixed)
    assert ("000002", "2025-04-04") in evaluation._target_keys(
        old, mixed
    ) & evaluation._target_keys(new, mixed)

    # 旧部分快照不能当作完整身份；保守阻断宽区间内的潜在重复。
    assert evaluation._overlap(old, new, china_only, mixed, mixed)
    assert evaluation._overlap(old, new, china_only, china_only, mixed)
    assert not evaluation._overlap(old, new, china_only, china_only, china_only)
    distant = {**new, "start_at": "2025-04-06T20:30:00+08:00"}
    assert not evaluation._overlap(old, distant, china_only, mixed, mixed)


def test_partial_historical_policy_blocks_registration_and_reads(registration, monkeypatch):
    from fund_research.paper import FundRules

    session, request, dependency, _ = registration

    def rules(calendar):
        return FundRules(
            calendar=calendar,
            purchase_fee_rate=0,
            redemption_fee_bands=[{"max_days": None, "fee_rate": 0}],
            confirmation_sessions=1,
            redemption_available_sessions=1,
            redemption_payment_sessions=2,
        ).model_dump(mode="json")

    partial = {"observation_cutoff": "20:45:00", "funds": {"000001": {"rules": rules("XSHG")}}}
    full = deepcopy(partial)
    full["funds"]["000002"] = {"rules": rules("XNYS")}
    shadow_records = deepcopy(evaluation.plans._records(session.ledger, session.clock()))
    shadow_records[0][request["plan_id"]]["identity"]["policy"] = full
    monkeypatch.setattr(evaluation.plans, "_records", lambda *_: deepcopy(shadow_records))
    old_dependency = {**dependency, "plan_protocol": partial}
    monkeypatch.setattr(evaluation, "_dependencies", lambda *_: deepcopy(old_dependency))
    old = {**request, "start_at": "2025-02-05T20:30:00+08:00", "end_target_date": "2025-04-05"}
    created = evaluation.register_future_evaluation(session, old)
    assert created["status"] == "registered", created
    full_dependency = {**dependency, "plan_protocol": full}
    monkeypatch.setattr(evaluation, "_dependencies", lambda *_: deepcopy(full_dependency))
    new = {**request, "start_at": "2025-04-03T20:30:00+08:00", "end_target_date": "2025-06-01"}
    assert evaluation.register_future_evaluation(session, new) == {
        "status": "waiting",
        "reason": "overlapping_evaluation_window",
    }
    historical = deepcopy(created["event"])
    historical["event_id"] = str(uuid4())
    historical["identity"]["protocol"] = new
    historical["identity"]["dependencies"] = full_dependency
    historical["plan_id"] = directories._digest(historical["identity"])
    historical["event_sha256"] = directories._digest(
        {k: v for k, v in historical.items() if k != "event_sha256"}
    )
    session.ledger._append(evaluation._EVENTS, historical)
    for plan_id in (created["event"]["plan_id"], historical["plan_id"]):
        assert evaluation.read_future_evaluation(session, plan_id) == {
            "status": "unknown",
            "reason": "overlapping_evaluation_window",
        }


def test_target_overlap_uses_each_fund_rules_and_cutoff():
    from fund_research.paper import FundRules

    base = {
        "calendar": "XSHG",
        "purchase_fee_rate": 0,
        "redemption_fee_bands": [{"max_days": None, "fee_rate": 0}],
        "confirmation_sessions": 1,
        "redemption_available_sessions": 1,
        "redemption_payment_sessions": 2,
    }
    open_rules = FundRules.model_validate(base)
    closed_rules = FundRules.model_validate({**base, "closed_dates": ["2025-02-12"]})
    shadow_closed = {
        "observation_cutoff": "20:45:00",
        "funds": {"000001": {"rules": closed_rules.model_dump(mode="json")}},
    }
    shadow_two = {
        "observation_cutoff": "20:45:00",
        "funds": {
            "000001": {"rules": closed_rules.model_dump(mode="json")},
            "000002": {"rules": open_rules.model_dump(mode="json")},
        },
    }
    old = {
        "plan_id": "p",
        "model_id": "m",
        "start_at": "2025-02-03T20:30:00+08:00",
        "end_target_date": "2025-02-12",
    }
    new = {**old, "start_at": "2025-02-11T20:30:00+08:00", "end_target_date": "2025-02-20"}
    assert not evaluation._overlap(old, new, shadow_closed, shadow_closed)
    assert evaluation._overlap(old, new, shadow_two, shadow_two)
    after_cutoff = {**new, "start_at": "2025-02-11T20:45:00.000001+08:00"}
    assert not evaluation._overlap(old, after_cutoff, shadow_two, shadow_two)
    assert not evaluation._overlap(old, {**new, "model_id": "another"}, shadow_two, shadow_two)
