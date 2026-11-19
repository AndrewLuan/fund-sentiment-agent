"""基金开放日预期网格及覆盖状态的离线合成测试。"""

from copy import deepcopy
from datetime import date, datetime, time, timedelta, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from filelock import FileLock
from test_provisional_candidate_selection import completed_run as completed_run
from test_shadow_counterfactual_scenario import cold_setup as cold_setup

from fund_research import shadow_counterfactual_future_coverage as coverage
from fund_research.models import Forecast


def test_grid_keeps_future_and_subscription_disabled(monkeypatch):
    protocol = SimpleNamespace(
        start_at=datetime(2024, 1, 2, tzinfo=timezone.utc), end_target_date=date(2024, 1, 5)
    )
    policy = SimpleNamespace(
        observation_cutoff=time(20, 30),
        funds={
            "003096": SimpleNamespace(rules=SimpleNamespace(subscription_allowed=True)),
            "022653": SimpleNamespace(rules=SimpleNamespace(subscription_allowed=False)),
        },
    )
    monkeypatch.setattr(coverage, "_session", lambda day, rules: day.weekday() < 5)
    monkeypatch.setattr(coverage, "_offset", lambda day, count, rules: day + timedelta(days=count))
    rows = coverage._expected(protocol, policy, datetime(2024, 1, 3, 0, 0, tzinfo=timezone.utc))
    assert len(rows) == 6
    assert sum(row["window_status"] == "due" for row in rows) == 2
    assert sum(row["window_status"] == "future" for row in rows) == 4
    assert sum(row["scope_status"] == "subscription_disabled" for row in rows) == 3


def test_window_is_due_only_after_the_cutoff(monkeypatch):
    protocol = SimpleNamespace(
        start_at=datetime(2024, 1, 2, tzinfo=timezone.utc), end_target_date=date(2024, 1, 3)
    )
    policy = SimpleNamespace(
        observation_cutoff=time(20, 30),
        funds={"003096": SimpleNamespace(rules=SimpleNamespace(subscription_allowed=True))},
    )
    monkeypatch.setattr(coverage, "_session", lambda day, rules: day.weekday() < 5)
    monkeypatch.setattr(coverage, "_offset", lambda day, count, rules: day + timedelta(days=count))
    cutoff = datetime(2024, 1, 2, 12, 30, tzinfo=timezone.utc)
    assert coverage._expected(protocol, policy, cutoff)[0]["window_status"] == "future"
    assert (
        coverage._expected(protocol, policy, cutoff + timedelta(microseconds=1))[0]["window_status"]
        == "due"
    )


def _forecast():
    return Forecast.model_validate(
        {
            "fund_code": "003096",
            "base_nav_date": "2024-01-02",
            "target_nav_date": "2024-01-03",
            "information_cutoff": "2024-01-02T10:00:00Z",
            "deadline": "2024-01-02T12:30:00Z",
            "p_up": 0.4,
            "method_id": "method",
            "evidence_ids": [],
            "sentiment_snapshot_ids": [],
            "data_snapshot_sha256": "a" * 64,
            "rationale": "test",
            "mode": "forward",
            "prediction_id": "p1",
            "issued_at": "2024-01-02T11:00:00Z",
            "late": False,
        }
    )


def test_forecast_missing_ambiguity_threshold_and_late(monkeypatch):
    prediction = _forecast()
    raw = prediction.model_dump(mode="json")
    request = prediction.model_dump(mode="json", include=set(coverage.ForecastInput.model_fields))
    snapshot = {"predictions": [raw], "intents": {"i": {"intent_id": "i", "request": request}}}
    row = {
        "fund_code": "003096",
        "target_nav_date": "2024-01-03",
        "observation_date": "2024-01-02",
        "window_cutoff": "2024-01-02T12:30:00+00:00",
    }
    policy = SimpleNamespace(
        nav_method_id="method", buy_threshold=0.5, start_at="2024-01-01T00:00:00Z"
    )
    protocol = SimpleNamespace(start_at="2024-01-01T00:00:00Z")
    session = SimpleNamespace(ledger=None, paper=None)
    monkeypatch.setattr(
        coverage.forecasts,
        "verify_forecast_prediction",
        lambda *args, **kwargs: {
            "prediction": prediction,
            "prediction_persistence_status": "within_deadline",
            "authenticated_timing_score_eligibility": "eligible_if_other_checks_pass",
        },
    )
    assert (
        coverage._forecast_status(session, row, policy, protocol, snapshot)["status"]
        == "ineligible_threshold"
    )
    policy.buy_threshold = 0.3
    assert (
        coverage._forecast_status(session, row, policy, protocol, snapshot)["status"]
        == "timely_eligible"
    )
    assert (
        coverage._forecast_status(session, row, policy, protocol, {**snapshot, "predictions": []})[
            "status"
        ]
        == "no_prediction"
    )
    assert (
        coverage._forecast_status(
            session, row, policy, protocol, {**snapshot, "predictions": [raw, raw]}
        )["status"]
        == "ambiguous"
    )
    late = {**raw, "late": True}
    assert (
        coverage._forecast_status(
            session, row, policy, protocol, {**snapshot, "predictions": [late], "intents": {}}
        )["status"]
        == "late"
    )


def test_prediction_uses_real_synthetic_intent_and_persistence_proofs(cold_setup):
    live, _, plan, _, _, prediction = cold_setup
    policy = coverage.plans.parse_protocol(plan["protocol"])
    local_day = prediction.deadline.astimezone(ZoneInfo("Asia/Shanghai")).date()
    cutoff = datetime.combine(local_day, policy.observation_cutoff, ZoneInfo("Asia/Shanghai"))
    row = {
        "fund_code": prediction.fund_code,
        "target_nav_date": prediction.target_nav_date.isoformat(),
        "observation_date": local_day.isoformat(),
        "window_cutoff": cutoff.isoformat(),
    }
    snapshot = {
        "predictions": live.ledger.records("predictions"),
        "intents": coverage.forecasts._rows(live.ledger, coverage._instant(live.clock()))[0],
    }
    result = coverage._forecast_status(
        live, row, policy, SimpleNamespace(start_at=policy.start_at), snapshot
    )
    assert result["status"] == "timely_eligible", result
    assert result["prediction_id"] == prediction.prediction_id


def _signal():
    return {
        "opportunity": {
            "opportunity_id": "op",
            "identity": {
                "plan_id": "plan",
                "prediction_id": "p1",
                "intent_id": "i",
                "model_id": "model",
            },
            "dependencies": {"deadline": "2024-01-02T12:30:00Z"},
        },
        "opportunity_timing": "within_deadline",
        "status": "predicted",
        "reason": None,
        "completion": {"observed_at": "2024-01-02T12:20:00Z"},
        "result": {
            "probability_target": coverage.plans._SHADOW_TARGET,
            "model_event_id": "event",
            "model_sha256": "sha",
            "model_completion_sha256": "completion",
            "baseline_probability": 0.5,
            "source_status": "verified_local_dependencies",
            "source_urls": ["https://news.example/a"],
            "overlap_source_urls": ["https://news.example/a"],
        },
    }


def test_signal_missing_model_late_and_overlap():
    forecast = {"status": "timely_eligible", "prediction_id": "p1", "intent_id": "i"}
    deps = {
        "model_event_id": "event",
        "model_sha256": "sha",
        "model_completion_sha256": "completion",
        "baseline": {"probability": 0.5},
    }
    assert (
        coverage._signal_status("plan", "model", forecast, [], deps, True)["status"]
        == "missing_signal"
    )
    assert (
        coverage._signal_status("plan", "model", forecast, [], deps, True, False)["status"]
        == "model_unavailable"
    )
    signal = _signal()
    assert (
        coverage._signal_status("plan", "model", forecast, [signal], deps, True)["source_overlap"]
        == "overlap"
    )
    assert (
        coverage._signal_status("plan", "model", forecast, [signal], deps, False)["source_overlap"]
        == "overlap"
    )
    signal["status"] = "model_unavailable"
    assert (
        coverage._signal_status("plan", "model", forecast, [signal], deps, True)["status"]
        == "model_unavailable"
    )
    signal = _signal()
    signal["status"] = "unknown"
    signal["completion"]["observed_at"] = "2024-01-02T12:31:00Z"
    assert (
        coverage._signal_status("plan", "model", forecast, [signal], deps, True)["status"] == "late"
    )


def test_signal_unknown_proof_and_wrong_model_do_not_become_model_unavailable():
    forecast = {"status": "timely_eligible", "prediction_id": "p1", "intent_id": "i"}
    deps = {
        "model_event_id": "event",
        "model_sha256": "sha",
        "model_completion_sha256": "completion",
        "baseline": {"probability": 0.5},
    }
    wrong = _signal()
    wrong["opportunity"]["identity"]["model_id"] = "another-model"
    wrong["status"] = "model_unavailable"
    assert coverage._signal_status("plan", "model", forecast, [wrong], deps, True) == {
        "status": "unknown",
        "reason": "signal_model_mismatch",
    }
    missing_proof = _signal()
    missing_proof["opportunity"]["identity"]["model_id"] = None
    missing_proof["status"] = "unknown"
    missing_proof["opportunity_timing"] = "unknown"
    missing_proof["reason"] = "observation_incomplete"
    assert coverage._signal_status("plan", "model", forecast, [missing_proof], deps, True) == {
        "status": "unknown",
        "reason": "observation_incomplete",
    }


def test_source_coverage_requires_every_training_case_and_preserves_known_url_overlap():
    forecast = {"status": "timely_eligible", "prediction_id": "p1", "intent_id": "i"}
    deps = {
        "model_event_id": "event",
        "model_sha256": "sha",
        "model_completion_sha256": "completion",
        "baseline": {"probability": 0.5},
    }
    signal = _signal()
    signal["result"]["overlap_source_urls"] = []
    partial = coverage._signal_status("plan", "model", forecast, [signal], deps, False, True, True)
    assert partial["source_overlap"] == "unknown"
    assert partial["known_url_overlap"] == "none_in_known_sources"
    assert partial["source_independence"] == "unknown"
    complete = coverage._signal_status("plan", "model", forecast, [signal], deps, True, True, True)
    assert complete["source_overlap"] == "no_common_url"
    assert complete["source_independence"] == "unknown"
    signal["result"]["overlap_source_urls"] = ["https://news.example/a"]
    assert (
        coverage._signal_status("plan", "model", forecast, [signal], deps, False, True, True)[
            "source_overlap"
        ]
        == "overlap"
    )


@pytest.mark.parametrize(
    ("finding", "stage", "expected"),
    [
        (
            {"status": "unknown", "reason": "ValueError: scenario requires one buy and one sell"},
            "buy_settlement_pending",
            "pending_confirmation",
        ),
        (
            {"status": "unknown", "reason": "ValueError: scenario requires one buy and one sell"},
            "holding",
            "holding",
        ),
        (
            {"status": "unknown", "reason": "ValueError: buy confirmation or sale payment pending"},
            "exit_settlement_pending",
            "exit_pending",
        ),
        ({"status": "observed", "label": "zero"}, "paid", "zero"),
        ({"status": "excluded_delayed"}, "paid", "delayed_exit"),
        ({"status": "unknown", "reason": "missing"}, "unknown", "unknown"),
    ],
)
def test_case_stages_remain_distinct(finding, stage, expected):
    row = {"fund_code": "003096", "target_nav_date": "2024-01-03"}
    scene = {
        "scenario_key": "key",
        "identity": {
            "plan_id": "plan",
            "fund_code": "003096",
            "target_date": "2024-01-03",
            "prediction_id": "p1",
        },
    }
    status, archived = coverage._case_status(
        row,
        "plan",
        {"prediction_id": "p1"},
        {"key": scene},
        {"key": {"stage": stage}},
        {"key": finding},
        ({}, {}, {}),
    )
    assert status["status"] == expected
    assert status["discovery_stage"] == stage
    assert archived["status"] == "missing"


@pytest.mark.parametrize(
    "reason",
    [
        "ValueError: execution NAV raw proof unavailable",
        "ValueError: counterfactual plan proof incomplete",
        "OSError: unreadable source",
        "ambiguous audit failure",
    ],
)
def test_audit_proof_failure_stays_unknown_even_when_discovery_says_holding(reason):
    row = {"fund_code": "003096", "target_nav_date": "2024-01-03"}
    scene = {
        "scenario_key": "key",
        "identity": {
            "plan_id": "plan",
            "fund_code": "003096",
            "target_date": "2024-01-03",
            "prediction_id": "p1",
        },
    }
    status, _ = coverage._case_status(
        row,
        "plan",
        {"prediction_id": "p1"},
        {"key": scene},
        {"key": {"stage": "holding"}},
        {"key": {"status": "unknown", "reason": reason}},
        ({}, {}, {}),
    )
    assert status["status"] == "unknown"
    assert status["reason"] == reason and status["discovery_stage"] == "holding"


def test_paid_case_uses_real_synthetic_audit_and_archive(cold_setup):
    from test_shadow_counterfactual_audit import _completed

    live, _, plan, _, _, _ = cold_setup
    _, key, prediction, _ = _completed(cold_setup)
    saved = coverage.archive.archive_scenario(live, scenario_key=key)
    now = coverage._instant(live.clock())
    scenes = coverage.scenarios._read(live.ledger, now)[0]
    result = coverage.audit.audit_scenario(live, scenario_key=key)
    found, archived = coverage._case_status(
        {
            "fund_code": prediction.fund_code,
            "target_nav_date": prediction.target_nav_date.isoformat(),
        },
        plan["plan_id"],
        {"prediction_id": prediction.prediction_id},
        scenes,
        {},
        {key: result},
        coverage.archive._records(live.ledger, coverage._instant(live.clock())),
    )
    assert found["status"] == "positive", (found, result)
    assert archived["status"] == "confirmed"
    assert archived["case_event_id"] == saved["event"]["event_id"]


def test_snapshot_change_returns_unknown(monkeypatch, tmp_path):
    session = SimpleNamespace(
        lock=FileLock(tmp_path / "session.lock"),
        ledger=SimpleNamespace(lock=FileLock(tmp_path / "ledger.lock")),
        clock=lambda: datetime(2024, 1, 4, tzinfo=timezone.utc),
    )
    request = {
        "plan_id": "a" * 64,
        "model_id": "b" * 64,
        "start_at": "2024-01-02T00:00:00Z",
        "end_target_date": "2024-01-05",
    }
    event = {
        "identity": {
            "protocol": request,
            "dependencies": {"plan_protocol": {}, "model_event_id": "model-event"},
        }
    }
    registered = {"status": "registered", "event": event}
    snap = {
        "scenarios": ({}, {}, {}, {}, {}),
        "signal_records": ({}, {}, {}, {}, {}),
        "evaluation_signal_records": ({}, {}, {}, {}, {}),
        "archive": ({}, {}, {}),
        "models": ({"model-event": {"evaluation": {"samples": []}}}, {}, {}, {}, set()),
    }
    calls = iter([deepcopy(snap), {**deepcopy(snap), "changed": True}])
    monkeypatch.setattr(coverage, "_source_hash", lambda: "loaded")
    monkeypatch.setattr(coverage, "_LOADED_SOURCE", "loaded")
    monkeypatch.setattr(coverage.archive, "_source_hash", lambda: "archive")
    monkeypatch.setattr(coverage.archive, "_LOADED_SOURCE", "archive")
    monkeypatch.setattr(
        coverage.evaluation_plans, "read_future_evaluation", lambda *args: deepcopy(registered)
    )
    monkeypatch.setattr(coverage.plans, "parse_protocol", lambda _: SimpleNamespace())
    monkeypatch.setattr(
        coverage.model_load,
        "inspect_counterfactual_model",
        lambda *_: {"status": "available", "inspection_completed_at": "2024-01-04T00:00:00Z"},
    )
    monkeypatch.setattr(coverage, "_ledger_snapshot", lambda *args: next(calls))
    monkeypatch.setattr(coverage.signals, "read_future_signals", lambda *_: [])
    monkeypatch.setattr(coverage.evaluation_signals, "read_evaluation_signals", lambda *_: [])
    monkeypatch.setattr(
        coverage.discovery,
        "discover_shadow_counterfactuals",
        lambda *_: {"discovery_complete": True, "scenarios": []},
    )
    monkeypatch.setattr(coverage, "_expected", lambda *_: [])
    assert coverage.evaluate_expected_coverage(session, evaluation_plan_id="id") == {
        "status": "unknown",
        "reason": "coverage_inputs_changed",
    }


def test_frozen_grid_survives_current_model_unavailable(monkeypatch, tmp_path):
    session = SimpleNamespace(
        lock=FileLock(tmp_path / "session.lock"),
        ledger=SimpleNamespace(lock=FileLock(tmp_path / "ledger.lock")),
        clock=lambda: datetime(2024, 1, 4, tzinfo=timezone.utc),
    )
    request = {
        "plan_id": "a" * 64,
        "model_id": "b" * 64,
        "start_at": "2024-01-02T00:00:00Z",
        "end_target_date": "2024-01-05",
    }
    dependencies = {"plan_protocol": {}, "model_event_id": "model-event"}
    event = {"identity": {"protocol": request, "dependencies": dependencies}}
    snap = {
        "scenarios": ({}, {}, {}, {}, {}),
        "signal_records": ({}, {}, {}, {}, {}),
        "evaluation_signal_records": ({}, {}, {}, {}, {}),
        "archive": ({}, {}, {}),
        "models": ({"model-event": {"evaluation": {"samples": []}}}, {}, {}, {}, set()),
    }
    row = {
        "fund_code": "003096",
        "target_nav_date": "2024-01-03",
        "observation_date": "2024-01-02",
        "scope_status": "eligible",
        "window_status": "due",
    }
    monkeypatch.setattr(coverage, "_source_hash", lambda: "loaded")
    monkeypatch.setattr(coverage, "_LOADED_SOURCE", "loaded")
    monkeypatch.setattr(coverage.archive, "_source_hash", lambda: "archive")
    monkeypatch.setattr(coverage.archive, "_LOADED_SOURCE", "archive")
    monkeypatch.setattr(
        coverage.evaluation_plans,
        "read_future_evaluation",
        lambda *args: {"status": "waiting", "reason": "evaluation_dependencies_changed"},
    )
    monkeypatch.setattr(coverage, "_frozen_registered", lambda *_: deepcopy(event))
    monkeypatch.setattr(coverage.plans, "parse_protocol", lambda _: SimpleNamespace())
    monkeypatch.setattr(coverage, "_ledger_snapshot", lambda *args: deepcopy(snap))
    monkeypatch.setattr(
        coverage.model_load,
        "inspect_counterfactual_model",
        lambda *_: {"status": "unavailable", "reason": "training_input_changed"},
    )
    monkeypatch.setattr(coverage.signals, "read_future_signals", lambda *_: [])
    monkeypatch.setattr(coverage.evaluation_signals, "read_evaluation_signals", lambda *_: [])
    monkeypatch.setattr(
        coverage.discovery,
        "discover_shadow_counterfactuals",
        lambda *_: {"discovery_complete": True, "scenarios": []},
    )
    monkeypatch.setattr(coverage, "_expected", lambda *_: [deepcopy(row)])
    monkeypatch.setattr(
        coverage,
        "_forecast_status",
        lambda *_: {"status": "timely_eligible", "prediction_id": "p1", "intent_id": "i"},
    )
    result = coverage.evaluate_expected_coverage(session, evaluation_plan_id="id")
    assert result["status"] == "observed", result
    assert result["evaluation_dependency_status"] == "waiting"
    assert result["rows"][0]["signal"]["status"] == "model_unavailable"
    assert result["rows"][0]["case"]["status"] == "missing_scenario"
    assert result["formal_forward_superiority_eligible"] is False


def test_partial_training_source_coverage_is_passed_as_incomplete(monkeypatch, tmp_path):
    session = SimpleNamespace(
        lock=FileLock(tmp_path / "session.lock"),
        ledger=SimpleNamespace(lock=FileLock(tmp_path / "ledger.lock")),
        clock=lambda: datetime(2024, 1, 4, tzinfo=timezone.utc),
    )
    request = {
        "plan_id": "a" * 64,
        "model_id": "b" * 64,
        "start_at": "2024-01-02T00:00:00Z",
        "end_target_date": "2024-01-05",
    }
    event = {
        "identity": {
            "protocol": request,
            "dependencies": {"plan_protocol": {}, "model_event_id": "model-event"},
        }
    }
    snapshot = {
        "scenarios": ({}, {}, {}, {}, {}),
        "signal_records": ({}, {}, {}, {}, {}),
        "evaluation_signal_records": ({}, {}, {}, {}, {}),
        "archive": ({}, {}, {}),
        "models": (
            {
                "model-event": {
                    "evaluation": {
                        "samples": [{"source_urls": ["https://example.org/a"]}, {"source_urls": []}]
                    }
                }
            },
            {},
            {},
            {},
            set(),
        ),
    }
    row = {
        "fund_code": "003096",
        "target_nav_date": "2024-01-03",
        "observation_date": "2024-01-02",
        "scope_status": "eligible",
        "window_status": "due",
    }
    monkeypatch.setattr(coverage, "_source_hash", lambda: "loaded")
    monkeypatch.setattr(coverage, "_LOADED_SOURCE", "loaded")
    monkeypatch.setattr(coverage.archive, "_source_hash", lambda: "archive")
    monkeypatch.setattr(coverage.archive, "_LOADED_SOURCE", "archive")
    monkeypatch.setattr(
        coverage.evaluation_plans,
        "read_future_evaluation",
        lambda *_: {"status": "registered", "event": event},
    )
    monkeypatch.setattr(coverage.plans, "parse_protocol", lambda _: SimpleNamespace())
    monkeypatch.setattr(coverage, "_ledger_snapshot", lambda *_: deepcopy(snapshot))
    monkeypatch.setattr(
        coverage.model_load,
        "inspect_counterfactual_model",
        lambda *_: {"status": "available", "inspection_completed_at": "2024-01-04T00:00:00Z"},
    )
    monkeypatch.setattr(coverage.signals, "read_future_signals", lambda *_: [])
    monkeypatch.setattr(coverage.evaluation_signals, "read_evaluation_signals", lambda *_: [])
    monkeypatch.setattr(
        coverage.discovery,
        "discover_shadow_counterfactuals",
        lambda *_: {"discovery_complete": True, "scenarios": []},
    )
    monkeypatch.setattr(coverage, "_expected", lambda *_: [deepcopy(row)])
    monkeypatch.setattr(
        coverage,
        "_forecast_status",
        lambda *_: {"status": "timely_eligible", "prediction_id": "p1", "intent_id": "i"},
    )
    seen = []

    def check(*args):
        seen.append((args[5], args[7]))
        return {"status": "missing_signal"}

    monkeypatch.setattr(coverage, "_signal_status", check)
    assert (
        coverage.evaluate_expected_coverage(session, evaluation_plan_id="id")["status"]
        == "observed"
    )
    assert seen == [(False, True), (False, True)]


def test_unknown_evaluation_identity_never_uses_frozen_fallback(monkeypatch, tmp_path):
    session = SimpleNamespace(
        lock=FileLock(tmp_path / "session.lock"),
        ledger=SimpleNamespace(lock=FileLock(tmp_path / "ledger.lock")),
        clock=lambda: datetime(2024, 1, 4, tzinfo=timezone.utc),
    )
    monkeypatch.setattr(coverage, "_source_hash", lambda: "loaded")
    monkeypatch.setattr(coverage, "_LOADED_SOURCE", "loaded")
    monkeypatch.setattr(coverage.archive, "_source_hash", lambda: "archive")
    monkeypatch.setattr(coverage.archive, "_LOADED_SOURCE", "archive")
    monkeypatch.setattr(
        coverage.evaluation_plans,
        "read_future_evaluation",
        lambda *_: {"status": "unknown", "reason": "overlapping_evaluation_window"},
    )
    monkeypatch.setattr(
        coverage,
        "_frozen_registered",
        lambda *_: (_ for _ in ()).throw(AssertionError("unsafe fallback")),
    )
    assert coverage.evaluate_expected_coverage(session, evaluation_plan_id="id") == {
        "status": "unknown",
        "reason": "evaluation_plan_unusable",
        "detail": "overlapping_evaluation_window",
    }


def test_frozen_plan_rejects_conflicting_historical_window(monkeypatch):
    session = SimpleNamespace(
        ledger=object(), clock=lambda: datetime(2024, 1, 4, tzinfo=timezone.utc)
    )
    request = {
        "plan_id": "a",
        "model_id": "b",
        "start_at": "2024-01-02T00:00:00Z",
        "end_target_date": "2024-01-05",
    }
    first = {"plan_id": "first", "event_id": "one", "identity": {"protocol": request}}
    second = {
        "plan_id": "second",
        "event_id": "two",
        "identity": {"protocol": {**request, "start_at": "2024-01-03T00:00:00Z"}},
    }
    monkeypatch.setattr(
        coverage.evaluation_plans,
        "_records",
        lambda *_: ({"one": first, "two": second}, {"one": {}}, {"one": {}}, set()),
    )
    monkeypatch.setattr(coverage.plans, "read_plan", lambda *_: {})
    with pytest.raises(ValueError, match="overlapping evaluation window"):
        coverage._frozen_registered(session, "first")


def test_frozen_plan_conflicts_with_same_partial_historical_policies(monkeypatch):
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

    partial = {"observation_cutoff": "20:45:00", "funds": {"000001": {"rules": rules("XSHG")}}}
    full = deepcopy(partial)
    full["funds"]["000002"] = {"rules": rules("XNYS")}
    old = {
        "plan_id": "p",
        "model_id": "m",
        "start_at": "2025-02-05T20:30:00+08:00",
        "end_target_date": "2025-04-05",
    }
    new = {**old, "start_at": "2025-04-03T20:30:00+08:00", "end_target_date": "2025-06-01"}
    first = {
        "plan_id": "first",
        "event_id": "one",
        "identity": {"protocol": old, "dependencies": {"plan_protocol": partial}},
    }
    second = {
        "plan_id": "second",
        "event_id": "two",
        "identity": {"protocol": new, "dependencies": {"plan_protocol": partial}},
    }
    monkeypatch.setattr(
        coverage.evaluation_plans,
        "_records",
        lambda *_: ({"one": first, "two": second}, {"one": {}}, {"one": {}}, set()),
    )
    monkeypatch.setattr(coverage.plans, "read_plan", lambda *_: {"protocol": full})
    session = SimpleNamespace(
        ledger=object(), clock=lambda: datetime(2025, 2, 1, tzinfo=timezone.utc)
    )
    with pytest.raises(ValueError, match="overlapping evaluation window"):
        coverage._frozen_registered(session, "first")


def test_frozen_plan_does_not_hide_shadow_identity_corruption(monkeypatch):
    session = SimpleNamespace(
        ledger=object(), clock=lambda: datetime(2024, 1, 4, tzinfo=timezone.utc)
    )
    request = {
        "plan_id": "a" * 64,
        "model_id": "b" * 64,
        "start_at": "2024-01-02T00:00:00Z",
        "end_target_date": "2024-01-05",
    }
    event = {
        "plan_id": "first",
        "event_id": "one",
        "identity": {
            "protocol": request,
            "dependencies": {"plan_event_sha256": "frozen"},
            "source_identity": "source",
        },
    }
    monkeypatch.setattr(
        coverage.evaluation_plans,
        "_records",
        lambda *_: ({"one": event}, {"one": {}}, {"one": {}}, set()),
    )
    monkeypatch.setattr(coverage.evaluation_plans, "_source_identity", lambda: "source")
    monkeypatch.setattr(coverage.evaluation_plans, "_LOADED_SOURCE", "source")
    monkeypatch.setattr(
        coverage.plans,
        "read_plan",
        lambda *_: {"timing_status": "before_start", "event_sha256": "altered"},
    )
    with pytest.raises(ValueError, match="frozen shadow plan identity"):
        coverage._frozen_registered(session, "first")


def test_frozen_plan_rechecks_original_model_and_shadow_proofs(monkeypatch):
    session = SimpleNamespace(
        ledger=object(), clock=lambda: datetime(2024, 1, 4, tzinfo=timezone.utc)
    )
    request = {
        "plan_id": "a" * 64,
        "model_id": "b" * 64,
        "start_at": "2024-01-02T00:00:00Z",
        "end_target_date": "2024-01-05",
    }
    completed = "2024-01-01T00:00:00+00:00"
    dependencies = {
        "plan_event_sha256": "plan-sha",
        "plan_confirmation_sha256": "plan-confirm",
        "plan_completion_sha256": "plan-confirm",
        "plan_completed_at": completed,
        "plan_protocol": {"schema_version": "shadow_counterfactual_protocol_v2"},
        "model_event_id": "model-event",
        "model_event_sha256": "model-event-sha",
        "model_sha256": "model-sha",
        "model_completion_sha256": "model-complete",
        "model_completed_at": completed,
    }
    event = {
        "plan_id": "first",
        "event_id": "one",
        "identity": {
            "protocol": request,
            "dependencies": dependencies,
            "source_identity": "source",
        },
    }
    monkeypatch.setattr(
        coverage.evaluation_plans,
        "_records",
        lambda *_: ({"one": event}, {"one": {}}, {"one": {}}, set()),
    )
    monkeypatch.setattr(coverage.evaluation_plans, "_source_identity", lambda: "source")
    monkeypatch.setattr(coverage.evaluation_plans, "_LOADED_SOURCE", "source")
    shadow = {
        "timing_status": "before_start",
        "event_sha256": "plan-sha",
        "protocol": dependencies["plan_protocol"],
        "confirmation": {"confirmation_sha256": "plan-confirm", "confirmed_at": completed},
    }
    monkeypatch.setattr(coverage.plans, "read_plan", lambda *_: shadow)
    model = {
        "model_id": request["model_id"],
        "event_sha256": "model-event-sha",
        "model_sha256": "model-sha",
    }
    completion = {"completion_sha256": "model-complete", "observed_at": completed}
    monkeypatch.setattr(
        coverage.models,
        "_records",
        lambda *_: (
            {"model-event": model},
            {"model-event": {}},
            {"model-event": {}},
            {"model-event": completion},
            set(),
        ),
    )
    assert coverage._frozen_registered(session, "first") == event
    model["event_sha256"] = "changed"
    with pytest.raises(ValueError, match="frozen model identity"):
        coverage._frozen_registered(session, "first")


def _v2_binding_fixture():
    protocol = {
        "plan_id": "plan",
        "model_id": "model",
        "start_at": "2024-01-01T00:00:00Z",
        "end_target_date": "2024-01-31",
    }
    dependencies = {
        "baseline": {"probability": 0.5},
        "model_event_id": "model-event",
        "model_event_sha256": "model-event-sha",
        "model_sha256": "model-sha",
        "model_completion_sha256": "model-complete-sha",
        "model_completed_at": "2023-12-30T00:00:00Z",
        "plan_event_sha256": "plan-event-sha",
        "plan_confirmation_sha256": "plan-confirm-sha",
        "plan_completion_sha256": "plan-complete-sha",
        "plan_completed_at": "2023-12-29T00:00:00Z",
    }
    registered = {
        "status": "registered",
        "event": {
            "event_sha256": "eval-event-sha",
            "identity": {"protocol": protocol, "dependencies": dependencies},
        },
        "completion": {"completion_sha256": "eval-complete-sha"},
        "finalization": {"finalization_sha256": "eval-final-sha"},
        "finalization_sync_observation": {
            "observation_sha256": "eval-sync-sha",
            "observed_at": "2023-12-31T00:00:00Z",
        },
    }
    binding = {
        **deepcopy(dependencies),
        "evaluation_plan_id": "eval",
        "event_sha256": "eval-event-sha",
        "completion_sha256": "eval-complete-sha",
        "finalization_sha256": "eval-final-sha",
        "sync_observation_sha256": "eval-sync-sha",
        "completed_at": "2023-12-31T00:00:00Z",
        "protocol": deepcopy(protocol),
    }
    item = {
        "evaluation_binding": "predeclared_local_observation",
        "opportunity": {
            "schema": coverage.evaluation_signals._SCHEMA,
            "identity": {
                "evaluation_plan_id": "eval",
                "plan_id": "plan",
                "model_id": "model",
                "prediction_id": "p1",
            },
            "dependencies": {
                "evaluation": binding,
                "plan_id": "plan",
                "plan_event_sha256": "plan-event-sha",
                "plan_confirmation_sha256": "plan-confirm-sha",
                "forecast": {
                    "prediction_id": "p1",
                    "target_nav_date": "2024-01-03",
                    "information_cutoff": "2024-01-02T10:00:00Z",
                },
            },
        },
    }
    return item, registered


def test_v2_binding_checks_event_model_baseline_and_plan_completion():
    item, registered = _v2_binding_fixture()
    assert coverage._v2_binding_valid(item, "eval", registered)
    for field in (
        "event_sha256",
        "completion_sha256",
        "finalization_sha256",
        "sync_observation_sha256",
        "model_event_id",
        "model_event_sha256",
        "model_sha256",
        "model_completion_sha256",
        "plan_event_sha256",
        "plan_confirmation_sha256",
        "plan_completion_sha256",
        "plan_completed_at",
    ):
        changed = deepcopy(item)
        changed["opportunity"]["dependencies"]["evaluation"][field] = "changed"
        assert not coverage._v2_binding_valid(changed, "eval", registered), field
    changed = deepcopy(item)
    changed["opportunity"]["dependencies"]["evaluation"]["baseline"]["probability"] = 0.6
    assert not coverage._v2_binding_valid(changed, "eval", registered)
    changed = deepcopy(item)
    changed["opportunity"]["schema"] = "shadow_fixed_horizon_future_signal_v1"
    assert not coverage._v2_binding_valid(changed, "eval", registered)


def test_v2_binding_strict_before_start_and_cutoff():
    item, registered = _v2_binding_fixture()
    changed = deepcopy(item)
    changed["opportunity"]["dependencies"]["evaluation"]["completed_at"] = "2024-01-01T00:00:00Z"
    matching = deepcopy(registered)
    matching["finalization_sync_observation"]["observed_at"] = "2024-01-01T00:00:00Z"
    assert not coverage._v2_binding_valid(changed, "eval", matching)
    changed = deepcopy(item)
    changed["opportunity"]["dependencies"]["forecast"]["information_cutoff"] = (
        "2023-12-31T00:00:00Z"
    )
    assert not coverage._v2_binding_valid(changed, "eval", registered)


def test_model_inspection_checks_time_bounds_and_dependency_identity():
    start = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    first_end = start + timedelta(seconds=2)
    second_start = start + timedelta(seconds=3)
    second_end = start + timedelta(seconds=5)
    first = {
        "status": "available",
        "model_sha256": "a",
        "inspection_completed_at": (start + timedelta(seconds=1)).isoformat(),
    }
    second = {
        "status": "available",
        "model_sha256": "a",
        "inspection_completed_at": (start + timedelta(seconds=4)).isoformat(),
    }
    assert coverage._same_model_inspection(
        first, second, start, first_end, second_start, second_end
    )
    for bad_first, bad_second in [
        ({**first, "inspection_completed_at": (start - timedelta(seconds=1)).isoformat()}, second),
        (
            {**first, "inspection_completed_at": (first_end + timedelta(seconds=1)).isoformat()},
            second,
        ),
        (
            first,
            {**second, "inspection_completed_at": (second_end + timedelta(seconds=1)).isoformat()},
        ),
        (
            first,
            {
                **second,
                "inspection_completed_at": (second_start - timedelta(seconds=1)).isoformat(),
            },
        ),
        (first, {**second, "model_sha256": "changed"}),
    ]:
        assert not coverage._same_model_inspection(
            bad_first, bad_second, start, first_end, second_start, second_end
        )


def test_v2_signal_requires_binding_before_marked_timely():
    stub, registered = _v2_binding_fixture()
    dependency = registered["event"]["identity"]["dependencies"]
    signal = _signal()
    signal["evaluation_binding"] = "predeclared_local_observation"
    signal["opportunity"]["schema"] = coverage.evaluation_signals._SCHEMA
    signal["opportunity"]["identity"]["evaluation_plan_id"] = "eval"
    signal["opportunity"]["dependencies"].update(deepcopy(stub["opportunity"]["dependencies"]))
    signal["result"].update(
        {
            "model_event_id": dependency["model_event_id"],
            "model_sha256": dependency["model_sha256"],
            "model_completion_sha256": dependency["model_completion_sha256"],
        }
    )
    forecast = {"status": "timely_eligible", "prediction_id": "p1", "intent_id": "i"}
    status = coverage._v2_signal_status(
        "plan", "model", forecast, [signal], dependency, True, True, True, "eval", registered
    )
    assert status["status"] == "timely", status
    assert status["evaluation_binding"] == "predeclared_local_observation"
    signal["opportunity"]["dependencies"]["evaluation"]["plan_completion_sha256"] = "changed"
    assert coverage._v2_signal_status(
        "plan", "model", forecast, [signal], dependency, True, True, True, "eval", registered
    ) == {"status": "unknown", "reason": "evaluation_binding_unavailable"}


def test_cross_version_raw_conflict_marks_both_unknown_even_if_one_result_missing(
    monkeypatch, tmp_path
):
    session = SimpleNamespace(
        lock=FileLock(tmp_path / "session.lock"),
        ledger=SimpleNamespace(lock=FileLock(tmp_path / "ledger.lock")),
        clock=lambda: datetime(2024, 1, 4, tzinfo=timezone.utc),
    )
    request = {
        "plan_id": "a" * 64,
        "model_id": "b" * 64,
        "start_at": "2024-01-02T00:00:00Z",
        "end_target_date": "2024-01-05",
    }
    event = {
        "identity": {
            "protocol": request,
            "dependencies": {"plan_protocol": {}, "model_event_id": "model-event"},
        }
    }
    registered = {"status": "registered", "event": event}
    key = coverage.signals._hash(["a" * 64, "i", "p1"])
    snapshot = {
        "scenarios": ({}, {}, {}, {}, {}),
        "archive": ({}, {}, {}),
        "signal_records": ({key: {}}, {}, {}, {}, {}),
        "evaluation_signal_records": ({key: {}}, {}, {}, {}, {}),
        "models": ({"model-event": {"evaluation": {"samples": []}}}, {}, {}, {}, set()),
    }
    row = {
        "fund_code": "003096",
        "target_nav_date": "2024-01-03",
        "observation_date": "2024-01-02",
        "scope_status": "eligible",
        "window_status": "due",
    }
    monkeypatch.setattr(coverage, "_source_hash", lambda: "loaded")
    monkeypatch.setattr(coverage, "_LOADED_SOURCE", "loaded")
    monkeypatch.setattr(coverage.archive, "_source_hash", lambda: "archive")
    monkeypatch.setattr(coverage.archive, "_LOADED_SOURCE", "archive")
    monkeypatch.setattr(
        coverage.evaluation_plans, "read_future_evaluation", lambda *_: deepcopy(registered)
    )
    monkeypatch.setattr(coverage.plans, "parse_protocol", lambda _: SimpleNamespace())
    monkeypatch.setattr(coverage, "_ledger_snapshot", lambda *_: deepcopy(snapshot))
    monkeypatch.setattr(
        coverage.model_load,
        "inspect_counterfactual_model",
        lambda *_: {"status": "available", "inspection_completed_at": "2024-01-04T00:00:00Z"},
    )
    monkeypatch.setattr(coverage.signals, "read_future_signals", lambda *_: [])
    monkeypatch.setattr(coverage.evaluation_signals, "read_evaluation_signals", lambda *_: [])
    monkeypatch.setattr(
        coverage.discovery,
        "discover_shadow_counterfactuals",
        lambda *_: {"discovery_complete": True, "scenarios": []},
    )
    monkeypatch.setattr(coverage, "_expected", lambda *_: [deepcopy(row)])
    monkeypatch.setattr(
        coverage,
        "_forecast_status",
        lambda *_: {"status": "timely_eligible", "prediction_id": "p1", "intent_id": "i"},
    )
    result = coverage.evaluate_expected_coverage(session, evaluation_plan_id="id")
    assert result["status"] == "observed", result
    assert result["rows"][0]["signal_v1"] == {
        "status": "unknown",
        "reason": "cross_version_opportunity_conflict",
    }
    assert result["rows"][0]["signal_v2"] == result["rows"][0]["signal_v1"]
    assert result["coverage"]["due_eligible_windows"] == 1


@pytest.mark.parametrize("future_inspection", [False, True])
def test_coverage_model_inspections_advance_and_cannot_be_future(
    monkeypatch, tmp_path, future_inspection
):
    point = [datetime(2024, 1, 4, tzinfo=timezone.utc)]

    def clock():
        point[0] += timedelta(microseconds=1)
        return point[0]

    session = SimpleNamespace(
        lock=FileLock(tmp_path / "session.lock"),
        ledger=SimpleNamespace(lock=FileLock(tmp_path / "ledger.lock")),
        clock=clock,
    )
    request = {
        "plan_id": "a" * 64,
        "model_id": "b" * 64,
        "start_at": "2024-01-02T00:00:00Z",
        "end_target_date": "2024-01-05",
    }
    event = {
        "identity": {
            "protocol": request,
            "dependencies": {"plan_protocol": {}, "model_event_id": "model-event"},
        }
    }
    snapshot = {
        "scenarios": ({}, {}, {}, {}, {}),
        "archive": ({}, {}, {}),
        "signal_records": ({}, {}, {}, {}, {}),
        "evaluation_signal_records": ({}, {}, {}, {}, {}),
        "models": ({"model-event": {"evaluation": {"samples": []}}}, {}, {}, {}, set()),
    }
    monkeypatch.setattr(coverage, "_source_hash", lambda: "loaded")
    monkeypatch.setattr(coverage, "_LOADED_SOURCE", "loaded")
    monkeypatch.setattr(coverage.archive, "_source_hash", lambda: "archive")
    monkeypatch.setattr(coverage.archive, "_LOADED_SOURCE", "archive")
    monkeypatch.setattr(
        coverage.evaluation_plans,
        "read_future_evaluation",
        lambda *_: {"status": "registered", "event": deepcopy(event)},
    )
    monkeypatch.setattr(coverage.plans, "parse_protocol", lambda _: SimpleNamespace())
    monkeypatch.setattr(coverage, "_ledger_snapshot", lambda *_: deepcopy(snapshot))
    monkeypatch.setattr(
        coverage.model_load,
        "inspect_counterfactual_model",
        lambda *_: {
            "status": "available",
            "model_sha256": "fixed",
            "inspection_completed_at": (
                clock() + timedelta(hours=1 if future_inspection else 0)
            ).isoformat(),
        },
    )
    monkeypatch.setattr(coverage.signals, "read_future_signals", lambda *_: [])
    monkeypatch.setattr(coverage.evaluation_signals, "read_evaluation_signals", lambda *_: [])
    monkeypatch.setattr(
        coverage.discovery,
        "discover_shadow_counterfactuals",
        lambda *_: {"discovery_complete": True, "scenarios": []},
    )
    monkeypatch.setattr(coverage, "_expected", lambda *_: [])
    result = coverage.evaluate_expected_coverage(session, evaluation_plan_id="id")
    assert result["status"] == ("unknown" if future_inspection else "observed"), result
    if future_inspection:
        assert result["reason"] == "coverage_inputs_changed"


def test_cross_version_conflict_window_exists_without_forecast_ledger_record():
    event = {
        "identity": {"plan_id": "plan"},
        "dependencies": {"forecast": {"fund_code": "003096", "target_nav_date": "2024-01-03"}},
    }
    assert coverage._cross_version_conflict_windows(
        "plan", {"key": event}, {"key": deepcopy(event)}
    ) == {("003096", "2024-01-03")}
    assert coverage._cross_version_conflict_windows("plan", {"key": event}, {}) == set()
