"""验证自动准备未来窗口时的模型选择和原窗口恢复。"""

from contextlib import nullcontext
from datetime import date, datetime, timezone
from types import SimpleNamespace

import pytest
from test_paid_shadow_freeze import rig as rig
from test_paid_shadow_future import setup_future as setup_future
from typer.testing import CliRunner

from fund_research import cli
from fund_research import paid_shadow_future_defaults as defaults


def setup(monkeypatch):
    session = SimpleNamespace(
        lock=nullcontext(),
        ledger=SimpleNamespace(lock=nullcontext()),
        clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
        funds={"000001": object()},
        settings=SimpleNamespace(forecast_time="20:30"),
    )
    horizon = {
        "status": "ready",
        "protocol_id": "a" * 64,
        "next_forecast_at": "2026-01-02T20:30:00+08:00",
        "event": {"identity": {"policy": {}}},
    }
    monkeypatch.setattr(defaults.horizon_defaults, "prepare_default_protocol", lambda _: horizon)
    monkeypatch.setattr(
        defaults.future.horizons, "_policy", lambda _: SimpleNamespace(end_date=date(2026, 1, 31))
    )
    monkeypatch.setattr(defaults.selections, "read_selection", lambda *_: {"status": "waiting"})
    monkeypatch.setattr(
        defaults.selections,
        "freeze_selection",
        lambda _s, request, selection: {
            "status": "locally_recorded",
            "request": request,
            "selection": selection,
            "event": {"record_id": "selection"},
        },
    )
    return session


def test_prepares_newest_model_and_preserves_missing_direction(monkeypatch):
    session = setup(monkeypatch)
    models = {
        "one": {
            "record_id": "b" * 64,
            "identity": {"fund_code": "buy", "target": "paid_buy_net_profit"},
        },
        "two": {
            "record_id": "c" * 64,
            "identity": {"fund_code": "buy", "target": "paid_buy_net_profit"},
        },
    }
    monkeypatch.setattr(
        defaults.proofs,
        "_records",
        lambda _ledger, _now, *names: (models if names == defaults.models._EVENTS else {}, {}, {}),
    )
    monkeypatch.setattr(
        defaults.models,
        "read_model",
        lambda _session, identity: {
            "status": "locally_recorded",
            "sync_observation": {
                "observed_at": "2025-12-30T00:00:00+00:00"
                if identity == "b" * 64
                else "2025-12-31T00:00:00+00:00"
            },
        },
    )
    requests = []
    monkeypatch.setattr(
        defaults.future,
        "register_plan",
        lambda _session, request: (
            requests.append(request) or {"status": "locally_recorded", "plan_id": "plan"}
        ),
    )
    result = defaults.prepare_future_plans(session)
    assert result["status"] == "partial"
    assert requests[0]["model_id"] == "c" * 64
    assert requests[0]["fund_codes"] == ["000001"]
    assert result["plans"][1]["reason"] == "model_unavailable"


def test_unknown_model_history_does_not_select_older_model(monkeypatch):
    session = setup(monkeypatch)
    models = {
        "one": {
            "record_id": "b" * 64,
            "identity": {"fund_code": "buy", "target": "paid_buy_net_profit"},
        }
    }
    monkeypatch.setattr(
        defaults.proofs,
        "_records",
        lambda _ledger, _now, *names: (models if names == defaults.models._EVENTS else {}, {}, {}),
    )
    monkeypatch.setattr(defaults.models, "read_model", lambda *_: {"status": "unknown"})
    assert (
        defaults.prepare_future_plans(session)["plans"][0]["reason"] == "model_history_unavailable"
    )


def test_existing_window_is_reused_without_registering_new_one(monkeypatch):
    session = setup(monkeypatch)
    plan = {
        "model_id": "b" * 64,
        "horizon_protocol_id": "a" * 64,
        "action": "buy",
        "target": "paid_buy_net_profit",
        "fund_codes": ["000001"],
        "forecast_start_time": "20:30",
        "forecast_window_minutes": 15,
        "start_at": "2026-01-02T20:00:00+08:00",
        "end_at": "2026-01-03T23:00:00+08:00",
    }
    events = {"one": {"record_id": "existing", "identity": {"plan": plan}}}
    monkeypatch.setattr(
        defaults.proofs,
        "_records",
        lambda _ledger, _now, *names: (events if names == defaults.future._PLAN else {}, {}, {}),
    )
    monkeypatch.setattr(
        defaults.future,
        "read_plan",
        lambda _s, identity: {"status": "locally_recorded", "plan_id": identity},
    )
    monkeypatch.setattr(
        defaults.future,
        "register_plan",
        lambda *_: (_ for _ in ()).throw(AssertionError("unexpected registration")),
    )
    result = defaults.prepare_future_plans(session)
    assert result["plans"][0]["plan_id"] == "existing"
    assert result["plans"][0]["created"] is False
    assert result["plans"][0]["configuration_changed"] is False
    session.settings.forecast_time = "21:00"
    changed = defaults.prepare_future_plans(session)
    assert changed["plans"][0]["plan_id"] == "existing"
    assert changed["plans"][0]["configuration_changed"] is True


def test_prepare_cli_exposes_status(monkeypatch):
    session = object()

    def existing(_root, _config, accounts, **options):
        assert accounts == ["frequency", "sentiment"]
        assert options == {"paper_write_lock": True}
        return nullcontext(session)

    monkeypatch.setattr(cli, "_existing_research_session", existing)
    monkeypatch.setattr(
        defaults,
        "prepare_future_plans",
        lambda value: {"status": "partial"} if value is session else None,
    )
    result = CliRunner().invoke(cli.app, ["forward-shadow-paid-future-prepare"])
    assert result.exit_code == 0, result.output
    assert '"partial"' in result.stdout


def test_registered_model_produces_idempotent_future_plan(setup_future, monkeypatch):
    session, _, request, _ = setup_future
    session.settings = SimpleNamespace(forecast_time="20:00")
    horizon = defaults.future.horizons.read_protocol(session, request["horizon_protocol_id"])
    monkeypatch.setattr(
        defaults.horizon_defaults,
        "prepare_default_protocol",
        lambda _: {
            **horizon,
            "protocol_id": request["horizon_protocol_id"],
            "next_forecast_at": request["start_at"],
        },
    )
    first = defaults.prepare_future_plans(session)
    assert first["plans"][0]["status"] == "locally_recorded", first
    assert first["plans"][0]["event"]["identity"]["plan"]["model_id"] == request["model_id"]
    again = defaults.prepare_future_plans(session)
    assert again["plans"][0]["plan_id"] == first["plans"][0]["plan_id"]
    assert again["plans"][0]["created"] is False


def test_interrupted_after_selection_recovers_original_plan(setup_future, monkeypatch):
    session, _, request, _ = setup_future
    session.settings = SimpleNamespace(forecast_time="20:00")
    horizon = defaults.future.horizons.read_protocol(session, request["horizon_protocol_id"])
    monkeypatch.setattr(
        defaults.horizon_defaults,
        "prepare_default_protocol",
        lambda _: {
            **horizon,
            "protocol_id": request["horizon_protocol_id"],
            "next_forecast_at": request["start_at"],
        },
    )
    frozen = defaults.selections.freeze_selection(session, request, {"status": "no_prior_policy"})
    assert frozen["status"] == "locally_recorded", frozen
    result = defaults.prepare_future_plans(session)
    assert result["plans"][0]["status"] == "locally_recorded", result
    assert result["plans"][0]["selection_id"] == frozen["event"]["record_id"]
    assert result["plans"][0]["event"]["identity"]["plan"]["model_id"] == request["model_id"]


def test_incomplete_selection_stays_unknown(setup_future, monkeypatch):
    session, _, request, _ = setup_future
    with monkeypatch.context() as patch:
        patch.setattr(
            defaults.selections.proofs,
            "_sync",
            lambda *_: (_ for _ in ()).throw(OSError("synthetic sync failure")),
        )
        failed = defaults.selections.freeze_selection(
            session, request, {"status": "no_prior_policy"}
        )
    assert failed["status"] == "unknown"
    result = defaults.selections.read_selection(session, request["action"], request["start_at"])
    assert result["reason"] == "selection_completion_unavailable"


def test_conflicting_plan_and_frozen_selection_stay_unknown(setup_future, monkeypatch):
    session, _, request, _ = setup_future
    session.settings = SimpleNamespace(forecast_time="20:00")
    horizon = defaults.future.horizons.read_protocol(session, request["horizon_protocol_id"])
    monkeypatch.setattr(
        defaults.horizon_defaults,
        "prepare_default_protocol",
        lambda _: {
            **horizon,
            "protocol_id": request["horizon_protocol_id"],
            "next_forecast_at": request["start_at"],
        },
    )
    frozen = defaults.selections.freeze_selection(session, request, {"status": "no_prior_policy"})
    assert frozen["status"] == "locally_recorded"
    conflict = {**request, "end_at": "2027-01-03T11:00:00+00:00"}
    assert defaults.future.register_plan(session, conflict)["status"] == "locally_recorded"
    result = defaults.prepare_future_plans(session)
    assert result["plans"][0]["reason"] == "active_plan_selection_conflict"


@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        ("research_threshold_reached", "b"),
        ("research_threshold_not_reached", "c"),
        ("insufficient_samples", "c"),
        ("waiting", "b"),
    ],
)
def test_completed_assessment_handoff_uses_correct_model(monkeypatch, outcome, expected):
    session = setup(monkeypatch)
    plan = {
        "model_id": "b" * 64,
        "horizon_protocol_id": "a" * 64,
        "action": "buy",
        "target": "paid_buy_net_profit",
        "fund_codes": ["000001"],
        "forecast_start_time": "20:30",
        "forecast_window_minutes": 15,
        "start_at": "2025-12-01T00:00:00+00:00",
        "end_at": "2025-12-31T00:00:00+00:00",
    }
    policy = {
        "event_id": "event",
        "record_id": "policy",
        "event_sha256": "sha",
        "identity": {"plan": plan},
    }
    models = {
        key: {
            "record_id": key * 64,
            "identity": {"fund_code": "buy", "target": "paid_buy_net_profit"},
        }
        for key in ("b", "c")
    }

    def records(_ledger, _now, *names):
        if names == defaults.policies._NAMES:
            return {"p": policy}, {}, {"event": object()}
        return (models if names == defaults.models._EVENTS else {}), {}, {}

    monkeypatch.setattr(defaults.proofs, "_records", records)
    monkeypatch.setattr(
        defaults.models,
        "read_model",
        lambda _s, mid: {
            "status": "locally_recorded",
            "sync_observation": {
                "observed_at": "2025-12-30T00:00:00+00:00"
                if mid.startswith("b")
                else "2025-12-31T00:00:00+00:00"
            },
        },
    )
    monkeypatch.setattr(
        defaults.assessment,
        "assess_policy",
        lambda *_: (
            {"status": "waiting", "reason": "no_paired_cases"}
            if outcome == "waiting"
            else {
                "status": "observed",
                "outcome": outcome,
                "observed_at": "2026-01-01T00:00:00+00:00",
            }
        ),
    )
    requests = []
    monkeypatch.setattr(
        defaults.future,
        "register_plan",
        lambda _s, request: requests.append(request) or {"status": "locally_recorded"},
    )
    result = defaults.prepare_future_plans(session)
    assert requests[0]["model_id"] == expected * 64
    assert result["plans"][0]["selection"]["policy_id"] == "policy"


def test_open_previous_window_keeps_model_without_reading_future_outcome(monkeypatch):
    session = setup(monkeypatch)
    plan = {
        "model_id": "b" * 64,
        "horizon_protocol_id": "a" * 64,
        "action": "buy",
        "target": "paid_buy_net_profit",
        "fund_codes": ["000001"],
        "forecast_start_time": "20:30",
        "forecast_window_minutes": 15,
        "start_at": "2025-12-01T00:00:00+00:00",
        "end_at": "2026-01-02T00:00:00+00:00",
    }
    event = {"event_id": "e", "record_id": "p", "event_sha256": "sha", "identity": {"plan": plan}}
    model = {
        "record_id": "b" * 64,
        "identity": {"fund_code": "buy", "target": "paid_buy_net_profit"},
    }

    def records(_ledger, _now, *names):
        if names == defaults.policies._NAMES:
            return {"p": event}, {}, {"e": object()}
        return ({"m": model} if names == defaults.models._EVENTS else {}), {}, {}

    monkeypatch.setattr(defaults.proofs, "_records", records)
    monkeypatch.setattr(
        defaults.models,
        "read_model",
        lambda *_: {
            "status": "locally_recorded",
            "sync_observation": {"observed_at": "2025-12-30T00:00:00+00:00"},
        },
    )
    monkeypatch.setattr(
        defaults.assessment,
        "assess_policy",
        lambda *_: (_ for _ in ()).throw(AssertionError("future outcome read")),
    )
    requests = []
    monkeypatch.setattr(
        defaults.future,
        "register_plan",
        lambda _s, request: requests.append(request) or {"status": "locally_recorded"},
    )
    result = defaults.prepare_future_plans(session)
    assert requests[0]["model_id"] == "b" * 64
    assert result["plans"][0]["selection"]["reason"] == "assessment_window_open"


def test_unknown_assessment_does_not_claim_next_window(monkeypatch):
    session = setup(monkeypatch)
    plan = {
        "model_id": "b" * 64,
        "horizon_protocol_id": "a" * 64,
        "action": "buy",
        "target": "paid_buy_net_profit",
        "fund_codes": ["000001"],
        "forecast_start_time": "20:30",
        "forecast_window_minutes": 15,
        "start_at": "2025-12-01T00:00:00+00:00",
        "end_at": "2025-12-31T00:00:00+00:00",
    }
    event = {"event_id": "e", "record_id": "p", "identity": {"plan": plan}}
    monkeypatch.setattr(
        defaults.proofs,
        "_records",
        lambda _l, _n, *names: (
            ({"p": event}, {}, {"e": object()})
            if names == defaults.policies._NAMES
            else ({}, {}, {})
        ),
    )
    monkeypatch.setattr(defaults.assessment, "assess_policy", lambda *_: {"status": "unknown"})
    result = defaults.prepare_future_plans(session)
    assert result["plans"][0]["reason"] == "assessment_unavailable"


@pytest.mark.parametrize(
    ("end_at", "duplicate", "reason"),
    [
        ("2025-12-31T00:00:00+00:00", True, "assessment_window_ambiguous"),
    ],
)
def test_pending_or_ambiguous_latest_window_waits(monkeypatch, end_at, duplicate, reason):
    session = setup(monkeypatch)
    plan = {
        "model_id": "b" * 64,
        "horizon_protocol_id": "a" * 64,
        "action": "buy",
        "target": "paid_buy_net_profit",
        "fund_codes": ["000001"],
        "forecast_start_time": "20:30",
        "forecast_window_minutes": 15,
        "start_at": "2025-12-01T00:00:00+00:00",
        "end_at": end_at,
    }
    events = {"p": {"event_id": "e", "record_id": "p", "identity": {"plan": plan}}}
    finals = {"e": object()}
    if duplicate:
        events["q"] = {"event_id": "f", "record_id": "q", "identity": {"plan": plan}}
        finals["f"] = object()
    monkeypatch.setattr(
        defaults.proofs,
        "_records",
        lambda _l, _n, *names: (
            (events, {}, finals) if names == defaults.policies._NAMES else ({}, {}, {})
        ),
    )
    monkeypatch.setattr(
        defaults.assessment,
        "assess_policy",
        lambda *_: (_ for _ in ()).throw(AssertionError("unexpected assessment")),
    )
    assert defaults.prepare_future_plans(session)["plans"][0]["reason"] == reason
