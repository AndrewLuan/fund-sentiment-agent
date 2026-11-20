"""验证自动准备未来窗口时的模型选择和原窗口恢复。"""

from contextlib import nullcontext
from datetime import date, datetime, timezone
from types import SimpleNamespace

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
