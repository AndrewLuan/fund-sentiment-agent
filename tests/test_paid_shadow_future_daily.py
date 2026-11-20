"""验证未来信号发现、逐建议推进与错误隔离。"""

from contextlib import nullcontext
from datetime import datetime, timezone
from types import SimpleNamespace

from typer.testing import CliRunner

from fund_research import cli
from fund_research import paid_shadow_future_daily as daily


def test_advances_each_waiting_advice_and_preserves_failures(monkeypatch):
    session = SimpleNamespace(
        lock=nullcontext(),
        ledger=SimpleNamespace(lock=nullcontext()),
        clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    monkeypatch.setattr(
        daily.proofs,
        "_records",
        lambda *_: ({"a": {"record_id": "p1"}, "b": {"record_id": "p2"}}, {}, {}),
    )
    monkeypatch.setattr(
        daily.evaluation,
        "coverage",
        lambda _s, plan: {
            "status": "observed",
            "rows": [
                {"status": "waiting_signal"},
                {"status": "waiting_signal", "binding_id": plan},
                {"status": "expired", "binding_id": "old"},
            ],
        },
    )
    calls = []

    def record(_session, *, plan_id, binding_id):
        calls.append((plan_id, binding_id))
        if plan_id == "p1":
            raise ValueError("synthetic failure")
        return {"status": "locally_recorded"}

    monkeypatch.setattr(daily.future, "record_signal", record)
    result = daily.advance_signals(session)
    assert calls == [("p1", "p1"), ("p2", "p2")]
    assert result["status"] == "partial"
    assert result["plans"][0]["signals"][0]["result"]["reason"] == "binding_id_unavailable"
    assert result["plans"][0]["signals"][1]["result"]["status"] == "unknown"
    assert result["plans"][1]["signals"][1]["result"]["status"] == "locally_recorded"
    assert result["plans"][0]["coverage"]["rows"][2]["status"] == "expired"


def test_invalid_plan_discovery_is_unknown(monkeypatch):
    session = SimpleNamespace(
        lock=nullcontext(),
        ledger=SimpleNamespace(lock=nullcontext()),
        clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    monkeypatch.setattr(
        daily.proofs,
        "_records",
        lambda *_: ({"a": {"record_id": "same"}, "b": {"record_id": "same"}}, {}, {}),
    )
    assert daily.advance_signals(session)["status"] == "unknown"


def test_prioritizes_actual_deadline_even_after_plan_end(monkeypatch):
    now = datetime(2026, 1, 3, tzinfo=timezone.utc)
    plan = {
        "model_id": "a" * 64,
        "horizon_protocol_id": "b" * 64,
        "action": "buy",
        "target": "paid_buy_net_profit",
        "fund_codes": ["000001"],
        "forecast_start_time": "20:30",
        "forecast_window_minutes": 15,
        "start_at": "2026-01-01T00:00:00+00:00",
        "end_at": "2026-01-02T00:00:00+00:00",
    }
    events = {
        "old": {"record_id": "a", "identity": {"plan": {**plan, "horizon_protocol_id": "c" * 64}}},
        "current": {"record_id": "z", "identity": {"plan": plan}},
        "invalid": {"record_id": "bad", "identity": {"plan": {}}},
    }
    item = {
        "protocol_id": "b" * 64,
        "action": "buy",
        "fund_code": "000001",
        "information_cutoff": "2026-01-01T12:00:00+00:00",
        "deadline": "2026-01-03T00:01:00+00:00",
    }
    monkeypatch.setattr(
        daily.bindings,
        "_records",
        lambda *_: (
            {
                "one": {"event_id": "e", "record_id": "binding", "identity": {"binding": item}},
                "bad": {"event_id": "incomplete"},
            },
            {},
            {"e": {}},
        ),
    )
    assert daily._priority_order(object(), events, now) == ["z", "a", "bad"]
    valid = {key: value for key, value in events.items() if key != "invalid"}
    assert daily._priority_order(object(), valid, now, urgent_only=True) == ["z"]
    monkeypatch.setattr(
        daily.proofs,
        "_records",
        lambda *_: (
            {"signal": {"event_id": "s", "identity": {"plan_id": "z", "binding_id": "binding"}}},
            {},
            {"s": {}},
        ),
    )
    assert (
        daily._priority_order(SimpleNamespace(ledger=object()), valid, now, urgent_only=True) == []
    )
    item["deadline"] = now.isoformat()
    assert daily._priority_order(object(), events, now) == ["a", "z", "bad"]


def test_priority_hint_failure_preserves_all_plans(monkeypatch):
    now = datetime(2026, 1, 3, tzinfo=timezone.utc)
    events = {"one": {"record_id": "b"}, "two": {"record_id": "a"}}
    monkeypatch.setattr(
        daily.bindings, "_records", lambda *_: (_ for _ in ()).throw(OSError("offline"))
    )
    assert daily._priority_order(object(), events, now) == ["a", "b"]


def test_urgent_scan_executes_only_ready_binding_then_full_scan_keeps_all(monkeypatch):
    now = datetime(2026, 1, 3, tzinfo=timezone.utc)
    session = SimpleNamespace(
        lock=nullcontext(), ledger=SimpleNamespace(lock=nullcontext()), clock=lambda: now
    )
    plan = {
        "model_id": "a" * 64,
        "horizon_protocol_id": "b" * 64,
        "action": "buy",
        "target": "paid_buy_net_profit",
        "fund_codes": ["000001"],
        "forecast_start_time": "20:30",
        "forecast_window_minutes": 15,
        "start_at": "2026-01-01T00:00:00+00:00",
        "end_at": "2026-01-02T00:00:00+00:00",
    }
    events = {
        "old": {"record_id": "a", "identity": {"plan": {**plan, "horizon_protocol_id": "c" * 64}}},
        "urgent": {"record_id": "z", "identity": {"plan": plan}},
    }
    binding = {
        "protocol_id": "b" * 64,
        "action": "buy",
        "fund_code": "000001",
        "information_cutoff": "2026-01-01T12:00:00+00:00",
        "deadline": "2026-01-03T00:01:00+00:00",
    }
    monkeypatch.setattr(
        daily.bindings,
        "_records",
        lambda *_: (
            {"e": {"event_id": "e", "record_id": "binding", "identity": {"binding": binding}}},
            {},
            {"e": {}},
        ),
    )
    monkeypatch.setattr(
        daily.proofs,
        "_records",
        lambda _ledger, _now, *names: (
            (events, {}, {}) if names == daily.future._PLAN else ({}, {}, {})
        ),
    )
    calls = []
    monkeypatch.setattr(
        daily.evaluation,
        "coverage",
        lambda _, plan_id: calls.append(plan_id) or {"status": "observed", "rows": []},
    )
    urgent = daily.advance_signals(session, urgent_only=True)
    assert calls == ["z"] and urgent["scan_scope"] == "urgent_candidates"
    calls.clear()
    full = daily.advance_signals(session)
    assert calls == ["z", "a"] and full["scan_scope"] == "all_plans"
    calls.clear()
    monkeypatch.setattr(
        daily.bindings,
        "_records",
        lambda *_: (_ for _ in ()).throw(OSError("synthetic hint failure")),
    )
    fallback = daily.advance_signals(session, urgent_only=True)
    assert calls == ["a", "z"] and fallback["scan_scope"] == "all_plans_fallback"
    assert fallback["priority_fallback_reason"] == "binding hints unavailable"


def test_cli_exposes_daily_signal_status(monkeypatch):
    session = object()

    def existing(_root, _config, accounts, **options):
        assert accounts == ["frequency", "sentiment"]
        assert options == {"paper_write_lock": True}
        return nullcontext(session)

    monkeypatch.setattr(cli, "_existing_research_session", existing)
    monkeypatch.setattr(
        daily, "advance_signals", lambda value: {"status": "partial"} if value is session else None
    )
    result = CliRunner().invoke(cli.app, ["forward-shadow-paid-future-advance"])
    assert result.exit_code == 0, result.output
    assert '"partial"' in result.stdout


def test_score_all_preserves_waiting_and_isolates_failure(monkeypatch):
    session = SimpleNamespace(
        lock=nullcontext(),
        ledger=SimpleNamespace(lock=nullcontext()),
        clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    monkeypatch.setattr(
        daily.proofs,
        "_records",
        lambda *_: ({"a": {"record_id": "p1"}, "b": {"record_id": "p2"}}, {}, {}),
    )
    calls = []

    def evaluate(_session, plan_id):
        calls.append(plan_id)
        if plan_id == "p1":
            raise OSError("synthetic failure")
        return {"status": "waiting", "reason": "no_paid_nonzero_pairs"}

    monkeypatch.setattr(daily.evaluation, "evaluate", evaluate)
    result = daily.score_registered(session)
    assert calls == ["p1", "p2"]
    assert result["status"] == "partial"
    assert result["plans"][0]["evaluation"]["status"] == "unknown"
    assert result["plans"][1]["evaluation"]["reason"] == "no_paid_nonzero_pairs"


def test_score_all_cli_exposes_status(monkeypatch):
    session = object()

    def existing(_root, _config, accounts, **options):
        assert accounts == ["frequency", "sentiment"]
        assert options == {"paper_write_lock": True}
        return nullcontext(session)

    monkeypatch.setattr(cli, "_existing_research_session", existing)
    monkeypatch.setattr(
        daily, "score_registered", lambda value: {"status": "partial"} if value is session else None
    )
    result = CliRunner().invoke(cli.app, ["forward-shadow-paid-future-score-all"])
    assert result.exit_code == 0, result.output
    assert '"partial"' in result.stdout
