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
