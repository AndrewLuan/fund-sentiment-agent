"""验证研究计划的时间边界、逐计划失败隔离及模型目标。"""

from contextlib import nullcontext
from datetime import datetime, timezone
from types import SimpleNamespace

from test_paid_shadow_freeze import rig as rig
from typer.testing import CliRunner

from fund_research import cli
from fund_research import paid_shadow_research_daily as daily


def test_research_stages_and_failure_isolation(monkeypatch):
    session = SimpleNamespace(
        lock=nullcontext(),
        ledger=SimpleNamespace(lock=nullcontext()),
        clock=lambda: datetime(2026, 1, 2, tzinfo=timezone.utc),
    )
    plans = {str(i): {"record_id": str(i)} for i in range(4)}
    evaluations = {
        "one": {"record_id": "e1", "identity": {"plan_id": "1"}},
        "three": {"record_id": "e3", "identity": {"plan_id": "3"}},
    }
    monkeypatch.setattr(
        daily.proofs,
        "_records",
        lambda _ledger, _now, *names: (
            plans if names == daily.freeze._PLAN else evaluations,
            {},
            {},
        ),
    )
    monkeypatch.setattr(
        daily.freeze,
        "read_plan",
        lambda _s, plan: {
            "status": "locally_recorded",
            "event": {
                "identity": {
                    "plan": {
                        "training_cutoff": "2026-01-03T00:00:00+00:00"
                        if plan == "0"
                        else "2026-01-01T00:00:00+00:00",
                        "target": "paid_buy_net_profit",
                    }
                }
            },
        },
    )
    monkeypatch.setattr(
        daily.freeze,
        "freeze_evaluation",
        lambda _s, _p: {"status": "waiting", "reason": "insufficient_data"},
    )

    def choose(_s, *, plan_id, evaluation_id):
        if plan_id == "3":
            raise ValueError("synthetic failure")
        return {
            "status": "locally_recorded",
            "selection_id": "s1",
            "event": {"identity": {"choice": {"selected": "numeric_logistic"}}},
        }

    monkeypatch.setattr(daily.selection, "select_candidate", choose)
    calls = []
    monkeypatch.setattr(
        daily.models,
        "publish_model",
        lambda _s, **kw: calls.append(kw) or {"status": "locally_recorded", "model_id": "m1"},
    )
    result = daily.advance_research(session)
    assert result["status"] == "partial"
    assert [row["status"] for row in result["plans"]] == [
        "waiting",
        "locally_recorded",
        "expired",
        "unknown",
    ]
    assert calls == [
        {"selection_id": "s1", "candidate": "numeric_logistic", "target": "paid_buy_net_profit"}
    ]


def test_research_advance_cli_preserves_status(monkeypatch):
    session = object()

    def existing(_root, _config, accounts, **options):
        assert accounts == ["sentiment"]
        assert options == {"paper_write_lock": True}
        return nullcontext(session)

    monkeypatch.setattr(cli, "_existing_research_session", existing)
    monkeypatch.setattr(
        daily, "advance_research", lambda value: {"status": "partial"} if value is session else None
    )
    result = CliRunner().invoke(cli.app, ["forward-shadow-paid-research-advance"])
    assert result.exit_code == 0, result.output
    assert '"partial"' in result.stdout


def test_real_ledger_freezes_and_recovers_selection_without_duplicates(rig):
    session, now, request = rig
    plan = daily.freeze.register_plan(session, request)
    assert plan["status"] == "locally_recorded"
    first = daily.advance_research(session)
    assert first["plans"][0]["status"] == "locally_recorded", first
    assert first["plans"][0]["stage"] == "freeze"
    now[0] = datetime(2027, 1, 1, tzinfo=timezone.utc)
    later = daily.advance_research(session)
    assert later["plans"][0]["status"] == "locally_recorded", later
    repeat = daily.advance_research(session)
    assert repeat["plans"][0]["status"] == "locally_recorded", repeat
    events, _, _ = daily.proofs._records(session.ledger, session.clock(), *daily.selection._EVENTS)
    assert len(events) == 1
