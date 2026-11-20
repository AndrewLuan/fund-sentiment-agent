"""核对独立配对账户命令的参数及会话权限交接。"""

import json
from contextlib import nullcontext
from types import SimpleNamespace

from typer.testing import CliRunner

from fund_research import cli
from fund_research import paid_shadow_adoption_action as actions
from fund_research import paid_shadow_adoption_carrier as carrier
from fund_research import paid_shadow_adoption_carrier_plan as plans
from fund_research import paid_shadow_adoption_cycle as cycle
from fund_research import paid_shadow_adoption_executor as executor
from fund_research import paid_shadow_adoption_fallback as fallback
from fund_research import provisional_paired_refresh as refresh


def test_execution_commands_route_arguments_and_session_modes(monkeypatch):
    session = object()
    calls = []

    def open_session(_root, _config, accounts, **options):
        calls.append((accounts, options))
        return nullcontext(session)

    monkeypatch.setattr(cli, "_existing_research_session", open_session)
    monkeypatch.setattr(
        plans,
        "register_plan",
        lambda s, carrier_id, selected: {
            "status": "observed",
            "args": [s is session, carrier_id, selected],
        },
    )
    monkeypatch.setattr(
        carrier,
        "initialize",
        lambda s, plan_id: {"status": "observed", "args": [s is session, plan_id]},
    )
    monkeypatch.setattr(
        carrier,
        "read_carrier",
        lambda s, binding: {"status": "observed", "args": [s is session, binding]},
    )
    monkeypatch.setattr(
        actions,
        "freeze_action",
        lambda s, assessment, signal: {
            "status": "observed",
            "args": [s is session, assessment, signal],
        },
    )
    monkeypatch.setattr(
        executor,
        "apply_action",
        lambda s, binding, action: {"status": "observed", "args": [s is session, binding, action]},
    )
    monkeypatch.setattr(
        fallback,
        "freeze_action",
        lambda s, binding, prediction: {
            "status": "observed",
            "args": [s is session, binding, prediction],
        },
    )
    monkeypatch.setattr(
        cycle, "advance", lambda s, binding: {"status": "observed", "args": [s is session, binding]}
    )
    commands = [
        (
            ["forward-shadow-paid-adoption-carrier-plan", "carrier", "--buy-archive", "buy"],
            [True, "carrier", {"buy": "buy", "sell": None}],
            {"paper_write_lock": True},
        ),
        (
            ["forward-shadow-paid-adoption-carrier-bind", "plan"],
            [True, "plan"],
            {"paper_write_lock": True},
        ),
        (
            ["forward-shadow-paid-adoption-carrier-read", "binding"],
            [True, "binding"],
            {"read_only": True},
        ),
        (
            ["forward-shadow-paid-adoption-action-freeze", "archive", "signal"],
            [True, "archive", "signal"],
            {"paper_write_lock": True},
        ),
        (
            ["forward-shadow-paid-adoption-execute", "binding", "action"],
            [True, "binding", "action"],
            {"paper_write_lock": True},
        ),
        (
            ["forward-shadow-paid-adoption-fallback-freeze", "binding", "prediction"],
            [True, "binding", "prediction"],
            {"paper_write_lock": True},
        ),
        (
            ["forward-shadow-paid-adoption-advance", "binding"],
            [True, "binding"],
            {"paper_write_lock": True},
        ),
    ]
    for args, expected, mode in commands:
        result = CliRunner().invoke(cli.app, args)
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout)["args"] == expected
        assert calls.pop() == (["frequency", "sentiment"], mode)


def test_refresh_uses_existing_batch(monkeypatch, tmp_path):
    session = SimpleNamespace(root=tmp_path)
    monkeypatch.setattr(
        cli, "_existing_research_session", lambda *_args, **_kwargs: nullcontext(session)
    )
    monkeypatch.setattr(cli, "read_json", lambda path: {"refresh_batch": {"batch_id": "existing"}})
    monkeypatch.setattr(
        refresh,
        "refresh_adoption_paired",
        lambda s, binding, batch: {"status": "observed", "args": [s is session, binding, batch]},
    )
    result = CliRunner().invoke(cli.app, ["forward-shadow-paid-adoption-refresh", "binding"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["args"] == [True, "binding", {"batch_id": "existing"}]
