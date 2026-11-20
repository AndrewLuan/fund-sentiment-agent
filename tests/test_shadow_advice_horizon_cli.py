"""离线验证逐建议影子日常命令的参数与状态交接。"""

import json

from test_shadow_advice_horizon_protocol import configured as configured
from typer.testing import CliRunner

from fund_research import cli


def test_horizon_commands_use_existing_session_and_custom_defaults(configured, monkeypatch):
    live, clock, _ = configured
    clock[0] = clock[0].replace(hour=20, minute=0)
    calls = []

    def session(_ctx, _path, *, require_existing=False):
        calls.append(require_existing)
        return live

    monkeypatch.setattr(cli, "_live_session", session)
    runner = CliRunner()
    result = runner.invoke(
        cli.app,
        [
            "forward-shadow-horizon-prepare",
            "--holding-sessions",
            "12",
            "--window-days",
            "45",
            "--exit-submission-cutoff",
            "23:10:00",
        ],
    )
    assert result.exit_code == 0, result.output
    plan = json.loads(result.stdout)
    assert plan["status"] == "ready"
    assert plan["event"]["identity"]["policy"]["holding_sessions"] == 12
    assert plan["event"]["identity"]["policy"]["exit_submission_cutoff"] == "23:10:00"
    result = runner.invoke(cli.app, ["forward-shadow-horizon-step"])
    assert result.exit_code == 0, result.output
    output = json.loads(result.stdout)
    assert output["status"] == "waiting" and output["reason"] == "shadow_store_unavailable"
    assert calls == [True, True]
