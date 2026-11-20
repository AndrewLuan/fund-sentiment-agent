# 功能概述：验证到账影子研究计划及冻结评价的 CLI 参数、会话模式和结果交接。
# 代码库关系：复用临时 Ledger 与合成研究 fixture；CLI 会话只替换构造边界。
# 输入输出与副作用：仅操作 pytest 临时目录，不访问真实账户或金融数据。

import json
from contextlib import contextmanager
from datetime import datetime, timezone
from types import SimpleNamespace

from test_paid_shadow_freeze import rig as rig
from typer.testing import CliRunner

from fund_research import cli, paid_shadow_freeze


def test_paid_freeze_cli_handoff_and_read_only_modes(rig, monkeypatch, tmp_path):
    session, now, request = rig
    sessions = []

    @contextmanager
    def existing(root, config, accounts, **options):
        sessions.append((accounts, options))
        yield session

    monkeypatch.setattr(cli, "_existing_research_session", existing)
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(request))
    runner = CliRunner()

    def call(*args):
        result = runner.invoke(cli.app, list(args))
        assert result.exit_code == 0, result.output
        return json.loads(result.stdout)

    plan = call("forward-shadow-paid-plan-register", str(path))
    assert plan["status"] == "locally_recorded"
    assert call("forward-shadow-paid-plan", plan["plan_id"])["plan_id"] == plan["plan_id"]
    frozen = call("forward-shadow-paid-freeze", plan["plan_id"])
    assert frozen["status"] == "locally_recorded"
    now[0] = datetime(2027, 1, 1, tzinfo=timezone.utc)
    checked = call("forward-shadow-paid-evaluation", frozen["evaluation_id"])
    assert checked["status"] == "locally_recorded"
    assert checked["cross_process_completion_authentication"] == "unknown"
    assert sessions == [
        (["sentiment"], {"paper_write_lock": True}),
        (["sentiment"], {"read_only": True}),
        (["sentiment"], {"paper_write_lock": True}),
        (["sentiment"], {"read_only": True}),
    ]


def test_paid_freeze_cli_preserves_unknown_status(monkeypatch):
    @contextmanager
    def existing(*_args, **_kwargs):
        yield object()

    monkeypatch.setattr(cli, "_existing_research_session", existing)
    monkeypatch.setattr(
        paid_shadow_freeze,
        "freeze_evaluation",
        lambda *_args: {"status": "unknown", "reason": "synthetic_uncertainty"},
    )
    result = CliRunner().invoke(cli.app, ["forward-shadow-paid-freeze", "fixture-plan"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"status": "unknown", "reason": "synthetic_uncertainty"}


def test_paid_plan_prepare_reads_config_and_registers_both_actions(rig, monkeypatch, tmp_path):
    session, _, request = rig
    session.settings = SimpleNamespace(enabled=True, shadow_enabled=True)

    @contextmanager
    def existing(*_args, **_kwargs):
        yield session

    monkeypatch.setattr(cli, "_existing_research_session", existing)
    defaults = tmp_path / "defaults.json"
    policy = tmp_path / "policy.json"
    defaults.write_text("{}")
    policy.write_text(json.dumps(request["selection_policy"]))
    result = CliRunner().invoke(
        cli.app,
        [
            "forward-shadow-paid-plan-prepare",
            "--defaults-file",
            str(defaults),
            "--selection-policy",
            str(policy),
        ],
    )
    assert result.exit_code == 0, result.output
    assert [row["action"] for row in json.loads(result.stdout)["items"]] == ["buy", "sell"]
