"""隔离账户测试开发模型和前向信号命令。"""

import json
import sqlite3

import test_live
from test_trade_candidate_selection import POLICY
from typer.testing import CliRunner

from fund_research.cli import app

rig = test_live.rig


def setup_cli(rig, tmp_path, monkeypatch):
    from fund_research import trade_research

    live, _, _ = rig
    live.initialize()
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(live.root)}).model_dump_json())
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps(POLICY))
    monkeypatch.setattr(
        trade_research,
        "_read_runs",
        lambda *args: [{"identity": {"protocol": {"account_ids": ["frequency"]}}}],
    )
    return live, config, policy


def test_publish_account_binding_and_failure(rig, tmp_path, monkeypatch):
    from fund_research import trade_model_publish

    live, config, policy = setup_cli(rig, tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(
        trade_model_publish,
        "publish_live_candidate",
        lambda session, run, p: calls.append(run) or {"status": "committed", "created": True},
    )
    args = [
        "forward-publish-model",
        "--live-config",
        str(config),
        "--policy-file",
        str(policy),
        "--run-id",
        "run",
        "--account",
    ]
    with sqlite3.connect(live.paper.path) as db:
        before = list(db.iterdump())
    runner = CliRunner()
    assert runner.invoke(app, args + ["sentiment"]).exit_code != 0 and calls == []
    result = runner.invoke(app, args + ["frequency"])
    assert result.exit_code == 0 and calls == ["run"] and json.loads(result.stdout)["created"]
    with sqlite3.connect(live.paper.path) as db:
        assert before == list(db.iterdump())

    def unavailable(*args):
        raise ValueError("candidate unavailable")

    monkeypatch.setattr(trade_model_publish, "publish_live_candidate", unavailable)
    assert runner.invoke(app, args + ["frequency"]).exit_code != 0


def test_freeze_checks_current_model_and_frozen_history(rig, tmp_path, monkeypatch):
    from fund_research import trade_forward_signals
    from fund_research.ledger import Ledger

    live, config, policy = setup_cli(rig, tmp_path, monkeypatch)
    original = Ledger._read

    def read(self, name):
        if name == "trade_model_registry":
            return [{"event_id": "model-event", "identity": {"research_run_id": "run"}}]
        return original(self, name)

    monkeypatch.setattr(Ledger, "_read", read)
    monkeypatch.setattr(trade_forward_signals, "_records", lambda *args: [])
    calls = []

    def freeze(*args, **kwargs):
        calls.append(kwargs["expected_accounts"])
        if kwargs["expected_accounts"] != ["frequency"]:
            raise ValueError("account scope changed")
        return {"status": "committed", "created": False, "verification": "frozen_history"}

    monkeypatch.setattr(trade_forward_signals, "freeze_live_signal", freeze)
    args = [
        "forward-freeze-signal",
        "--live-config",
        str(config),
        "--policy-file",
        str(policy),
        "--prediction-id",
        "p",
        "--account",
    ]
    runner = CliRunner()
    assert runner.invoke(app, args + ["sentiment"]).exit_code != 0
    result = runner.invoke(app, args + ["frequency"])
    assert result.exit_code == 0 and json.loads(result.stdout)["verification"] == "frozen_history"


def test_missing_account_database_not_created(rig, tmp_path):
    live, _, _ = rig
    root = tmp_path / "missing"
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(root)}).model_dump_json())
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps(POLICY))
    for command, key in [
        ("forward-publish-model", "--run-id"),
        ("forward-freeze-signal", "--prediction-id"),
    ]:
        args = [
            command,
            "--live-config",
            str(config),
            "--policy-file",
            str(policy),
            key,
            "x",
            "--account",
            "frequency",
        ]
        assert CliRunner().invoke(app, args).exit_code != 0
    assert not root.exists()
