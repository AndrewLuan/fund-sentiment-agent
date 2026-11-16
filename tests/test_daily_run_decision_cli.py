"""验证日常候选状态 CLI 的只读行为。"""

import json
import sqlite3

import test_live
from typer.testing import CliRunner

from fund_research.cli import app

rig = test_live.rig


def test_daily_decision_read_only(rig, tmp_path, monkeypatch):
    import fund_research.live as live_module

    live, _, _ = rig
    live.initialize()
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(live.root)}).model_dump_json())
    with sqlite3.connect(live.paper.path) as db:
        before = list(db.iterdump())
    monkeypatch.setattr(
        live_module,
        "fetch_nav_history",
        lambda *a: (_ for _ in ()).throw(AssertionError("network")),
    )
    args = ["forward-daily-decision", "--live-config", str(config), "--account", "frequency"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    output = json.loads(result.stdout)
    assert output["account_id"] == "frequency" and output["status"] == "coverage_unknown"
    assert not output["notify"] and not output["candidate_threshold_met"]
    with sqlite3.connect(live.paper.path) as db:
        assert before == list(db.iterdump())
    assert CliRunner().invoke(app, args[:-2]).exit_code != 0
    assert CliRunner().invoke(app, args[:-1] + ["buy_hold"]).exit_code != 0
    assert CliRunner().invoke(app, args + ["--account", "sentiment"]).exit_code != 0


def test_daily_decision_missing_database(rig, tmp_path):
    live, _, _ = rig
    root = tmp_path / "missing"
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(root)}).model_dump_json())
    result = CliRunner().invoke(
        app, ["forward-daily-decision", "--live-config", str(config), "--account", "frequency"]
    )
    assert result.exit_code != 0 and not root.exists()
