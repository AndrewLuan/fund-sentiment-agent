"""离线验证前向模型开发评价 CLI。"""

import json
import sqlite3

import test_live
from typer.testing import CliRunner

from fund_research.cli import app

rig = test_live.rig


def test_read_only_empty_evaluation(rig, tmp_path, monkeypatch):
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
    args = ["forward-model-evaluation", "--live-config", str(config), "--account", "frequency"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    value = json.loads(result.stdout)
    assert value["evaluation_mode"] == "development_observation"
    assert value["date_weighting"] == "equal_target_dates" and value["metrics"] is None
    assert value["exclusions"] == dict(pending=0, overlap=0, unknown=0, zero=0)
    with sqlite3.connect(live.paper.path) as db:
        assert before == list(db.iterdump())
    assert CliRunner().invoke(app, args[:-2]).exit_code != 0
    assert CliRunner().invoke(app, args[:-1] + ["buy_hold"]).exit_code != 0


def test_missing_account_does_not_create_root(rig, tmp_path):
    live, _, _ = rig
    root = tmp_path / "missing"
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(root)}).model_dump_json())
    result = CliRunner().invoke(
        app, ["forward-model-evaluation", "--live-config", str(config), "--account", "frequency"]
    )
    assert result.exit_code != 0 and not root.exists()
