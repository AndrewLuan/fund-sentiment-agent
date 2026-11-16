"""隔离前向监督 CLI 的只读与缺失库测试。"""

import json
import sqlite3

import test_live
from typer.testing import CliRunner

from fund_research.cli import app

rig = test_live.rig


def test_signal_supervision_cli_read_only(rig, tmp_path, monkeypatch):
    import fund_research.live as live_module

    live, _, _ = rig
    live.cycle()
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(live.root)}).model_dump_json())
    with sqlite3.connect(live.paper.path) as db:
        before = list(db.iterdump())
    existing = {str(p.relative_to(live.root)) for p in live.root.rglob("*")}
    monkeypatch.setattr(
        live_module,
        "fetch_nav_history",
        lambda *a: (_ for _ in ()).throw(AssertionError("network")),
    )
    runner = CliRunner()
    result = runner.invoke(
        app, ["forward-signal-supervision", "--live-config", str(config), "--account", "frequency"]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["signals"] == []
    with sqlite3.connect(live.paper.path) as db:
        assert before == list(db.iterdump())
    assert existing == {str(p.relative_to(live.root)) for p in live.root.rglob("*")}
    assert (
        runner.invoke(app, ["forward-signal-supervision", "--live-config", str(config)]).exit_code
        != 0
    )
    assert (
        runner.invoke(
            app,
            ["forward-signal-supervision", "--live-config", str(config), "--account", "buy_hold"],
        ).exit_code
        != 0
    )


def test_signal_supervision_missing_root_no_creation(rig, tmp_path):
    live, _, _ = rig
    root = tmp_path / "missing"
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(root)}).model_dump_json())
    result = CliRunner().invoke(
        app, ["forward-signal-supervision", "--live-config", str(config), "--account", "frequency"]
    )
    assert result.exit_code != 0 and not root.exists()
