"""用临时账户验证胜率查询入口只读，并检查账户和缺库边界。"""

import json
import sqlite3

import test_live
from typer.testing import CliRunner

from fund_research.cli import app

rig = test_live.rig


def test_forward_trade_success_is_read_only(rig, tmp_path):
    live, _, _ = rig
    live.initialize()
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(live.root)}).model_dump_json())
    with sqlite3.connect(live.paper.path) as db:
        before = list(db.iterdump())
    runner = CliRunner()
    result = runner.invoke(app, ["forward-trade-success", "--live-config", str(config)])
    assert result.exit_code == 0, result.output
    summary = json.loads(result.stdout)
    assert summary["account_id"] == "sentiment"
    assert summary["completed"] == 0 and summary["threshold_met"] is False
    with sqlite3.connect(live.paper.path) as db:
        assert list(db.iterdump()) == before
    rejected = runner.invoke(
        app, ["forward-trade-success", "--account", "buy_hold", "--live-config", str(config)]
    )
    assert rejected.exit_code != 0


def test_forward_trade_success_does_not_create_missing_database(rig, tmp_path):
    live, _, _ = rig
    missing = tmp_path / "missing"
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(missing)}).model_dump_json())
    result = CliRunner().invoke(app, ["forward-trade-success", "--live-config", str(config)])
    assert result.exit_code != 0
    assert not missing.exists()
