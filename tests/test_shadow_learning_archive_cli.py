"""验证影子日度归档命令使用本地合成账户与版本记录。"""

import json

import test_live
from test_shadow_learning_archive import live_shadow
from typer.testing import CliRunner

from fund_research.cli import app


def test_shadow_daily_command_archives_synthetic_observations(tmp_path):
    live, _, _ = live_shadow(tmp_path)
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(live.root)}).model_dump_json())
    command = ["forward-shadow-daily-cases", "--live-config", str(config)]
    result = CliRunner().invoke(app, command)
    assert result.exit_code == 0, result.output
    output = json.loads(result.stdout)
    assert any(case["status"] == "observed" for case in output["cases"])
    assert all(case["included_in_account_win_rate"] is False for case in output["cases"])
    repeat = CliRunner().invoke(app, command)
    assert repeat.exit_code == 0, repeat.output
    assert [case["archive_event_id"] for case in json.loads(repeat.stdout)["cases"]] == [
        case["archive_event_id"] for case in output["cases"]
    ]


def test_shadow_daily_command_requires_existing_account(tmp_path):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    root = tmp_path / "missing"
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(root)}).model_dump_json())
    result = CliRunner().invoke(app, ["forward-shadow-daily-cases", "--live-config", str(config)])
    assert result.exit_code != 0
    assert not root.exists()
