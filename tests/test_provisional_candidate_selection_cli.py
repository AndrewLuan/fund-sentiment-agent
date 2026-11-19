"""验证暂定候选选择命令使用已有合成研究与明确的开发策略。"""

import json
from pathlib import Path

import test_live
from typer.testing import CliRunner

from fund_research.cli import app


def test_insufficient_research_returns_provisional_baseline(tmp_path):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(live.root)}).model_dump_json())
    research = CliRunner().invoke(
        app, ["forward-provisional-trade-research", "--live-config", str(config)]
    )
    assert research.exit_code == 0, research.output
    run_id = json.loads(research.stdout)["run_id"]
    policy = Path(__file__).resolve().parents[1] / "config/trade-candidate-development-policy.json"
    selected = CliRunner().invoke(
        app,
        [
            "forward-provisional-select",
            "--live-config",
            str(config),
            "--run-id",
            run_id,
            "--policy-file",
            str(policy),
        ],
    )
    assert selected.exit_code == 0, selected.output
    output = json.loads(selected.stdout)
    assert output["selected"] == "baseline"
    assert output["label_quality"] == "provisional_simulated_ledger"
    assert output["formal_model_authorization"] is False
    assert output["reasons"]


def test_select_requires_existing_account(tmp_path):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    root = tmp_path / "absent"
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(root)}).model_dump_json())
    policy = Path(__file__).resolve().parents[1] / "config/trade-candidate-development-policy.json"
    result = CliRunner().invoke(
        app,
        [
            "forward-provisional-select",
            "--live-config",
            str(config),
            "--run-id",
            "missing",
            "--policy-file",
            str(policy),
        ],
    )
    assert result.exit_code != 0
    assert not root.exists()
