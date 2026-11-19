"""验证暂定模型命令在合成空账户上保留数据不足的边界。"""

import json
from pathlib import Path

import test_live
from typer.testing import CliRunner

from fund_research.cli import app


def test_publish_requires_eligible_candidate_and_status_requires_existing_model(tmp_path):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(live.root)}).model_dump_json())
    runner = CliRunner()
    research = runner.invoke(
        app, ["forward-provisional-trade-research", "--live-config", str(config)]
    )
    assert research.exit_code == 0, research.output
    models = runner.invoke(app, ["forward-provisional-models", "--live-config", str(config)])
    assert models.exit_code == 0, models.output
    assert json.loads(models.stdout)["models"] == []
    run_id = json.loads(research.stdout)["run_id"]
    policy = Path(__file__).resolve().parents[1] / "config/trade-candidate-development-policy.json"
    result = runner.invoke(
        app,
        [
            "forward-provisional-publish",
            "--live-config",
            str(config),
            "--run-id",
            run_id,
            "--policy-file",
            str(policy),
        ],
    )
    assert result.exit_code != 0
    assert "candidate unavailable" in result.output
    assert not (live.root / "provisional-trade-models").exists()
    status = runner.invoke(
        app, ["forward-provisional-model-status", "missing", "--live-config", str(config)]
    )
    assert status.exit_code != 0
    assert "provisional model unavailable" in status.output
