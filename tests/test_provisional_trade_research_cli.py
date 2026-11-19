"""验证暂定交易研究 CLI 的空样本、失败退出与标签质量交接。

使用临时配置、合成账户及本地时钟；读取和写入均限于测试目录，测试不会获取行情。
"""

import json
import sqlite3

import test_live
from typer.testing import CliRunner

from fund_research.cli import app


def _config(live, tmp_path, root=None):
    path = tmp_path / "forward.json"
    settings = live.settings.model_copy(update={"root": str(root or live.root)})
    path.write_text(settings.model_dump_json(), encoding="utf-8")
    return path


def _invoke(config, *options):
    return CliRunner().invoke(
        app,
        ["forward-provisional-trade-research", "--live-config", str(config), *options],
    )


def test_empty_sample_exits_success_with_provisional_quality(tmp_path):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    config = _config(live, tmp_path)
    with sqlite3.connect(live.paper.path) as db:
        before = list(db.iterdump())
    result = _invoke(config)
    assert result.exit_code == 0, result.output
    output = json.loads(result.stdout)
    assert output["status"] == "insufficient_data"
    assert output["identity"]["case_events"] == []
    assert output["identity"]["protocol"]["label_quality"] == "provisional_simulated_ledger"
    assert output["result"]["label_quality"] == "provisional_simulated_ledger"
    assert output["result"]["formal_model_authorization"] is False
    assert output["result"]["preparation_status"] == "insufficient_data"
    assert all(
        candidate["label_quality"] == "provisional_simulated_ledger"
        for candidate in output["result"]["candidates"].values()
    )
    with sqlite3.connect(live.paper.path) as db:
        assert list(db.iterdump()) == before
    repeat = _invoke(config)
    assert repeat.exit_code == 0, repeat.output
    assert json.loads(repeat.stdout)["event_id"] == output["event_id"]
    assert json.loads(repeat.stdout)["created"] is False


def test_missing_account_does_not_create_directory(tmp_path):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    missing = tmp_path / "missing-forward"
    result = _invoke(_config(live, tmp_path, root=missing))
    assert result.exit_code != 0
    assert not missing.exists()


def test_training_failure_returns_nonzero_and_keeps_quality(tmp_path, monkeypatch):
    from fund_research import provisional_trade_research as research

    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()

    def fail(*_args, **_kwargs):
        raise RuntimeError("synthetic fit failure")

    monkeypatch.setattr(research.trade_training, "evaluate_trade_candidates", fail)
    result = _invoke(_config(live, tmp_path))
    assert result.exit_code != 0
    output = json.loads(result.stdout)
    assert output["status"] == "failed"
    assert "synthetic fit failure" in output["result"]["error"]
    assert output["result"]["label_quality"] == "provisional_simulated_ledger"
    assert output["result"]["formal_model_authorization"] is False
