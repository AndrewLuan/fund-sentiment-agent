# 功能概述：验证到账影子候选选择与模型登记的 CLI 交接。
# 代码库关系：复用临时 Ledger、合成冻结研究与真实选择/模型模块，替换会话构造边界。
# 输入输出与副作用：只访问 pytest 临时目录，不执行真实行情采集或前向交易。

import json
from contextlib import contextmanager
from datetime import datetime, timezone

from test_paid_shadow_freeze import rig as rig
from test_paid_shadow_selection import _frozen
from typer.testing import CliRunner

from fund_research import cli


def test_selection_and_model_cli_handoff(rig, monkeypatch):
    session, now, plan, frozen = _frozen(rig, monkeypatch)
    modes = []

    @contextmanager
    def existing(_root, _config, accounts, **options):
        modes.append((accounts, options))
        yield session

    monkeypatch.setattr(cli, "_existing_research_session", existing)
    runner = CliRunner()

    def call(*args):
        result = runner.invoke(cli.app, list(args))
        assert result.exit_code == 0, result.output
        return json.loads(result.stdout)

    assert (
        call("forward-shadow-paid-select", plan["plan_id"], frozen["evaluation_id"])["reason"]
        == "training_cutoff_not_passed"
    )
    now[0] = datetime(2027, 1, 1, tzinfo=timezone.utc)
    selected = call("forward-shadow-paid-select", plan["plan_id"], frozen["evaluation_id"])
    assert selected["status"] == "locally_recorded"
    assert (
        call("forward-shadow-paid-selection", selected["selection_id"])["status"]
        == "locally_recorded"
    )
    rejected = call(
        "forward-shadow-paid-model-publish",
        selected["selection_id"],
        "numeric_logistic",
        "wrong-target",
    )
    assert rejected["reason"] == "model_target_mismatch"
    model = call(
        "forward-shadow-paid-model-publish",
        selected["selection_id"],
        "numeric_logistic",
        "paid_buy_net_profit",
    )
    assert model["status"] == "locally_recorded"
    checked = call("forward-shadow-paid-model", model["model_id"])
    assert (
        checked["status"] == "locally_recorded"
        and checked["future_validation"] == "not_established"
    )
    assert modes == [
        (["sentiment"], {"paper_write_lock": True}),
        (["sentiment"], {"paper_write_lock": True}),
        (["sentiment"], {"read_only": True}),
        (["sentiment"], {"paper_write_lock": True}),
        (["sentiment"], {"paper_write_lock": True}),
        (["sentiment"], {"read_only": True}),
    ]
