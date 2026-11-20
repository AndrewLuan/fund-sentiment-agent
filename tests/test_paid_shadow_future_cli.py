# 功能概述：验证到账影子未来评价 CLI 的参数、会话模式和状态交接。
# 代码库关系：复用真实临时模型/未来计划 fixture；期限绑定和评分输出使用显式合成替身。
# 输入输出与副作用：仅访问 pytest 临时目录，不运行真实行情或真实交易。

import json
from contextlib import contextmanager
from datetime import datetime, timezone

from test_paid_shadow_freeze import rig as rig
from test_paid_shadow_future import setup_future as setup_future
from typer.testing import CliRunner

from fund_research import cli
from fund_research import paid_shadow_future_evaluation as evaluation


def test_future_cli_plan_signal_and_score_handoff(setup_future, monkeypatch, tmp_path):
    session, now, request, _ = setup_future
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

    path = tmp_path / "request.json"
    path.write_text(json.dumps(request))
    plan = call("forward-shadow-paid-future-register", str(path))
    assert plan["status"] == "locally_recorded", plan
    assert call("forward-shadow-paid-future-plan", plan["plan_id"])["status"] == "locally_recorded"
    now[0] = datetime(2027, 1, 2, 12, 10, tzinfo=timezone.utc)
    signal = call("forward-shadow-paid-future-signal", plan["plan_id"], "binding")
    assert signal["status"] == "locally_recorded", signal
    assert (
        call("forward-shadow-paid-future-signal-read", signal["signal_id"])["status"]
        == "locally_recorded"
    )
    monkeypatch.setattr(
        evaluation, "coverage", lambda _session, _id: {"status": "observed", "rows": []}
    )
    monkeypatch.setattr(
        evaluation,
        "evaluate",
        lambda _session, _id: {"status": "waiting", "reason": "no_paid_nonzero_pairs"},
    )
    assert call("forward-shadow-paid-future-coverage", plan["plan_id"])["status"] == "observed"
    assert (
        call("forward-shadow-paid-future-score", plan["plan_id"])["reason"]
        == "no_paid_nonzero_pairs"
    )
    assert modes == [
        (["frequency", "sentiment"], {"paper_write_lock": True}),
        (["frequency", "sentiment"], {"read_only": True}),
        (["frequency", "sentiment"], {"paper_write_lock": True}),
        (["frequency", "sentiment"], {"read_only": True}),
        (["frequency", "sentiment"], {"read_only": True}),
        (["frequency", "sentiment"], {"paper_write_lock": True}),
    ]
