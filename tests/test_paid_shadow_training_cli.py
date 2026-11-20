"""以合成结果验证到账影子研究命令的参数与状态交接。"""

import json
from contextlib import contextmanager

from typer.testing import CliRunner

from fund_research import cli, paid_shadow_training


def test_paid_research_discovers_cases_with_explicit_policy(monkeypatch):
    session = object()
    calls = []

    @contextmanager
    def existing(_root, _config, accounts, **options):
        assert accounts == ["sentiment"]
        assert options == {"paper_write_lock": True}
        yield session

    def evaluate(actual, **parameters):
        assert actual is session
        calls.append(parameters)
        return {"status": "waiting", "reason": "insufficient_data"}

    monkeypatch.setattr(cli, "_existing_research_session", existing)
    monkeypatch.setattr(paid_shadow_training, "discover_and_evaluate_paid_shadow", evaluate)
    result = CliRunner().invoke(
        cli.app,
        [
            "forward-shadow-paid-research",
            "--action",
            "sell",
            "--training-cutoff",
            "2026-11-21T12:00:00+08:00",
            "--source-overlap-policy",
            "exploratory_unknown",
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"status": "waiting", "reason": "insufficient_data"}
    assert calls == [
        {
            "action": "sell",
            "training_cutoff": "2026-11-21T12:00:00+08:00",
            "n_splits": 2,
            "min_train_samples": 4,
            "source_overlap_policy": "exploratory_unknown",
        }
    ]
