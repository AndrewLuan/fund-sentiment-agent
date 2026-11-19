"""验证广域证据、未来收益信号与影子分折命令的本地交接。"""

import json

import test_live
from test_shadow_learning_archive import live_shadow
from typer.testing import CliRunner

from fund_research.cli import app
from fund_research.shadow_learning_archive import archive_shadow_daily_cases


def _config(live, tmp_path):
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(live.root)}).model_dump_json())
    return config


def test_shadow_learning_uses_archived_synthetic_cases(tmp_path):
    live, _, _ = live_shadow(tmp_path)
    archive_shadow_daily_cases(live)
    result = CliRunner().invoke(
        app,
        [
            "forward-shadow-learning",
            "--action",
            "buy",
            "--horizon",
            "1",
            "--live-config",
            str(_config(live, tmp_path)),
        ],
    )
    assert result.exit_code == 0, result.output
    output = json.loads(result.stdout)
    assert output["status"] == "insufficient_data"
    assert output["protocol"]["action"] == "buy"
    research = CliRunner().invoke(
        app,
        [
            "forward-shadow-research",
            "--action",
            "buy",
            "--horizon",
            "1",
            "--live-config",
            str(_config(live, tmp_path)),
        ],
    )
    assert research.exit_code == 0, research.output
    evaluated = json.loads(research.stdout)
    assert evaluated["status"] == "insufficient_data"
    assert evaluated["included_in_account_win_rate"] is False


def test_collection_audit_and_profit_signal_pass_explicit_identities(tmp_path, monkeypatch):
    from fund_research import (
        collection_input_audit,
        collection_input_preflight,
        provisional_future_evaluation,
        provisional_future_signal,
    )

    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    config = _config(live, tmp_path)
    calls = []

    def audit(session, dispatch_id, bundle_id, *, direct_evidence_ids):
        assert session.root == live.root
        calls.append((dispatch_id, bundle_id, direct_evidence_ids))
        return {"execution_enforced": False}

    def freeze(session, *, model_id, intent_id, prediction_id):
        assert session.root == live.root
        calls.append((model_id, intent_id, prediction_id))
        return {"probability_target": "simulated_final_net_profit"}

    def preflight(session, **request):
        assert session.root == live.root
        calls.append(
            (request["dispatch_id"], request["evidence_ids"], request["direct_evidence_ids"])
        )
        return {"status": "ready"}

    def evaluate(session):
        assert session.root == live.root
        calls.append(("evaluate",))
        return {"scope": "provisional"}

    monkeypatch.setattr(collection_input_audit, "audit_collection_input", audit)
    monkeypatch.setattr(collection_input_preflight, "preflight_collection_input", preflight)
    monkeypatch.setattr(provisional_future_signal, "freeze_provisional_profit_signal", freeze)
    monkeypatch.setattr(
        provisional_future_evaluation, "evaluate_provisional_future_signals", evaluate
    )
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "forward-collection-input-audit",
            "dispatch",
            "bundle",
            "--direct-evidence",
            "direct",
            "--live-config",
            str(config),
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["execution_enforced"] is False
    request = tmp_path / "input.json"
    request.write_text(
        json.dumps(
            {
                "cycle_id": "a" * 64,
                "fund_code": "000001",
                "method_id": "method",
                "evidence_ids": ["direct"],
                "information_cutoff": "2026-11-19T20:38:00+08:00",
            }
        )
    )
    result = runner.invoke(
        app,
        [
            "forward-collection-preflight",
            "dispatch",
            str(request),
            "--direct-evidence",
            "direct",
            "--live-config",
            str(config),
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["status"] == "ready"
    result = runner.invoke(
        app,
        [
            "forward-provisional-profit-signal",
            "--model-id",
            "model",
            "--intent-id",
            "intent",
            "--prediction-id",
            "prediction",
            "--live-config",
            str(config),
        ],
    )
    assert result.exit_code == 0, result.output
    result = runner.invoke(
        app, ["forward-provisional-future-evaluation", "--live-config", str(config)]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["scope"] == "provisional"
    assert calls == [
        ("dispatch", "bundle", ["direct"]),
        ("dispatch", ["direct"], ["direct"]),
        ("model", "intent", "prediction"),
        ("evaluate",),
    ]
