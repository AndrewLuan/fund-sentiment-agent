"""验证固定期限影子协议、场景及已有净值批次的命令交接。"""

import json

import test_live
from typer.testing import CliRunner

from fund_research.cli import app


def test_counterfactual_commands_handoff_existing_data(tmp_path, monkeypatch):
    from fund_research import (
        shadow_counterfactual_archive,
        shadow_counterfactual_audit,
        shadow_counterfactual_defaults,
        shadow_counterfactual_discovery,
        shadow_counterfactual_evaluation_defaults,
        shadow_counterfactual_evaluation_plan,
        shadow_counterfactual_evaluation_signal,
        shadow_counterfactual_exit,
        shadow_counterfactual_future_coverage,
        shadow_counterfactual_future_score,
        shadow_counterfactual_future_signal,
        shadow_counterfactual_model_load,
        shadow_counterfactual_model_registry,
        shadow_counterfactual_protocol,
        shadow_counterfactual_scenario,
        shadow_counterfactual_training,
    )

    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(live.root)}).model_dump_json())
    policy = tmp_path / "policy.json"
    policy.write_text('{"name":"synthetic"}')
    selection_policy = tmp_path / "selection.json"
    selection_policy.write_text('{"name":"selection"}')
    evaluation_file = tmp_path / "evaluation.json"
    evaluation_file.write_text('{"status":"completed"}')
    (live.root / "report.json").write_text(json.dumps({"refresh_batch": {"batch_id": "batch"}}))
    calls = []

    def prepare(session, *, project_root, defaults):
        assert session.root == live.root and defaults == "defaults"
        calls.append(("prepare", project_root))
        return {"status": "waiting"}

    def register(session, request):
        assert session.root == live.root
        calls.append(("register", request))
        return {"plan_id": "plan"}

    def read(session, plan_id):
        calls.append(("plan", plan_id))
        return {"plan_id": plan_id}

    def create(session, **request):
        calls.append(("create", request))
        return {"scenario_key": "scenario"}

    def discover(session):
        assert session.root == live.root
        calls.append(("list", None))
        return {"plans": [], "scenarios": []}

    def refresh(session, **request):
        calls.append(("refresh", request))
        return {"status": "waiting"}

    def audit(session, **request):
        calls.append(("audit", request))
        return {"status": "unknown"}

    def archive(session, **request):
        calls.append(("archive", request))
        return {"status": "unknown"}

    def cases(session, **request):
        calls.append(("cases", request))
        return {"cases": []}

    def research(session, **request):
        calls.append(("research", request))
        return {"status": "insufficient_data"}

    def publish(session, **request):
        calls.append(("publish", request))
        return {"status": "waiting"}

    def model_status(session, model_id):
        calls.append(("model_status", model_id))
        return {"status": "unknown"}

    def signal(session, **request):
        calls.append(("signal", request))
        return {"status": "unknown"}

    def signals(session):
        calls.append(("signals", None))
        return []

    def register_evaluation(session, request):
        calls.append(("register_evaluation", request))
        return {"status": "registered"}

    def prepare_evaluation(session, *, defaults):
        assert defaults == "evaluation_defaults"
        calls.append(("prepare_evaluation", defaults))
        return {"status": "waiting"}

    def list_evaluations(session):
        calls.append(("list_evaluations", None))
        return {"plans": []}

    def read_evaluation(session, evaluation_plan_id):
        calls.append(("evaluation_plan", evaluation_plan_id))
        return {"status": "unknown"}

    def coverage(session, **request):
        calls.append(("coverage", request))
        return {"status": "waiting"}

    def score(session, **request):
        calls.append(("score", request))
        return {"status": "waiting"}

    def evaluation_signal(session, **request):
        calls.append(("evaluation_signal", request))
        return {"status": "unknown"}

    def evaluation_signals(session):
        calls.append(("evaluation_signals", None))
        return []

    monkeypatch.setattr(shadow_counterfactual_protocol, "register_plan", register)
    monkeypatch.setattr(shadow_counterfactual_defaults, "load_defaults", lambda _: "defaults")
    monkeypatch.setattr(
        shadow_counterfactual_defaults, "prepare_default_shadow_counterfactual", prepare
    )
    monkeypatch.setattr(shadow_counterfactual_protocol, "read_plan", read)
    monkeypatch.setattr(shadow_counterfactual_scenario, "create_scenario", create)
    monkeypatch.setattr(
        shadow_counterfactual_discovery, "discover_shadow_counterfactuals", discover
    )
    monkeypatch.setattr(shadow_counterfactual_exit, "refresh_scenario", refresh)
    monkeypatch.setattr(shadow_counterfactual_audit, "audit_scenario", audit)
    monkeypatch.setattr(shadow_counterfactual_archive, "archive_scenario", archive)
    monkeypatch.setattr(shadow_counterfactual_archive, "training_cases", cases)
    monkeypatch.setattr(
        shadow_counterfactual_training, "evaluate_counterfactual_candidates", research
    )
    monkeypatch.setattr(
        shadow_counterfactual_model_registry, "publish_counterfactual_model", publish
    )
    monkeypatch.setattr(
        shadow_counterfactual_model_load, "inspect_counterfactual_model", model_status
    )
    monkeypatch.setattr(shadow_counterfactual_future_signal, "record_future_signal", signal)
    monkeypatch.setattr(shadow_counterfactual_future_signal, "read_future_signals", signals)
    monkeypatch.setattr(
        shadow_counterfactual_evaluation_plan, "register_future_evaluation", register_evaluation
    )
    monkeypatch.setattr(
        shadow_counterfactual_evaluation_defaults, "load_defaults", lambda _: "evaluation_defaults"
    )
    monkeypatch.setattr(
        shadow_counterfactual_evaluation_defaults,
        "prepare_default_future_evaluation",
        prepare_evaluation,
    )
    monkeypatch.setattr(
        shadow_counterfactual_evaluation_defaults,
        "discover_future_evaluation_plans",
        list_evaluations,
    )
    monkeypatch.setattr(
        shadow_counterfactual_evaluation_plan, "read_future_evaluation", read_evaluation
    )
    monkeypatch.setattr(
        shadow_counterfactual_future_coverage, "evaluate_expected_coverage", coverage
    )
    monkeypatch.setattr(shadow_counterfactual_future_score, "evaluate_paired_future_scores", score)
    monkeypatch.setattr(
        shadow_counterfactual_evaluation_signal, "record_evaluation_signal", evaluation_signal
    )
    monkeypatch.setattr(
        shadow_counterfactual_evaluation_signal, "read_evaluation_signals", evaluation_signals
    )
    commands = [
        ["forward-counterfactual-prepare"],
        ["forward-counterfactual-register", str(policy)],
        ["forward-counterfactual-plan", "plan"],
        ["forward-counterfactual-list"],
        [
            "forward-counterfactual-create",
            "plan",
            "--intent-id",
            "intent",
            "--prediction-id",
            "prediction",
            "--signal-id",
            "signal",
        ],
        ["forward-counterfactual-refresh", "scenario", "--redemption-status", "unknown"],
        ["forward-counterfactual-audit", "scenario"],
        ["forward-counterfactual-archive", "scenario", "--fresh-review"],
        ["forward-counterfactual-cases", "--training-cutoff", "2026-11-20T20:30:00+08:00"],
        [
            "forward-counterfactual-research",
            "plan",
            "--training-cutoff",
            "2026-11-20T20:30:00+08:00",
            "--selection-policy",
            str(selection_policy),
        ],
        [
            "forward-counterfactual-publish",
            str(evaluation_file),
            "--plan-id",
            "plan",
            "--training-cutoff",
            "2026-11-20T20:30:00+08:00",
            "--selection-policy",
            str(selection_policy),
        ],
        ["forward-counterfactual-model-status", "model"],
        [
            "forward-counterfactual-signal",
            "plan",
            "--intent-id",
            "intent",
            "--prediction-id",
            "prediction",
        ],
        ["forward-counterfactual-signals"],
        ["forward-counterfactual-evaluation-prepare"],
        ["forward-counterfactual-evaluation-list"],
        ["forward-counterfactual-evaluation-register", str(policy)],
        ["forward-counterfactual-evaluation-plan", "evaluation"],
        ["forward-counterfactual-coverage", "evaluation"],
        ["forward-counterfactual-score", "evaluation"],
        [
            "forward-counterfactual-evaluation-signal",
            "evaluation",
            "--intent-id",
            "intent",
            "--prediction-id",
            "prediction",
        ],
        ["forward-counterfactual-evaluation-signals"],
    ]
    for command in commands:
        result = CliRunner().invoke(app, [*command, "--live-config", str(config)])
        assert result.exit_code == 0, result.output
    assert [name for name, _ in calls] == [
        "prepare",
        "register",
        "plan",
        "list",
        "create",
        "refresh",
        "audit",
        "archive",
        "cases",
        "research",
        "publish",
        "model_status",
        "signal",
        "signals",
        "prepare_evaluation",
        "list_evaluations",
        "register_evaluation",
        "evaluation_plan",
        "coverage",
        "score",
        "evaluation_signal",
        "evaluation_signals",
    ]
    assert calls[4][1] == {
        "plan_id": "plan",
        "intent_id": "intent",
        "prediction_id": "prediction",
        "signal_id": "signal",
    }
    assert calls[5][1] == {
        "scenario_key": "scenario",
        "nav_batch": {"batch_id": "batch"},
        "redemption_status": "unknown",
    }
    assert calls[6][1] == {"scenario_key": "scenario"}
    assert calls[7][1] == {"scenario_key": "scenario", "fresh_review": True}
    assert calls[8][1] == {"training_cutoff": "2026-11-20T20:30:00+08:00"}
    assert calls[9][1] == {
        "plan_id": "plan",
        "training_cutoff": "2026-11-20T20:30:00+08:00",
        "policy": {"name": "selection"},
        "n_splits": 2,
        "min_train_samples": 4,
    }
    assert calls[10][1] == {**calls[9][1], "evaluation": {"status": "completed"}}
    assert calls[11][1] == "model"
    assert calls[12][1] == {
        "plan_id": "plan",
        "intent_id": "intent",
        "prediction_id": "prediction",
        "model_id": None,
    }
    assert calls[16][1] == {"name": "synthetic"}
    assert calls[17][1] == "evaluation"
    assert calls[18][1] == {"evaluation_plan_id": "evaluation"}
    assert calls[19][1] == {"evaluation_plan_id": "evaluation"}
    assert calls[20][1] == {
        "evaluation_plan_id": "evaluation",
        "intent_id": "intent",
        "prediction_id": "prediction",
    }


def test_cold_protocol_schema_is_available():
    result = CliRunner().invoke(app, ["schema", "counterfactual-cold-protocol"])
    assert result.exit_code == 0, result.output
    assert "shadow_counterfactual_protocol_v2" in result.output
