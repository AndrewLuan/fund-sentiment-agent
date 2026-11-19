"""验证配对模拟命令交接本地账户、协议和已有净值批次。"""

import json

import test_live
from typer.testing import CliRunner

from fund_research.cli import app


def test_paired_commands_use_controlled_path_and_existing_batch(tmp_path, monkeypatch):
    from fund_research import (
        provisional_comparison_defaults,
        provisional_liquidation_terms,
        provisional_paired_cases,
        provisional_paired_control,
        provisional_paired_daily,
        provisional_paired_discovery,
        provisional_paired_liquidation,
        provisional_paired_live_evaluation,
        provisional_paired_lot_liquidation,
        provisional_paired_refresh,
        provisional_paired_terminal_evaluation,
    )

    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(live.root)}).model_dump_json())
    policy = tmp_path / "policy.json"
    policy.write_text('{"policy_name":"synthetic"}')
    protocol_id = "a" * 64
    path = live.root / "provisional-paired" / f"{protocol_id}.sqlite3"
    calls = []

    def prepare(session, *, project_root, defaults, selection_policy):
        assert session.root == live.root
        assert defaults == "defaults" and selection_policy == "selection"
        calls.append(("prepare", project_root))
        return {"status": "waiting"}

    def discover(session):
        assert session.root == live.root
        calls.append(("list", None))
        return {"registry_status": "ok"}

    def initialize(session, request):
        assert session.root == live.root
        calls.append(("initialize", request))
        return {"protocol_id": protocol_id}

    def action(session, paired_path, **request):
        assert session.root == live.root and paired_path == path
        calls.append(("action", request))
        return {"decision_id": "decision"}

    def skip(session, paired_path, **request):
        assert session.root == live.root and paired_path == path
        calls.append(("skip", request))
        return {"decision_id": "skip"}

    def apply(session, paired_path, **request):
        assert session.root == live.root and paired_path == path
        calls.append(("apply", request))
        return {"status": "applied"}

    def abandon(session, paired_path, **request):
        assert session.root == live.root and paired_path == path
        calls.append(("abandon", request))
        return {"status": "abandoned"}

    def refresh(session, paired_path, batch):
        assert session.root == live.root and paired_path == path
        calls.append(("refresh", batch))
        return {"batch_id": batch["batch_id"]}

    def evaluation(session, paired_path):
        assert session.root == live.root and paired_path == path
        calls.append(("evaluation", paired_path))
        return {"status": "insufficient"}

    def cases(session, paired_path):
        assert session.root == live.root and paired_path == path
        calls.append(("cases", paired_path))
        return {"arms": {}}

    def terminal(session, paired_path):
        assert session.root == live.root and paired_path == path
        calls.append(("terminal", paired_path))
        return {"status": "pending"}

    def read_terms(session, selected):
        assert session.root == live.root and selected == protocol_id
        calls.append(("terms", selected))
        return {"status": "legacy"}

    def register_terms(session, selected, terms):
        assert session.root == live.root and selected == protocol_id
        assert isinstance(terms, provisional_liquidation_terms.LiquidationTerms)
        calls.append(("register_terms", selected))
        return {"status": "ready"}

    def liquidate(session, paired_path, *, protocol_id, redemption_status):
        assert session.root == live.root and paired_path == path
        assert redemption_status is None
        calls.append(("liquidate", protocol_id))
        return {"status": "pending"}

    def read_lots(session, selected):
        assert session.root == live.root and selected == protocol_id
        calls.append(("lot_terms", selected))
        return {"status": "legacy"}

    def register_lots(session, selected):
        assert session.root == live.root and selected == protocol_id
        calls.append(("register_lots", selected))
        return {"status": "ready"}

    def liquidate_lots(session, paired_path, *, protocol_id, redemption_status):
        assert session.root == live.root and paired_path == path
        assert redemption_status is None
        calls.append(("liquidate_lots", protocol_id))
        return {"status": "pending"}

    monkeypatch.setattr(provisional_paired_control, "initialize_comparison", initialize)
    monkeypatch.setattr(
        provisional_comparison_defaults, "load_defaults", lambda _: ("defaults", "selection")
    )
    monkeypatch.setattr(provisional_comparison_defaults, "prepare_default_comparison", prepare)
    monkeypatch.setattr(provisional_paired_discovery, "discover_paired_comparisons", discover)
    monkeypatch.setattr(provisional_paired_daily, "freeze_action", action)
    monkeypatch.setattr(provisional_paired_daily, "freeze_skip", skip)
    monkeypatch.setattr(provisional_paired_daily, "apply_decision", apply)
    monkeypatch.setattr(provisional_paired_daily, "abandon_decision", abandon)
    monkeypatch.setattr(provisional_paired_refresh, "refresh_paired", refresh)
    monkeypatch.setattr(provisional_paired_live_evaluation, "evaluate_saved_paired", evaluation)
    monkeypatch.setattr(provisional_paired_cases, "audit_paired_cases", cases)
    monkeypatch.setattr(
        provisional_paired_terminal_evaluation, "evaluate_paired_terminal", terminal
    )
    monkeypatch.setattr(provisional_liquidation_terms, "read_liquidation_terms", read_terms)
    monkeypatch.setattr(provisional_liquidation_terms, "register_liquidation_terms", register_terms)
    monkeypatch.setattr(provisional_paired_liquidation, "liquidate_paired", liquidate)
    monkeypatch.setattr(provisional_paired_lot_liquidation, "read_lot_terms", read_lots)
    monkeypatch.setattr(provisional_paired_lot_liquidation, "register_lot_terms", register_lots)
    monkeypatch.setattr(provisional_paired_lot_liquidation, "liquidate_lots", liquidate_lots)
    (live.root / "report.json").write_text(json.dumps({"refresh_batch": {"batch_id": "batch"}}))
    runner = CliRunner()
    commands = [
        ["forward-paired-prepare"],
        ["forward-paired-list"],
        ["forward-paired-initialize", str(policy)],
        [
            "forward-paired-action",
            protocol_id,
            "--intent-id",
            "intent",
            "--prediction-id",
            "prediction",
        ],
        ["forward-paired-skip", protocol_id, "000001", "2026-11-20", "missing evidence"],
        ["forward-paired-apply", protocol_id, "decision"],
        ["forward-paired-abandon", protocol_id, "decision"],
        ["forward-paired-refresh", protocol_id],
        ["forward-paired-evaluation", protocol_id],
        ["forward-paired-cases", protocol_id],
        ["forward-paired-terminal", protocol_id],
        ["forward-paired-liquidation-terms", protocol_id],
        ["forward-paired-register-liquidation", protocol_id],
        ["forward-paired-liquidate", protocol_id],
        ["forward-paired-lot-terms", protocol_id],
        ["forward-paired-register-lots", protocol_id],
        ["forward-paired-liquidate-lots", protocol_id],
    ]
    for command in commands:
        result = runner.invoke(app, [*command, "--live-config", str(config)])
        assert result.exit_code == 0, result.output
    assert [item[0] for item in calls] == [
        "prepare",
        "list",
        "initialize",
        "action",
        "skip",
        "apply",
        "abandon",
        "refresh",
        "evaluation",
        "cases",
        "terminal",
        "terms",
        "register_terms",
        "liquidate",
        "lot_terms",
        "register_lots",
        "liquidate_lots",
    ]
    assert calls[-10][1] == {"batch_id": "batch"}


def test_paired_commands_reject_invalid_protocol_path(tmp_path):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(live.root)}).model_dump_json())
    result = CliRunner().invoke(
        app, ["forward-paired-apply", "../outside", "decision", "--live-config", str(config)]
    )
    assert result.exit_code != 0
    assert "invalid comparison protocol identity" in result.output


def test_liquidation_passes_explicit_fund_redemption_status(tmp_path, monkeypatch):
    from fund_research import provisional_paired_liquidation

    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(live.root)}).model_dump_json())
    status_file = tmp_path / "status.json"
    status_file.write_text(json.dumps({"000001": "unknown"}))
    observed = {}

    def liquidate(session, path, *, protocol_id, redemption_status):
        observed.update(redemption_status)
        return {"status": "pending"}

    monkeypatch.setattr(provisional_paired_liquidation, "liquidate_paired", liquidate)
    result = CliRunner().invoke(
        app,
        [
            "forward-paired-liquidate",
            "a" * 64,
            "--redemption-status-file",
            str(status_file),
            "--live-config",
            str(config),
        ],
    )
    assert result.exit_code == 0, result.output
    assert observed == {"000001": "unknown"}
