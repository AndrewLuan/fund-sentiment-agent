"""用临时模拟账本检查暂定胜率命令的审计交接和只读边界。

复用已冻结买入、卖出及结算的离线合成样本，核对命令返回完整身份与暂定门槛，
并检查已知关联丢失和账户缺失；全部文件和行情均属于临时测试目录。
"""

import json
import sqlite3

from test_provisional_workflow_win_rate import audit as synthetic_audit
from test_workflow_proof_audit import frozen_trades as frozen_trades
from typer.testing import CliRunner

from fund_research.cli import app


def invoke(config):
    return CliRunner().invoke(app, ["forward-provisional-decision", "--live-config", str(config)])


def config_for(live, tmp_path):
    path = tmp_path / "forward.json"
    path.write_text(live.settings.model_copy(update={"root": str(live.root)}).model_dump_json())
    return path


def test_provisional_decision_outputs_proven_transactions_without_mutation(
    frozen_trades, tmp_path, monkeypatch
):
    import fund_research.live as live_module

    live, _ = frozen_trades
    config = config_for(live, tmp_path)
    before = {p: p.read_bytes() for p in live.ledger.root.glob("*.jsonl")}
    with sqlite3.connect(live.paper.path) as db:
        dump = list(db.iterdump())
    monkeypatch.setattr(
        live_module,
        "fetch_nav_history",
        lambda *a: (_ for _ in ()).throw(AssertionError("network access")),
    )
    result = invoke(config)
    assert result.exit_code == 0, result.output
    output = json.loads(result.stdout)
    decision, audit = output["decision"], output["audit"]
    assert decision["sample"]["completed_associated"] == 1
    assert decision["provisional_alert_eligible"] is False
    assert decision["alert_authorized"] is False
    assert decision["limits"]["corporate_action_coverage"] == "unknown"
    assert audit["batches"][0]["identity"]["buy"]["prediction_id"]
    assert audit["batches"][0]["identity"]["sales"][0]["order_id"]
    assert audit["batches"][0]["buy_order_id"] == decision["included"][0]["buy_order_id"]
    assert {p: p.read_bytes() for p in live.ledger.root.glob("*.jsonl")} == before
    with sqlite3.connect(live.paper.path) as db:
        assert list(db.iterdump()) == dump


def test_missing_proof_is_visible_and_excluded(frozen_trades, tmp_path):
    live, _ = frozen_trades
    config = config_for(live, tmp_path)
    application = next((live.root / "applications").glob("*.json"))
    application.unlink()
    result = invoke(config)
    assert result.exit_code == 0, result.output
    output = json.loads(result.stdout)
    assert output["decision"]["sample"]["completed_associated"] == 0
    assert output["decision"]["sample"]["completed_identity_unknown"] == 1
    assert output["audit"]["batches"][0]["workflow_status"] == "unknown"
    assert output["audit"]["batches"][0]["workflow_reason"]


def test_twenty_completed_profits_are_passed_through(tmp_path, monkeypatch):
    import test_live

    from fund_research import workflow_proof_audit

    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    source = synthetic_audit(["1"] * 11 + ["-1"] * 9)
    monkeypatch.setattr(workflow_proof_audit, "audit_proven_workflow", lambda *_: source)
    result = invoke(config_for(live, tmp_path))
    assert result.exit_code == 0, result.output
    output = json.loads(result.stdout)
    assert output["decision"]["provisional_alert_eligible"] is True
    assert output["decision"]["sample"]["completed_associated"] == 20
    assert output["decision"]["sample"]["profitable"] == 11
    assert output["decision"]["alert_authorized"] is False
    assert output["audit"] == source


def test_missing_database_fails_without_creating_it(tmp_path):
    import test_live

    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    missing = tmp_path / "missing"
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(missing)}).model_dump_json())
    result = invoke(config)
    assert result.exit_code != 0
    assert not missing.exists()


def test_failed_audit_returns_no_stale_decision(tmp_path, monkeypatch):
    import test_live

    from fund_research import workflow_proof_audit

    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()

    def fail_audit(*_):
        raise ValueError("synthetic audit failure")

    monkeypatch.setattr(workflow_proof_audit, "audit_proven_workflow", fail_audit)
    result = invoke(config_for(live, tmp_path))
    assert result.exit_code != 0
    assert "synthetic audit failure" in result.output
    assert result.stdout == ""


def test_alert_refresh_and_caller_ack_use_persisted_events(tmp_path, monkeypatch):
    import test_live

    from fund_research import reviewed_workflow_discovery, reviewed_workflow_win_rate

    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    config = config_for(live, tmp_path)
    source = synthetic_audit(["1"] * 11 + ["-1"] * 9)
    monkeypatch.setattr(reviewed_workflow_discovery, "audit_proven_workflow", lambda *_: source)
    monkeypatch.setattr(reviewed_workflow_win_rate, "audit_proven_workflow", lambda *_: source)
    command = ["forward-provisional-alert-refresh", "--live-config", str(config)]
    first = CliRunner().invoke(app, command)
    assert first.exit_code == 0, first.output
    payload = json.loads(first.stdout)
    event = payload["event"]
    assert event["kind"] == "threshold_crossed"
    assert event["delivery_status"] == "unknown"
    assert payload["pending_events"] == [event]
    assert payload["inspection_error"] is None
    assert payload["inspection"]["unknown_count"] == 20
    repeat = CliRunner().invoke(app, command)
    assert repeat.exit_code == 0, repeat.output
    assert json.loads(repeat.stdout)["pending_events"] == [event]
    assert json.loads(repeat.stdout)["event"] is None
    from fund_research import workflow_alert_refresh

    with monkeypatch.context() as failure:

        def fail_inspection(*_args, **_kwargs):
            raise ValueError("synthetic inspection failure")

        failure.setattr(workflow_alert_refresh, "inspect_discovered_workflow", fail_inspection)
        failed = CliRunner().invoke(app, command)
    assert failed.exit_code == 0, failed.output
    failed_payload = json.loads(failed.stdout)
    assert failed_payload["inspection_error"]["message"] == "synthetic inspection failure"
    assert failed_payload["pending_events"] == [event]
    ack = [
        "forward-provisional-alert-ack",
        event["event_id"],
        "--live-config",
        str(config),
    ]
    for _ in range(2):
        result = CliRunner().invoke(app, ack)
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout)["delivery_status"] == "unknown"
        assert json.loads(result.stdout)["acknowledgement"] == "caller_processed"
    assert json.loads(CliRunner().invoke(app, command).stdout)["pending_events"] == []


def test_ack_missing_outbox_preserves_absence(tmp_path):
    import test_live

    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    config = config_for(live, tmp_path)
    result = CliRunner().invoke(
        app,
        ["forward-provisional-alert-ack", "missing", "--live-config", str(config)],
    )
    assert result.exit_code != 0
    assert not (live.root / "provisional-alerts.sqlite3").exists()
