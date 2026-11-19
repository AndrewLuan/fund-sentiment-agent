"""验证进度 CLI 接入既有账户，覆盖中断恢复和业务数据隔离。"""

import json
import sqlite3
from contextlib import contextmanager

import test_live
from typer.testing import CliRunner

from fund_research import cli


def _invoke(config, *args):
    return CliRunner().invoke(cli.app, [*args, "--live-config", str(config)])


def _configured(tmp_path):
    live, clock, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    settings = live.settings.model_copy(update={"root": str(live.root)})
    config = tmp_path / "forward.json"
    config.write_text(settings.model_dump_json(), encoding="utf-8")
    return live, clock, config


def _dump(path):
    with sqlite3.connect(path) as db:
        return list(db.iterdump())


def test_refresh_cli_records_stages_without_mutating_business_data(tmp_path, monkeypatch):
    live, _, config = _configured(tmp_path)
    before = _dump(live.paper.path)
    ledger_before = {path.name: path.read_bytes() for path in live.ledger.root.glob("*.jsonl")}
    monkeypatch.setattr(
        live.__class__, "_fetch", lambda *_: (_ for _ in ()).throw(AssertionError("network access"))
    )
    created = _invoke(config, "forward-workflow-start", "refresh", "2026-11-19-2230")
    assert created.exit_code == 0, created.output
    run = json.loads(created.stdout)
    assert run["created"] is True
    run_id = run["run_id"]
    repeat = _invoke(config, "forward-workflow-start", "refresh", "2026-11-19-2230")
    assert json.loads(repeat.stdout)["created"] is False
    start = _invoke(config, "forward-workflow-stage-start", run_id, "refresh", "request-1")
    assert start.exit_code == 0, start.output
    inspect = _invoke(config, "forward-workflow-status", run_id)
    assert inspect.exit_code == 0, inspect.output
    assert json.loads(inspect.stdout)["unfinished"][0]["outcome"] == "unknown"
    blocked = _invoke(config, "forward-workflow-stage-start", run_id, "refresh", "request-2")
    assert blocked.exit_code != 0
    assert "unfinished stage requires recovery" in blocked.output
    refs = tmp_path / "refs.json"
    refs.write_text(json.dumps({"batch_id": "fixture"}), encoding="utf-8")
    done = _invoke(
        config,
        "forward-workflow-stage-finish",
        run_id,
        "refresh",
        "request-1",
        "success",
        "--refs-file",
        str(refs),
    )
    assert done.exit_code == 0, done.output
    state = json.loads(_invoke(config, "forward-workflow-status", run_id).stdout)
    assert state["stages"][0]["refs"] == {"batch_id": "fixture"}
    assert state["stages"][0]["evidence_status"] == "caller_declared"
    assert state["result_authentication"] == "caller_declared"
    assert _dump(live.paper.path) == before
    assert {
        path.name: path.read_bytes() for path in live.ledger.root.glob("*.jsonl")
    } == ledger_before


def test_cli_retry_records_recovery_and_rejects_unreviewed_attempt(tmp_path):
    _, _, config = _configured(tmp_path)
    run_id = json.loads(_invoke(config, "forward-workflow-start", "refresh", "slot").stdout)[
        "run_id"
    ]
    assert _invoke(config, "forward-workflow-stage-start", run_id, "alert", "first").exit_code == 0
    assert (
        _invoke(
            config, "forward-workflow-stage-finish", run_id, "alert", "first", "unknown"
        ).exit_code
        == 0
    )
    rejected = _invoke(config, "forward-workflow-stage-start", run_id, "alert", "second")
    assert rejected.exit_code != 0
    assert "explicit recovery assessment required" in rejected.output
    recovery = tmp_path / "recovery.json"
    recovery.write_text(
        json.dumps({"assessment": "same_idempotent_request", "reference": "outbox-event-1"}),
        encoding="utf-8",
    )
    assert (
        _invoke(
            config,
            "forward-workflow-stage-start",
            run_id,
            "alert",
            "second",
            "--recovery-file",
            str(recovery),
        ).exit_code
        == 0
    )
    status = json.loads(_invoke(config, "forward-workflow-status", run_id).stdout)
    assert status["stages"][-1]["recovery_authentication"] == "caller_declared"
    assert status["stages"][-1]["recovery"]["reference"] == "outbox-event-1"


def test_forecast_cli_forwards_existing_cycle_and_fund_scope(tmp_path, monkeypatch):
    live, clock, config = _configured(tmp_path)
    live.cycle()
    cycle = json.loads((live.root / "cycle-latest.json").read_text())["registry"]["cycle_id"]

    @contextmanager
    def session_for_test(*_args, **_kwargs):
        yield live

    monkeypatch.setattr(cli, "_existing_research_session", session_for_test)
    run = _invoke(
        config, "forward-workflow-start", "forecast", "2025-03-03-2030", "--cycle-id", cycle
    )
    assert run.exit_code == 0, run.output
    run_id = json.loads(run.stdout)["run_id"]
    stage = _invoke(
        config, "forward-workflow-stage-start", run_id, "prediction", "p1", "--fund-code", "000001"
    )
    assert stage.exit_code == 0, stage.output
    clock[0] = clock[0].replace(minute=46)
    late = _invoke(
        config, "forward-workflow-stage-start", run_id, "application", "a1", "--fund-code", "000001"
    )
    assert late.exit_code != 0
    assert "deadline" in late.output
    status = json.loads(_invoke(config, "forward-workflow-status", run_id).stdout)
    assert status["cycle_status"] == "verified"
    assert status["unfinished"][0]["fund_code"] == "000001"
