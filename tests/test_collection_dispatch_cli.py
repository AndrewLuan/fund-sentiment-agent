"""验证广域采集派发命令的请求交接和既有账户边界。"""

import json

import test_live
from typer.testing import CliRunner

from fund_research.cli import app


def test_collection_commands_forward_existing_ledger_requests(tmp_path, monkeypatch):
    from fund_research import collection_dispatch
    from fund_research import collection_report_diagnostics

    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(live.root)}).model_dump_json())
    seen = []

    def plan(ledger, **request):
        assert ledger.root == live.ledger.root
        seen.append(request)
        return {"dispatch_id": "dispatch"}

    def result(ledger, **request):
        assert ledger.root == live.ledger.root
        seen.append(request)
        return {"event_id": "event"}

    def summary(ledger, dispatch_id):
        assert ledger.root == live.ledger.root
        return {"dispatch_id": dispatch_id, "workers": []}

    monkeypatch.setattr(collection_dispatch, "freeze_dispatch", plan)
    monkeypatch.setattr(collection_dispatch, "record_worker_result", result)
    monkeypatch.setattr(collection_report_diagnostics, "summarize_with_report_status", summary)
    data = {
        "handoff_plan_id": "handoff",
        "output_root": str(tmp_path / "sources"),
        "information_cutoff": "2026-11-19T20:38:00+08:00",
        "join_deadline": "2026-11-19T20:37:00+08:00",
        "workers": [],
    }
    spec = tmp_path / "plan.json"
    spec.write_text(json.dumps(data), encoding="utf-8")
    runner = CliRunner()
    response = runner.invoke(
        app, ["forward-collection-plan", str(spec), "--live-config", str(config)]
    )
    assert response.exit_code == 0, response.output
    assert json.loads(response.stdout)["dispatch_id"] == "dispatch"
    worker = {
        "dispatch_id": "dispatch",
        "worker_id": "a",
        "status": "timed_out",
        "started_at": None,
        "completed_at": None,
        "usage": {"search": None, "open": None, "read": None},
        "capture_ids": [],
        "error": "no response",
    }
    spec.write_text(json.dumps(worker), encoding="utf-8")
    response = runner.invoke(
        app, ["forward-collection-result", str(spec), "--live-config", str(config)]
    )
    assert response.exit_code == 0, response.output
    assert json.loads(response.stdout)["event_id"] == "event"
    response = runner.invoke(
        app, ["forward-collection-summary", "dispatch", "--live-config", str(config)]
    )
    assert response.exit_code == 0, response.output
    assert json.loads(response.stdout)["dispatch_id"] == "dispatch"
    assert seen == [data, worker]


def test_collection_rejects_unknown_fields_before_creating_directory(tmp_path):
    spec = tmp_path / "bad.json"
    spec.write_text('{"unexpected": true}', encoding="utf-8")
    missing = tmp_path / "missing"
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(missing)}).model_dump_json())
    for command in ("forward-collection-plan", "forward-collection-result"):
        response = CliRunner().invoke(app, [command, str(spec), "--live-config", str(config)])
        assert response.exit_code != 0
    assert not missing.exists()
