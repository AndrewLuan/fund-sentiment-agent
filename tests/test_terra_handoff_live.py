"""用临时会话验证交接 CLI 和锁定的周期核验。"""

import json
from contextlib import contextmanager
from datetime import timedelta

import pytest
import test_live
from typer.testing import CliRunner

from fund_research.cli import app
from fund_research.models import SearchRunInput
from fund_research.terra_handoff_live import freeze, status

rig = test_live.rig


def test_cli_plan_capture_status_and_historical(rig, tmp_path, monkeypatch):
    import fund_research.cli as cli

    live, clock, state = rig
    live.cycle()

    @contextmanager
    def existing(*args, **kwargs):
        yield live

    monkeypatch.setattr(cli, "_existing_research_session", existing)
    budget = tmp_path / "budget.json"
    budget.write_text(json.dumps(dict(search=2, open=1, read=1)))
    runner = CliRunner()
    response = runner.invoke(app, ["forward-handoff-plan", str(budget)])
    assert response.exit_code == 0, response.output
    plan = json.loads(response.stdout)
    assert runner.invoke(app, ["forward-handoff-plan", str(budget)]).exit_code == 0
    raw = tmp_path / "raw.txt"
    raw.write_text("搜索结果")
    run = live.ledger.add_search_run(
        SearchRunInput(
            provider="fixture",
            query="q",
            parameters={"search_query": [{"q": "q"}]},
            started_at=clock[0],
            completed_at=clock[0],
            outcome="completed",
            results=[],
            raw_response="搜索结果",
        )
    )
    response = runner.invoke(
        app,
        ["forward-handoff-capture", plan["plan_id"], str(run.search_run_id), str(raw), "search"],
    )
    assert response.exit_code == 0, response.output
    result = runner.invoke(app, ["forward-handoff-status", plan["plan_id"]])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["cycle_relation"] == "current"
    clock[0] += timedelta(days=1)
    state["last"] = clock[0].date()
    live.cycle()
    result = runner.invoke(app, ["forward-handoff-status", plan["plan_id"]])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["cycle_relation"] == "historical_or_unknown"


def test_bad_cycle_and_missing_cli_root(rig, tmp_path):
    live, _, _ = rig
    live.cycle()
    cycle_path = live.root / "cycle-latest.json"
    cycle = json.loads(cycle_path.read_text())
    cycle["fund_rules"][next(iter(cycle["fund_rules"]))]["purchase_fee_rate"] = 0.5
    cycle_path.write_text(json.dumps(cycle))
    with pytest.raises(ValueError, match="fund rules"):
        freeze(live, dict(search=1, open=1, read=1))
    missing = tmp_path / "absent"
    config = tmp_path / "config.json"
    config.write_text(live.settings.model_copy(update={"root": str(missing)}).model_dump_json())
    budget = tmp_path / "budget.json"
    budget.write_text("{}")
    result = CliRunner().invoke(
        app, ["forward-handoff-plan", str(budget), "--live-config", str(config)]
    )
    assert result.exit_code != 0 and not missing.exists()


def test_snapshot_change_yields_unknown(rig):
    live, _, _ = rig
    live.cycle()
    plan = freeze(live, dict(search=1, open=1, read=1))
    cycle = json.loads((live.root / "cycle-latest.json").read_text())
    from pathlib import Path

    Path(cycle["snapshot"]).write_bytes(b"changed")
    assert status(live, plan["plan_id"])["cycle_relation"] == "historical_or_unknown"


def test_cycle_lock_blocks_concurrent_freeze(rig):
    from concurrent.futures import ThreadPoolExecutor

    from filelock import Timeout

    live, _, _ = rig
    live.cycle()
    with live.lock:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(freeze, live, dict(search=1, open=1, read=1))
            with pytest.raises(Timeout):
                future.result(timeout=5)
    assert live.ledger._read("terra_handoff_plans") == []
