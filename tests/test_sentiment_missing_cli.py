"""离线验证缺证恢复入口对真实合成决策和模拟订单的交接。"""

import json
from contextlib import contextmanager
from datetime import timedelta

import test_live
from test_sentiment_missing_decision import _make_rig
from typer.testing import CliRunner

from fund_research import cli


def _session(monkeypatch, live):
    @contextmanager
    def existing(*args, **kwargs):
        yield live

    monkeypatch.setattr(cli, "_existing_research_session", existing)


def _call(*args):
    result = CliRunner().invoke(cli.app, list(args))
    assert result.exit_code == 0, (result.output, result.exception)
    return json.loads(result.output)


def test_missing_cli_policy_register_and_read(tmp_path, monkeypatch):
    live, clock, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    _session(monkeypatch, live)
    request = tmp_path / "policy.json"
    request.write_text(
        json.dumps(
            {
                "start_at": (clock[0] + timedelta(minutes=1)).isoformat(),
                "end_at": (clock[0] + timedelta(days=3)).isoformat(),
            }
        )
    )
    saved = _call("forward-missing-policy-register", str(request))
    policy_id = saved["event"]["record_id"]
    assert _call("forward-missing-policy-read", policy_id)["status"] == "registered"
    discovered = _call("forward-missing-list")
    assert discovered["policies"] == [{"record_id": policy_id, "status": "registered"}]
    assert discovered["decisions"] == []


def test_missing_prepare_cli_reuses_future_policy(tmp_path, monkeypatch):
    live, clock, _ = test_live.rig.__wrapped__(tmp_path)
    clock[0] = clock[0].replace(hour=20, minute=0)
    live.initialize()
    _session(monkeypatch, live)
    options = tmp_path / "defaults.json"
    options.write_text(
        json.dumps({"action": "hold", "window_days": 10, "minimum_lead_minutes": 10})
    )
    first = _call("forward-missing-prepare", "--defaults-file", str(options))
    second = _call("forward-missing-prepare", "--defaults-file", str(options))
    assert first["status"] == second["status"] == "ready"
    assert first["created"] and not second["created"]
    assert first["policy_id"] == second["policy_id"]
    assert first["window"]["action"] == "hold"


def test_missing_cli_freezes_recovers_and_applies_once(tmp_path, monkeypatch):
    live, clock, _, ids = _make_rig(tmp_path)
    _session(monkeypatch, live)
    clock[0] += timedelta(minutes=5)
    request = tmp_path / "decision.json"
    request.write_text(json.dumps(ids))
    saved = _call("forward-missing-decision", str(request))
    decision_id = saved["event"]["record_id"]
    assert _call("forward-missing-decision-read", decision_id)["status"] == "recorded"
    rows = _call("forward-missing-list")["decisions"]
    assert len(rows) == 1 and rows[0]["status"] == "recorded"
    assert rows[0]["record_id"] == decision_id
    clock[0] += timedelta(microseconds=1)
    first = _call("forward-missing-apply", decision_id)
    second = _call("forward-missing-apply", decision_id)
    assert first["status"] == second["status"] == "submitted"
    assert first["sentiment_success_eligible"] is False
    assert len(live.paper.report("sentiment", [])["orders"]) == 1


def test_missing_cli_saves_capture_review_declaration(tmp_path, monkeypatch):
    from fund_research import collection_dispatch
    from fund_research.models import SearchRunInput
    from fund_research.terra_handoff import record_capture

    live, clock, _, ids = _make_rig(tmp_path)
    _session(monkeypatch, live)
    plan = collection_dispatch._read_plan(live.ledger, ids["dispatch_id"])
    folder = tmp_path / "collection" / "web"
    folder.mkdir(parents=True, exist_ok=True)
    raw = folder / "capture.txt"
    raw.write_text("synthetic raw data")
    run = live.ledger.add_search_run(
        SearchRunInput(
            provider="synthetic",
            query="fixture",
            started_at=clock[0],
            completed_at=clock[0],
            outcome="completed",
            results=[{"url": "https://fixture.invalid/item"}],
        )
    )
    record_capture(
        live.ledger,
        plan_id=plan["handoff_plan_id"],
        kind="search",
        search_run_id=run.search_run_id,
        path=raw,
    )
    clock[0] += timedelta(minutes=5)
    request = tmp_path / "capture-decision.json"
    request.write_text(
        json.dumps(
            {
                **ids,
                "capture_reviews": {
                    str(run.search_run_id): {"status": "unreadable", "detail": "fixture error"}
                },
            }
        )
    )
    saved = _call("forward-missing-decision", str(request))
    declaration = saved["event"]["identity"]["capture_declarations"][0]
    assert declaration["status"] == "unreadable"
    assert declaration["authentication"] == "caller_declared"
    assert declaration["search_run_id"] == str(run.search_run_id)


def test_discovery_preserves_unverified_record(tmp_path, monkeypatch):
    live, clock, _, ids = _make_rig(tmp_path)
    _session(monkeypatch, live)
    clock[0] += timedelta(minutes=5)
    request = tmp_path / "decision.json"
    request.write_text(json.dumps(ids))
    saved = _call("forward-missing-decision", str(request))
    from fund_research import sentiment_missing_decision

    def unavailable(*args):
        raise ValueError("source unavailable")

    monkeypatch.setattr(sentiment_missing_decision, "read_missing_decision", unavailable)
    row = _call("forward-missing-list")["decisions"][0]
    assert row["record_id"] == saved["event"]["record_id"]
    assert row["status"] == "unknown" and row["reason"] == "source unavailable"


def test_cli_uses_existing_research_session_for_saved_policy(tmp_path, monkeypatch):
    live, clock, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(live.root)}).model_dump_json())
    original = cli._existing_research_session

    @contextmanager
    def timed(*args, **kwargs):
        with original(*args, **kwargs) as session:
            session.clock = session.ledger.clock = session.paper.clock = lambda: clock[0]
            yield session

    monkeypatch.setattr(cli, "_existing_research_session", timed)
    request = tmp_path / "policy.json"
    request.write_text(
        json.dumps(
            {
                "start_at": (clock[0] + timedelta(minutes=1)).isoformat(),
                "end_at": (clock[0] + timedelta(days=1)).isoformat(),
            }
        )
    )
    saved = _call("forward-missing-policy-register", str(request), "--live-config", str(config))
    checked = _call(
        "forward-missing-policy-read", saved["event"]["record_id"], "--live-config", str(config)
    )
    assert checked["status"] == "registered"


def test_missing_prepare_cli_uses_existing_session(tmp_path, monkeypatch):
    live, clock, _ = test_live.rig.__wrapped__(tmp_path)
    clock[0] = clock[0].replace(hour=20, minute=0)
    live.initialize()
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(live.root)}).model_dump_json())
    options = tmp_path / "defaults.json"
    options.write_text("{}")
    original = cli._existing_research_session

    @contextmanager
    def timed(*args, **kwargs):
        with original(*args, **kwargs) as session:
            session.clock = session.ledger.clock = session.paper.clock = lambda: clock[0]
            yield session

    monkeypatch.setattr(cli, "_existing_research_session", timed)
    args = (
        "forward-missing-prepare",
        "--defaults-file",
        str(options),
        "--live-config",
        str(config),
    )
    first, second = _call(*args), _call(*args)
    assert first["created"] and not second["created"]
    assert first["policy_id"] == second["policy_id"]


def test_cli_uses_existing_session_to_freeze_and_apply(tmp_path, monkeypatch):
    live, clock, _, ids = _make_rig(tmp_path)
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(live.root)}).model_dump_json())
    original = cli._existing_research_session

    @contextmanager
    def timed(*args, **kwargs):
        with original(*args, **kwargs) as session:
            session.clock = session.ledger.clock = session.paper.clock = lambda: clock[0]
            yield session

    monkeypatch.setattr(cli, "_existing_research_session", timed)
    clock[0] += timedelta(minutes=5)
    request = tmp_path / "decision.json"
    request.write_text(json.dumps(ids))
    saved = _call("forward-missing-decision", str(request), "--live-config", str(config))
    identity = saved["event"]["record_id"]
    listed = _call("forward-missing-list", "--live-config", str(config))
    assert listed["decisions"][0]["status"] == "recorded"
    clock[0] += timedelta(microseconds=1)
    result = _call("forward-missing-apply", identity, "--live-config", str(config))
    assert result["status"] == "submitted"
    assert len(live.paper.report("sentiment", [])["orders"]) == 1
