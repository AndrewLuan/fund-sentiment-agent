"""用隔离的模拟账户核验晋升 CLI 参数、路径和等待状态交接。"""

import json
import sqlite3
from pathlib import Path

import test_live
from test_fixed_horizon_paired_evidence import fixed as fixed
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_liquidation_terms import controlled as controlled
from test_provisional_paired_control import ticking_prepared as ticking_prepared
from typer.testing import CliRunner

from fund_research import fixed_horizon_promotion as promotion
from fund_research.cli import app


def _fixture(tmp_path, *, initialize=True):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    if initialize:
        live.initialize()
    config = tmp_path / "forward.json"
    settings = live.settings.model_copy(update={"root": str(live.root)})
    config.write_text(settings.model_dump_json(), encoding="utf-8")
    return live, config


def _invoke(config, *args):
    return CliRunner().invoke(app, [*args, "--live-config", str(config)])


def test_cli_dispatches_identity_and_preserves_paper_and_ledger(tmp_path, monkeypatch):
    live, config = _fixture(tmp_path)
    with sqlite3.connect(live.paper.path) as db:
        before = list(db.iterdump())
    ledger_before = {path.name: path.read_bytes() for path in live.ledger.root.glob("*.jsonl")}
    protocol_id, policy_id, promotion_id = "a" * 64, "b" * 64, "c" * 64
    calls = []

    def register(session, path, *, fixed_policy_id):
        calls.append(("register", path, fixed_policy_id))
        return {"status": "observed", "record_id": promotion_id, "execution_authorized": False}

    def read(session, path, identity):
        calls.append(("read", path, identity))
        return {"status": "registered", "execution_authorized": False}

    def evaluate(session, path, identity):
        calls.append(("evaluate", path, identity))
        return {
            "status": "waiting",
            "reason": "fixed_executor_case_adapter_unavailable",
            "execution_authorized": False,
        }

    monkeypatch.setattr(promotion, "register_promotion", register)
    monkeypatch.setattr(promotion, "read_promotion", read)
    monkeypatch.setattr(promotion, "evaluate_promotion", evaluate)
    for command, identity, status in (
        ("forward-fixed-promotion-register", policy_id, "observed"),
        ("forward-fixed-promotion-read", promotion_id, "registered"),
        ("forward-fixed-promotion-evaluate", promotion_id, "waiting"),
    ):
        result = _invoke(config, command, protocol_id, identity)
        assert result.exit_code == 0, result.output
        output = json.loads(result.stdout)
        assert output["status"] == status
        assert output["execution_authorized"] is False
    assert calls == [
        ("register", live.root / "provisional-paired" / f"{protocol_id}.sqlite3", policy_id),
        ("read", live.root / "provisional-paired" / f"{protocol_id}.sqlite3", promotion_id),
        ("evaluate", live.root / "provisional-paired" / f"{protocol_id}.sqlite3", promotion_id),
    ]
    with sqlite3.connect(live.paper.path) as db:
        assert list(db.iterdump()) == before
    assert {
        path.name: path.read_bytes() for path in live.ledger.root.glob("*.jsonl")
    } == ledger_before


def test_cli_invalid_identity_and_missing_account_fail_closed(tmp_path):
    live, config = _fixture(tmp_path)
    rejected = _invoke(config, "forward-fixed-promotion-evaluate", "../unsafe", "x" * 64)
    assert rejected.exit_code != 0
    assert "invalid comparison protocol identity" in rejected.output
    assert not (live.root / "provisional-paired").exists()

    other = tmp_path / "missing"
    live.settings = live.settings.model_copy(update={"root": str(other)})
    config.write_text(live.settings.model_dump_json(), encoding="utf-8")
    missing = _invoke(config, "forward-fixed-promotion-register", "a" * 64, "b" * 64)
    assert missing.exit_code != 0
    assert not other.exists()


def test_cli_with_registered_synthetic_fixed_policy(fixed, monkeypatch, tmp_path):
    from contextlib import contextmanager

    from test_fixed_horizon_paired_evidence import register

    from fund_research import cli

    live, _, initialized, _ = fixed
    policy = register(fixed)
    assert policy["status"] == "observed"
    protocol_id = initialized["protocol"]["protocol_id"]
    assert (
        cli._paired_path(live, protocol_id).resolve() == Path(initialized["paired_path"]).resolve()
    )
    config = tmp_path / "unused-forward.json"

    @contextmanager
    def synthetic_session(*_args, **_kwargs):
        yield live

    monkeypatch.setattr(cli, "_existing_research_session", synthetic_session)
    result = _invoke(
        config, "forward-fixed-promotion-register", protocol_id, policy["event"]["record_id"]
    )
    assert result.exit_code == 0, result.output
    created = json.loads(result.stdout)
    assert created["status"] == "observed"
    promotion_id = created["event"]["record_id"]
    result = _invoke(config, "forward-fixed-promotion-read", protocol_id, promotion_id)
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["status"] == "registered"
    result = _invoke(config, "forward-fixed-promotion-evaluate", protocol_id, promotion_id)
    assert result.exit_code == 0, result.output
    status = json.loads(result.stdout)
    assert status["status"] == "waiting"
    assert status["reason"] == "comparison_window_open"
    assert status["execution_authorized"] is False
