"""以隔离模拟账户验证固定期限配对 CLI 的参数交接和等待状态。"""

import json
import socket
import sqlite3

import test_live
from typer.testing import CliRunner

from fund_research import fixed_horizon_paired_defaults as defaults
from fund_research import fixed_horizon_paired_discovery as discovery
from fund_research import fixed_horizon_paired_evidence as evidence
from fund_research import fixed_horizon_paired_executor as executor
from fund_research import fixed_horizon_paired_skip as skip
from fund_research.cli import app


def test_prepare_waits_for_real_executor_without_creating_carrier(tmp_path, monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic CLI attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    config = tmp_path / "forward.json"
    config.write_text(
        live.settings.model_copy(
            update={
                "root": str(live.root),
                "shadow_enabled": True,
                "shadow_buy_amounts": {code: "100" for code in live.funds},
                "shadow_buy_sources": {code: "synthetic fixture" for code in live.funds},
            }
        ).model_dump_json()
    )
    before = {p.name: p.read_bytes() for p in live.ledger.root.glob("*.jsonl")}
    result = CliRunner().invoke(app, ["forward-fixed-paired-prepare", "--live-config", str(config)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        "status": "waiting",
        "reason": "fixed_executor_identity_unavailable",
    }
    assert not (live.root / "provisional-paired").exists()
    assert {p.name: p.read_bytes() for p in live.ledger.root.glob("*.jsonl")} == before


def test_fixed_paired_commands_pass_exact_identity_and_preserve_waiting(tmp_path, monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic CLI attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(live.root)}).model_dump_json())
    policy = tmp_path / "policy.json"
    policy.write_text('{"policy_name":"synthetic"}')
    protocol, policy_id, action_id = "a" * 64, "b" * 64, "c" * 64
    path = live.root / "provisional-paired" / f"{protocol}.sqlite3"
    with sqlite3.connect(live.paper.path) as db:
        before = list(db.iterdump())
    ledger_before = {p.name: p.read_bytes() for p in live.ledger.root.glob("*.jsonl")}
    calls = []

    def prepare(session, **values):
        assert session.root == live.root
        assert values["fixed_defaults"] == {"fixed": True}
        assert values["carrier_defaults"] == {"carrier": True}
        assert values["selection_policy"] == {"selection": True}
        calls.append(("prepare", None))
        return {"status": "waiting", "reason": "fixed_executor_identity_unavailable"}

    def listing(session):
        assert session.root == live.root
        calls.append(("list", None))
        return {"status": "observed", "protocols": []}

    def register(session, paired_path, **values):
        assert session.root == live.root and paired_path == path
        calls.append(("register", values))
        return {"status": "waiting", "reason": "fixed_executor_identity_unavailable"}

    def freeze(session, paired_path, **values):
        assert session.root == live.root and paired_path == path
        calls.append(("action", values))
        return {"status": "observed", "event": {"record_id": action_id}}

    def skipped(session, paired_path, **values):
        assert session.root == live.root and paired_path == path
        calls.append(("skip", values))
        return {"status": "observed"}

    def apply(session, paired_path, **values):
        assert session.root == live.root and paired_path == path
        calls.append(("apply", values))
        return {"status": "unknown"}

    monkeypatch.setattr(discovery, "discover_fixed_paired", listing)
    monkeypatch.setattr(
        defaults,
        "load_defaults",
        lambda _root: ({"fixed": True}, {"carrier": True}, {"selection": True}),
    )
    monkeypatch.setattr(defaults, "prepare_default_fixed_paired", prepare)
    monkeypatch.setattr(evidence, "register_policy", register)
    monkeypatch.setattr(evidence, "freeze_action", freeze)
    monkeypatch.setattr(skip, "freeze_skip", skipped)
    monkeypatch.setattr(executor, "apply_fixed_action", apply)
    runner = CliRunner()
    commands = [
        (["forward-fixed-paired-prepare"], "waiting"),
        (["forward-fixed-paired-list"], "observed"),
        (["forward-fixed-paired-register", protocol, str(policy)], "waiting"),
        (
            [
                "forward-fixed-paired-action",
                protocol,
                policy_id,
                "--intent-id",
                "intent",
                "--prediction-id",
                "prediction",
            ],
            "observed",
        ),
        (
            [
                "forward-fixed-paired-skip",
                protocol,
                policy_id,
                "000001",
                "2026-11-20",
                "missing evidence",
            ],
            "observed",
        ),
        (["forward-fixed-paired-apply", protocol, policy_id, action_id], "unknown"),
    ]
    for args, status in commands:
        result = runner.invoke(app, [*args, "--live-config", str(config)])
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout)["status"] == status
    assert calls == [
        ("prepare", None),
        ("list", None),
        ("register", {"carrier_protocol_id": protocol, "policy": {"policy_name": "synthetic"}}),
        ("action", {"policy_id": policy_id, "intent_id": "intent", "prediction_id": "prediction"}),
        (
            "skip",
            {
                "policy_id": policy_id,
                "fund_code": "000001",
                "target_date": "2026-11-20",
                "reason": "missing evidence",
            },
        ),
        ("apply", {"policy_id": policy_id, "action_id": action_id}),
    ]
    invalid = runner.invoke(
        app,
        [
            "forward-fixed-paired-apply",
            "../bad",
            policy_id,
            action_id,
            "--live-config",
            str(config),
        ],
    )
    assert invalid.exit_code != 0
    assert "invalid comparison protocol identity" in invalid.output
    schema = runner.invoke(app, ["schema", "fixed-horizon-paired"])
    assert schema.exit_code == 0 and "holding_sessions" in schema.stdout
    with sqlite3.connect(live.paper.path) as db:
        assert list(db.iterdump()) == before
    assert {p.name: p.read_bytes() for p in live.ledger.root.glob("*.jsonl")} == ledger_before
