"""禁网验证通用载体晋升政策、评价绑定和只读评价的 CLI 交接。"""

import json
import socket
import sqlite3

import test_live
from typer.testing import CliRunner

from fund_research import fixed_horizon_promotion_defaults as defaults
from fund_research import fixed_horizon_promotion_evaluator_binding as bindings
from fund_research import fixed_horizon_promotion_v2 as policy
from fund_research import fixed_horizon_promotion_v2_evaluation as evaluation
from fund_research.cli import app


def test_v2_cli_passes_exact_frozen_identities_without_account_writes(tmp_path, monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic promotion CLI attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(live.root)}).model_dump_json())
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text('{"max_single_loss":"0.1"}')
    protocol, fixed_id, promotion_id, binding_id = "a" * 64, "b" * 64, "c" * 64, "d" * 64
    path = live.root / "provisional-paired" / f"{protocol}.sqlite3"
    with sqlite3.connect(live.paper.path) as db:
        before = list(db.iterdump())
    calls = []

    def prepare(session, target, **values):
        assert session.root == live.root and target == path
        values["defaults"] = values["defaults"]()
        calls.append(("prepare", values))
        return {"status": "waiting", "reason": "evaluator_unavailable"}

    def register(session, target, **values):
        assert session.root == live.root and target == path
        calls.append(("register", values))
        return {"status": "observed"}

    def read(session, target, value):
        assert session.root == live.root and target == path
        calls.append(("read", value))
        return {"status": "registered"}

    def bind(session, target, **values):
        assert session.root == live.root and target == path
        calls.append(("bind", values))
        return {"status": "waiting", "reason": "evaluator_identity_unavailable"}

    def read_binding(session, target, value):
        assert session.root == live.root and target == path
        calls.append(("binding", value))
        return {"status": "unknown"}

    def evaluate(session, target, **values):
        assert session.root == live.root and target == path
        calls.append(("evaluate", values))
        return {"status": "waiting", "reason": "comparison_window_open"}

    monkeypatch.setattr(policy, "register_promotion", register)
    monkeypatch.setattr(defaults, "load_defaults", lambda _root: {"configured": True})
    monkeypatch.setattr(defaults, "prepare_default_promotion", prepare)
    monkeypatch.setattr(policy, "read_promotion", read)
    monkeypatch.setattr(bindings, "register_binding", bind)
    monkeypatch.setattr(bindings, "read_binding", read_binding)
    monkeypatch.setattr(evaluation, "evaluate_promotion", evaluate)
    commands = [
        (["forward-fixed-promotion-v2-prepare", protocol, fixed_id], "waiting"),
        (["forward-fixed-promotion-v2-register", protocol, fixed_id, str(thresholds)], "observed"),
        (["forward-fixed-promotion-v2-read", protocol, promotion_id], "registered"),
        (["forward-fixed-promotion-v2-bind", protocol, promotion_id], "waiting"),
        (["forward-fixed-promotion-v2-binding", protocol, binding_id], "unknown"),
        (["forward-fixed-promotion-v2-evaluate", protocol, promotion_id, binding_id], "waiting"),
    ]
    runner = CliRunner()
    for args, status in commands:
        result = runner.invoke(app, [*args, "--live-config", str(config)])
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout)["status"] == status
    assert calls == [
        ("prepare", {"fixed_policy_id": fixed_id, "defaults": {"configured": True}}),
        ("register", {"fixed_policy_id": fixed_id, "thresholds": {"max_single_loss": "0.1"}}),
        ("read", promotion_id),
        ("bind", {"promotion_id": promotion_id}),
        ("binding", binding_id),
        ("evaluate", {"promotion_id": promotion_id, "binding_id": binding_id}),
    ]
    with sqlite3.connect(live.paper.path) as db:
        assert list(db.iterdump()) == before
