"""验证 V3 CLI 的现有会话、路径与待完成互斥状态。"""

import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from fund_research import cli
from fund_research import main_strategy_atomic_executor as executor
from fund_research import main_strategy_auto_route as route
from fund_research import main_strategy_eligibility_v3 as eligibility
from fund_research import main_strategy_policy_v3 as policy


@pytest.fixture
def calls(monkeypatch):
    seen = []
    session = SimpleNamespace()

    @contextmanager
    def existing(root, config, accounts, **options):
        seen.append(("session", root, config, accounts, options))
        yield session

    def stub(label):
        def invoke(actual, *args, **kwargs):
            assert actual is session
            seen.append((label, args, kwargs))
            return {"status": "observed", "label": label}

        return invoke

    monkeypatch.setattr(cli, "_existing_research_session", existing)
    for module, name, label in (
        (policy, "register_main_strategy_plan", "register"),
        (policy, "read_main_strategy_plan", "plan"),
        (eligibility, "record_main_strategy_eligibility", "qualify"),
        (eligibility, "read_main_strategy_eligibility", "qualification"),
        (route, "freeze_qualified_action", "freeze"),
        (executor, "apply_future_strategy", "apply"),
        (executor, "inspect_existing_execution", "execution"),
    ):
        monkeypatch.setattr(module, name, stub(label))
    return seen


def test_v3_cli_routes_all_commands_and_resolves_paired_path(calls, monkeypatch, tmp_path):
    monkeypatch.setattr(policy, "_LEGACY_INTERLOCK_READY", True)
    request = tmp_path / "request.json"
    request.write_text('{"fixture": true}')
    config = tmp_path / "config" / "project.toml"
    config.parent.mkdir()
    config.write_bytes(Path("config/project.toml").read_bytes())
    runner = CliRunner()
    commands = [
        ("register", [str(request)]),
        ("plan", ["plan-id"]),
        ("qualify", ["plan-id", "binding-id", "relative.sqlite"]),
        ("qualification", ["eligibility-id", "relative.sqlite"]),
        ("freeze", ["plan-id", "intent-id", "prediction-id"]),
        ("apply", ["action-id", "eligibility-id", "relative.sqlite"]),
        ("execution", ["action-id"]),
    ]
    for label, args in commands:
        result = runner.invoke(
            cli.app, ["--config", str(config), f"forward-main-strategy-v3-{label}", *args]
        )
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout) == {"status": "observed", "label": label}
    by_label = {row[0]: row for row in calls if row[0] != "session"}
    assert by_label["register"][1] == ({"fixture": True},)
    assert by_label["qualify"][1] == (tmp_path / "relative.sqlite",)
    assert by_label["qualification"][1] == (tmp_path / "relative.sqlite", "eligibility-id")
    assert by_label["apply"][2]["paired_path"] == tmp_path / "relative.sqlite"
    assert by_label["freeze"][2] == {
        "plan_id": "plan-id",
        "intent_id": "intent-id",
        "prediction_id": "prediction-id",
        "paired_path": None,
    }
    sessions = [row for row in calls if row[0] == "session"]
    assert all(row[3] == ["sentiment"] for row in sessions)
    assert sessions[-1][-1] == {"read_only": True}


def test_apply_reports_interlock_waiting_without_opening_account(calls, monkeypatch):
    monkeypatch.setattr(policy, "_LEGACY_INTERLOCK_READY", False)
    result = CliRunner().invoke(
        cli.app, ["forward-main-strategy-v3-apply", "action", "eligibility", "pair.sqlite"]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["reason"] == "legacy_interlock_not_integrated"
    assert calls == []


@pytest.mark.parametrize("advice_status", ["submitted", "blocked"])
def test_apply_connects_actual_receipt_to_shadow(calls, monkeypatch, advice_status):
    from fund_research import shadow_v3_orchestration

    monkeypatch.setattr(policy, "_LEGACY_INTERLOCK_READY", True)
    monkeypatch.setattr(
        executor,
        "apply_future_strategy",
        lambda *_a, **_k: {"status": "recorded", "receipt": {"outcome": advice_status}},
    )
    seen = []

    def prepare(_session, *, action_id):
        seen.append(action_id)
        return {"action_id": action_id, "status": "submitted"}

    monkeypatch.setattr(shadow_v3_orchestration, "prepare_action", prepare)
    result = CliRunner().invoke(
        cli.app, ["forward-main-strategy-v3-apply", "action", "eligibility", "pair.sqlite"]
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["receipt"]["outcome"] == advice_status
    assert payload["shadow_supervision"]["status"] == "submitted"
    assert seen == ["action"]


def test_shadow_recover_command_exposes_partial_scan(calls, monkeypatch):
    from fund_research import shadow_v3_orchestration

    scan = {"status": "partial", "items": [{"action_id": "action", "status": "unknown"}]}
    monkeypatch.setattr(shadow_v3_orchestration, "scan_actions", lambda _session: scan)
    result = CliRunner().invoke(cli.app, ["forward-shadow-v3-recover"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == scan


@pytest.mark.parametrize("shadow_status", ["waiting", "expired", "unknown"])
def test_apply_preserves_receipt_when_shadow_is_incomplete(calls, monkeypatch, shadow_status):
    from fund_research import shadow_v3_orchestration

    monkeypatch.setattr(policy, "_LEGACY_INTERLOCK_READY", True)
    receipt = {"outcome": "submitted"}
    monkeypatch.setattr(
        executor,
        "apply_future_strategy",
        lambda *_a, **_k: {"status": "recorded", "receipt": receipt},
    )
    monkeypatch.setattr(
        shadow_v3_orchestration,
        "prepare_action",
        lambda *_a, **_k: {"status": shadow_status},
    )
    result = CliRunner().invoke(
        cli.app, ["forward-main-strategy-v3-apply", "action", "eligibility", "pair.sqlite"]
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["status"] == "partial"
    assert payload["execution_status"] == "recorded"
    assert payload["receipt"] == receipt
    assert payload["shadow_supervision"]["status"] == shadow_status


def test_apply_reports_shadow_exception_without_losing_receipt(calls, monkeypatch):
    from fund_research import shadow_v3_orchestration

    monkeypatch.setattr(policy, "_LEGACY_INTERLOCK_READY", True)
    receipt = {"outcome": "blocked"}
    monkeypatch.setattr(
        executor,
        "apply_future_strategy",
        lambda *_a, **_k: {"status": "recorded", "receipt": receipt},
    )

    def fail(*_args, **_kwargs):
        raise OSError("synthetic shadow failure")

    monkeypatch.setattr(shadow_v3_orchestration, "prepare_action", fail)
    result = CliRunner().invoke(
        cli.app, ["forward-main-strategy-v3-apply", "action", "eligibility", "pair.sqlite"]
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["status"] == "partial"
    assert payload["execution_status"] == "recorded"
    assert payload["receipt"] == receipt
    assert payload["shadow_supervision"]["reason"] == "v3_shadow_preparation_failed"
