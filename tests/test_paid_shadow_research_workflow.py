"""验证日常研究编排的顺序、失败隔离与命令交接。"""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_paid_shadow_freeze import rig as rig
from typer.testing import CliRunner

from fund_research import cli
from fund_research import paid_shadow_research_workflow as workflow


def test_research_workflow_continues_after_plan_error(monkeypatch, tmp_path):
    calls = []
    session = object()
    monkeypatch.setattr(
        workflow.paid_shadow_plan_defaults,
        "load_defaults",
        lambda _: (_ for _ in ()).throw(OSError("config unavailable")),
    )
    monkeypatch.setattr(
        workflow.paid_shadow_research_daily,
        "advance_research",
        lambda value: calls.append(("research", value)) or {"status": "waiting"},
    )
    monkeypatch.setattr(
        workflow.paid_shadow_future_defaults,
        "prepare_future_plans",
        lambda value: calls.append(("prepare", value)) or {"status": "partial"},
    )
    monkeypatch.setattr(
        workflow.paid_shadow_future_daily,
        "advance_signals",
        lambda value, **_: calls.append(("signal", value)) or {"status": "observed"},
    )
    monkeypatch.setattr(
        workflow.shadow_v3_orchestration,
        "scan_actions",
        lambda value: calls.append(("v3", value)) or {"status": "unknown"},
    )
    monkeypatch.setattr(
        workflow.shadow_advice_horizon_discovery,
        "discover_registered_advice",
        lambda value, **_: calls.append(("binding", value)) or {"status": "observed"},
    )
    monkeypatch.setattr(
        workflow.shadow_advice_horizon_run,
        "advance_registered_advice",
        lambda value: calls.append(("horizon", value)) or {"status": "observed"},
    )
    monkeypatch.setattr(
        workflow.paid_shadow_adoption_runner,
        "advance_registered",
        lambda value: calls.append(("accounts", value)) or {"status": "observed"},
    )
    monkeypatch.setattr(
        workflow.workflow_alert_refresh,
        "refresh_workflow_alert",
        lambda value: (
            calls.append(("alert", value)) or {"inspection_error": None, "pending_events": []}
        ),
    )
    monkeypatch.setattr(
        workflow.paid_shadow_adoption_runner,
        "refresh_latest",
        lambda value: calls.append(("refresh", value)) or {"status": "observed"},
    )
    monkeypatch.setattr(
        workflow.paid_shadow_future_daily,
        "score_registered",
        lambda value: calls.append(("score", value)) or {"status": "observed"},
    )
    monkeypatch.setattr(
        workflow.shadow_counterfactual_rearchive,
        "rearchive_stale",
        lambda value: calls.append(("rearchive", value)) or {"status": "observed"},
    )
    result = workflow.run_research_workflow(session, project_root=tmp_path)
    assert calls == [
        ("signal", session),
        ("binding", session),
        ("signal", session),
        ("v3", session),
        ("binding", session),
        ("signal", session),
        ("accounts", session),
        ("horizon", session),
        ("refresh", session),
        ("alert", session),
        ("prepare", session),
        ("research", session),
        ("prepare", session),
        ("score", session),
        ("rearchive", session),
    ]
    assert result["status"] == "partial"
    assert (
        next(x for x in result["stages"] if x["stage"] == "research_plan")["result"]["reason"]
        == "stage_unavailable"
    )
    assert result["main_account_win_rate"] == "excluded"


def test_new_horizon_binding_is_seen_by_second_signal_pass(monkeypatch, tmp_path):
    session = object()
    binding = []
    passes = []
    monkeypatch.setattr(
        workflow.shadow_v3_orchestration, "scan_actions", lambda _: {"status": "observed"}
    )
    monkeypatch.setattr(
        workflow.shadow_advice_horizon_discovery,
        "discover_registered_advice",
        lambda _, **__: binding.append("binding") or {"status": "observed"},
    )
    monkeypatch.setattr(
        workflow.paid_shadow_future_daily,
        "advance_signals",
        lambda _, **__: passes.append(list(binding)) or {"status": "observed"},
    )
    result = workflow.run_research_workflow(session, project_root=tmp_path)
    assert passes == [[], ["binding"], ["binding", "binding"]]
    assert [stage["stage"] for stage in result["stages"][:6]] == [
        "future_signal_urgent",
        "shadow_binding_urgent",
        "future_signal_after_urgent_binding",
        "v3_shadow_recover",
        "shadow_binding",
        "future_signal_after_binding",
    ]


def test_unknown_horizon_item_is_visible_as_partial_stage(monkeypatch, tmp_path):
    monkeypatch.setattr(
        workflow.shadow_advice_horizon_run,
        "advance_registered_advice",
        lambda _: {
            "status": "observed",
            "items": [{"status": "unknown", "reason": "binding_unavailable"}],
        },
    )
    result = workflow.run_research_workflow(object(), project_root=tmp_path)
    horizon = next(
        stage["result"] for stage in result["stages"] if stage["stage"] == "shadow_horizon"
    )
    assert horizon["status"] == "partial"
    assert horizon["items"][0]["reason"] == "binding_unavailable"


def test_submitted_horizon_exit_remains_waiting(monkeypatch, tmp_path):
    monkeypatch.setattr(
        workflow.shadow_advice_horizon_run,
        "advance_registered_advice",
        lambda _: {"status": "observed", "items": [{"status": "submitted"}]},
    )
    result = workflow.run_research_workflow(object(), project_root=tmp_path)
    horizon = next(
        stage["result"] for stage in result["stages"] if stage["stage"] == "shadow_horizon"
    )
    assert horizon["status"] == "waiting"


@pytest.mark.parametrize(
    ("daily_status", "expected"),
    [("unknown", "partial"), ("waiting", "waiting"), ("observed", "observed")],
)
def test_daily_supervision_status_reaches_workflow_stage(
    monkeypatch, tmp_path, daily_status, expected
):
    monkeypatch.setattr(
        workflow.shadow_advice_horizon_run,
        "advance_registered_advice",
        lambda _: {
            "status": "observed",
            "items": [{"status": "observed", "daily_supervision": {"status": daily_status}}],
        },
    )
    result = workflow.run_research_workflow(object(), project_root=tmp_path)
    horizon = next(
        stage["result"] for stage in result["stages"] if stage["stage"] == "shadow_horizon"
    )
    assert horizon["status"] == expected


@pytest.mark.parametrize(
    ("freshness_status", "expected"),
    [
        ("current", "observed"),
        ("ended", "observed"),
        ("waiting", "waiting"),
        ("unknown", "partial"),
    ],
)
def test_daily_freshness_reaches_workflow_stage(monkeypatch, tmp_path, freshness_status, expected):
    monkeypatch.setattr(
        workflow.shadow_advice_horizon_run,
        "advance_registered_advice",
        lambda _: {
            "status": "observed",
            "items": [
                {
                    "status": "observed",
                    "daily_supervision": {"status": "observed"},
                    "daily_freshness": {"status": freshness_status},
                }
            ],
        },
    )
    result = workflow.run_research_workflow(object(), project_root=tmp_path)
    horizon = next(
        stage["result"] for stage in result["stages"] if stage["stage"] == "shadow_horizon"
    )
    assert horizon["status"] == expected


@pytest.mark.parametrize(
    ("coverage_status", "expected"),
    [("observed", "observed"), ("waiting", "waiting"), ("unknown", "partial")],
)
def test_daily_coverage_reaches_workflow_stage(monkeypatch, tmp_path, coverage_status, expected):
    monkeypatch.setattr(
        workflow.shadow_advice_horizon_run,
        "advance_registered_advice",
        lambda _: {
            "status": "observed",
            "items": [{"status": "observed", "daily_coverage": {"status": coverage_status}}],
        },
    )
    result = workflow.run_research_workflow(object(), project_root=tmp_path)
    horizon = next(
        stage["result"] for stage in result["stages"] if stage["stage"] == "shadow_horizon"
    )
    assert horizon["status"] == expected


def test_signal_retry_replaces_earlier_partial_in_final_status(monkeypatch, tmp_path):
    states = iter([{"status": "observed"}, {"status": "partial"}, {"status": "observed"}])
    monkeypatch.setattr(
        workflow.paid_shadow_future_daily, "advance_signals", lambda _, **__: next(states)
    )
    for module, name in [
        (workflow.shadow_v3_orchestration, "scan_actions"),
        (workflow.shadow_advice_horizon_discovery, "discover_registered_advice"),
        (workflow.shadow_advice_horizon_run, "advance_registered_advice"),
        (workflow.paid_shadow_adoption_runner, "advance_registered"),
        (workflow.paid_shadow_adoption_runner, "refresh_latest"),
        (workflow.paid_shadow_future_defaults, "prepare_future_plans"),
        (workflow.paid_shadow_research_daily, "advance_research"),
        (workflow.paid_shadow_future_daily, "score_registered"),
        (workflow.paid_shadow_adoption_daily, "assess_policies"),
        (workflow.shadow_counterfactual_rearchive, "rearchive_stale"),
    ]:
        monkeypatch.setattr(module, name, lambda *_, **__: {"status": "observed"})
    monkeypatch.setattr(
        workflow.workflow_alert_refresh,
        "refresh_workflow_alert",
        lambda _: {"inspection_error": None},
    )
    monkeypatch.setattr(workflow.paid_shadow_plan_defaults, "load_defaults", lambda _: ({}, {}))
    monkeypatch.setattr(
        workflow.paid_shadow_plan_defaults,
        "prepare_default_plans",
        lambda *_, **__: {"status": "observed"},
    )
    monkeypatch.setattr(workflow.paid_shadow_adoption_daily, "load_defaults", lambda _: {})
    monkeypatch.setattr(
        workflow.paid_shadow_adoption_daily,
        "prepare_policies",
        lambda *_, **__: {"status": "observed"},
    )
    monkeypatch.setattr(
        workflow.paid_shadow_adoption_prepare, "prepare", lambda *_: {"status": "observed"}
    )
    result = workflow.run_research_workflow(object(), project_root=tmp_path)
    assert result["status"] == "observed"
    assert (
        next(
            stage
            for stage in result["stages"]
            if stage["stage"] == "future_signal_after_urgent_binding"
        )["result"]["status"]
        == "partial"
    )


def test_research_workflow_cli_uses_existing_accounts(monkeypatch):
    session = object()

    def existing(_root, _config, accounts, **options):
        assert accounts == ["frequency", "sentiment"]
        assert options == {"paper_write_lock": True}
        return nullcontext(session)

    monkeypatch.setattr(cli, "_existing_research_session", existing)
    monkeypatch.setattr(
        workflow,
        "run_research_workflow",
        lambda value, *, project_root: {"status": "waiting"} if value is session else None,
    )
    result = CliRunner().invoke(cli.app, ["forward-shadow-paid-research-cycle"])
    assert result.exit_code == 0, result.output
    assert '"waiting"' in result.stdout


def test_research_workflow_uses_registered_ledger_plans(rig, monkeypatch):
    session, _, _ = rig
    session.settings = SimpleNamespace(enabled=True, shadow_enabled=True)
    monkeypatch.setattr(
        workflow.paid_shadow_future_defaults,
        "prepare_future_plans",
        lambda _: {"status": "waiting", "reason": "model_unavailable"},
    )
    monkeypatch.setattr(
        workflow.paid_shadow_future_daily,
        "score_registered",
        lambda _: {"status": "observed", "plans": []},
    )
    result = workflow.run_research_workflow(session, project_root=Path.cwd())
    plans = next(x["result"] for x in result["stages"] if x["stage"] == "research_plan")
    assert len(plans["items"]) == 2
    assert all(row["status"] == "locally_recorded" for row in plans["items"])
    research = next(x["result"] for x in result["stages"] if x["stage"] == "research_advance")
    assert len(research["plans"]) == 2
    assert any(row["status"] == "locally_recorded" for row in research["plans"])
    signal = next(
        row["result"]
        for row in result["stages"]
        if row["stage"] == "future_signal_after_urgent_binding"
    )
    assert signal["status"] == "observed" and signal["plans"] == []


def test_cycle_preserves_threshold_alert_until_acknowledged(tmp_path, monkeypatch):
    from copy import deepcopy

    from filelock import FileLock
    from test_provisional_workflow_win_rate import audit

    from fund_research.provisional_alert_outbox import record_observation

    session = SimpleNamespace(root=tmp_path, lock=FileLock(str(tmp_path / "cycle.lock")))
    current = [audit(["1"] * 10 + ["-1"] * 10)]
    monkeypatch.setattr(
        workflow.workflow_alert_refresh,
        "inspect_discovered_workflow",
        lambda *_args, **_kwargs: {
            "provisional_outbox": record_observation(
                tmp_path / "provisional-alerts.sqlite3", deepcopy(current[0])
            )
        },
    )
    first = workflow.run_research_workflow(session, project_root=tmp_path)
    stage = next(row["result"] for row in first["stages"] if row["stage"] == "workflow_alert")
    assert stage["status"] == "observed" and stage["pending_events"] == []
    current[0] = audit(["1"] * 11 + ["-1"] * 9)
    current[0]["observed_at"] = "2026-11-03T12:01:00+00:00"
    crossed = workflow.run_research_workflow(session, project_root=tmp_path)
    stage = next(row["result"] for row in crossed["stages"] if row["stage"] == "workflow_alert")
    event = stage["pending_events"][0]
    assert event["sample"]["completed_associated"] == 20
    assert event["sample"]["profitable"] == 11
    repeated = workflow.run_research_workflow(session, project_root=tmp_path)
    stage = next(row["result"] for row in repeated["stages"] if row["stage"] == "workflow_alert")
    assert stage["pending_events"] == [event]
