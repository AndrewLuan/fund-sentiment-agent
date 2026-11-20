"""验证到账采用评价的实际时间存证、重验和异常边界。"""

import json
from contextlib import nullcontext
from copy import deepcopy
from datetime import datetime, timezone

from test_paid_shadow_adoption_assessment import ready
from test_paid_shadow_adoption_policy import setup
from typer.testing import CliRunner

from fund_research import cli
from fund_research import paid_shadow_adoption_archive as archive
from fund_research.paired_portfolio_protocol import _digest


def rig(tmp_path, monkeypatch):
    session, now, dependency, _ = setup(tmp_path, monkeypatch)
    now[0] = datetime(2026, 1, 4, tzinfo=timezone.utc)
    policy = {
        "status": "locally_recorded",
        "event": {
            "event_sha256": "a" * 64,
            "identity": {"plan": dependency["event"]["identity"]["plan"]},
        },
    }
    content = {
        "policy_id": "policy",
        "outcome": "research_threshold_reached",
        "cases": [{"binding_id": "one", "net_value": "2"}],
    }
    captured = {
        "status": "observed",
        "assessment": {
            "policy_id": "policy",
            "outcome": "research_threshold_reached",
            "observed_at": "2026-01-04T00:00:00+00:00",
        },
        "projection": content,
        "projection_sha256": _digest(content),
    }
    monkeypatch.setattr(archive.policies, "read_policy", lambda *_: policy)
    monkeypatch.setattr(
        archive.projection, "capture_current_assessment", lambda *_: deepcopy(captured)
    )
    return session, now, policy, captured


def test_freezes_and_rechecks_current_evidence(tmp_path, monkeypatch):
    session, _, _, captured = rig(tmp_path, monkeypatch)
    start = "2026-01-05T00:00:00+00:00"
    result = archive.freeze_assessment(session, "policy", future_start=start)
    assert result["status"] == "locally_recorded", result
    assessment_id = result["assessment_id"]
    assert archive.read_assessment(session, assessment_id)["status"] == "locally_recorded"
    assert (
        archive.freeze_assessment(session, "policy", future_start=start)["assessment_id"]
        == assessment_id
    )
    captured["projection"]["cases"][0]["net_value"] = "-2"
    captured["projection_sha256"] = _digest(captured["projection"])
    changed = archive.read_assessment(session, assessment_id)
    assert changed["status"] == "unknown"
    assert "assessment_evidence_changed" in changed["detail"]


def test_requires_future_window_and_positive_research_result(tmp_path, monkeypatch):
    session, _, _, captured = rig(tmp_path, monkeypatch)
    assert (
        archive.freeze_assessment(session, "policy", future_start="2026-01-04T00:00:00+00:00")[
            "reason"
        ]
        == "future_window_started"
    )
    captured["assessment"]["outcome"] = "insufficient_samples"
    captured["projection"]["outcome"] = "insufficient_samples"
    captured["projection_sha256"] = _digest(captured["projection"])
    assert (
        archive.freeze_assessment(session, "policy", future_start="2026-01-05T00:00:00+00:00")[
            "reason"
        ]
        == "research_threshold_not_reached"
    )
    assert session.ledger._read(archive._EVENTS[0]) == []


def test_dependency_change_during_write_is_unknown(tmp_path, monkeypatch):
    session, _, policy, _ = rig(tmp_path, monkeypatch)
    original = archive.proofs._sync

    def change_dependency(*args):
        original(*args)
        policy["event"]["event_sha256"] = "b" * 64

    monkeypatch.setattr(archive.proofs, "_sync", change_dependency)
    result = archive.freeze_assessment(session, "policy", future_start="2026-01-05T00:00:00+00:00")
    assert result["status"] == "unknown"


def test_completion_after_new_window_start_is_unknown(tmp_path, monkeypatch):
    session, now, _, _ = rig(tmp_path, monkeypatch)
    original = archive.proofs._sync

    def cross_deadline(*args):
        original(*args)
        now[0] = datetime(2026, 1, 5, tzinfo=timezone.utc)

    monkeypatch.setattr(archive.proofs, "_sync", cross_deadline)
    result = archive.freeze_assessment(session, "policy", future_start="2026-01-05T00:00:00+00:00")
    assert result["status"] == "unknown"


def test_archive_commands_use_existing_accounts(monkeypatch):
    session = object()
    monkeypatch.setattr(
        cli,
        "_existing_research_session",
        lambda _root, _config, accounts, **options: (
            nullcontext(session)
            if accounts == ["frequency", "sentiment"] and options == {"paper_write_lock": True}
            else None
        ),
    )
    monkeypatch.setattr(
        archive,
        "freeze_assessment",
        lambda value, policy_id, *, future_start: (
            {"status": "locally_recorded", "policy_id": policy_id, "future_start": future_start}
            if value is session
            else None
        ),
    )
    monkeypatch.setattr(
        archive, "read_assessment", lambda value, key: {"status": "waiting", "key": key}
    )
    runner = CliRunner()
    for args, expected in (
        (
            ["forward-shadow-paid-adoption-archive", "policy", "2026-01-05T00:00:00Z"],
            "locally_recorded",
        ),
        (["forward-shadow-paid-adoption-read-archive", "assessment"], "waiting"),
    ):
        result = runner.invoke(cli.app, args)
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout)["status"] == expected


def test_archive_rechecks_same_real_assessment_and_signal_projection(tmp_path, monkeypatch):
    session, _, policy_id, evaluation = ready(tmp_path, monkeypatch, "buy")
    evaluation["coverage"]["rows"][0]["signal_id"] = "signal"
    saved = archive.freeze_assessment(session, policy_id, future_start="2026-01-05T00:00:00+00:00")
    assert saved["status"] == "locally_recorded", saved
    assert archive.read_assessment(session, saved["assessment_id"])["status"] == "locally_recorded"
    # 概率变化仍保留同一动作时，案例投影也必须发生变化。
    evaluation["paired_cases"][0]["model_probability"] = 0.45
    changed = archive.read_assessment(session, saved["assessment_id"])
    assert changed["status"] == "unknown"
    assert "assessment_evidence_changed" in changed["detail"]
