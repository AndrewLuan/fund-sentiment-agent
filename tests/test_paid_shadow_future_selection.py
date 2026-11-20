"""以临时账本验证评价快照与未来模型选择的关联。"""

from datetime import date, timedelta
from types import SimpleNamespace

from test_paid_shadow_adoption_assessment import ready

from fund_research import paid_shadow_adoption_assessment as assessment
from fund_research import paid_shadow_adoption_policy as policies
from fund_research import paid_shadow_future_defaults as defaults
from fund_research import paid_shadow_future_selection as selection


def test_assessment_snapshot_is_checked_and_persisted(tmp_path, monkeypatch):
    session, _, policy_id, _ = ready(tmp_path, monkeypatch, "buy")
    policy = policies.read_policy(session, policy_id)["event"]
    previous = policy["identity"]["plan"]
    request = {
        **previous,
        "start_at": "2026-01-05T00:00:00+00:00",
        "end_at": "2026-01-06T00:00:00+00:00",
    }
    checked = assessment.assess_policy(session, policy_id)
    snapshot = {
        "policy_id": policy_id,
        "outcome": checked["outcome"],
        "observed_at": checked["observed_at"],
        "policy_event_sha256": policy["event_sha256"],
        "assessment": checked,
    }
    model = {
        "status": "locally_recorded",
        "event": {"event_sha256": "model-sha"},
        "sync_observation": {"observed_at": "2026-01-01T00:00:00+00:00"},
    }
    monkeypatch.setattr(selection.models, "read_model", lambda *_: model)
    wrong = {**snapshot, "outcome": "research_threshold_not_reached"}
    assert selection.freeze_selection(session, request, wrong)["status"] == "unknown"
    assert (
        selection.freeze_selection(session, {**request, "fund_codes": ["000001"]}, snapshot)[
            "status"
        ]
        == "unknown"
    )
    saved = selection.freeze_selection(session, request, snapshot)
    assert saved["status"] == "locally_recorded", saved
    restored = selection.read_selection(session, "buy", request["start_at"])
    assert restored["selection"] == snapshot
    assert restored["event"]["identity"]["source_hashes"]


def test_waiting_evaluation_with_advancing_clock_keeps_next_window(tmp_path, monkeypatch):
    session, clock, policy_id, _ = ready(tmp_path, monkeypatch, "buy")
    policy = policies.read_policy(session, policy_id)["event"]
    previous = policy["identity"]["plan"]
    request = {
        **previous,
        "start_at": "2026-01-05T00:00:00+00:00",
        "end_at": "2026-01-06T00:00:00+00:00",
    }

    def evaluate(*_):
        clock[0] += timedelta(seconds=1)
        return {
            "status": "waiting",
            "reason": "no_paid_nonzero_pairs",
            "observed_at": clock[0].isoformat(),
            "coverage": {"observed_at": clock[0].isoformat()},
        }

    monkeypatch.setattr(assessment.evaluation, "evaluate", evaluate)
    checked = assessment.assess_policy(session, policy_id)
    snapshot = {
        "policy_id": policy_id,
        "status": "waiting",
        "reason": checked["reason"],
        "policy_event_sha256": policy["event_sha256"],
        "assessment": checked,
    }
    model = {
        "status": "locally_recorded",
        "event": {"event_sha256": "model-sha"},
        "sync_observation": {"observed_at": "2026-01-01T00:00:00+00:00"},
    }
    monkeypatch.setattr(selection.models, "read_model", lambda *_: model)
    saved = selection.freeze_selection(session, request, snapshot)
    assert saved["status"] == "locally_recorded", saved
    assert (
        saved["selection"]["assessment"]["evaluation"]["observed_at"]
        != checked["evaluation"]["observed_at"]
    )


def test_waiting_evaluation_reaches_registered_future_plan(tmp_path, monkeypatch):
    session, clock, policy_id, _ = ready(tmp_path, monkeypatch, "buy")
    policy = policies.read_policy(session, policy_id)["event"]
    previous = policy["identity"]["plan"]
    start = "2026-01-05T00:00:00+00:00"
    event = {
        "record_id": previous["model_id"],
        "event_sha256": "model-sha",
        "identity": {"fund_code": "buy", "target": previous["target"]},
    }
    original_records = selection.proofs._records

    def records(ledger, now, *names, **kwargs):
        if names == selection.models._EVENTS:
            return {"model": event}, {}, {}
        return original_records(ledger, now, *names, **kwargs)

    monkeypatch.setattr(selection.proofs, "_records", records)
    model = {
        "status": "locally_recorded",
        "event": event,
        "sync_observation": {"observed_at": "2026-01-01T00:00:00+00:00"},
    }
    monkeypatch.setattr(selection.models, "read_model", lambda *_: model)

    def evaluate(*_):
        clock[0] += timedelta(seconds=1)
        return {
            "status": "waiting",
            "reason": "no_paid_nonzero_pairs",
            "observed_at": clock[0].isoformat(),
            "coverage": {"observed_at": clock[0].isoformat()},
        }

    monkeypatch.setattr(assessment.evaluation, "evaluate", evaluate)
    session.funds = {"003096": object()}
    session.settings = SimpleNamespace(forecast_time="14:00")
    horizon = {
        "status": "ready",
        "protocol_id": "b" * 64,
        "next_forecast_at": start,
        "event": {"event_sha256": "horizon", "identity": {"policy": {}}},
    }
    monkeypatch.setattr(defaults.horizon_defaults, "prepare_default_protocol", lambda _: horizon)
    monkeypatch.setattr(defaults.future.horizons, "read_protocol", lambda *_: horizon)
    monkeypatch.setattr(
        defaults.future.horizons,
        "_policy",
        lambda _: SimpleNamespace(
            start_at="2026-01-01T00:00:00+00:00", end_date=date(2026, 1, 31), funds={"003096": {}}
        ),
    )
    result = defaults.prepare_future_plans(session)
    assert result["plans"][0]["status"] == "locally_recorded", result
    assert result["plans"][0]["event"]["identity"]["plan"]["model_id"] == previous["model_id"]
    assert result["plans"][0]["selection"]["status"] == "waiting"
