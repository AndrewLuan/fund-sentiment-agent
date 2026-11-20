"""验证已存证研究与后续买卖模拟意图之间的身份和时序。"""

from contextlib import nullcontext
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from fund_research import paid_shadow_adoption_intent as intent


def rig(monkeypatch, action):
    now = [datetime(2026, 1, 5, 12, 31, tzinfo=timezone.utc)]
    sync = {"event_id": "event", "observed_at": "2026-01-04T00:00:00+00:00"}
    session = SimpleNamespace(
        lock=nullcontext(),
        ledger=SimpleNamespace(lock=nullcontext(), _read=lambda _: [sync]),
        clock=lambda: now[0],
    )
    target = {"buy": "paid_buy_net_profit", "sell": "paid_sell_minus_holding_control_net_profit"}[
        action
    ]
    old = {
        "model_id": "a" * 64,
        "horizon_protocol_id": "b" * 64,
        "action": action,
        "target": target,
        "fund_codes": ["003096"],
        "forecast_start_time": "20:30",
        "start_at": "2026-01-02T12:30:00Z",
        "end_at": "2026-01-03T12:30:00Z",
    }
    new = {
        **old,
        "horizon_protocol_id": "c" * 64,
        "start_at": "2026-01-05T12:30:00Z",
        "end_at": "2026-01-06T12:30:00Z",
    }
    old_terms = {
        "schema_version": "shadow_advice_horizon_v2",
        "start_at": "2026-01-02T12:30:00Z",
        "end_date": "2026-01-03",
        "funds": {"003096": {"fee": "0.01"}},
        "holding_sessions": 10,
        "exit_submission_cutoff": "23:30",
    }
    new_terms = {**old_terms, "start_at": "2026-01-05T12:30:00Z", "end_date": "2026-01-06"}
    session.terms = new_terms
    archived = {
        "event_id": "event",
        "identity": {"policy_id": "policy", "target_date": "2026-01-05T12:30:00Z"},
    }
    policy = {
        "event": {
            "identity": {
                "plan": old,
                "policy_id": "old-plan",
                "policy": {
                    "threshold": 0.5,
                    "min_cases": 20,
                    "min_dates": 10,
                    "min_net_improvement": 0.0,
                },
            }
        }
    }
    signal = {
        "event": {
            "identity": {
                "plan_id": "new-plan",
                "binding_id": "binding",
                "fund_code": "003096",
                "target_date": "2026-01-06",
                "decision": {
                    "observed_at": "2026-01-05T12:30:10Z",
                    "deadline": "2026-01-05T12:45:00Z",
                },
                "signal": {
                    "model_id": old["model_id"],
                    "target": target,
                    "prediction_id": "prediction",
                    "information_cutoff": "2026-01-05T12:30:00Z",
                    "model_probability": 0.4,
                    "features": {"p_up": 0.7},
                },
            }
        }
    }
    monkeypatch.setattr(
        intent.archives,
        "read_assessment",
        lambda *_: {"status": "locally_recorded", "event": archived},
    )
    monkeypatch.setattr(
        intent.proofs, "_records", lambda *_: ({"event": archived}, {}, {"event": {}})
    )
    monkeypatch.setattr(
        intent.policies, "read_policy", lambda *_: {"status": "locally_recorded", **policy}
    )
    monkeypatch.setattr(
        intent.future,
        "read_plan",
        lambda _session, plan_id: {
            "status": "locally_recorded",
            "event": {
                "identity": {
                    "plan": old if plan_id == "old-plan" else new,
                    "horizon_policy": old_terms if plan_id == "old-plan" else new_terms,
                }
            },
        },
    )
    monkeypatch.setattr(
        intent.future, "read_signal", lambda *_: {"status": "locally_recorded", **signal}
    )
    return session, now, sync, new, signal


@pytest.mark.parametrize("action", ["buy", "sell"])
def test_valid_future_signal_yields_hold_or_original_action(monkeypatch, action):
    session, _, _, _, signal = rig(monkeypatch, action)
    result = intent.propose_intent(session, assessment_id="assessment", signal_id="signal")
    assert result["status"] == "proposed"
    assert result["original_action"] == action and result["candidate_action"] == "hold"
    assert result["order_authorized"] is False
    signal["event"]["identity"]["signal"]["model_probability"] = 0.5
    assert (
        intent.propose_intent(session, assessment_id="assessment", signal_id="signal")[
            "candidate_action"
        ]
        == action
    )


def test_rejects_mismatched_model_unobserved_prior_and_expired_signal(monkeypatch):
    session, now, sync, new, _ = rig(monkeypatch, "buy")
    new["model_id"] = "c" * 64
    assert (
        intent.propose_intent(session, assessment_id="assessment", signal_id="signal")["status"]
        == "unknown"
    )
    new["model_id"] = "a" * 64
    session.terms["holding_sessions"] = 11
    assert (
        intent.propose_intent(session, assessment_id="assessment", signal_id="signal")["status"]
        == "unknown"
    )
    session.terms["holding_sessions"] = 10
    sync["observed_at"] = "2026-01-05T12:30:10Z"
    assert (
        intent.propose_intent(session, assessment_id="assessment", signal_id="signal")["status"]
        == "unknown"
    )
    sync["observed_at"] = "2026-01-04T00:00:00Z"
    now[0] = datetime(2026, 1, 5, 12, 45, tzinfo=timezone.utc)
    assert (
        intent.propose_intent(session, assessment_id="assessment", signal_id="signal")["status"]
        == "expired"
    )
    historical = intent.propose_intent(
        session, assessment_id="assessment", signal_id="signal", historical=True
    )
    assert historical["status"] == "proposed" and historical["order_authorized"] is False
