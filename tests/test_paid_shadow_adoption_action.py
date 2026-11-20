"""离线检查动作冻结的依赖边界。"""

import json
from copy import deepcopy
from datetime import datetime, timezone
from unittest.mock import patch

import pytest
from test_paid_shadow_adoption_policy import setup

from fund_research import paid_shadow_adoption_action as action


def test_dependencies_require_recorded_assessment():
    with patch.object(action.intents, "propose_intent", return_value={"status": "unknown"}):
        with pytest.raises(ValueError, match="proposal_unavailable"):
            action._dependencies(object(), "assessment", "signal")


def rig(tmp_path, monkeypatch, baseline="buy", candidate="hold"):
    session, now, _, _ = setup(tmp_path, monkeypatch)
    now[0] = datetime(2026, 1, 4, tzinfo=timezone.utc)
    deps = {
        "assessment": {"identity": {"policy_id": "policy"}, "event_sha256": "a"},
        "signal": {"event_sha256": "b"},
        "policy": {"event_sha256": "c"},
        "proposal": {
            "assessment_id": "assessment",
            "signal_id": "signal",
            "fund_code": "003096",
            "target_date": "2026-01-05",
            "nav_p_up": "0.7",
            "prediction_id": "prediction",
            "original_action": baseline,
            "candidate_action": candidate,
            "deadline": "2026-01-05T00:00:00+00:00",
        },
    }
    monkeypatch.setattr(action, "_dependencies", lambda *_, **_kwargs: deepcopy(deps))
    return session, now, deps


@pytest.mark.parametrize(
    ("baseline", "candidate"), [("buy", "buy"), ("sell", "hold"), ("sell", "sell"), ("buy", "hold")]
)
def test_freeze_retry_and_dependency_change(tmp_path, monkeypatch, baseline, candidate):
    session, _, deps = rig(tmp_path, monkeypatch, baseline, candidate)
    result = action.freeze_action(session, "assessment", "signal")
    assert result["status"] == "locally_recorded", result
    identity = result["event"]["identity"]
    assert (identity["baseline_action"], identity["candidate_action"]) == (baseline, candidate)
    assert identity["fund_code"] == "003096"
    assert identity["nav_p_up"] == "0.7"
    assert identity["prediction_id"] == "prediction"
    assert action.freeze_action(session, "assessment", "signal")["action_id"] == result["action_id"]
    deps["signal"]["event_sha256"] = "changed"
    assert action.read_action(session, result["action_id"])["status"] == "unknown"


def test_deadline_and_write_change(tmp_path, monkeypatch):
    session, now, deps = rig(tmp_path, monkeypatch)
    original = action.proofs._sync

    def change(*args):
        original(*args)
        deps["policy"]["event_sha256"] = "changed"

    monkeypatch.setattr(action.proofs, "_sync", change)
    assert action.freeze_action(session, "assessment", "signal")["status"] == "unknown"
    now[0] = datetime(2026, 1, 5, tzinfo=timezone.utc)
    assert action.freeze_action(session, "another", "signal")["status"] == "unknown"


def test_deadline_after_freeze(tmp_path, monkeypatch):
    session, now, _ = rig(tmp_path, monkeypatch)
    result = action.freeze_action(session, "assessment", "signal")
    assert result["status"] == "locally_recorded", result
    now[0] = datetime(2026, 1, 5, tzinfo=timezone.utc)
    assert action.read_action(session, result["action_id"])["status"] == "unknown"
    history = action.read_action(session, result["action_id"], historical=True)
    assert history["status"] == "locally_recorded"
    assert history["execution_valid"] is False


def test_tampered_record_is_rejected(tmp_path, monkeypatch):
    session, _, _ = rig(tmp_path, monkeypatch)
    result = action.freeze_action(session, "assessment", "signal")
    assert result["status"] == "locally_recorded"
    path = session.ledger.root / f"{action._EVENTS[0]}.jsonl"
    row = json.loads(path.read_text(encoding="utf-8"))
    row["identity"]["candidate_action"] = "sell"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert action.read_action(session, result["action_id"])["status"] == "unknown"
