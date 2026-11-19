"""用合成账本验证通用证明、幂等恢复与同步失败。"""

from datetime import timedelta

import pytest
import test_live

from fund_research import local_event_proofs as shared


def _input(tmp_path):
    live, clock, _ = test_live.rig.__wrapped__(tmp_path)
    identity = {
        "policy_id": "fixture-policy",
        "fund_code": "000001",
        "target_date": "2025-01-03",
        "decision": {
            "observed_at": clock[0].isoformat(),
            "deadline": (clock[0] + timedelta(minutes=2)).isoformat(),
        },
    }
    return live, clock, identity


def test_shared_proof_round_trip_and_retry_is_idempotent(tmp_path):
    live, clock, identity = _input(tmp_path)
    names = ("local_proof_events", "local_proof_observations", "local_proof_finals")
    args = (live, *names, identity, clock[0] + timedelta(minutes=2), lambda: None, lambda: None)
    first = shared._save(*args)
    second = shared._save(*args)
    assert first["status"] == "observed" and first["created"] is True
    assert second["created"] is False and second["event"] == first["event"]
    events, observations, finals = shared._records(live.ledger, clock[0], *names)
    event_id = first["event"]["event_id"]
    assert events[event_id] == first["event"]
    assert observations[event_id] == first["observation"]
    assert finals[event_id] == first["final_observation"]


def test_failed_final_sync_remains_unknown(tmp_path):
    live, clock, identity = _input(tmp_path)
    names = ("local_proof_events", "local_proof_observations", "local_proof_finals")

    def fail_final(ledger, name, check):
        if name == names[-1]:
            raise OSError("synthetic sync failure")
        shared._sync(ledger, name, check)

    with pytest.raises(OSError, match="synthetic sync failure"):
        shared._save(
            live,
            *names,
            identity,
            clock[0] + timedelta(minutes=2),
            lambda: None,
            lambda: None,
            sync=fail_final,
        )
    new = shared._records(live.ledger, clock[0], *names)
    assert len(new[0]) == 1 and not new[2]
