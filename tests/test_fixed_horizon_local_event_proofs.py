"""验证固定策略包装沿用通用证明的事件结构及异常处理。"""

from datetime import timedelta

import pytest
from test_local_event_proofs import _input

from fund_research import fixed_horizon_paired_evidence as fixed
from fund_research import local_event_proofs as shared


def test_fixed_reader_accepts_generic_proof_and_retry(tmp_path):
    live, clock, identity = _input(tmp_path)
    names = ("local_proof_events", "local_proof_observations", "local_proof_finals")
    args = (live, *names, identity, clock[0] + timedelta(minutes=2), lambda: None, lambda: None)
    first = shared._save(*args)
    second = fixed._save(*args)
    assert first["status"] == "observed" and second["created"] is False
    assert second["event"] == first["event"]
    assert fixed._records(live.ledger, clock[0], *names) == shared._records(
        live.ledger, clock[0], *names
    )


def test_fixed_wrapper_preserves_injected_sync_failure(tmp_path, monkeypatch):
    live, clock, identity = _input(tmp_path)
    names = ("local_proof_events", "local_proof_observations", "local_proof_finals")
    original_sync = fixed.control._sync

    def fail_final(ledger, name, check):
        if name == names[-1]:
            raise OSError("synthetic sync failure")
        original_sync(ledger, name, check)

    monkeypatch.setattr(fixed.control, "_sync", fail_final)
    with pytest.raises(OSError, match="synthetic sync failure"):
        fixed._save(
            live, *names, identity, clock[0] + timedelta(minutes=2), lambda: None, lambda: None
        )
    events, _, finals = fixed._records(live.ledger, clock[0], *names)
    assert len(events) == 1 and not finals
