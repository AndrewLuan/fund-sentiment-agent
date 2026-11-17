"""临时账本验证事前认证事件及开始后重放。"""

from datetime import datetime, timedelta

import test_live
from test_paired_action_registry import configure
from test_trade_candidate_selection import POLICY

from fund_research import paired_preflight

rig = test_live.rig


def test_preflight_replay_after_start_and_account_change(rig, monkeypatch):
    live, clock, content, _ = configure(rig, monkeypatch)
    item = paired_preflight.register(
        live, group=content["group"], policy=POLICY, expected_accounts=["frequency"]
    )
    assert item["status"] == "recorded" and not item["execution_authorized"]
    again = paired_preflight.register(
        live, group=content["group"], policy=POLICY, expected_accounts=["frequency"]
    )
    assert not again["created"]
    with live.paper._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        state = live.paper._load(db, "frequency")
        state["cash"] = "99999"
        live.paper._save(db, state)
        db.commit()
    clock[0] = datetime.fromisoformat(content["start_at"]) + timedelta(seconds=1)
    result = paired_preflight.replay(live, event_id=item["event_id"], policy=POLICY)
    assert (
        result["status"] == "verified_historical_preflight" and not result["execution_authorized"]
    )
    assert result["recorded_account_state_sha256"] != result["current_account_state_sha256"]


def test_missing_proof_and_source_changes_are_unknown(rig, monkeypatch):
    live, clock, content, _ = configure(rig, monkeypatch)
    item = paired_preflight.register(
        live, group=content["group"], policy=POLICY, expected_accounts=["frequency"]
    )
    proof = live.ledger.root / "paired_preflight_proofs.jsonl"
    data = proof.read_bytes()
    proof.unlink()
    assert (
        paired_preflight.replay(live, event_id=item["event_id"], policy=POLICY)["status"]
        == "unknown"
    )
    proof.write_bytes(data)
    clock[0] = datetime.fromisoformat(content["start_at"]) + timedelta(seconds=1)
    model = live.ledger._read("trade_model_registry")[-1]
    (live.root / "trade-models" / (model["model_sha256"] + ".bin")).write_bytes(b"changed")
    assert (
        paired_preflight.replay(live, event_id=item["event_id"], policy=POLICY)["status"]
        == "unknown"
    )


def test_old_missing_event_unknown(rig):
    live, _, _ = rig
    result = paired_preflight.replay(live, event_id="missing", policy=POLICY)
    assert result["status"] == "unknown" and not result["execution_authorized"]


def test_preflight_crosses_start_before_proof_is_unknown(rig, monkeypatch):
    import pytest

    from fund_research import paired_portfolio_protocol

    live, clock, content, _ = configure(rig, monkeypatch)
    original = paired_portfolio_protocol._sync_ledger_directory

    def cross(ledger):
        original(ledger)
        clock[0] = datetime.fromisoformat(content["start_at"])

    monkeypatch.setattr(paired_portfolio_protocol, "_sync_ledger_directory", cross)
    with pytest.raises(ValueError, match="time changed"):
        paired_preflight.register(
            live, group=content["group"], policy=POLICY, expected_accounts=["frequency"]
        )
    rows = live.ledger._read("paired_preflight")
    assert len(rows) == 1
    assert (
        paired_preflight.replay(live, event_id=rows[0]["event_id"], policy=POLICY)["status"]
        == "unknown"
    )


def test_interrupted_proof_retries_with_new_event_before_start(rig, monkeypatch):
    import pytest

    live, clock, content, _ = configure(rig, monkeypatch)
    original = live.ledger._append

    def interrupt(name, item):
        if name == "paired_preflight_proofs":
            raise OSError("interrupted")
        return original(name, item)

    monkeypatch.setattr(live.ledger, "_append", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        paired_preflight.register(
            live, group=content["group"], policy=POLICY, expected_accounts=["frequency"]
        )
    old = live.ledger._read("paired_preflight")[0]
    monkeypatch.setattr(live.ledger, "_append", original)
    clock[0] += timedelta(microseconds=1)
    result = paired_preflight.register(
        live, group=content["group"], policy=POLICY, expected_accounts=["frequency"]
    )
    assert result["created"] and result["event_id"] != old["event_id"]
    assert len(live.ledger._read("paired_preflight")) == 2
    assert (
        paired_preflight.replay(live, event_id=old["event_id"], policy=POLICY)["status"]
        == "unknown"
    )
    clock[0] = datetime.fromisoformat(content["start_at"]) + timedelta(seconds=1)
    assert (
        paired_preflight.replay(live, event_id=result["event_id"], policy=POLICY)["status"]
        == "verified_historical_preflight"
    )
    with pytest.raises(ValueError, match="authentication unavailable"):
        paired_preflight.register(
            live, group=content["group"], policy=POLICY, expected_accounts=["frequency"]
        )
