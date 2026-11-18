"""使用临时账本与数据库验证初始化证明和中断边界。"""

import shutil
from datetime import datetime, timedelta

import pytest
import test_live
from test_paired_action_registry import configure
from test_trade_candidate_selection import POLICY

from fund_research import paired_preflight, paired_store, paired_store_proof

rig = test_live.rig


def setup(rig, monkeypatch):
    live, clock, content, _ = configure(rig, monkeypatch)
    event = paired_preflight.register(
        live, group=content["group"], policy=POLICY, expected_accounts=["frequency"]
    )
    return live, clock, content, event["event_id"]


def run(live, path, event_id):
    return paired_store_proof.initialize_verified(
        live, path, preflight_event_id=event_id, policy=POLICY
    )


def test_creation_replay_and_copy_rejected(rig, monkeypatch, tmp_path):
    live, clock, content, event_id = setup(rig, monkeypatch)
    path = tmp_path / "paired.sqlite"
    first = run(live, path, event_id)
    assert first["created"] and not first["execution_authorized"]
    assert (
        paired_store.inspect(path)["identity"]["protocol_event_id"]
        == first["event"]["protocol_event_id"]
    )
    clock[0] = datetime.fromisoformat(content["start_at"]) + timedelta(seconds=1)
    assert not run(live, path, event_id)["created"]
    other = tmp_path / "copy.sqlite"
    shutil.copyfile(path, other)
    with pytest.raises(ValueError, match="proof invalid"):
        run(live, other, event_id)


def test_old_database_and_missing_proof_never_retroactively_certified(rig, monkeypatch, tmp_path):
    live, _, content, event_id = setup(rig, monkeypatch)
    old = tmp_path / "old.sqlite"
    paired_store.initialize(
        old, protocol=content, protocol_event_id="old", protocol_event_sha256="a" * 64
    )
    with pytest.raises(ValueError):
        run(live, old, event_id)
    path = tmp_path / "new.sqlite"
    original = live.ledger._append

    def fail(name, item):
        if name == paired_store_proof._PROOFS:
            raise OSError("interrupted")
        return original(name, item)

    monkeypatch.setattr(live.ledger, "_append", fail)
    with pytest.raises(OSError, match="interrupted"):
        run(live, path, event_id)
    monkeypatch.setattr(live.ledger, "_append", original)
    with pytest.raises(ValueError, match="proof unavailable"):
        run(live, path, event_id)
    assert not live.ledger._read(paired_store_proof._PROOFS)


def test_directory_replaced_after_write_rejected(rig, monkeypatch, tmp_path):
    live, _, _, event_id = setup(rig, monkeypatch)
    parent = tmp_path / "target"
    parent.mkdir()
    path = parent / "paired.sqlite"
    original = paired_store_proof.os.fsync
    done = []

    def swap(fd):
        result = original(fd)
        if not done and path.exists():
            done.append(True)
            parent.rename(tmp_path / "moved")
            parent.mkdir()
        return result

    monkeypatch.setattr(paired_store_proof.os, "fsync", swap)
    with pytest.raises((ValueError, OSError)):
        run(live, path, event_id)
    assert not path.exists()
    assert not live.ledger._read(paired_store_proof._PROOFS)


def test_sync_failure_leaves_unproven_database(rig, monkeypatch, tmp_path):
    live, _, _, event_id = setup(rig, monkeypatch)
    path = tmp_path / "paired.sqlite"
    original = paired_store_proof.protocol_store._sync_ledger_directory

    def fail(target):
        if target.root == tmp_path:
            raise OSError("directory sync failed")
        return original(target)

    monkeypatch.setattr(paired_store_proof.protocol_store, "_sync_ledger_directory", fail)
    with pytest.raises(OSError, match="directory sync failed"):
        run(live, path, event_id)
    monkeypatch.setattr(paired_store_proof.protocol_store, "_sync_ledger_directory", original)
    with pytest.raises(ValueError, match="event unavailable"):
        run(live, path, event_id)


def test_clock_crossing_and_proof_written_then_exception(rig, monkeypatch, tmp_path):
    live, clock, content, event_id = setup(rig, monkeypatch)
    path = tmp_path / "paired.sqlite"
    original = live.ledger._append

    def interrupted(name, item):
        result = original(name, item)
        if name == paired_store_proof._PROOFS:
            raise OSError("after proof")
        return result

    monkeypatch.setattr(live.ledger, "_append", interrupted)
    with pytest.raises(OSError, match="after proof"):
        run(live, path, event_id)
    monkeypatch.setattr(live.ledger, "_append", original)
    assert not run(live, path, event_id)["created"]
    other = tmp_path / "late.sqlite"
    clock[0] = datetime.fromisoformat(content["start_at"])
    with pytest.raises(ValueError, match="precede start"):
        run(live, other, event_id)
    assert not other.exists()


def test_changed_database_and_duplicate_proof_rejected(rig, monkeypatch, tmp_path):
    import sqlite3

    live, _, _, event_id = setup(rig, monkeypatch)
    path = tmp_path / "paired.sqlite"
    result = run(live, path, event_id)
    live.ledger._append(paired_store_proof._PROOFS, result["proof"])
    with pytest.raises(ValueError, match="proof unavailable"):
        run(live, path, event_id)
    (live.ledger.root / (paired_store_proof._PROOFS + ".jsonl")).unlink()
    live.ledger._append(paired_store_proof._PROOFS, result["proof"])
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO requests VALUES ('a', 'b', 'c', 'd')")
    with pytest.raises(ValueError, match="requests changed"):
        run(live, path, event_id)


def test_replaced_directory_with_same_file_rejected(rig, monkeypatch, tmp_path):
    import os

    live, _, _, event_id = setup(rig, monkeypatch)
    parent = tmp_path / "target"
    parent.mkdir()
    path = parent / "paired.sqlite"
    run(live, path, event_id)
    parent.rename(tmp_path / "original")
    parent.mkdir()
    os.link(tmp_path / "original" / "paired.sqlite", path)
    with pytest.raises(ValueError, match="proof invalid"):
        run(live, path, event_id)


def test_receipt_directory_sync_failure_requires_successful_retry(rig, monkeypatch, tmp_path):
    live, _, _, event_id = setup(rig, monkeypatch)
    path = tmp_path / "paired.sqlite"
    original = paired_store_proof.protocol_store._sync_ledger_directory
    calls = []

    def fail_after_receipt(target):
        if target.root == live.ledger.root and live.ledger._read(paired_store_proof._PROOFS):
            calls.append(True)
            raise OSError("receipt directory sync failed")
        return original(target)

    monkeypatch.setattr(
        paired_store_proof.protocol_store, "_sync_ledger_directory", fail_after_receipt
    )
    with pytest.raises(OSError, match="receipt directory sync failed"):
        run(live, path, event_id)
    with pytest.raises(OSError, match="receipt directory sync failed"):
        run(live, path, event_id)
    assert len(calls) == 2
    monkeypatch.setattr(paired_store_proof.protocol_store, "_sync_ledger_directory", original)
    assert not run(live, path, event_id)["created"]


def test_receipt_sync_may_finish_after_start(rig, monkeypatch, tmp_path):
    live, clock, content, event_id = setup(rig, monkeypatch)
    path = tmp_path / "paired.sqlite"
    original = paired_store_proof.protocol_store._sync_ledger_directory

    def crossing(target):
        result = original(target)
        if target.root == live.ledger.root and live.ledger._read(paired_store_proof._PROOFS):
            clock[0] = datetime.fromisoformat(content["start_at"]) + timedelta(seconds=1)
        return result

    monkeypatch.setattr(paired_store_proof.protocol_store, "_sync_ledger_directory", crossing)
    result = run(live, path, event_id)
    assert result["created"] and not result["execution_authorized"]
    assert datetime.fromisoformat(result["proof"]["observed_at"]) < datetime.fromisoformat(
        content["start_at"]
    )


def test_receipt_fsync_failure_must_be_retried(rig, monkeypatch, tmp_path):
    import os

    live, _, _, event_id = setup(rig, monkeypatch)
    path = tmp_path / "paired.sqlite"
    receipt_path = live.ledger.root / f"{paired_store_proof._PROOFS}.jsonl"
    original = os.fsync
    failures = []

    def fail_receipt(fd):
        if receipt_path.exists():
            st = os.fstat(fd)
            receipt = receipt_path.stat()
            if (st.st_dev, st.st_ino) == (receipt.st_dev, receipt.st_ino):
                failures.append(True)
                raise OSError("receipt fsync failed")
        return original(fd)

    monkeypatch.setattr(os, "fsync", fail_receipt)
    with pytest.raises(OSError, match="receipt fsync failed"):
        run(live, path, event_id)
    assert live.ledger._read(paired_store_proof._PROOFS)
    replay = paired_store_proof.replay_verified(
        live, path, preflight_event_id=event_id, policy=POLICY
    )
    assert replay["initialization_status"] == "unknown"
    assert replay["receipt_durability_status"] == "unknown"
    assert not replay["execution_authorized"]
    with pytest.raises(OSError, match="receipt fsync failed"):
        run(live, path, event_id)
    assert len(failures) == 2
    monkeypatch.setattr(os, "fsync", original)
    assert not run(live, path, event_id)["created"]


def test_readonly_replay_current_changes_and_identity(rig, monkeypatch, tmp_path):
    import json
    import sqlite3

    live, _, content, event_id = setup(rig, monkeypatch)
    path = tmp_path / "paired.sqlite"
    run(live, path, event_id)
    with sqlite3.connect(path) as db:
        account, raw = db.execute("SELECT id, state FROM accounts LIMIT 1").fetchone()
        state = json.loads(raw)
        initial_cash = state["initial_cash"]
        state["cash"] = "10"
        state["orders"] = [{"id": "synthetic"}]
        db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), account))
        db.execute("INSERT INTO requests VALUES ('a', 'b', 'c', 'd')")
    before = path.read_bytes()
    result = paired_store_proof.replay_verified(
        live, path, preflight_event_id=event_id, policy=POLICY
    )
    assert result["initialization_status"] == "unknown"
    assert result["initialization_event_time_status"] == "receipt_recorded"
    assert result["receipt_durability_status"] == "unknown"
    assert result["current_identity_status"] == "matched_declared_protocol_identity"
    assert result["current_view"]["accounts"][account]["cash"] == "10"
    assert not result["execution_authorized"] and path.read_bytes() == before
    with sqlite3.connect(path) as db:
        state["initial_cash"] = "0"
        db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), account))
    with pytest.raises(ValueError):
        paired_store_proof.replay_verified(live, path, preflight_event_id=event_id, policy=POLICY)
    old = tmp_path / "old.sqlite"
    paired_store.initialize(
        old, protocol=content, protocol_event_id="old", protocol_event_sha256="a" * 64
    )
    with pytest.raises((ValueError, sqlite3.Error)):
        paired_store_proof.replay_verified(live, old, preflight_event_id=event_id, policy=POLICY)
    with sqlite3.connect(path) as db:
        state["initial_cash"] = initial_cash
        db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), account))
    (live.ledger.root / (paired_store_proof._PROOFS + ".jsonl")).unlink()
    with pytest.raises(ValueError, match="proof unavailable"):
        paired_store_proof.replay_verified(live, path, preflight_event_id=event_id, policy=POLICY)
