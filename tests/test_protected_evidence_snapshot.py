"""组合本机受保护账本、SQLite 及证据文件的离线回归。"""

import os
import socket
import sqlite3
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import pytest

from fund_research.ledger import Ledger
from fund_research.protected_evidence_snapshot import reserve_evidence_snapshot
from fund_research.protected_sqlite_snapshot import protected_databases


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic snapshot attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


def database(path):
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE records (id INTEGER PRIMARY KEY, payload TEXT)")
    db.executemany("INSERT INTO records VALUES (?, ?)", [(i, "x" * 120) for i in range(1000)])
    db.commit()
    db.close()


@pytest.mark.parametrize("suffix", ["-wal", "-shm", "-journal"])
def test_preflight_rejects_aliased_auxiliary_before_opening_resources(tmp_path, suffix):
    ledger = Ledger(tmp_path / "ledger")
    path = tmp_path / "main.sqlite"
    target = tmp_path / "unrelated"
    database(path)
    before_database = path.read_bytes()
    before_target = b"preserve unrelated data"
    target.write_bytes(before_target)
    os.link(target, str(path) + suffix)

    with pytest.raises(ValueError, match="unaliased"):
        with reserve_evidence_snapshot(ledger, [path]):
            pass

    assert target.read_bytes() == before_target
    assert path.read_bytes() == before_database


def test_preflight_rejects_aliased_wal_database(tmp_path):
    ledger = Ledger(tmp_path / "ledger")
    path = tmp_path / "main.sqlite"
    database(path)
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA journal_mode=WAL")
    alias = tmp_path / "alias.sqlite"
    os.link(path, alias)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="unaliased"):
        with reserve_evidence_snapshot(ledger, [path]):
            pass
    assert path.read_bytes() == before == alias.read_bytes()


def test_explicit_self_append_and_protected_databases(tmp_path):
    ledger = Ledger(tmp_path / "ledger")
    ledger._append("historical", {"id": "original"})
    paths = [tmp_path / "main.sqlite", tmp_path / "scenario.sqlite", tmp_path / "paired.sqlite"]
    for path in paths:
        database(path)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "nav.json").write_text('{"nav":"1"}')
    (artifacts / "model.bin").write_bytes(b"synthetic-model")
    with reserve_evidence_snapshot(ledger, paths, artifact_directories=[artifacts]) as protected:
        snapshot = protected.capture()
        assert snapshot["snapshot_origin_authentication"] == "unknown"
        assert snapshot["sqlite_physical_layout_may_change"] is True
        assert len(protected.connections) == 3
        evaluation_calls = []

        def evaluate_once(connections):
            evaluation_calls.append(1)
            return [
                connection.execute("SELECT COUNT(*) FROM records").fetchone()[0]
                for connection in connections
            ]

        assert evaluate_once(protected.connections) == [1000, 1000, 1000]
        ledger._append("eligibility", {"id": "expected"})
        result = protected.verify(
            snapshot, expected_ledger_appends={"eligibility.jsonl": [{"id": "expected"}]}
        )
        assert result["status"] == "verified"
        assert result["snapshot_origin_authentication"] == "unknown"
        assert result["sqlite_physical_layout_may_change"] is True
        logical = protected.verify(
            snapshot,
            expected_ledger_appends={"eligibility.jsonl": [{"id": "expected"}]},
            allow_checkpoint=True,
        )
        assert logical["sqlite_comparison"] == "logical_and_main_file_identity"
        assert evaluation_calls == [1]
        with pytest.raises(ValueError, match="differs"):
            protected.verify(
                snapshot, expected_ledger_appends={"eligibility.jsonl": [{"id": "different"}]}
            )
        with pytest.raises(sqlite3.OperationalError):
            protected.connections[0].execute("INSERT INTO records VALUES (1001, 'changed')")


@pytest.mark.parametrize("damage", ["nav", "model", "new_file", "removed_file", "symlink"])
def test_artifact_mutations_fail_closed(tmp_path, damage):
    ledger = Ledger(tmp_path / "ledger")
    path = tmp_path / "main.sqlite"
    database(path)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "nav.json").write_text("nav")
    (artifacts / "model.bin").write_bytes(b"model")
    with reserve_evidence_snapshot(ledger, [path], artifact_directories=[artifacts]) as protected:
        snapshot = protected.capture()
        if damage == "nav":
            (artifacts / "nav.json").write_text("altered")
        elif damage == "model":
            (artifacts / "model.bin").write_bytes(b"altered")
        elif damage == "new_file":
            (artifacts / "extra.txt").write_text("extra")
        elif damage == "removed_file":
            (artifacts / "model.bin").unlink()
        else:
            (artifacts / "model.bin").unlink()
            (artifacts / "model.bin").symlink_to(artifacts / "nav.json")
        with pytest.raises((ValueError, OSError)):
            protected.verify(snapshot)


def test_read_only_snapshot_rechecks_ledger_prefix(tmp_path):
    ledger = Ledger(tmp_path / "ledger")
    ledger._append("events", {"id": "first"})
    path = tmp_path / "main.sqlite"
    database(path)
    with reserve_evidence_snapshot(ledger, [path]) as protected:
        snapshot = protected.capture()
        (ledger.root / "events.jsonl").write_text('{"id":"changed"}\n')
        with pytest.raises(ValueError, match="prefix"):
            protected.verify(snapshot)


@pytest.mark.parametrize("damage", ["rewrite", "append"])
def test_snapshot_reuses_original_ledger_baseline_across_contexts(tmp_path, damage):
    ledger = Ledger(tmp_path / "ledger")
    ledger._append("events", {"id": "first"})
    path = tmp_path / "main.sqlite"
    database(path)
    with reserve_evidence_snapshot(ledger, [path]) as protected:
        snapshot = protected.capture()
    if damage == "rewrite":
        (ledger.root / "events.jsonl").write_text('{"id":"changed"}\n')
    else:
        ledger._append("events", {"id": "unexpected"})
    with reserve_evidence_snapshot(ledger, [path]) as protected:
        with pytest.raises(ValueError):
            protected.verify(snapshot)


@pytest.mark.parametrize("location", ["ledger", "artifact"])
def test_rejects_hardlink_to_protected_database_before_opening(tmp_path, location):
    ledger = Ledger(tmp_path / "ledger")
    path = tmp_path / "main.sqlite"
    database(path)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    target = ledger.root / "alias.jsonl" if location == "ledger" else artifacts / "alias"
    # The ledger constructor reads JSONL on entry, so introduce the alias after locking.
    with reserve_evidence_snapshot(ledger, [path], artifact_directories=[artifacts]) as protected:
        os.link(path, target)
        with pytest.raises(ValueError, match="aliases|identity changed"):
            protected.capture()


def test_fifo_artifact_rejected_without_blocking(tmp_path):
    ledger = Ledger(tmp_path / "ledger")
    path = tmp_path / "main.sqlite"
    database(path)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    os.mkfifo(artifacts / "fifo")
    with reserve_evidence_snapshot(ledger, [path], artifact_directories=[artifacts]) as protected:
        with pytest.raises(ValueError, match="regular"):
            protected.capture()


def test_combined_snapshot_preserves_cross_process_sqlite_lock(tmp_path):
    ledger = Ledger(tmp_path / "ledger")
    ledger._append("events", {"id": "first"})
    path = tmp_path / "main.sqlite"
    database(path)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "nav.json").write_text("synthetic")
    program = """import sqlite3, sys
db = sqlite3.connect(sys.argv[1], timeout=0.01)
try:
    db.execute("INSERT INTO records VALUES (1001, 'external')")
    db.commit()
except sqlite3.OperationalError as exc:
    assert "locked" in str(exc), str(exc)
    sys.exit(0)
sys.exit(1)
"""
    with reserve_evidence_snapshot(ledger, [path], artifact_directories=[artifacts]) as protected:
        snapshot = protected.capture()
        assert protected.verify(snapshot)["status"] == "verified"
        result = subprocess.run(
            [sys.executable, "-c", program, str(path)], capture_output=True, text=True, timeout=5
        )
        assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("location", ["ledger", "artifact"])
def test_other_reserved_database_alias_never_opened(tmp_path, location):
    ledger = Ledger(tmp_path / "ledger")
    outer_path, inner_path = tmp_path / "outer.sqlite", tmp_path / "inner.sqlite"
    database(outer_path)
    database(inner_path)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    alias = ledger.root / "alias.jsonl" if location == "ledger" else artifacts / "alias"
    program = """import sqlite3, sys
db = sqlite3.connect(sys.argv[1], timeout=0.01)
try:
    db.execute("INSERT INTO records VALUES (1001, 'external')")
    db.commit()
except sqlite3.OperationalError as exc:
    assert "locked" in str(exc), str(exc)
    sys.exit(0)
sys.exit(1)
"""
    with protected_databases([outer_path]) as outer:
        snapshot = outer.capture()
        os.link(outer_path, alias)
        with pytest.raises(ValueError, match="aliases SQLite reserved"):
            with reserve_evidence_snapshot(
                ledger, [inner_path], artifact_directories=[artifacts]
            ) as inner:
                inner.capture()
        alias.unlink()
        assert outer.verify(snapshot)
        result = subprocess.run(
            [sys.executable, "-c", program, str(outer_path)],
            capture_output=True,
            text=True,
            timeout=5,
        )
        assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("target", ["outer", "requested"])
def test_ledger_lock_alias_never_truncates_database(tmp_path, target):
    ledger = Ledger(tmp_path / "ledger")
    outer_path, inner_path = tmp_path / "outer.sqlite", tmp_path / "inner.sqlite"
    database(outer_path)
    database(inner_path)
    target_path = outer_path if target == "outer" else inner_path
    lock_path = Path(ledger.lock.lock_file)
    if lock_path.exists():
        lock_path.unlink()
    before_outer, before_inner = outer_path.read_bytes(), inner_path.read_bytes()
    program = """import sqlite3, sys
db = sqlite3.connect(sys.argv[1], timeout=0.01)
try:
    db.execute("INSERT INTO records VALUES (1001, 'external')")
    db.commit()
except sqlite3.OperationalError as exc:
    assert "locked" in str(exc), str(exc)
    sys.exit(0)
sys.exit(1)
"""
    with protected_databases([outer_path]) as outer:
        outer_snapshot = outer.capture()
        os.link(target_path, lock_path)
        with pytest.raises(ValueError):
            with reserve_evidence_snapshot(ledger, [inner_path]):
                pass
        lock_path.unlink()
        assert outer.verify(outer_snapshot)
        result = subprocess.run(
            [sys.executable, "-c", program, str(outer_path)],
            capture_output=True,
            text=True,
            timeout=5,
        )
        assert result.returncode == 0, result.stdout + result.stderr
    assert outer_path.read_bytes() == before_outer
    assert inner_path.read_bytes() == before_inner


def test_missing_database_rejected_before_creating_ledger_lock(tmp_path):
    ledger = Ledger(tmp_path / "ledger")
    path = tmp_path / "missing.sqlite"
    lock_path = Path(ledger.lock.lock_file)
    assert not lock_path.exists()
    with pytest.raises(FileNotFoundError):
        with reserve_evidence_snapshot(ledger, [path]):
            pass
    assert not lock_path.exists()
    assert not path.exists()


def test_nonempty_journal_preserves_account_rows(tmp_path):
    ledger = Ledger(tmp_path / "ledger")
    path = tmp_path / "main.sqlite"
    database(path)
    journal = Path(str(path) + "-journal")
    journal.write_bytes(b"synthetic pending transaction")
    with reserve_evidence_snapshot(ledger, [path]) as protected:
        assert protected.connections[0].execute("SELECT count(*) FROM records").fetchone() == (
            1000,
        )
        assert protected.verify(protected.capture())["status"] == "verified"
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT count(*) FROM records").fetchone() == (1000,)


def test_combined_small_synthetic_timing(tmp_path):
    ledger = Ledger(tmp_path / "ledger")
    for index in range(100):
        ledger._append("events", {"id": index})
    paths = [tmp_path / "main.sqlite", tmp_path / "paired.sqlite"]
    for path in paths:
        database(path)
    start = perf_counter()
    with reserve_evidence_snapshot(ledger, paths) as protected:
        snapshot = protected.capture()
        captured = perf_counter()
        for _ in range(3):
            assert protected.verify(snapshot)["status"] == "verified"
        end = perf_counter()
    print(
        f"synthetic_two_databases_capture_s={captured - start:.6f} verify3_s={end - captured:.6f}"
    )
