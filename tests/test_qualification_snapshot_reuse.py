"""单次计算后固定 SQLite 的离线资格快照原型。"""

import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from filelock import FileLock

from fund_research import local_event_proofs as proofs
from fund_research import qualification_snapshot_reuse as reuse
from fund_research.ledger import Ledger


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "forward"
    root.mkdir()
    ledger = Ledger(root / "ledger")
    now = [datetime(2026, 1, 1, tzinfo=timezone.utc)]

    def tick():
        now[0] += timedelta(microseconds=1)
        return now[0]

    ledger.clock = tick
    session = SimpleNamespace(
        root=root, ledger=ledger, lock=FileLock(str(root / "cycle.lock")), clock=tick
    )
    databases = [root / "paper.sqlite3", root / "paired.sqlite3"]
    for path in databases:
        with closing(sqlite3.connect(path)) as db:
            db.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, value TEXT)")
            db.execute("INSERT INTO items VALUES (1, 'original')")
            db.commit()
    paths = [
        "ledger/events.jsonl",
        "ledger/observations.jsonl",
        "ledger/finals.jsonl",
        "ledger/finals_sync_observations.jsonl",
    ]
    for name in paths:
        (root / name).write_bytes(b"")
    return session, now, databases, paths


def test_single_calculation_and_actual_proof_writes(workspace):
    session, now, databases, paths = workspace
    calls = []
    deadline = now[0] + timedelta(minutes=1)
    identity = {
        "policy_id": "fixture",
        "fund_code": "all",
        "target_date": "2026-01-02",
        "decision": {"observed_at": now[0].isoformat(), "deadline": deadline.isoformat()},
    }
    with session.lock, session.ledger.lock:
        with reuse.compute_then_pin(
            session,
            evidence_paths=paths,
            database_paths=databases,
            deadline=deadline,
            compute=lambda: calls.append("full") or {"status": "eligible", "fixture": True},
        ) as pinned:
            previous = {name: b"" for name in paths}
            stages = []

            def validate():
                events, observations, finals = proofs._records(
                    session.ledger, session.clock(), "events", "observations", "finals"
                )
                assert len(events) == 1
                event = next(iter(events.values()))
                assert event["identity"] == identity
                assert set(observations).issubset(events)
                assert set(finals).issubset(observations)
                updates = {}
                counts = []
                for name in paths:
                    raw = (session.root / name).read_bytes()
                    assert raw.startswith(previous[name])
                    suffix = raw[len(previous[name]) :]
                    if suffix:
                        updates[name] = suffix
                    previous[name] = raw
                    counts.append(len(raw.splitlines()))
                assert counts in ([1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1])
                assert not stages or sum(counts) > stages[-1]
                stages.append(sum(counts))
                assert pinned.verify(expected_appends=updates)["result"]["status"] == "eligible"

            result = proofs._save(
                session,
                "events",
                "observations",
                "finals",
                identity,
                deadline,
                lambda: None,
                validate,
            )
            assert result["status"] == "observed"
            assert stages == [1, 2, 3, 4]
            assert pinned.verify()["dependency_scope_authentication"] == "caller_declared"
            assert calls == ["full"]
    with pytest.raises(ValueError, match="inactive"):
        pinned.verify()


def test_database_mutation_during_computation_is_rejected(workspace):
    session, now, databases, paths = workspace

    def changed():
        with closing(sqlite3.connect(databases[1])) as db:
            db.execute("UPDATE items SET value='changed'")
            db.commit()
        return {"status": "eligible"}

    with session.lock, session.ledger.lock:
        with pytest.raises(ValueError, match="logical snapshot changed"):
            with reuse.compute_then_pin(
                session,
                evidence_paths=paths,
                database_paths=databases,
                deadline=now[0] + timedelta(minutes=1),
                compute=changed,
            ):
                pytest.fail("changed database accepted")


def test_competing_database_write_blocked_until_context_exit(workspace):
    session, now, databases, paths = workspace
    with session.lock, session.ledger.lock:
        with reuse.compute_then_pin(
            session,
            evidence_paths=paths,
            database_paths=databases,
            deadline=now[0] + timedelta(minutes=1),
            compute=lambda: "ok",
        ) as pinned:
            with closing(sqlite3.connect(databases[1], timeout=0)) as db:
                with pytest.raises(sqlite3.OperationalError, match="locked"):
                    db.execute("UPDATE items SET value='racing'")
            script = """
import sqlite3, sys
try:
    with sqlite3.connect(sys.argv[1], timeout=0) as db:
        db.execute("UPDATE items SET value='other process'")
except sqlite3.OperationalError as exc:
    assert 'locked' in str(exc)
else:
    raise AssertionError('concurrent write was not blocked')
"""
            process = subprocess.run(
                [sys.executable, "-c", script, str(databases[1])],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            assert process.returncode == 0, process.stderr
            assert pinned.verify()["result"] == "ok"
        with closing(sqlite3.connect(databases[1], timeout=0)) as db:
            db.execute("UPDATE items SET value='after'")
            db.commit()


def test_wal_evidence_and_unexpected_append_fail_closed(workspace):
    session, now, databases, paths = workspace
    with closing(sqlite3.connect(databases[1])) as keeper:
        assert keeper.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        keeper.execute("UPDATE items SET value='wal'")
        keeper.commit()
        with session.lock, session.ledger.lock:
            with reuse.compute_then_pin(
                session,
                evidence_paths=paths,
                database_paths=databases,
                deadline=now[0] + timedelta(minutes=1),
                compute=lambda: "ok",
            ) as pinned:
                assert pinned.verify()["result"] == "ok"
                with (session.root / paths[0]).open("ab") as stream:
                    stream.write(b"unexpected\n")
                with pytest.raises(ValueError, match="changed"):
                    pinned.verify()
                with pytest.raises(ValueError, match="inactive"):
                    pinned.verify()


def test_second_database_lock_failure_releases_first_and_skips_evaluation(workspace):
    session, now, databases, paths = workspace
    calls = []
    with closing(sqlite3.connect(databases[1], isolation_level=None, timeout=0)) as other:
        other.execute("BEGIN IMMEDIATE")
        with session.lock, session.ledger.lock:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                with reuse.compute_then_pin(
                    session,
                    evidence_paths=paths,
                    database_paths=databases,
                    deadline=now[0] + timedelta(minutes=1),
                    compute=lambda: calls.append("unexpected"),
                ):
                    pass
            with closing(sqlite3.connect(databases[0], timeout=0)) as first:
                first.execute("UPDATE items SET value='unlocked'")
                first.commit()
        other.rollback()
    assert calls == []


def test_exception_releases_databases(workspace):
    session, now, databases, paths = workspace
    with session.lock, session.ledger.lock:
        with pytest.raises(RuntimeError, match="interrupted"):
            with reuse.compute_then_pin(
                session,
                evidence_paths=paths,
                database_paths=databases,
                deadline=now[0] + timedelta(minutes=1),
                compute=lambda: "ok",
            ):
                raise RuntimeError("interrupted")
        with closing(sqlite3.connect(databases[1], timeout=0)) as db:
            db.execute("UPDATE items SET value='after'")
            db.commit()


def test_reuse_result_is_copied_and_tampering_is_rejected(workspace):
    session, now, databases, paths = workspace
    evaluation = {"status": "eligible", "metrics": {"count": 1}}
    with session.lock, session.ledger.lock:
        with reuse.compute_then_pin(
            session,
            evidence_paths=paths,
            database_paths=databases,
            deadline=now[0] + timedelta(minutes=1),
            compute=lambda: evaluation,
        ) as pinned:
            evaluation["metrics"]["count"] = 9
            read = pinned.verify()["result"]
            assert read["metrics"]["count"] == 1
            read["metrics"]["count"] = 8
            assert pinned.verify()["result"]["metrics"]["count"] == 1
            pinned._result["metrics"]["count"] = 7
            with pytest.raises(ValueError, match="result changed"):
                pinned.verify()
