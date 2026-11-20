"""单次评价的本机动态依赖观察；不接真实资格入口。"""

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from filelock import FileLock

from fund_research import qualification_dynamic_evidence as dynamic
from fund_research.ledger import Ledger


@pytest.fixture(autouse=True)
def initialize_observer():
    """本测试进程显式启用观察器，与生产子进程入口一致。"""
    dynamic.initialize_worker_observer()


@pytest.fixture
def session(tmp_path):
    root = tmp_path / "forward"
    root.mkdir()
    ledger = Ledger(root / "ledger")
    now = [datetime(2026, 1, 1, tzinfo=timezone.utc)]
    value = SimpleNamespace(
        root=root, ledger=ledger, lock=FileLock(str(root / "cycle.lock")), clock=lambda: now[0]
    )
    (root / "bundle").mkdir()
    (root / "bundle" / "evidence.json").write_text('{"value":1}')
    database = root / "pair.sqlite3"
    with closing(sqlite3.connect(database)) as db:
        db.execute("CREATE TABLE evidence (id INTEGER PRIMARY KEY, value TEXT)")
        db.execute("INSERT INTO evidence VALUES (1, 'first')")
        db.commit()
    return value, now, database


def _evaluate(value, database, *, branch="first"):
    if branch == "first":
        payload = json.loads((value.root / "bundle" / "evidence.json").read_text())
    else:
        payload = {"value": 2}
    assert not (value.root / "missing.json").exists()
    assert os.listdir(value.root / "bundle") == ["evidence.json"]
    with closing(sqlite3.connect(database)) as db:
        rows = db.execute("SELECT id, value FROM evidence ORDER BY id").fetchall()
    return {"payload": payload, "rows": rows, "branch": branch}


def test_actual_branch_capture_and_content_addressed_reuse(session):
    value, now, db = session
    calls = []
    sources = {"implementation": "fixture"}
    with value.lock, value.ledger.lock:
        with dynamic.observe_evaluation(
            value,
            evaluate=lambda: calls.append("called") or _evaluate(value, db),
            source_fingerprint=lambda: dict(sources),
            input_fingerprint=lambda: {"branch": "first"},
            deadline=now[0] + timedelta(minutes=1),
        ) as snapshot:
            assert calls == ["called"]
            assert snapshot.result["payload"] == {"value": 1}
            assert str(value.root / "bundle" / "evidence.json") in snapshot.manifest["files"]
            assert str(value.root / "missing.json") in snapshot.manifest["absent"]
            assert str(value.root / "bundle") in snapshot.manifest["directories"]
            assert len(snapshot.manifest["databases"]["databases"]) == 1
            first = snapshot.verify()
            assert first["status"] == "observed_paths_unchanged"
            assert first["dependency_closure_authentication"] == "unknown"
            assert snapshot.verify() == first
            assert calls == ["called"]
        with pytest.raises(ValueError, match="inactive"):
            snapshot.verify()


@pytest.mark.parametrize("mutation", ["file", "absent", "directory", "source", "input", "result"])
def test_observed_changes_invalidate_candidate(session, mutation):
    value, now, db = session
    sources = {"implementation": "fixture"}
    inputs = {"branch": "first"}
    with value.lock, value.ledger.lock:
        with dynamic.observe_evaluation(
            value,
            evaluate=lambda: _evaluate(value, db),
            source_fingerprint=lambda: dict(sources),
            input_fingerprint=lambda: dict(inputs),
            deadline=now[0] + timedelta(minutes=1),
        ) as snapshot:
            if mutation == "file":
                (value.root / "bundle" / "evidence.json").write_text('{"value":9}')
            elif mutation == "absent":
                (value.root / "missing.json").write_text("added")
            elif mutation == "directory":
                (value.root / "bundle" / "new").write_text("added")
            elif mutation == "source":
                sources["implementation"] = "changed"
            elif mutation == "input":
                inputs["branch"] = "second"
            else:
                snapshot.result["payload"]["value"] = 99
            with pytest.raises(ValueError, match="changed|appeared"):
                snapshot.verify()
            with pytest.raises(ValueError, match="inactive"):
                snapshot.verify()


def test_branch_is_recorded_and_unobserved_files_are_not_certified(session):
    value, now, db = session
    with value.lock, value.ledger.lock:
        with dynamic.observe_evaluation(
            value,
            evaluate=lambda: _evaluate(value, db, branch="second"),
            source_fingerprint=lambda: {"implementation": "fixture"},
            input_fingerprint=lambda: {"branch": "second"},
            deadline=now[0] + timedelta(minutes=1),
        ) as snapshot:
            assert str(value.root / "bundle" / "evidence.json") not in snapshot.manifest["files"]
            assert snapshot.result["branch"] == "second"
            assert snapshot.verify()["dependency_closure_authentication"] == "unknown"


def test_sqlite_writer_is_blocked_while_snapshot_is_held(session):
    value, now, db = session
    with value.lock, value.ledger.lock:
        with dynamic.observe_evaluation(
            value,
            evaluate=lambda: _evaluate(value, db),
            source_fingerprint=lambda: {"implementation": "fixture"},
            input_fingerprint=lambda: {"branch": "first"},
            deadline=now[0] + timedelta(minutes=1),
        ) as snapshot:
            with closing(sqlite3.connect(db, timeout=0)) as other:
                with pytest.raises(sqlite3.OperationalError, match="locked"):
                    other.execute("UPDATE evidence SET value='changed'")
            assert snapshot.verify()["status"] == "observed_paths_unchanged"


def test_sqlite_change_during_evaluation_is_rejected(session):
    value, now, db = session

    def changed():
        result = _evaluate(value, db)
        with closing(sqlite3.connect(db)) as connection:
            connection.execute("UPDATE evidence SET value='changed during evaluation'")
            connection.commit()
        return result

    with value.lock, value.ledger.lock:
        with pytest.raises(ValueError, match="SQLite identity changed"):
            with dynamic.observe_evaluation(
                value,
                evaluate=changed,
                source_fingerprint=lambda: {"implementation": "fixture"},
                input_fingerprint=lambda: {"branch": "first"},
                deadline=now[0] + timedelta(minutes=1),
            ):
                pass


def test_observer_restores_stat_after_evaluation_error(session):
    value, now, _ = session
    previous = os.stat
    with value.lock, value.ledger.lock:

        def fail():
            raise RuntimeError("synthetic evaluation failure")

        with pytest.raises(RuntimeError, match="synthetic evaluation failure"):
            with dynamic.observe_evaluation(
                value,
                evaluate=fail,
                source_fingerprint=lambda: {"implementation": "fixture"},
                input_fingerprint=lambda: {"branch": "first"},
                deadline=now[0] + timedelta(minutes=1),
            ):
                pass
    assert os.stat is previous
