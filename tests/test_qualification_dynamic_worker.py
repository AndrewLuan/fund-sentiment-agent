"""短生命周期依赖观察进程的竞争、恢复与父进程重核测试。"""

import json
import os
import selectors
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from filelock import FileLock, Timeout

from fund_research import paired_portfolio_protocol as directories
from fund_research import qualification_dynamic_evidence as dynamic
from fund_research.ledger import Ledger

WORKER = Path(__file__).with_name("qualification_dynamic_worker_fixture.py")


@pytest.fixture
def session(tmp_path):
    root = tmp_path / "forward"
    root.mkdir()
    ledger = Ledger(root / "ledger")
    (root / "bundle").mkdir()
    (root / "bundle" / "evidence.json").write_text('{"value":1}')
    with closing(sqlite3.connect(root / "pair.sqlite3")) as db:
        db.execute("CREATE TABLE evidence (id INTEGER PRIMARY KEY, value TEXT)")
        db.execute("INSERT INTO evidence VALUES (1, 'first')")
        db.commit()
    return SimpleNamespace(
        root=root,
        ledger=ledger,
        lock=FileLock(str(root / "cycle.lock"), timeout=0),
        clock=lambda: datetime.now(timezone.utc),
    )


def _worker(session):
    result = subprocess.run(
        [sys.executable, str(WORKER), str(session.root)],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _recheck(session, saved):
    return dynamic.recheck_observed_manifest(
        session,
        manifest=saved["manifest"],
        manifest_sha256=saved["manifest_sha256"],
        result=saved["result"],
        source_fingerprint=lambda: {"fixture": "implementation-v1"},
        input_fingerprint=lambda: {"fixture": "input-v1"},
    )


def test_fresh_worker_then_parent_rechecks_and_rejects_change(session):
    before = os.stat
    saved = _worker(session)
    assert os.stat is before
    assert saved["result"]["value"] == {"value": 1}
    with session.lock, session.ledger.lock:
        with _recheck(session, saved) as (proof, check):
            assert proof["status"] == "observed_paths_unchanged"
            assert proof["manifest_authentication"] == "caller_declared"
            assert proof["cross_process_lock_continuity_authentication"] == "unknown"
            check()
    (session.root / "bundle" / "evidence.json").write_text('{"value":2}')
    with session.lock, session.ledger.lock:
        with pytest.raises(ValueError, match="changed"):
            with _recheck(session, saved):
                pass


def test_parent_lock_prevents_worker_evaluation(session):
    with session.lock:
        result = subprocess.run(
            [sys.executable, str(WORKER), str(session.root)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    assert result.returncode != 0
    assert "Timeout" in result.stderr
    assert result.stdout == ""


@pytest.mark.parametrize("mutation", ["sqlite", "absent", "input", "expired"])
def test_recheck_rejects_changed_worker_inputs(session, mutation):
    saved = _worker(session)
    if mutation == "sqlite":
        with closing(sqlite3.connect(session.root / "pair.sqlite3")) as db:
            db.execute("UPDATE evidence SET value='changed'")
            db.commit()
    elif mutation == "absent":
        (session.root / "missing.json").write_text("created")
    elif mutation == "expired":
        session.clock = lambda: (
            datetime.fromisoformat(saved["manifest"]["deadline"]) + timedelta(seconds=1)
        )
    with session.lock, session.ledger.lock:
        kwargs = {
            "manifest": saved["manifest"],
            "manifest_sha256": saved["manifest_sha256"],
            "result": saved["result"],
            "source_fingerprint": lambda: {"fixture": "implementation-v1"},
            "input_fingerprint": lambda: {
                "fixture": "changed" if mutation == "input" else "input-v1"
            },
        }
        assert directories._digest(saved["manifest"]) == saved["manifest_sha256"]
        with pytest.raises(ValueError, match="changed|appeared|expired|identity"):
            with dynamic.recheck_observed_manifest(session, **kwargs):
                pass


def test_worker_locks_block_parent_and_interruption_releases_them(session):
    process = subprocess.Popen(
        [sys.executable, str(WORKER), str(session.root), "--hold"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout is not None
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            assert selector.select(timeout=15), "worker did not establish held snapshot"
            saved = json.loads(process.stdout.readline())
        assert saved["result"]["value"] == {"value": 1}
        with pytest.raises(Timeout):
            with session.lock:
                pass
        with closing(sqlite3.connect(session.root / "pair.sqlite3", timeout=0)) as db:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                db.execute("UPDATE evidence SET value='conflict'")
    finally:
        process.terminate()
        process.communicate(timeout=10)
    with session.lock, session.ledger.lock:
        with _recheck(session, saved) as (proof, _):
            assert proof["status"] == "observed_paths_unchanged"
    with closing(sqlite3.connect(session.root / "pair.sqlite3", timeout=0)) as db:
        db.execute("UPDATE evidence SET value='after'")
        db.commit()


def test_import_does_not_install_process_audit_hook():
    """只有工作进程显式初始化时才注册一次不可移除的 hook。"""
    script = """
import sys
calls = []
sys.addaudithook = calls.append
from fund_research import qualification_dynamic_evidence as dynamic
assert dynamic._audit not in calls
before = len(calls)
dynamic.initialize_worker_observer()
dynamic.initialize_worker_observer()
assert len(calls) == before + 1
assert calls[-1] is dynamic._audit
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=15
    )
    assert result.returncode == 0, result.stderr
