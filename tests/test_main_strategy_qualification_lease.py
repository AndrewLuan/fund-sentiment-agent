"""临时账本和 SQLite 的同轮资格复用与失效检查。"""

import os
import sqlite3
from contextlib import closing
from time import perf_counter
from types import SimpleNamespace

import pytest
from filelock import FileLock

from fund_research import main_strategy_qualification_lease as leases
from fund_research.ledger import Ledger


def test_single_evaluation_reuse_and_dependency_invalidation(
    tmp_path, monkeypatch, record_property
):
    root = tmp_path / "forward"
    root.mkdir()
    ledger = Ledger(root / "ledger")
    paired = root / "paired.sqlite3"
    with closing(sqlite3.connect(paired)) as db:
        db.execute("CREATE TABLE accounts (id INTEGER)")
        db.commit()
    session = SimpleNamespace(root=root, lock=FileLock(str(root / "cycle.lock")), ledger=ledger)
    calls = []
    monkeypatch.setattr(leases.eligibility, "_sources", lambda: {"source": "fixture"})

    def qualify(*_args):
        calls.append("full")
        return {"status": "eligible", "event": {"identity": {"plan_id": "plan"}}}

    monkeypatch.setattr(leases.eligibility, "read_main_strategy_eligibility", qualify)
    started = perf_counter()
    with leases.reserve_qualification(
        session, plan_id="plan", eligibility_id="eligible", paired_path=paired
    ) as lease:
        start_verify = perf_counter()
        for _ in range(3):
            assert (
                lease.verify(
                    session, plan_id="plan", eligibility_id="eligible", paired_path=paired
                )["status"]
                == "eligible"
            )
        record_property("three_verify_seconds", perf_counter() - start_verify)
        with closing(sqlite3.connect(paired)) as db:
            db.execute("INSERT INTO accounts VALUES (1)")
            db.commit()
        with pytest.raises(ValueError, match="dependency changed"):
            lease.verify(session, plan_id="plan", eligibility_id="eligible", paired_path=paired)
    record_property("full_lease_seconds", perf_counter() - started)
    assert calls == ["full"]
    with session.lock, session.ledger.lock, pytest.raises(ValueError, match="dependency changed"):
        lease.verify(session, plan_id="plan", eligibility_id="eligible", paired_path=paired)


def test_unknown_ledger_append_invalidates_lease(tmp_path, monkeypatch):
    root = tmp_path / "forward"
    root.mkdir()
    ledger = Ledger(root / "ledger")
    paired = root / "paired.sqlite3"
    paired.write_bytes(b"synthetic")
    session = SimpleNamespace(root=root, lock=FileLock(str(root / "cycle.lock")), ledger=ledger)
    monkeypatch.setattr(leases.eligibility, "_sources", lambda: {"source": "fixture"})
    monkeypatch.setattr(
        leases.eligibility,
        "read_main_strategy_eligibility",
        lambda *_: {"status": "eligible", "event": {"identity": {"plan_id": "plan"}}},
    )
    with leases.reserve_qualification(
        session, plan_id="plan", eligibility_id="eligible", paired_path=paired
    ) as lease:
        ledger._append("unexpected_dependency", {"fixture": True})
        with pytest.raises(ValueError, match="ledger added"):
            lease.verify(session, plan_id="plan", eligibility_id="eligible", paired_path=paired)


@pytest.mark.parametrize("lock_kind", ["cycle", "ledger"])
def test_lock_hardlink_to_database_is_rejected_before_lock_open(tmp_path, monkeypatch, lock_kind):
    root = tmp_path / "forward"
    root.mkdir()
    ledger = Ledger(root / "ledger")
    paired = root / "paired.sqlite3"
    with closing(sqlite3.connect(paired)) as db:
        db.execute("CREATE TABLE items (id INTEGER)")
        db.commit()
    original = paired.read_bytes()
    lock_path = root / "cycle.lock" if lock_kind == "cycle" else ledger.root / ".ledger.lock"
    os.link(paired, lock_path)
    session = SimpleNamespace(root=root, lock=FileLock(str(root / "cycle.lock")), ledger=ledger)
    monkeypatch.setattr(
        leases.eligibility,
        "read_main_strategy_eligibility",
        lambda *_: pytest.fail("must reject before evaluation"),
    )
    with pytest.raises(ValueError, match="unaliased"):
        with leases.reserve_qualification(
            session, plan_id="plan", eligibility_id="eligible", paired_path=paired
        ):
            pytest.fail("must not acquire aliased lock")
    assert paired.read_bytes() == original


def test_synthetic_64_mib_archive_verification_cost(tmp_path, monkeypatch, record_property):
    root = tmp_path / "forward"
    root.mkdir()
    ledger = Ledger(root / "ledger")
    paired = root / "paired.sqlite3"
    with closing(sqlite3.connect(paired)) as db:
        db.execute("CREATE TABLE accounts (id INTEGER)")
        db.commit()
    archives = root / "archive"
    archives.mkdir()
    block = bytes(range(256)) * 8192
    for index in range(32):
        (archives / f"material-{index:02}.bin").write_bytes(block)
    session = SimpleNamespace(root=root, lock=FileLock(str(root / "cycle.lock")), ledger=ledger)
    monkeypatch.setattr(leases.eligibility, "_sources", lambda: {"source": "fixture"})
    monkeypatch.setattr(
        leases.eligibility,
        "read_main_strategy_eligibility",
        lambda *_: {"status": "eligible", "event": {"identity": {"plan_id": "plan"}}},
    )
    start = perf_counter()
    with leases.reserve_qualification(
        session, plan_id="plan", eligibility_id="eligible", paired_path=paired
    ) as lease:
        capture_seconds = perf_counter() - start
        start = perf_counter()
        for _ in range(3):
            lease.verify(session, plan_id="plan", eligibility_id="eligible", paired_path=paired)
        record_property("three_checks_64_mib_seconds", perf_counter() - start)
        record_property("capture_64_mib_seconds", capture_seconds)
