"""临时文件验证净值版本、回执、弃用恢复及锁和持久化边界。"""

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from fund_research.ledger import Ledger
from fund_research.versioned_nav_store import record_snapshot, recover_incomplete_snapshot


def test_versions_observations_and_tamper(tmp_path):
    clock = [datetime(2026, 1, 2, tzinfo=timezone.utc)]
    ledger = Ledger(tmp_path / "ledger", clock=lambda: clock[0])

    def snapshot(name, value):
        path = tmp_path / name
        pd.DataFrame(
            [
                dict(
                    fund_code="000001",
                    nav_date="2026-01-01",
                    unit_nav=value,
                    observed_at=clock[0].isoformat(),
                    source="fixture",
                )
            ]
        ).to_csv(path, index=False)
        return path

    first_path = snapshot("one.csv", 1.0)
    first = record_snapshot(ledger, first_path, observed_at=clock[0], source="fixture")
    assert (
        record_snapshot(ledger, first_path, observed_at=clock[0], source="fixture")["created"]
        is False
    )
    clock[0] += timedelta(seconds=1)
    same = record_snapshot(ledger, snapshot("two.csv", 1.0), observed_at=clock[0], source="fixture")
    clock[0] += timedelta(seconds=1)
    changed = record_snapshot(
        ledger, snapshot("three.csv", 1.1), observed_at=clock[0], source="fixture"
    )
    assert same["event"]["rows"][0]["kind"] == "same_value"
    assert same["event"]["rows"][0]["version_id"] == first["event"]["rows"][0]["version_id"]
    assert (
        changed["event"]["rows"][0]["previous_version_id"]
        == first["event"]["rows"][0]["version_id"]
    )
    first_path.write_text("tampered")
    clock[0] += timedelta(seconds=1)
    with pytest.raises(ValueError, match="snapshot content changed"):
        record_snapshot(ledger, snapshot("four.csv", 1.2), observed_at=clock[0], source="fixture")


def test_incomplete_receipt_and_late_refused(tmp_path, monkeypatch):
    now = datetime(2026, 1, 2, tzinfo=timezone.utc)
    ledger = Ledger(tmp_path / "ledger", clock=lambda: now)
    path = tmp_path / "nav.csv"
    pd.DataFrame(
        [
            dict(
                fund_code="000001",
                nav_date="2026-01-01",
                unit_nav=1,
                observed_at=now.isoformat(),
                source="fixture",
            )
        ]
    ).to_csv(path, index=False)
    with pytest.raises(ValueError, match="late"):
        record_snapshot(
            ledger, path, observed_at=now, source="fixture", deadline=now - timedelta(seconds=1)
        )
    original = ledger._append

    def fail(name, item):
        if name == "versioned_nav_receipts":
            raise OSError("interrupted")
        return original(name, item)

    monkeypatch.setattr(ledger, "_append", fail)
    with pytest.raises(OSError, match="interrupted"):
        record_snapshot(ledger, path, observed_at=now, source="fixture")
    monkeypatch.setattr(ledger, "_append", original)
    with pytest.raises(ValueError, match="incomplete"):
        record_snapshot(ledger, path, observed_at=now, source="fixture")


def test_directory_replacement_after_snapshot_sync_rejected(tmp_path, monkeypatch):
    from fund_research import versioned_nav_store as module

    now = datetime(2026, 1, 2, tzinfo=timezone.utc)
    ledger = Ledger(tmp_path / "ledger", clock=lambda: now)
    directory = tmp_path / "source"
    directory.mkdir()
    path = directory / "nav.csv"
    pd.DataFrame(
        [
            dict(
                fund_code="000001",
                nav_date="2026-01-01",
                unit_nav=1,
                observed_at=now.isoformat(),
                source="fixture",
            )
        ]
    ).to_csv(path, index=False)
    original = module.directories._sync_ledger_directory

    def swap(target):
        result = original(target)
        if target.root == directory:
            directory.rename(tmp_path / "moved")
            directory.mkdir()
        return result

    monkeypatch.setattr(module.directories, "_sync_ledger_directory", swap)
    with pytest.raises((ValueError, OSError)):
        record_snapshot(ledger, path, observed_at=now, source="fixture")
    assert not ledger._read(module._EVENTS)


def test_receipt_fsync_failure_requires_recovery_sync(tmp_path, monkeypatch):
    import os

    from fund_research import versioned_nav_store as module

    now = datetime(2026, 1, 2, tzinfo=timezone.utc)
    ledger = Ledger(tmp_path / "ledger", clock=lambda: now)
    path = tmp_path / "nav.csv"
    pd.DataFrame(
        [
            dict(
                fund_code="000001",
                nav_date="2026-01-01",
                unit_nav=1,
                observed_at=now.isoformat(),
                source="fixture",
            )
        ]
    ).to_csv(path, index=False)
    receipt_path = ledger.root / f"{module._RECEIPTS}.jsonl"
    original = os.fsync
    failures = []

    def fail(fd):
        if receipt_path.exists():
            a, b = os.fstat(fd), receipt_path.stat()
            if (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino):
                failures.append(True)
                raise OSError("receipt fsync failed")
        return original(fd)

    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(OSError, match="receipt fsync failed"):
        record_snapshot(ledger, path, observed_at=now, source="fixture")
    with pytest.raises(OSError, match="receipt fsync failed"):
        record_snapshot(ledger, path, observed_at=now, source="fixture")
    assert len(failures) == 2
    monkeypatch.setattr(os, "fsync", original)
    assert record_snapshot(ledger, path, observed_at=now, source="fixture")["created"] is False


def test_snapshot_modified_during_event_append_rejected(tmp_path, monkeypatch):
    now = datetime(2026, 1, 2, tzinfo=timezone.utc)
    ledger = Ledger(tmp_path / "ledger", clock=lambda: now)
    path = tmp_path / "nav.csv"
    pd.DataFrame(
        [
            dict(
                fund_code="000001",
                nav_date="2026-01-01",
                unit_nav=1,
                observed_at=now.isoformat(),
                source="fixture",
            )
        ]
    ).to_csv(path, index=False)
    original = ledger._append

    def mutate(name, item):
        result = original(name, item)
        if name == "versioned_nav_observations":
            path.write_text("changed")
        return result

    monkeypatch.setattr(ledger, "_append", mutate)
    with pytest.raises(ValueError, match="snapshot changed"):
        record_snapshot(ledger, path, observed_at=now, source="fixture")


def test_decimal_precision_and_source_mismatch(tmp_path):
    clock = [datetime(2026, 1, 2, tzinfo=timezone.utc)]
    ledger = Ledger(tmp_path / "ledger", clock=lambda: clock[0])

    def write(name, value, source):
        path = tmp_path / name
        path.write_text(
            "fund_code,nav_date,unit_nav,observed_at,source\n"
            f"000001,2026-01-01,{value},{clock[0].isoformat()},{source}\n"
        )
        return path

    first = record_snapshot(
        ledger, write("one.csv", "1.0", "fixture"), observed_at=clock[0], source="fixture"
    )
    clock[0] += timedelta(seconds=1)
    second = record_snapshot(
        ledger,
        write("two.csv", "1.0000000000000001", "fixture"),
        observed_at=clock[0],
        source="fixture",
    )
    assert second["event"]["rows"][0]["kind"] == "new_version"
    assert second["event"]["rows"][0]["unit_nav"] == "1.0000000000000001"
    assert (
        second["event"]["rows"][0]["previous_version_id"] == first["event"]["rows"][0]["version_id"]
    )
    with pytest.raises(ValueError, match="source mismatch"):
        record_snapshot(
            ledger, write("three.csv", "1", "other"), observed_at=clock[0], source="fixture"
        )


def test_late_retry_and_clock_regression(tmp_path):
    clock = [datetime(2026, 1, 2, tzinfo=timezone.utc)]
    ledger = Ledger(tmp_path / "ledger", clock=lambda: clock[0])
    path = tmp_path / "nav.csv"
    pd.DataFrame(
        [
            dict(
                fund_code="000001",
                nav_date="2026-01-01",
                unit_nav=1,
                observed_at=clock[0].isoformat(),
                source="fixture",
            )
        ]
    ).to_csv(path, index=False)
    cutoff = clock[0] + timedelta(seconds=1)
    first = record_snapshot(ledger, path, observed_at=clock[0], source="fixture", deadline=cutoff)
    clock[0] += timedelta(seconds=2)
    replay = record_snapshot(
        ledger, path, observed_at=first["event"]["observed_at"], source="fixture", deadline=cutoff
    )
    assert replay["created"] is False and replay["receipt"] == first["receipt"]
    clock[0] -= timedelta(seconds=3)
    older = tmp_path / "older.csv"
    pd.DataFrame(
        [
            dict(
                fund_code="000001",
                nav_date="2026-01-01",
                unit_nav=2,
                observed_at=clock[0].isoformat(),
                source="fixture",
            )
        ]
    ).to_csv(older, index=False)
    with pytest.raises(ValueError, match="clock moved backwards across batches"):
        record_snapshot(ledger, older, observed_at=clock[0], source="fixture")


def _recovery_fixture(tmp_path, monkeypatch):
    from fund_research import versioned_nav_store as module

    clock = [datetime(2026, 1, 2, tzinfo=timezone.utc)]
    ledger = Ledger(tmp_path / "ledger", clock=lambda: clock[0])

    def snapshot(name, fund, amount):
        path = tmp_path / name
        path.write_text(
            "fund_code,nav_date,unit_nav,observed_at,source\n"
            f"{fund},2026-01-01,{amount},{clock[0].isoformat()},fixture\n"
        )
        return path

    original = ledger._append

    def interrupt():
        def fail(name, item):
            if name == module._RECEIPTS:
                raise OSError("interrupted")
            return original(name, item)

        monkeypatch.setattr(ledger, "_append", fail)

    def restore():
        monkeypatch.setattr(ledger, "_append", original)

    return ledger, clock, snapshot, interrupt, restore


def test_aborted_event_keeps_identity_and_committed_predecessor(tmp_path, monkeypatch):
    from fund_research import versioned_nav_store as module

    ledger, clock, snapshot, interrupt, restore = _recovery_fixture(tmp_path, monkeypatch)
    first = record_snapshot(
        ledger, snapshot("first.csv", "000001", "1"), observed_at=clock[0], source="fixture"
    )
    clock[0] += timedelta(seconds=1)
    path = snapshot("pending.csv", "000001", "1.1")
    interrupt()
    with pytest.raises(OSError, match="interrupted"):
        record_snapshot(ledger, path, observed_at=clock[0], source="fixture")
    restore()
    pending = ledger._read(module._EVENTS)[-1]
    clock[0] += timedelta(seconds=1)
    abort = recover_incomplete_snapshot(ledger)
    assert abort["event_id"] == pending["event_id"]
    assert abort["recovery_observed_at"] == clock[0].isoformat()
    assert recover_incomplete_snapshot(ledger) == abort
    details = recover_incomplete_snapshot(ledger, with_status=True)
    assert details == {
        "abort": abort,
        "created": False,
        "event_id": pending["event_id"],
        "event_fund_codes": ["000001"],
        "event_fund_codes_authentication": "unknown",
    }
    assert len(ledger._read(module._ABORTS)) == 1
    new = record_snapshot(ledger, path, observed_at=pending["observed_at"], source="fixture")
    assert new["event"]["event_id"] != pending["event_id"]
    assert new["event"]["rows"][0]["version_id"] != pending["rows"][0]["version_id"]
    assert new["event"]["rows"][0]["previous_version_id"] == first["event"]["rows"][0]["version_id"]
    assert new["receipt"]["observed_at"] == clock[0].isoformat()
    assert ledger._read(module._EVENTS)[1] == pending


def test_recovery_detects_existing_receipt_after_sync_failure(tmp_path, monkeypatch):
    from fund_research import versioned_nav_store as module

    ledger, clock, snapshot, _, _ = _recovery_fixture(tmp_path, monkeypatch)
    path = snapshot("pending.csv", "000001", "1")
    original = ledger._append

    def fail_after_write(name, item):
        original(name, item)
        if name == module._RECEIPTS:
            raise OSError("receipt sync uncertain")

    monkeypatch.setattr(ledger, "_append", fail_after_write)
    with pytest.raises(OSError, match="sync uncertain"):
        record_snapshot(ledger, path, observed_at=clock[0], source="fixture")
    monkeypatch.setattr(ledger, "_append", original)
    assert recover_incomplete_snapshot(ledger) is None
    assert ledger._read(module._ABORTS) == []
    assert record_snapshot(ledger, path, observed_at=clock[0], source="fixture")["created"] is False


def test_abort_write_uncertain_recovered_idempotently(tmp_path, monkeypatch):
    from fund_research import versioned_nav_store as module

    ledger, clock, snapshot, interrupt, restore = _recovery_fixture(tmp_path, monkeypatch)
    path = snapshot("pending.csv", "000001", "1")
    interrupt()
    with pytest.raises(OSError):
        record_snapshot(ledger, path, observed_at=clock[0], source="fixture")
    restore()
    original = ledger._append

    def fail_after_write(name, item):
        original(name, item)
        if name == module._ABORTS:
            raise OSError("abort sync uncertain")

    monkeypatch.setattr(ledger, "_append", fail_after_write)
    with pytest.raises(OSError, match="abort sync uncertain"):
        recover_incomplete_snapshot(ledger)
    monkeypatch.setattr(ledger, "_append", original)
    assert recover_incomplete_snapshot(ledger) == ledger._read(module._ABORTS)[0]
    assert len(ledger._read(module._ABORTS)) == 1


@pytest.mark.parametrize("payload", [b'{"receipt_id":', b'{"receipt_id":"complete"}'])
def test_recovery_rejects_partial_lines(tmp_path, monkeypatch, payload):
    from fund_research import versioned_nav_store as module

    ledger, clock, snapshot, interrupt, restore = _recovery_fixture(tmp_path, monkeypatch)
    path = snapshot("pending.csv", "000001", "1")
    interrupt()
    with pytest.raises(OSError):
        record_snapshot(ledger, path, observed_at=clock[0], source="fixture")
    restore()
    receipt_path = ledger.root / f"{module._RECEIPTS}.jsonl"
    receipt_path.write_bytes(payload)
    with pytest.raises(ValueError, match="incomplete ledger line"):
        recover_incomplete_snapshot(ledger)
    assert receipt_path.read_bytes() == payload
    assert ledger._read(module._ABORTS) == []


def test_conflicting_terminal_and_invalid_chain_rejected(tmp_path, monkeypatch):
    from fund_research import versioned_nav_store as module

    ledger, clock, snapshot, interrupt, restore = _recovery_fixture(tmp_path, monkeypatch)
    path = snapshot("pending.csv", "000001", "1")
    interrupt()
    with pytest.raises(OSError):
        record_snapshot(ledger, path, observed_at=clock[0], source="fixture")
    restore()
    event = ledger._read(module._EVENTS)[0]
    recover_incomplete_snapshot(ledger)
    receipt = dict(
        receipt_id="conflict",
        event_id=event["event_id"],
        event_sha256=event["event_sha256"],
        observed_at=clock[0].isoformat(),
    )
    receipt["receipt_sha256"] = module._hash(receipt)
    ledger._append(module._RECEIPTS, receipt)
    with pytest.raises(ValueError, match="incomplete or invalid"):
        recover_incomplete_snapshot(ledger)


def test_concurrent_recoveries_write_one_terminal(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from fund_research import versioned_nav_store as module

    ledger, clock, snapshot, interrupt, restore = _recovery_fixture(tmp_path, monkeypatch)
    path = snapshot("pending.csv", "000001", "1")
    interrupt()
    with pytest.raises(OSError):
        record_snapshot(ledger, path, observed_at=clock[0], source="fixture")
    restore()
    barrier = Barrier(2)

    def worker():
        independent = Ledger(ledger.root, clock=lambda: clock[0])
        barrier.wait(timeout=5)
        return recover_incomplete_snapshot(independent)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: worker(), range(2)))
    assert results[0] == results[1]
    assert len(ledger._read(module._ABORTS)) == 1


def _process_recovery(root, now, barrier, queue):
    try:
        ledger = Ledger(root, clock=lambda: now)
        barrier.wait(timeout=10)
        queue.put(("ok", recover_incomplete_snapshot(ledger)))
    except Exception as exc:
        queue.put(("error", repr(exc)))


def test_concurrent_processes_share_terminal(tmp_path, monkeypatch):
    import multiprocessing

    from fund_research import versioned_nav_store as module

    ledger, clock, snapshot, interrupt, restore = _recovery_fixture(tmp_path, monkeypatch)
    path = snapshot("pending.csv", "000001", "1")
    interrupt()
    with pytest.raises(OSError):
        record_snapshot(ledger, path, observed_at=clock[0], source="fixture")
    restore()
    context = multiprocessing.get_context("spawn")
    barrier, queue = context.Barrier(2), context.Queue()
    processes = [
        context.Process(target=_process_recovery, args=(ledger.root, clock[0], barrier, queue))
        for _ in range(2)
    ]
    try:
        for process in processes:
            process.start()
        results = [queue.get(timeout=20) for _ in processes]
        for process in processes:
            process.join(timeout=20)
            assert process.exitcode == 0
        assert results[0][0] == results[1][0] == "ok"
        assert results[0][1] == results[1][1]
        assert len(ledger._read(module._ABORTS)) == 1
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        queue.close()


@pytest.mark.parametrize("corruption", ["previous", "identity"])
def test_chain_cannot_reference_aborted_version(tmp_path, monkeypatch, corruption):
    import json

    from fund_research import versioned_nav_store as module

    ledger, clock, snapshot, interrupt, restore = _recovery_fixture(tmp_path, monkeypatch)
    path = snapshot("pending.csv", "000001", "1")
    interrupt()
    with pytest.raises(OSError):
        record_snapshot(ledger, path, observed_at=clock[0], source="fixture")
    restore()
    pending = ledger._read(module._EVENTS)[0]
    recover_incomplete_snapshot(ledger)
    clock[0] += timedelta(seconds=1)
    record_snapshot(
        ledger, snapshot("later.csv", "000001", "1.1"), observed_at=clock[0], source="fixture"
    )
    events = ledger._read(module._EVENTS)
    if corruption == "previous":
        events[-1]["rows"][0]["previous_version_id"] = pending["rows"][0]["version_id"]
    else:
        events[-1]["rows"][0]["version_id"] = pending["rows"][0]["version_id"]
    events[-1]["event_sha256"] = module._hash(
        {k: v for k, v in events[-1].items() if k != "event_sha256"}
    )
    receipts = ledger._read(module._RECEIPTS)
    receipts[-1]["event_sha256"] = events[-1]["event_sha256"]
    receipts[-1]["receipt_sha256"] = module._hash(
        {k: v for k, v in receipts[-1].items() if k != "receipt_sha256"}
    )
    for name, rows in ((module._EVENTS, events), (module._RECEIPTS, receipts)):
        (ledger.root / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="invalid (version chain|new version)"):
        recover_incomplete_snapshot(ledger)


def test_recovery_requires_tail_and_valid_event_hash(tmp_path, monkeypatch):
    from fund_research import versioned_nav_store as module

    ledger, clock, snapshot, interrupt, restore = _recovery_fixture(tmp_path, monkeypatch)
    path = snapshot("pending.csv", "000001", "1")
    interrupt()
    with pytest.raises(OSError):
        record_snapshot(ledger, path, observed_at=clock[0], source="fixture")
    restore()
    pending = ledger._read(module._EVENTS)[0]
    second = dict(pending, event_id="another", event_sha256="incorrect")
    ledger._append(module._EVENTS, second)
    with pytest.raises(ValueError, match="incomplete or invalid"):
        recover_incomplete_snapshot(ledger)
    assert ledger._read(module._ABORTS) == []


def test_recovered_event_cannot_be_backdated_before_cutoff(tmp_path, monkeypatch):
    from fund_research import versioned_nav_store as module

    ledger, clock, snapshot, interrupt, restore = _recovery_fixture(tmp_path, monkeypatch)
    original_time = clock[0]
    cutoff = original_time + timedelta(seconds=1)
    path = snapshot("pending.csv", "000001", "1")
    interrupt()
    with pytest.raises(OSError):
        record_snapshot(ledger, path, observed_at=original_time, source="fixture", deadline=cutoff)
    restore()
    clock[0] += timedelta(seconds=2)
    abort = recover_incomplete_snapshot(ledger)
    assert abort["recovery_observed_at"] == clock[0].isoformat()
    with pytest.raises(ValueError, match="late"):
        record_snapshot(ledger, path, observed_at=original_time, source="fixture", deadline=cutoff)
    assert len(ledger._read(module._EVENTS)) == 1
    new = record_snapshot(ledger, path, observed_at=original_time, source="fixture")
    assert new["receipt"]["observed_at"] == clock[0].isoformat()
