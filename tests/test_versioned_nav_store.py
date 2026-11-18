"""临时文件验证净值版本、回执与中断边界。"""

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from fund_research.ledger import Ledger
from fund_research.versioned_nav_store import record_snapshot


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
