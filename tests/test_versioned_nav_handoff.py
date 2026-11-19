"""验证逐基金交接的时点、范围和失败隔离。"""

from datetime import datetime, timedelta, timezone
from hashlib import sha256

import pandas as pd

from fund_research.ledger import Ledger
from fund_research.versioned_nav_handoff import handoff_snapshots


def test_per_fund_partial_failure_and_idempotency(tmp_path):
    clock = [datetime(2026, 1, 2, 12, tzinfo=timezone.utc)]
    ledger = Ledger(tmp_path / "ledger", clock=lambda: clock[0])

    def item(fund, observed, name):
        path = tmp_path / name
        pd.DataFrame(
            [
                dict(
                    fund_code=fund,
                    nav_date="2026-01-01",
                    unit_nav=1,
                    observed_at=observed.isoformat(),
                    source="fixture",
                )
            ]
        ).to_csv(path, index=False)
        return dict(
            fund_code=fund,
            path=str(path),
            sha256=sha256(path.read_bytes()).hexdigest(),
            observed_at=observed.isoformat(),
            source="fixture",
        )

    first = item("000001", clock[0] - timedelta(minutes=2), "one.csv")
    second = item("000002", clock[0] - timedelta(minutes=1), "two.csv")
    bad = dict(second, sha256="0" * 64)
    cutoff = clock[0] + timedelta(minutes=1)
    result = handoff_snapshots(
        ledger, [first, bad], allowed_funds=["000001", "000002", "000003"], cutoff=cutoff
    )
    a, b, c = result["results"]
    assert a["status"] == "recorded" and a["cutoff_status"] == "on_time"
    assert a["observation_time_authentication"] == "caller_declared"
    assert b["status"] == "unknown" and "sha256 mismatch" in b["reason"]
    assert c["reason"] == "source_missing" and a["raw_http"] == "unknown"
    retry = handoff_snapshots(
        ledger, [first, second], allowed_funds=["000001", "000002"], cutoff=cutoff
    )
    assert retry["results"][0]["created"] is False and retry["results"][1]["created"] is True
    assert retry["results"][0]["observed_at"] != retry["results"][1]["observed_at"]
    clock[0] += timedelta(minutes=2)
    late = item("000003", clock[0], "three.csv")
    result = handoff_snapshots(ledger, [late], allowed_funds=["000003"], cutoff=cutoff)
    assert (
        result["results"][0]["status"] == "unknown"
        and result["results"][0]["cutoff_status"] == "late"
    )


def test_missing_receipt_stays_unknown(tmp_path, monkeypatch):
    now = datetime(2026, 1, 2, 12, tzinfo=timezone.utc)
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
    item = dict(
        fund_code="000001",
        path=str(path),
        sha256=sha256(path.read_bytes()).hexdigest(),
        observed_at=now.isoformat(),
        source="fixture",
    )
    original = ledger._append

    def fail(name, value):
        if name == "versioned_nav_receipts":
            raise OSError("receipt interrupted")
        return original(name, value)

    monkeypatch.setattr(ledger, "_append", fail)
    first = handoff_snapshots(ledger, [item], allowed_funds=["000001"], cutoff=now)
    assert first["results"][0]["status"] == "unknown"
    monkeypatch.setattr(ledger, "_append", original)
    retry = handoff_snapshots(ledger, [item], allowed_funds=["000001"], cutoff=now)
    assert retry["results"][0]["status"] == "unknown"
    assert "incomplete" in retry["results"][0]["reason"]
    assert retry["results"][0]["reason_code"] == "blocked_by_incomplete_or_invalid_chain"


def test_failed_source_preserves_details_and_other_source_continues(tmp_path):
    now = datetime(2026, 1, 2, 12, tzinfo=timezone.utc)
    ledger = Ledger(tmp_path / "ledger", clock=lambda: now)
    path = tmp_path / "nav.csv"
    pd.DataFrame(
        [
            dict(
                fund_code="000002",
                nav_date="2026-01-01",
                unit_nav=1,
                observed_at=now.isoformat(),
                source="fixture",
            )
        ]
    ).to_csv(path, index=False)
    failure = dict(
        stage="fetch",
        reason="timeout",
        started_at=(now - timedelta(seconds=5)).isoformat(),
        completed_at=now.isoformat(),
        source="provider",
        parameters={"fund": "000001"},
    )
    success = dict(
        fund_code="000002",
        path=str(path),
        sha256=sha256(path.read_bytes()).hexdigest(),
        observed_at=now.isoformat(),
        source="fixture",
    )
    result = handoff_snapshots(
        ledger,
        [dict(fund_code="000001", failure=failure), success],
        allowed_funds=["000001", "000002"],
        cutoff=now,
    )
    failed, recorded = result["results"]
    assert failed["status"] == "failed" and failed["failure"] == failure
    assert failed["failure_time_authentication"] == "caller_declared"
    assert failed["cutoff_status"] == "not_applicable" and not failed["completed_after_cutoff"]
    assert recorded["status"] == "recorded"
    assert len(ledger._read("versioned_nav_observations")) == 1
    failure["parameters"]["fund"] = "changed"
    assert failed["failure"]["parameters"]["fund"] == "000001"


def test_interrupted_receipt_blocks_subsequent_source(tmp_path, monkeypatch):
    now = datetime(2026, 1, 2, 12, tzinfo=timezone.utc)
    ledger = Ledger(tmp_path / "ledger", clock=lambda: now)
    sources = []
    for fund in ("000001", "000002"):
        path = tmp_path / f"{fund}.csv"
        pd.DataFrame(
            [
                dict(
                    fund_code=fund,
                    nav_date="2026-01-01",
                    unit_nav=1,
                    observed_at=now.isoformat(),
                    source="fixture",
                )
            ]
        ).to_csv(path, index=False)
        sources.append(
            dict(
                fund_code=fund,
                path=str(path),
                sha256=sha256(path.read_bytes()).hexdigest(),
                observed_at=now.isoformat(),
                source="fixture",
            )
        )
    append = ledger._append

    def fail_receipt(name, item):
        if name == "versioned_nav_receipts":
            raise OSError("interrupted")
        return append(name, item)

    monkeypatch.setattr(ledger, "_append", fail_receipt)
    result = handoff_snapshots(ledger, sources, allowed_funds=["000001", "000002"], cutoff=now)
    first, second = result["results"]
    assert first["status"] == "unknown" and "interrupted" in first["reason"]
    assert second["status"] == "unknown"
    assert second["reason_code"] == "blocked_by_incomplete_or_invalid_chain"
    assert len(ledger._read("versioned_nav_observations")) == 1
    assert ledger._read("versioned_nav_receipts") == []


def test_idempotent_retry_rejects_clock_rollback(tmp_path):
    now = datetime(2026, 1, 2, 12, tzinfo=timezone.utc)
    clock = [now]
    ledger = Ledger(tmp_path / "ledger", clock=lambda: clock[0])
    path = tmp_path / "nav.csv"
    observed = now - timedelta(hours=2)
    pd.DataFrame(
        [
            dict(
                fund_code="000001",
                nav_date="2026-01-01",
                unit_nav=1,
                observed_at=observed.isoformat(),
                source="fixture",
            )
        ]
    ).to_csv(path, index=False)
    item = dict(
        fund_code="000001",
        path=str(path),
        sha256=sha256(path.read_bytes()).hexdigest(),
        observed_at=observed.isoformat(),
        source="fixture",
    )
    assert (
        handoff_snapshots(ledger, [item], allowed_funds=["000001"], cutoff=now)["results"][0][
            "status"
        ]
        == "recorded"
    )
    clock[0] -= timedelta(hours=1)
    result = handoff_snapshots(ledger, [item], allowed_funds=["000001"], cutoff=now)
    assert result["results"][0]["status"] == "unknown"
    assert "clock moved backwards" in result["results"][0]["reason"]


def test_event_completed_after_cutoff_is_not_backdated(tmp_path, monkeypatch):
    now = datetime(2026, 1, 2, 12, tzinfo=timezone.utc)
    clock = [now]
    ledger = Ledger(tmp_path / "ledger", clock=lambda: clock[0])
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
    item = dict(
        fund_code="000001",
        path=str(path),
        sha256=sha256(path.read_bytes()).hexdigest(),
        observed_at=now.isoformat(),
        source="fixture",
    )
    append = ledger._append

    def cross_deadline(name, value):
        result = append(name, value)
        if name == "versioned_nav_observations":
            clock[0] = now + timedelta(seconds=1)
        return result

    monkeypatch.setattr(ledger, "_append", cross_deadline)
    result = handoff_snapshots(ledger, [item], allowed_funds=["000001"], cutoff=now)
    assert result["results"][0]["status"] == "unknown"
    assert result["results"][0]["cutoff_status"] == "late"
    assert ledger._read("versioned_nav_receipts") == []
    assert len(ledger._read("versioned_nav_observations")) == 1
