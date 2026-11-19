"""验证逐基金交接的时点、范围和失败隔离。"""

from datetime import datetime, timedelta, timezone
from hashlib import sha256

import pandas as pd
import pytest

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
    assert first["results"][0]["recovery"]["status"] == "tail_aborted"
    monkeypatch.setattr(ledger, "_append", original)
    retry = handoff_snapshots(ledger, [item], allowed_funds=["000001"], cutoff=now)
    assert retry["results"][0]["status"] == "recorded"
    assert retry["results"][0]["created"] is True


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


def test_interrupted_receipt_is_aborted_and_subsequent_source_continues(tmp_path, monkeypatch):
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
    failed = []

    def fail_receipt(name, item):
        if name == "versioned_nav_receipts" and not failed:
            failed.append(True)
            raise OSError("interrupted")
        return append(name, item)

    monkeypatch.setattr(ledger, "_append", fail_receipt)
    result = handoff_snapshots(ledger, sources, allowed_funds=["000001", "000002"], cutoff=now)
    first, second = result["results"]
    assert first["status"] == "unknown" and "interrupted" in first["reason"]
    assert first["recovery"]["status"] == "tail_aborted"
    assert first["recovery"]["created"] is True
    assert first["recovery"]["event_fund_codes"] == ["000001"]
    assert second["status"] == "recorded" and second["cutoff_status"] == "on_time"
    events = ledger._read("versioned_nav_observations")
    assert len(events) == 2
    assert first["recovery"]["abort"]["event_id"] == events[0]["event_id"]
    assert [r["event_id"] for r in ledger._read("versioned_nav_receipts")] == [
        events[1]["event_id"]
    ]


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
    assert result["results"][0]["recovery"]["abort"]["recovery_observed_at"] == clock[0].isoformat()
    assert ledger._read("versioned_nav_receipts") == []
    assert len(ledger._read("versioned_nav_observations")) == 1


def _source_items(tmp_path, now):
    items = []
    for fund in ("000001", "000002"):
        path = tmp_path / f"{fund}.csv"
        path.write_text(
            "fund_code,nav_date,unit_nav,observed_at,source\n"
            f"{fund},2026-01-01,1,{now.isoformat()},fixture\n"
        )
        items.append(
            dict(
                fund_code=fund,
                path=str(path),
                sha256=sha256(path.read_bytes()).hexdigest(),
                observed_at=now.isoformat(),
                source="fixture",
            )
        )
    return items


@pytest.mark.parametrize("failure", ["partial_receipt", "abort_write"])
def test_unverifiable_recovery_blocks_remaining_funds(tmp_path, monkeypatch, failure):
    now = datetime(2026, 1, 2, 12, tzinfo=timezone.utc)
    ledger = Ledger(tmp_path / "ledger", clock=lambda: now)
    sources = _source_items(tmp_path, now)
    append = ledger._append

    def fail(name, item):
        if name == "versioned_nav_receipts":
            if failure == "partial_receipt":
                (ledger.root / f"{name}.jsonl").write_bytes(b'{"receipt_id":')
            raise OSError("receipt interrupted")
        if name == "versioned_nav_aborts" and failure == "abort_write":
            raise OSError("abort unavailable")
        return append(name, item)

    monkeypatch.setattr(ledger, "_append", fail)
    result = handoff_snapshots(ledger, sources, allowed_funds=["000001", "000002"], cutoff=now)
    first, second = result["results"]
    assert first["status"] == "unknown" and first["recovery"]["status"] == "blocked"
    assert second["status"] == "unknown"
    assert second["reason_code"] == "blocked_by_recovery_failure"
    assert len(ledger._read("versioned_nav_observations")) == 1
    assert ledger._read("versioned_nav_aborts") == []
    if failure == "partial_receipt":
        assert (ledger.root / "versioned_nav_receipts.jsonl").read_bytes() == b'{"receipt_id":'


def test_receipt_present_after_write_error_preserves_original_and_continues(tmp_path, monkeypatch):
    now = datetime(2026, 1, 2, 12, tzinfo=timezone.utc)
    ledger = Ledger(tmp_path / "ledger", clock=lambda: now)
    sources = _source_items(tmp_path, now)
    append = ledger._append
    raised = []

    def uncertain(name, item):
        result = append(name, item)
        if name == "versioned_nav_receipts" and not raised:
            raised.append(True)
            raise OSError("receipt result uncertain")
        return result

    monkeypatch.setattr(ledger, "_append", uncertain)
    result = handoff_snapshots(ledger, sources, allowed_funds=["000001", "000002"], cutoff=now)
    first, second = result["results"]
    assert first["status"] == "unknown" and first["recovery"]["status"] == "no_pending"
    assert second["status"] == "recorded"
    assert len(ledger._read("versioned_nav_receipts")) == 2
    assert ledger._read("versioned_nav_aborts") == []
    retry = handoff_snapshots(ledger, sources[:1], allowed_funds=["000001"], cutoff=now)
    assert retry["results"][0]["status"] == "recorded"
    assert retry["results"][0]["created"] is False


def test_recovery_never_backdates_later_fund(tmp_path, monkeypatch):
    now = datetime(2026, 1, 2, 12, tzinfo=timezone.utc)
    clock = [now]
    ledger = Ledger(tmp_path / "ledger", clock=lambda: clock[0])
    sources = _source_items(tmp_path, now)
    append = ledger._append

    def cross_deadline(name, item):
        result = append(name, item)
        if name == "versioned_nav_observations":
            clock[0] = now + timedelta(seconds=1)
        return result

    monkeypatch.setattr(ledger, "_append", cross_deadline)
    result = handoff_snapshots(ledger, sources, allowed_funds=["000001", "000002"], cutoff=now)
    first, second = result["results"]
    assert first["cutoff_status"] == "late"
    assert first["recovery"]["abort"]["recovery_observed_at"] == clock[0].isoformat()
    assert second["status"] == "unknown" and second["cutoff_status"] == "late"
    assert len(ledger._read("versioned_nav_observations")) == 1
    assert ledger._read("versioned_nav_receipts") == []


def test_existing_aborted_tail_reported_without_claiming_new_abort(tmp_path, monkeypatch):
    now = datetime(2026, 1, 2, 12, tzinfo=timezone.utc)
    ledger = Ledger(tmp_path / "ledger", clock=lambda: now)
    sources = _source_items(tmp_path, now)
    append = ledger._append

    def fail_receipt(name, item):
        if name == "versioned_nav_receipts":
            raise OSError("receipt interrupted")
        return append(name, item)

    monkeypatch.setattr(ledger, "_append", fail_receipt)
    first = handoff_snapshots(ledger, sources[:1], allowed_funds=["000001"], cutoff=now)
    original_abort = first["results"][0]["recovery"]["abort"]
    monkeypatch.setattr(ledger, "_append", append)
    bad = dict(sources[1], sha256="0" * 64)
    result = handoff_snapshots(ledger, [bad], allowed_funds=["000002"], cutoff=now)
    row = result["results"][0]
    assert "sha256 mismatch" in row["reason"]
    assert row["recovery"] == {
        "status": "tail_aborted",
        "abort": original_abort,
        "created": False,
        "event_id": original_abort["event_id"],
        "event_fund_codes": ["000001"],
        "event_fund_codes_authentication": "unknown",
    }
    assert len(ledger._read("versioned_nav_aborts")) == 1


def test_corrupt_existing_event_blocks_handoff(tmp_path):
    now = datetime(2026, 1, 2, 12, tzinfo=timezone.utc)
    ledger = Ledger(tmp_path / "ledger", clock=lambda: now)
    sources = _source_items(tmp_path, now)
    corrupt = {"event_id": "bad-event", "event_sha256": "incorrect"}
    ledger._append("versioned_nav_observations", corrupt)
    result = handoff_snapshots(ledger, sources, allowed_funds=["000001", "000002"], cutoff=now)
    first, second = result["results"]
    assert first["recovery"]["status"] == "blocked"
    assert second["reason_code"] == "blocked_by_recovery_failure"
    assert ledger._read("versioned_nav_observations") == [corrupt]
    assert ledger._read("versioned_nav_aborts") == []


@pytest.mark.parametrize("observed_at", [None, 123, [], {}])
def test_invalid_observation_timestamp_isolated_per_fund(tmp_path, observed_at):
    now = datetime(2026, 1, 2, 12, tzinfo=timezone.utc)
    ledger = Ledger(tmp_path / "ledger", clock=lambda: now)
    sources = _source_items(tmp_path, now)
    sources[0]["observed_at"] = observed_at
    result = handoff_snapshots(ledger, sources, allowed_funds=["000001", "000002"], cutoff=now)
    first, second = result["results"]
    assert first["status"] == "unknown" and "invalid observation timestamp" in first["reason"]
    assert second["status"] == "recorded"
    assert len(ledger._read("versioned_nav_observations")) == 1


@pytest.mark.parametrize(
    "name", ["versioned_nav_observations", "versioned_nav_receipts", "versioned_nav_aborts"]
)
@pytest.mark.parametrize("payload", [b"null\n", b"[]\n", b"0\n", b'"x"\n', b"true\n"])
def test_invalid_ledger_record_types_block_handoff(tmp_path, name, payload):
    now = datetime(2026, 1, 2, 12, tzinfo=timezone.utc)
    ledger = Ledger(tmp_path / "ledger", clock=lambda: now)
    sources = _source_items(tmp_path, now)
    ledger_file = ledger.root / f"{name}.jsonl"
    ledger_file.write_bytes(payload)
    result = handoff_snapshots(ledger, sources, allowed_funds=["000001", "000002"], cutoff=now)
    first, second = result["results"]
    assert first["status"] == "unknown" and first["recovery"]["status"] == "blocked"
    assert second["status"] == "unknown"
    assert second["reason_code"] == "blocked_by_recovery_failure"
    assert ledger_file.read_bytes() == payload
    if name != "versioned_nav_aborts":
        assert ledger._read("versioned_nav_aborts") == []


@pytest.mark.parametrize("bad_field", ["timestamp", "rows"])
def test_invalid_nested_event_data_blocks_recovery(tmp_path, bad_field):
    from fund_research import versioned_nav_store as module

    now = datetime(2026, 1, 2, 12, tzinfo=timezone.utc)
    ledger = Ledger(tmp_path / "ledger", clock=lambda: now)
    sources = _source_items(tmp_path, now)
    event = dict(
        event_id="bad-event",
        snapshot_completed_at=now.isoformat(),
        rows=[],
    )
    event["snapshot_completed_at" if bad_field == "timestamp" else "rows"] = None
    event["event_sha256"] = module._hash(event)
    ledger._append("versioned_nav_observations", event)
    result = handoff_snapshots(ledger, sources, allowed_funds=["000001", "000002"], cutoff=now)
    first, second = result["results"]
    assert first["recovery"]["status"] == "blocked"
    assert second["reason_code"] == "blocked_by_recovery_failure"
    assert ledger._read("versioned_nav_observations") == [event]
    assert ledger._read("versioned_nav_aborts") == []


@pytest.mark.parametrize("terminal", ["receipt", "abort"])
def test_invalid_terminal_timestamp_blocks_recovery(tmp_path, monkeypatch, terminal):
    import json

    from fund_research import versioned_nav_store as module

    now = datetime(2026, 1, 2, 12, tzinfo=timezone.utc)
    ledger = Ledger(tmp_path / "ledger", clock=lambda: now)
    sources = _source_items(tmp_path, now)
    append = ledger._append
    if terminal == "abort":

        def fail(name, item):
            if name == module._RECEIPTS:
                raise OSError("receipt interrupted")
            return append(name, item)

        monkeypatch.setattr(ledger, "_append", fail)
    handoff_snapshots(ledger, sources[:1], allowed_funds=["000001"], cutoff=now)
    monkeypatch.setattr(ledger, "_append", append)
    name = module._RECEIPTS if terminal == "receipt" else module._ABORTS
    timestamp_key = "observed_at" if terminal == "receipt" else "recovery_observed_at"
    hash_key = "receipt_sha256" if terminal == "receipt" else "abort_sha256"
    record = ledger._read(name)[0]
    record[timestamp_key] = None
    record[hash_key] = module._hash(
        {key: value for key, value in record.items() if key != hash_key}
    )
    (ledger.root / f"{name}.jsonl").write_text(json.dumps(record) + "\n")
    result = handoff_snapshots(ledger, sources[1:], allowed_funds=["000002"], cutoff=now)
    assert result["results"][0]["status"] == "unknown"
    assert result["results"][0]["recovery"]["status"] == "blocked"


def test_daily_observation_without_cutoff_preserves_real_times_and_retry(tmp_path):
    now = datetime(2026, 1, 2, 12, tzinfo=timezone.utc)
    clock = [now + timedelta(seconds=2)]
    ledger = Ledger(tmp_path / "ledger", clock=lambda: clock[0])
    sources = _source_items(tmp_path, now)
    first = handoff_snapshots(ledger, sources[:1], allowed_funds=["000001", "000002"], cutoff=None)
    assert first["cutoff"] is None
    recorded, missing = first["results"]
    assert recorded["status"] == "recorded" and recorded["cutoff_status"] == "not_applicable"
    assert recorded["observed_at"] == now.isoformat()
    assert recorded["snapshot_completed_at"] == clock[0].isoformat()
    assert recorded["event_completed_at"] == clock[0].isoformat()
    assert missing["reason"] == "source_missing" and missing["cutoff_status"] == "not_applicable"
    clock[0] += timedelta(seconds=3)
    retry = handoff_snapshots(ledger, sources[:1], allowed_funds=["000001"], cutoff=None)
    assert retry["results"][0]["created"] is False
    assert retry["results"][0]["event_completed_at"] == recorded["event_completed_at"]
    assert retry["results"][0]["cutoff_status"] == "not_applicable"
    strict = handoff_snapshots(ledger, sources[:1], allowed_funds=["000001"], cutoff=now)
    assert strict["results"][0]["status"] == "unknown"
    assert strict["results"][0]["cutoff_status"] == "late"


def test_daily_observation_recovers_interruption_without_cutoff(tmp_path, monkeypatch):
    now = datetime(2026, 1, 2, 12, tzinfo=timezone.utc)
    clock = [now]
    ledger = Ledger(tmp_path / "ledger", clock=lambda: clock[0])
    sources = _source_items(tmp_path, now)
    append = ledger._append
    failed = []

    def fail_once(name, item):
        if name == "versioned_nav_receipts" and not failed:
            failed.append(True)
            raise OSError("interrupted")
        return append(name, item)

    monkeypatch.setattr(ledger, "_append", fail_once)
    result = handoff_snapshots(ledger, sources, allowed_funds=["000001", "000002"], cutoff=None)
    first, second = result["results"]
    assert first["status"] == "unknown" and first["cutoff_status"] == "not_applicable"
    assert first["recovery"]["created"] is True
    assert second["status"] == "recorded" and second["cutoff_status"] == "not_applicable"
    clock[0] += timedelta(seconds=1)
    retry = handoff_snapshots(ledger, sources[:1], allowed_funds=["000001"], cutoff=None)
    assert retry["results"][0]["status"] == "recorded"
    assert retry["results"][0]["event_completed_at"] == clock[0].isoformat()


def test_daily_observation_failed_source_has_no_cutoff_comparison(tmp_path):
    now = datetime(2026, 1, 2, 12, tzinfo=timezone.utc)
    ledger = Ledger(tmp_path / "ledger", clock=lambda: now)
    sources = _source_items(tmp_path, now)
    failure = dict(
        stage="fetch",
        reason="timeout",
        started_at=(now - timedelta(seconds=2)).isoformat(),
        completed_at=now.isoformat(),
        source="provider",
        parameters={"fund": "000001"},
    )
    result = handoff_snapshots(
        ledger,
        [dict(fund_code="000001", failure=failure), sources[1]],
        allowed_funds=["000001", "000002"],
        cutoff=None,
    )
    failed, recorded = result["results"]
    assert failed["status"] == "failed" and failed["failure"] == failure
    assert failed["cutoff_status"] == "not_applicable"
    assert failed["completed_after_cutoff"] is None
    assert recorded["status"] == "recorded" and recorded["cutoff_status"] == "not_applicable"


@pytest.mark.parametrize("payload", [b"[]\n", b'{"partial":'])
def test_daily_observation_corrupt_ledger_blocks_remaining_funds(tmp_path, payload):
    now = datetime(2026, 1, 2, 12, tzinfo=timezone.utc)
    ledger = Ledger(tmp_path / "ledger", clock=lambda: now)
    sources = _source_items(tmp_path, now)
    ledger_file = ledger.root / "versioned_nav_observations.jsonl"
    ledger_file.write_bytes(payload)
    result = handoff_snapshots(ledger, sources, allowed_funds=["000001", "000002"], cutoff=None)
    first, second = result["results"]
    assert first["status"] == "unknown" and first["recovery"]["status"] == "blocked"
    assert second["status"] == "unknown" and second["reason_code"] == "blocked_by_recovery_failure"
    assert all(row["cutoff_status"] == "not_applicable" for row in result["results"])
    assert ledger_file.read_bytes() == payload
