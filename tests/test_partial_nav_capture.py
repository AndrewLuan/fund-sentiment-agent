# 功能概述：验证逐基金净值采集封装的隔离、时间与持久化边界。
# 主要职责：用合成 fetcher 和可控时钟检查部分失败、来源异常、版本交接与快照写入错误。
# 代码库关系：复用真实 Ledger、版本净值交接和临时目录；不访问网络或正式前向账户。
# 输入输出与副作用：所有文件写入 pytest 临时目录；验证每基金只请求一次且 latest 不变。

import json
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest

from fund_research import partial_nav_capture
from fund_research.ledger import Ledger
from fund_research.market import NAV_COLUMNS


@pytest.fixture
def rig(tmp_path):
    now = [datetime(2026, 1, 2, 12, tzinfo=timezone.utc)]

    def clock():
        now[0] += timedelta(microseconds=100)
        return now[0]

    root = tmp_path / "captures"
    root.mkdir()
    ledger = Ledger(tmp_path / "ledger", clock=clock)
    return root, ledger, clock


def nav(code, observed, *, source="synthetic"):
    return pd.DataFrame(
        [
            dict(
                fund_code=code,
                nav_date="2026-01-01",
                unit_nav=1.234,
                observed_at=observed.isoformat(),
                source=source,
            )
        ]
    )


def test_partial_failure_persists_attempts_and_successful_version(rig, tmp_path):
    root, ledger, clock = rig
    latest = tmp_path / "market-latest.json"
    latest.write_text('{"sha256":"old"}')
    calls = []

    def fetch(code):
        calls.append(code)
        if code == "000002":
            raise TimeoutError("synthetic timeout")
        return nav(code, clock())

    output = partial_nav_capture.capture_partial_nav(
        ledger, root, ["000001", "000002"], fetch, source="fixture fetcher", parameters={"x": 1}
    )
    a, b = output["results"]
    assert calls == ["000001", "000002"]
    assert list(output["history"].fund_code) == ["000001"]
    assert a["usable_for_settlement"] and a["handoff"]["cutoff_status"] == "not_applicable"
    assert b["status"] == "failed" and b["failure"]["stage"] == "fetch"
    assert b["handoff"]["status"] == "failed" and not b["usable_for_settlement"]
    assert latest.read_text() == '{"sha256":"old"}'
    assert len(ledger._read("versioned_nav_observations")) == 1
    snapshot = a["snapshot"]
    assert sha256(Path(snapshot["path"]).read_bytes()).hexdigest() == snapshot["sha256"]
    manifest = Path(output["manifest"]["path"])
    assert sha256(manifest.read_bytes()).hexdigest() == output["manifest"]["sha256"]
    saved = json.loads(manifest.read_bytes())
    assert saved["results"] == output["results"] and saved["handoff"]["cutoff"] is None
    assert all(Path(row["checkpoint"]["path"]).exists() for row in output["results"])
    assert a["started_at"] <= snapshot["observed_at"] <= a["completed_at"]


@pytest.mark.parametrize("case", ["wrong_fund", "empty", "source", "old_time", "future"])
def test_invalid_data_is_explicit_failure(rig, case):
    root, ledger, clock = rig

    def fetch(code):
        stamp = clock()
        if case == "old_time":
            stamp -= timedelta(days=1)
        if case == "future":
            stamp += timedelta(days=1)
        frame = nav("000002" if case == "wrong_fund" else code, stamp)
        if case == "empty":
            return frame.iloc[:0]
        if case == "source":
            frame.loc[0, "source"] = ""
        return frame

    out = partial_nav_capture.capture_partial_nav(ledger, root, ["000001"], fetch, source="fixture")
    row = out["results"][0]
    assert row["status"] == "failed" and row["failure"]["stage"] == "validate"
    assert row["handoff"]["status"] == "failed" and out["history"].empty
    assert ledger._read("versioned_nav_observations") == []


def test_snapshot_write_failure_is_not_success(rig, monkeypatch):
    root, ledger, clock = rig
    original = partial_nav_capture.trusted_model_bytes.put_bytes

    def fail_csv(directory, payload):
        if payload.startswith(b"fund_code,"):
            raise OSError("synthetic filesystem failure")
        return original(directory, payload)

    monkeypatch.setattr(partial_nav_capture.trusted_model_bytes, "put_bytes", fail_csv)
    out = partial_nav_capture.capture_partial_nav(
        ledger, root, ["000001"], lambda code: nav(code, clock()), source="fixture"
    )
    assert out["results"][0]["failure"]["stage"] == "snapshot"
    assert out["results"][0]["handoff"]["status"] == "failed"
    assert out["history"].empty


def test_handoff_failure_excludes_rows_but_preserves_snapshot(rig, monkeypatch):
    root, ledger, clock = rig

    def fail(ledger, declarations, *, allowed_funds, cutoff):
        assert cutoff is None
        return {
            "cutoff": None,
            "results": [
                {"fund_code": "000001", "status": "unknown", "reason": "synthetic ledger failure"}
            ],
        }

    monkeypatch.setattr(partial_nav_capture, "handoff_snapshots", fail)
    out = partial_nav_capture.capture_partial_nav(
        ledger, root, ["000001"], lambda code: nav(code, clock()), source="fixture"
    )
    assert out["history"].empty and out["results"][0]["status"] == "captured"
    assert not out["results"][0]["usable_for_settlement"]
    assert Path(out["results"][0]["snapshot"]["path"]).exists()


def test_independent_batches_keep_distinct_observations(rig):
    root, ledger, clock = rig

    def fetch(code):
        return nav(code, clock())

    first = partial_nav_capture.capture_partial_nav(
        ledger, root, ["000001"], fetch, source="fixture"
    )
    second = partial_nav_capture.capture_partial_nav(
        ledger, root, ["000001"], fetch, source="fixture"
    )
    assert first["batch_directory"] != second["batch_directory"]
    assert (
        first["results"][0]["snapshot"]["observed_at"]
        != second["results"][0]["snapshot"]["observed_at"]
    )
    assert len(ledger._read("versioned_nav_observations")) == 2
    assert list(first["history"].columns) == NAV_COLUMNS


def test_failed_checkpoint_stops_before_handoff_and_keeps_existing_evidence(rig, monkeypatch):
    root, ledger, clock = rig
    original = partial_nav_capture.trusted_model_bytes.put_bytes
    called = []

    def fail_checkpoint(directory, payload):
        if b'"kind":"fund_attempt"' in payload:
            raise OSError("checkpoint failure")
        return original(directory, payload)

    def observe_handoff(*args, **kwargs):
        called.append(True)
        raise AssertionError("handoff must not run")

    monkeypatch.setattr(partial_nav_capture.trusted_model_bytes, "put_bytes", fail_checkpoint)
    monkeypatch.setattr(partial_nav_capture, "handoff_snapshots", observe_handoff)
    with pytest.raises(OSError, match="checkpoint failure"):
        partial_nav_capture.capture_partial_nav(
            ledger, root, ["000001"], lambda code: nav(code, clock()), source="fixture"
        )
    assert not called
    batch = next(path for path in root.iterdir() if path.name != "snapshots")
    saved = list(batch.glob("*.bin"))
    assert len(saved) == 1
    assert any(
        path.read_bytes().startswith(b"fund_code,") for path in (root / "snapshots").glob("*.bin")
    )
    assert any(b'"kind":"batch_started"' in path.read_bytes() for path in saved)


def test_clock_rollback_during_fetch_stops_entire_batch(rig):
    root, ledger, _ = rig
    base = datetime(2026, 1, 2, 12, tzinfo=timezone.utc)
    moments = iter([base, base + timedelta(seconds=1), base + timedelta(milliseconds=500)])
    ledger.clock = lambda: next(moments)
    calls = []

    def fetch(code):
        calls.append(code)
        return nav(code, base + timedelta(seconds=1))

    with pytest.raises(ValueError, match="clock moved backwards"):
        partial_nav_capture.capture_partial_nav(
            ledger, root, ["000001", "000002"], fetch, source="fixture"
        )
    assert calls == ["000001"]
    assert ledger._read("versioned_nav_observations") == []


def test_same_observation_reuses_stable_path_and_original_receipt(rig):
    root, ledger, _ = rig
    now = datetime(2026, 1, 2, 12, tzinfo=timezone.utc)
    ledger.clock = lambda: now

    def fetch(code):
        return nav(code, now)

    first = partial_nav_capture.capture_partial_nav(
        ledger, root, ["000001"], fetch, source="fixture"
    )
    second = partial_nav_capture.capture_partial_nav(
        ledger, root, ["000001"], fetch, source="fixture"
    )
    left, right = first["results"][0], second["results"][0]
    assert first["batch_directory"] != second["batch_directory"]
    assert left["snapshot"]["path"] == right["snapshot"]["path"]
    assert left["handoff"]["created"] is True and right["handoff"]["created"] is False
    assert left["handoff"]["receipt_id"] == right["handoff"]["receipt_id"]
    assert left["handoff"]["event_completed_at"] == right["handoff"]["event_completed_at"]
    assert len(ledger._read("versioned_nav_observations")) == 1
    assert len(second["history"]) == 1


@pytest.mark.parametrize("kind", ["receipt", "recovery"])
def test_batch_assembly_rejects_time_before_handoff(rig, monkeypatch, kind):
    root, ledger, clock = rig
    seen = []

    def handoff(ledger, declarations, *, allowed_funds, cutoff):
        future = (clock() + timedelta(hours=1)).isoformat()
        seen.append(future)
        row = {"fund_code": "000001", "status": "unknown"}
        if kind == "receipt":
            row.update(status="recorded", event_completed_at=future)
        else:
            row["recovery"] = {"status": "tail_aborted", "abort": {"recovery_observed_at": future}}
        return {"cutoff": None, "results": [row]}

    monkeypatch.setattr(partial_nav_capture, "handoff_snapshots", handoff)
    with pytest.raises(ValueError, match="clock moved backwards during batch"):
        partial_nav_capture.capture_partial_nav(
            ledger, root, ["000001"], lambda code: nav(code, clock()), source="fixture"
        )
    assert seen and list((root / "snapshots").glob("*.bin"))


def test_caught_clock_rollback_inside_handoff_still_aborts_batch(rig, monkeypatch):
    root, ledger, _ = rig
    now = [datetime(2026, 1, 2, 12, tzinfo=timezone.utc)]
    ledger.clock = lambda: now[0]

    def handoff(guarded, declarations, *, allowed_funds, cutoff):
        now[0] += timedelta(seconds=2)
        guarded.clock()
        now[0] -= timedelta(seconds=1)
        with pytest.raises(ValueError, match="clock moved backwards"):
            guarded.clock()
        return {"cutoff": None, "results": [{"fund_code": "000001", "status": "unknown"}]}

    monkeypatch.setattr(partial_nav_capture, "handoff_snapshots", handoff)
    with pytest.raises(ValueError, match="clock moved backwards"):
        partial_nav_capture.capture_partial_nav(
            ledger, root, ["000001"], lambda code: nav(code, now[0]), source="fixture"
        )
    assert list((root / "snapshots").glob("*.bin"))
