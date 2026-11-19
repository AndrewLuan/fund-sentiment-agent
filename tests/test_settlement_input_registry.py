"""使用临时 Ledger 和合成 CSV 验证结算输入登记、可追溯及中断边界。"""

import copy
import multiprocessing
from datetime import datetime, timedelta, timezone
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from fund_research.ledger import Ledger
from fund_research.settlement_input_registry import read_settlement_input, register_settlement_input

NOW = datetime(2026, 11, 19, 12, tzinfo=timezone.utc)
CSV = (
    b"fund_code,nav_date,unit_nav,observed_at,source\n"
    b"000001,2026-11-17,0.12345678901234560,2026-11-19T10:00:00+00:00,NA\n"
    b"000001,2026-11-18,0.12345678901234568,2026-11-19T10:00:00+00:00,123\n"
)


def test_register_and_read_same_bytes_sources_and_actual_time(tmp_path, monkeypatch):
    from fund_research import settlement_input_registry as module

    clock = [NOW]
    ledger = Ledger(tmp_path / "ledger", clock=lambda: clock[0])
    put = module.trusted_model_bytes.put_bytes

    def advancing(root, payload):
        result = put(root, payload)
        clock[0] = NOW + timedelta(seconds=1)
        return result

    monkeypatch.setattr(module.trusted_model_bytes, "put_bytes", advancing)
    result = register_settlement_input(ledger, CSV)
    registration = result["registration"]
    identity = registration["identity"]
    assert result["created"] is True
    assert registration["input_persisted_at"] == clock[0].isoformat()
    assert identity["snapshot_sha256"] == sha256(CSV).hexdigest()
    assert (
        identity["pandas_version"] == pd.__version__ and identity["numpy_version"] == np.__version__
    )
    assert identity["fund_codes"] == ["000001"]
    assert identity["source_authentication"] == "unknown"
    assert identity["runtime_source_equivalence"] == "unknown"
    assert identity["usage_status"] == "candidate_not_bound_to_outcome"
    read = read_settlement_input(ledger, registration["registration_id"])
    assert read["registration"] == registration and read["snapshot_bytes"] == CSV
    assert set(read["parser_source_bytes"]) == {"nav_snapshot_csv.py", "ledger.py", "experiment.py"}
    for name, source in read["parser_source_bytes"].items():
        assert sha256(source).hexdigest() == identity["source_sha256"][name]
    clock[0] += timedelta(seconds=1)
    retry = register_settlement_input(ledger, CSV)
    assert retry == {"registration": registration, "created": False}
    assert len(ledger._read(module._EVENTS)) == 1
    assert not (ledger.root / "outcomes.jsonl").exists()


def test_clock_rollback_and_invalid_payload_rejected(tmp_path):
    clock = [NOW]
    ledger = Ledger(tmp_path / "ledger", clock=lambda: clock[0])
    record = register_settlement_input(ledger, CSV)["registration"]
    clock[0] -= timedelta(seconds=1)
    with pytest.raises(ValueError):
        register_settlement_input(ledger, CSV)
    with pytest.raises(ValueError):
        read_settlement_input(ledger, record["registration_id"])
    clock[0] = NOW
    for payload in (b"invalid", b"", bytearray(CSV)):
        with pytest.raises(ValueError):
            register_settlement_input(ledger, payload)
    with pytest.raises(TypeError):
        register_settlement_input(ledger, CSV, expected_sha256="0" * 64)


@pytest.mark.parametrize("fail_stage", ["archive", "event_before", "event_after"])
def test_interrupted_registration_recovers_without_fabricating_times(
    tmp_path, monkeypatch, fail_stage
):
    from fund_research import settlement_input_registry as module

    clock = [NOW]
    ledger = Ledger(tmp_path / "ledger", clock=lambda: clock[0])
    original_append = ledger._append
    original_put = module.trusted_model_bytes.put_bytes

    def append(name, item):
        if name == module._EVENTS and fail_stage == "event_before":
            raise OSError("event before append")
        result = original_append(name, item)
        if name == module._EVENTS and fail_stage == "event_after":
            raise OSError("event fsync uncertain")
        return result

    def put(root, data):
        result = original_put(root, data)
        if fail_stage == "archive":
            raise OSError("artifact result uncertain")
        return result

    monkeypatch.setattr(ledger, "_append", append)
    monkeypatch.setattr(module.trusted_model_bytes, "put_bytes", put)
    with pytest.raises(OSError):
        register_settlement_input(ledger, CSV)
    present = ledger._read(module._EVENTS)
    assert len(present) == (1 if fail_stage == "event_after" else 0)
    monkeypatch.setattr(ledger, "_append", original_append)
    monkeypatch.setattr(module.trusted_model_bytes, "put_bytes", original_put)
    clock[0] += timedelta(seconds=1)
    result = register_settlement_input(ledger, CSV)
    assert len(ledger._read(module._EVENTS)) == 1
    assert result["created"] is (fail_stage != "event_after")
    expected = NOW if fail_stage == "event_after" else clock[0]
    assert result["registration"]["input_persisted_at"] == expected.isoformat()


def test_partial_registry_and_corrupt_artifact_preserve_evidence(tmp_path):
    from fund_research import settlement_input_registry as module

    ledger = Ledger(tmp_path / "ledger", clock=lambda: NOW)
    registration = register_settlement_input(ledger, CSV)["registration"]
    path = ledger.root / module._ARTIFACTS / f"{sha256(CSV).hexdigest()}.bin"
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        read_settlement_input(ledger, registration["registration_id"])
    with pytest.raises(ValueError, match="sha256 mismatch"):
        register_settlement_input(ledger, CSV)
    assert path.read_bytes() == b"corrupt"
    record_path = ledger.root / f"{module._EVENTS}.jsonl"
    record_path.write_bytes(b'{"incomplete":')
    with pytest.raises(ValueError, match="incomplete"):
        read_settlement_input(ledger, registration["registration_id"])
    assert record_path.read_bytes() == b'{"incomplete":'


def test_event_tampering_and_duplicate_identity_fail_closed(tmp_path):
    from fund_research import settlement_input_registry as module

    ledger = Ledger(tmp_path / "ledger", clock=lambda: NOW)
    record = register_settlement_input(ledger, CSV)["registration"]
    duplicate = copy.deepcopy(record)
    ledger._append(module._EVENTS, duplicate)
    with pytest.raises(ValueError, match="invalid settlement input registration"):
        read_settlement_input(ledger, record["registration_id"])


def test_real_event_fsync_failure_reuses_fully_written_record(tmp_path, monkeypatch):
    import os

    from fund_research import settlement_input_registry as module

    clock = [NOW]
    ledger = Ledger(tmp_path / "ledger", clock=lambda: clock[0])
    event_path = ledger.root / f"{module._EVENTS}.jsonl"
    original = os.fsync

    def fail_event(fd):
        if event_path.exists():
            left, right = os.fstat(fd), event_path.stat()
            if (left.st_dev, left.st_ino) == (right.st_dev, right.st_ino):
                raise OSError("event fsync failed")
        return original(fd)

    monkeypatch.setattr(os, "fsync", fail_event)
    with pytest.raises(OSError, match="event fsync failed"):
        register_settlement_input(ledger, CSV)
    original_record = ledger._read(module._EVENTS)[0]
    with pytest.raises(OSError, match="event fsync failed"):
        register_settlement_input(ledger, CSV)
    monkeypatch.setattr(os, "fsync", original)
    clock[0] += timedelta(seconds=1)
    result = register_settlement_input(ledger, CSV)
    assert result == {"registration": original_record, "created": False}
    assert len(ledger._read(module._EVENTS)) == 1
    assert result["registration"]["input_persisted_at"] == NOW.isoformat()


def test_parser_dependency_drift_leaves_only_unbound_artifacts(tmp_path, monkeypatch):
    from fund_research import settlement_input_registry as module

    ledger = Ledger(tmp_path / "ledger", clock=lambda: NOW)
    original = module._source_material
    calls = []

    def drift():
        sources, environment = original()
        calls.append(True)
        if len(calls) > 1:
            environment = dict(environment, pandas_version="different")
        return sources, environment

    monkeypatch.setattr(module, "_source_material", drift)
    with pytest.raises(ValueError, match="dependencies changed"):
        register_settlement_input(ledger, CSV)
    assert ledger._read(module._EVENTS) == []
    assert (ledger.root / module._ARTIFACTS / f"{sha256(CSV).hexdigest()}.bin").exists()


def test_directory_sync_failure_leaves_no_registration(tmp_path, monkeypatch):
    from fund_research import settlement_input_registry as module

    ledger = Ledger(tmp_path / "ledger", clock=lambda: NOW)
    original = module.directories._sync_ledger_directory

    def fail_directory(target):
        if target.root.name == module._ARTIFACTS:
            raise OSError("artifact directory sync failed")
        return original(target)

    monkeypatch.setattr(module.directories, "_sync_ledger_directory", fail_directory)
    with pytest.raises(OSError, match="artifact directory sync failed"):
        register_settlement_input(ledger, CSV)
    assert ledger._read(module._EVENTS) == []
    monkeypatch.setattr(module.directories, "_sync_ledger_directory", original)
    assert register_settlement_input(ledger, CSV)["created"] is True


def test_damaged_saved_parser_source_rejected(tmp_path):
    from fund_research import settlement_input_registry as module

    ledger = Ledger(tmp_path / "ledger", clock=lambda: NOW)
    record = register_settlement_input(ledger, CSV)["registration"]
    digest = record["identity"]["source_sha256"]["experiment.py"]
    (ledger.root / module._ARTIFACTS / f"{digest}.bin").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        read_settlement_input(ledger, record["registration_id"])


@pytest.mark.parametrize("target", ["snapshot", "source", "event"])
def test_same_call_tampering_after_append_is_rejected(tmp_path, monkeypatch, target):
    from fund_research import settlement_input_registry as module

    ledger = Ledger(tmp_path / "ledger", clock=lambda: NOW)
    original_append = ledger._append

    def append_then_tamper(name, event):
        result = original_append(name, event)
        if name == module._EVENTS:
            if target == "event":
                (ledger.root / f"{module._EVENTS}.jsonl").write_bytes(b"{}\n")
            else:
                digest = (
                    event["identity"]["snapshot_sha256"]
                    if target == "snapshot"
                    else event["identity"]["source_sha256"]["experiment.py"]
                )
                (ledger.root / module._ARTIFACTS / f"{digest}.bin").write_bytes(b"corrupt")
        return result

    monkeypatch.setattr(ledger, "_append", append_then_tamper)
    with pytest.raises(ValueError):
        register_settlement_input(ledger, CSV)
    assert (ledger.root / f"{module._EVENTS}.jsonl").exists()


def test_retry_rechecks_event_and_artifacts_before_return(tmp_path, monkeypatch):
    from fund_research import settlement_input_registry as module

    ledger = Ledger(tmp_path / "ledger", clock=lambda: NOW)
    register_settlement_input(ledger, CSV)
    original = module._source_material
    calls = []

    def mutate_after_first_read():
        result = original()
        calls.append(True)
        if len(calls) == 2:
            path = ledger.root / module._ARTIFACTS / f"{sha256(CSV).hexdigest()}.bin"
            path.write_bytes(b"corrupt")
        return result

    monkeypatch.setattr(module, "_source_material", mutate_after_first_read)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        register_settlement_input(ledger, CSV)
    assert len(ledger._read(module._EVENTS)) == 1


def test_partial_and_nonobject_registry_records_block_registration(tmp_path):
    from fund_research import settlement_input_registry as module

    ledger = Ledger(tmp_path / "ledger", clock=lambda: NOW)
    path = ledger.root / f"{module._EVENTS}.jsonl"
    for data in (b"{}", b"[]\n", b"null\n"):
        path.write_bytes(data)
        with pytest.raises(ValueError):
            register_settlement_input(ledger, CSV)
        assert path.read_bytes() == data


def _register_process(root, barrier, queue):
    try:
        ledger = Ledger(root, clock=lambda: NOW)
        barrier.wait(timeout=10)
        queue.put(("ok", register_settlement_input(ledger, CSV)))
    except Exception as exc:
        queue.put(("error", repr(exc)))


def test_cross_process_registration_is_idempotent(tmp_path):
    ledger = Ledger(tmp_path / "ledger", clock=lambda: NOW)
    context = multiprocessing.get_context("spawn")
    barrier, queue = context.Barrier(2), context.Queue()
    workers = [
        context.Process(target=_register_process, args=(ledger.root, barrier, queue))
        for _ in range(2)
    ]
    try:
        for worker in workers:
            worker.start()
        output = [queue.get(timeout=20) for _ in workers]
        for worker in workers:
            worker.join(timeout=20)
            assert worker.exitcode == 0
        assert all(status == "ok" for status, _ in output), output
        values = [value for _, value in output]
        assert sorted(value["created"] for value in values) == [False, True]
        assert values[0]["registration"] == values[1]["registration"]
        assert len(ledger._read("settlement_input_registrations")) == 1
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)
        queue.close()
