"""限定证据快照的离线合成验证；不接入资格或真实账户。"""

import os
from datetime import datetime, timedelta, timezone
from time import perf_counter
from types import SimpleNamespace

import pytest
from filelock import FileLock

from fund_research.ledger import Ledger
from fund_research.qualification_evidence_checkpoint import evidence_checkpoint


@pytest.fixture
def session(tmp_path):
    root = tmp_path / "forward"
    root.mkdir()
    ledger = Ledger(root / "ledger")
    clock = [datetime(2026, 1, 1, tzinfo=timezone.utc)]
    value = SimpleNamespace(
        root=root, ledger=ledger, lock=FileLock(str(root / "cycle.lock")), clock=lambda: clock[0]
    )
    return value, clock


def test_expected_bytes_reuse_and_unknown_append_fail(session):
    value, clock = session
    file = value.ledger.root / "proof.jsonl"
    file.write_bytes(b'{"event":1}\n')
    with value.lock, value.ledger.lock:
        with evidence_checkpoint(
            value, ["ledger/proof.jsonl"], deadline=clock[0] + timedelta(minutes=1)
        ) as proof:
            assert proof.verify()["dependency_scope_authentication"] == "caller_declared"
            with file.open("ab") as handle:
                handle.write(b'{"event":2}\n')
            assert (
                proof.verify(expected_appends={"ledger/proof.jsonl": b'{"event":2}\n'})["status"]
                == "unchanged_or_expected_append"
            )
            with file.open("ab") as handle:
                handle.write(b'{"event":3}\n')
            with pytest.raises(ValueError, match="changed"):
                proof.verify()
            with pytest.raises(ValueError, match="inactive"):
                proof.verify(expected_appends={"ledger/proof.jsonl": b'{"event":3}\n'})
        with pytest.raises(ValueError, match="inactive"):
            proof.verify()


@pytest.mark.parametrize("mutation", ["overwrite", "replace", "wrong_suffix", "shorten"])
def test_evidence_tampering_fails_closed(session, mutation):
    value, clock = session
    file = value.ledger.root / "proof.jsonl"
    file.write_bytes(b'{"event":1}\n')
    with value.lock, value.ledger.lock:
        with evidence_checkpoint(
            value, ["ledger/proof.jsonl"], deadline=clock[0] + timedelta(minutes=1)
        ) as proof:
            if mutation == "overwrite":
                file.write_bytes(b'{"event":9}\n')
            elif mutation == "replace":
                replacement = file.with_suffix(".replacement")
                replacement.write_bytes(file.read_bytes())
                os.replace(replacement, file)
            elif mutation == "shorten":
                file.write_bytes(b"")
            else:
                with file.open("ab") as handle:
                    handle.write(b'{"event":3}\n')
            with pytest.raises(ValueError, match="changed"):
                proof.verify(
                    expected_appends={"ledger/proof.jsonl": b'{"event":2}\n'}
                    if mutation == "wrong_suffix"
                    else None
                )


def test_missing_lock_expiry_and_explicit_boundaries(session):
    value, clock = session
    file = value.ledger.root / "proof.jsonl"
    file.write_bytes(b"original\n")
    with pytest.raises(ValueError, match="lock unavailable"):
        with evidence_checkpoint(
            value, ["ledger/proof.jsonl"], deadline=clock[0] + timedelta(seconds=1)
        ):
            pass
    with value.lock, value.ledger.lock:
        with pytest.raises(ValueError, match="SQLite evidence"):
            with evidence_checkpoint(
                value, ["paper.sqlite3"], deadline=clock[0] + timedelta(seconds=1)
            ):
                pass
        with evidence_checkpoint(
            value, ["ledger/proof.jsonl"], deadline=clock[0] + timedelta(seconds=1)
        ) as proof:
            clock[0] += timedelta(seconds=1)
            with pytest.raises(ValueError, match="time or process"):
                proof.verify()


def test_reacquired_lock_is_not_proof_of_continuous_exclusion(session):
    value, clock = session
    (value.ledger.root / "proof.jsonl").write_bytes(b"original\n")
    with value.lock, value.ledger.lock:
        with evidence_checkpoint(
            value, ["ledger/proof.jsonl"], deadline=clock[0] + timedelta(minutes=1)
        ) as proof:
            value.lock.release()
            value.lock.acquire()
            assert proof.verify()["lock_continuity_authentication"] == "unknown"


def test_deadline_crossing_during_file_validation_invalidates(session):
    value, clock = session
    (value.ledger.root / "proof.jsonl").write_bytes(b"original\n")
    deadline = clock[0] + timedelta(seconds=1)
    with value.lock, value.ledger.lock:
        with evidence_checkpoint(value, ["ledger/proof.jsonl"], deadline=deadline) as proof:
            ticks = iter((clock[0], deadline))
            value.clock = lambda: next(ticks)
            with pytest.raises(ValueError, match="expired during validation"):
                proof.verify()
            with pytest.raises(ValueError, match="inactive"):
                proof.verify()


def test_append_across_stream_chunks_is_compared_exactly(session):
    value, clock = session
    file = value.ledger.root / "proof.jsonl"
    prefix = b"a" * (1024 * 1024 + 13)
    suffix = b"b" * (2 * 1024 * 1024 + 37)
    file.write_bytes(prefix)
    with value.lock, value.ledger.lock:
        with evidence_checkpoint(
            value, ["ledger/proof.jsonl"], deadline=clock[0] + timedelta(minutes=1)
        ) as proof:
            with file.open("ab") as handle:
                handle.write(suffix)
            assert proof.verify(expected_appends={"ledger/proof.jsonl": suffix})["status"] == (
                "unchanged_or_expected_append"
            )


def test_symlink_hardlink_and_parent_escape_rejected(session, tmp_path):
    value, clock = session
    original = value.ledger.root / "original"
    original.write_bytes(b"safe")
    os.link(original, value.ledger.root / "alias")
    (value.ledger.root / "link").symlink_to(original)
    with value.lock, value.ledger.lock:
        for path in ("ledger/original", "ledger/alias", "ledger/link", "../outside"):
            with pytest.raises((ValueError, OSError)):
                with evidence_checkpoint(value, [path], deadline=clock[0] + timedelta(seconds=1)):
                    pass
    assert original.read_bytes() == b"safe"


def test_synthetic_large_file_cost_and_unlisted_file_scope(session, record_property):
    value, clock = session
    file = value.ledger.root / "large.jsonl"
    file.write_bytes(b"x" * (64 * 1024 * 1024))
    irrelevant = value.root / "unlisted"
    irrelevant.write_text("before")
    with value.lock, value.ledger.lock:
        start = perf_counter()
        with evidence_checkpoint(
            value, ["ledger/large.jsonl"], deadline=clock[0] + timedelta(minutes=1)
        ) as proof:
            captured = perf_counter() - start
            irrelevant.write_text("after")
            start = perf_counter()
            for _ in range(3):
                assert proof.verify()["sqlite_transaction_authentication"] == "not_checked"
            verified = perf_counter() - start
    record_property("capture_64m_seconds", captured)
    record_property("three_verifications_64m_seconds", verified)
    print(
        f"checkpoint_64m_capture_seconds={captured:.3f} three_verifications_seconds={verified:.3f}"
    )
