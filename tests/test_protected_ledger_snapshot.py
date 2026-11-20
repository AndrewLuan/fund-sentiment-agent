"""受保护账本前缀与明确增量的本地合成测试。"""

import os
import socket
import threading
from pathlib import Path
from time import perf_counter

import pytest

from fund_research.ledger import Ledger
from fund_research.protected_ledger_snapshot import reserve_ledger_snapshot


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic snapshot attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


def test_validated_appends_are_exact_and_old_prefix_stays_immutable(tmp_path):
    ledger = Ledger(tmp_path)
    ledger._append("records", {"id": "old"})
    with reserve_ledger_snapshot(ledger) as snapshot:
        assert snapshot.verify()["status"] == "verified"
        first, second = {"id": "first"}, {"id": "second"}
        ledger._append("records", first)
        ledger._append("qualification", second)
        expected = {"records.jsonl": [first], "qualification.jsonl": [second]}
        assert snapshot.verify(expected_appends=expected)["status"] == "verified"
        with pytest.raises(ValueError, match="differs"):
            snapshot.verify(
                expected_appends={
                    "records.jsonl": [{"id": "wrong"}],
                    "qualification.jsonl": [second],
                }
            )
        ledger._append("records", {"id": "unexpected"})
        with pytest.raises(ValueError, match="differs"):
            snapshot.verify(expected_appends=expected)


@pytest.mark.parametrize(
    "damage", ["rewrite", "replace", "truncate", "remove", "new_file", "symlink"]
)
def test_prefix_or_file_set_changes_fail_closed(tmp_path, damage):
    ledger = Ledger(tmp_path)
    ledger._append("records", {"id": "old"})
    path = ledger.root / "records.jsonl"
    with reserve_ledger_snapshot(ledger) as snapshot:
        if damage == "rewrite":
            path.write_text('{"id":"bad"}\n')
        elif damage == "replace":
            prior = path.read_bytes()
            path.unlink()
            path.write_bytes(prior)
        elif damage == "truncate":
            path.write_bytes(b"")
        elif damage == "remove":
            path.unlink()
        elif damage == "new_file":
            (ledger.root / "extra.jsonl").write_text("{}\n")
        else:
            original = ledger.root / "external.txt"
            original.write_text("{}\n")
            path.unlink()
            path.symlink_to(original)
        with pytest.raises((ValueError, OSError)):
            snapshot.verify()


def test_append_requires_valid_complete_jsonl(tmp_path):
    ledger = Ledger(tmp_path)
    ledger._append("records", {"id": "old"})
    with reserve_ledger_snapshot(ledger) as snapshot:
        with (ledger.root / "records.jsonl").open("ab") as stream:
            stream.write(b'{"id":')
        with pytest.raises(ValueError, match="incomplete"):
            snapshot.verify(expected_appends={"records.jsonl": [{"id": "new"}]})


@pytest.mark.parametrize(("actual", "expected"), [(True, 1), (1, 1.0)])
def test_appended_json_types_are_not_interchangeable(tmp_path, actual, expected):
    ledger = Ledger(tmp_path)
    with reserve_ledger_snapshot(ledger) as snapshot:
        ledger._append("records", {"value": actual})
        with pytest.raises(ValueError, match="differs"):
            snapshot.verify(expected_appends={"records.jsonl": [{"value": expected}]})


@pytest.mark.parametrize("kind", ["nonempty", "hardlink", "symlink", "fifo"])
def test_ledger_lock_rejects_dangerous_file_before_opening(tmp_path, kind):
    ledger = Ledger(tmp_path / "ledger")
    lock_path = Path(ledger.lock.lock_file)
    target = tmp_path / "protected"
    target.write_bytes(b"retain these bytes")
    if kind == "nonempty":
        lock_path.write_bytes(b"retain lock bytes")
    elif kind == "hardlink":
        os.link(target, lock_path)
    elif kind == "symlink":
        lock_path.symlink_to(target)
    else:
        os.mkfifo(lock_path)
    with pytest.raises(ValueError):
        with reserve_ledger_snapshot(ledger):
            pass
    assert target.read_bytes() == b"retain these bytes"
    if kind == "nonempty":
        assert lock_path.read_bytes() == b"retain lock bytes"


def test_ledger_lock_inode_is_reserved_against_concurrent_sqlite_open(tmp_path):
    from fund_research.protected_sqlite_snapshot import protected_databases

    ledger = Ledger(tmp_path / "ledger")
    errors = []
    started = threading.Event()
    alias = tmp_path / "alias.sqlite"

    def compete():
        started.set()
        try:
            with protected_databases([alias]):
                pass
        except Exception as exc:
            errors.append(exc)

    with reserve_ledger_snapshot(ledger) as snapshot:
        os.link(ledger.lock.lock_file, alias)
        worker = threading.Thread(target=compete)
        worker.start()
        assert started.wait(timeout=2)
        worker.join(timeout=2)
        assert not worker.is_alive()
        assert len(errors) == 1 and isinstance(errors[0], ValueError)
        assert "unaliased" in str(errors[0])
        assert snapshot.verify()["status"] == "verified"


def test_snapshot_lock_released_and_synthetic_baseline_cost(tmp_path, capsys):
    ledger = Ledger(tmp_path)
    with ledger.lock:
        for index in range(5000):
            ledger._append("records", {"id": index, "content": "x" * 120})
    start = perf_counter()
    with reserve_ledger_snapshot(ledger) as snapshot:
        captured = perf_counter()
        for _ in range(5):
            assert snapshot.verify()["status"] == "verified"
        finished = perf_counter()
    assert not ledger.lock.is_locked
    print(
        f"synthetic_ledger_bytes={os.stat(ledger.root / 'records.jsonl').st_size} capture_s={captured - start:.6f} verify5_s={finished - captured:.6f}"
    )
    captured_output = capsys.readouterr().out
    assert "capture_s=" in captured_output and "verify5_s=" in captured_output
