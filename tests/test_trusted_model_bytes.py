"""以临时目录验证模型字节的原子发布、校验和错误边界。"""

import hashlib
import threading

import pytest

from fund_research import trusted_model_bytes as storage


def test_roundtrip_corruption_and_path_rejection(tmp_path):
    digest = storage.put_bytes(tmp_path, b"synthetic model bytes")
    assert storage.read_bytes(tmp_path, digest) == b"synthetic model bytes"
    for bad in ("../x", "A" * 64, "a" * 63):
        with pytest.raises(ValueError):
            storage.read_bytes(tmp_path, bad)
    (tmp_path / (digest + ".bin")).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="sha256"):
        storage.read_bytes(tmp_path, digest)
    with pytest.raises(ValueError, match="sha256"):
        storage.put_bytes(tmp_path, b"synthetic model bytes")


def test_concurrent_publish_and_failed_link_cleanup(tmp_path, monkeypatch):
    data = b"concurrent"
    outputs = []
    errors = []

    def worker():
        try:
            outputs.append(storage.put_bytes(tmp_path, data))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)
    assert all(not thread.is_alive() for thread in threads) and not errors
    assert outputs == [hashlib.sha256(data).hexdigest()] * 4
    assert not list(tmp_path.glob(".pending-*"))

    def fail(*args, **kwargs):
        raise OSError("synthetic interruption")

    monkeypatch.setattr(storage.os, "link", fail)
    with pytest.raises(OSError, match="interruption"):
        storage.put_bytes(tmp_path, b"other")
    assert not list(tmp_path.glob(".pending-*"))


def test_symlinks_and_single_read(tmp_path, monkeypatch):
    data = b"model"
    digest = storage.put_bytes(tmp_path, data)
    calls = []
    original = storage._read_at

    def read_once(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(storage, "_read_at", read_once)
    assert storage.read_bytes(tmp_path, digest) == data and len(calls) == 1
    target = tmp_path / (digest + ".bin")
    target.unlink()
    target.symlink_to(tmp_path / "outside")
    with pytest.raises(OSError):
        storage.read_bytes(tmp_path, digest)
    link = tmp_path.parent / (tmp_path.name + "-link")
    link.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(OSError):
        storage.put_bytes(link, b"new")


def test_interruption_after_publish_leaves_valid_content(tmp_path, monkeypatch):
    original = storage.os.link

    def publish_then_fail(*args, **kwargs):
        original(*args, **kwargs)
        raise OSError("after publish")

    monkeypatch.setattr(storage.os, "link", publish_then_fail)
    data = b"already published"
    with pytest.raises(OSError, match="after publish"):
        storage.put_bytes(tmp_path, data)
    digest = hashlib.sha256(data).hexdigest()
    assert storage.read_bytes(tmp_path, digest) == data
    assert not list(tmp_path.glob(".pending-*"))


def test_fifo_rejected_without_waiting(tmp_path):
    import os

    digest = "a" * 64
    os.mkfifo(tmp_path / (digest + ".bin"))
    with pytest.raises(ValueError, match="regular file"):
        storage.read_bytes(tmp_path, digest)


def test_fdopen_failure_closes_write_and_read_descriptors(tmp_path, monkeypatch):
    import os

    digest = storage.put_bytes(tmp_path, b"existing")
    seen = []

    def fail(fd, mode):
        seen.append(fd)
        raise OSError("fdopen failed")

    monkeypatch.setattr(storage.os, "fdopen", fail)
    for action in (
        lambda: storage.put_bytes(tmp_path, b"new"),
        lambda: storage.read_bytes(tmp_path, digest),
    ):
        with pytest.raises(OSError, match="fdopen failed"):
            action()
        with pytest.raises(OSError):
            os.fstat(seen[-1])
    assert not list(tmp_path.glob(".pending-*"))


def test_collision_is_not_deleted(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(storage.uuid, "uuid4", lambda: SimpleNamespace(hex="collision"))
    path = tmp_path / ".pending-collision"
    path.write_bytes(b"other writer")
    with pytest.raises(FileExistsError):
        storage.put_bytes(tmp_path, b"new")
    assert path.read_bytes() == b"other writer"


def test_unlink_failure_still_closes_directory(tmp_path, monkeypatch):
    import os

    opened = []
    original = storage._directory

    def directory(root):
        fd = original(root)
        opened.append(fd)
        return fd

    def fail(*args, **kwargs):
        raise OSError("unlink failed")

    monkeypatch.setattr(storage, "_directory", directory)
    monkeypatch.setattr(storage.os, "unlink", fail)
    with pytest.raises(OSError, match="unlink failed"):
        storage.put_bytes(tmp_path, b"new")
    with pytest.raises(OSError):
        os.fstat(opened[0])


def test_missing_platform_capability_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "_HAS_DIRFD", False)
    with pytest.raises(OSError, match="APIs unavailable"):
        storage.put_bytes(tmp_path, b"new")


def test_uuid_failure_occurs_before_directory_open(tmp_path, monkeypatch):
    opened = []
    original = storage._directory

    def spy(root):
        fd = original(root)
        opened.append(fd)
        return fd

    def fail():
        raise OSError("uuid failure")

    monkeypatch.setattr(storage, "_directory", spy)
    monkeypatch.setattr(storage.uuid, "uuid4", fail)
    with pytest.raises(OSError, match="uuid failure"):
        storage.put_bytes(tmp_path, b"data")
    assert opened == [] and list(tmp_path.iterdir()) == []
