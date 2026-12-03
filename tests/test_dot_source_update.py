"""测试 Dot 原地源码更新器的目录同步和中断恢复。

release 用带提交标记的两个 tar 包模拟签发端，并在临时项目中保留原模拟账本。
run_cli 通过脚本入口执行 check、apply、recover。测试记录 fsync 的文件及目录
身份，核对发布的字节、子目录与父目录的同步次序，以及目录写回失败后的重试。
"""

import errno
import hashlib
import io
import os
import runpy
import stat
import sys
import tarfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "dot_source_update.py"
COMMON = {"AGENTS.md": b"rules", "pyproject.toml": b"project", "uv.lock": b"lock"}
OLD = {**COMMON, "src/live.py": b"previous", "docs/keep.md": b"keep", "docs/retired.md": b"old"}
NEW = {**COMMON, "src/live.py": b"updated", "docs/keep.md": b"keep", "tools/sub/new.py": b"added"}
LEDGER = {"data/forward/paper.sqlite3": b"existing paper ledger"}


def make_archive(path, files, commit):
    with tarfile.open(path, "w", format=tarfile.PAX_FORMAT, pax_headers={"comment": commit}) as tar:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
    return [str(path), hashlib.sha256(path.read_bytes()).hexdigest(), commit]


def file_contents(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def release(tmp_path, monkeypatch):
    root = tmp_path / "project"
    for name, data in (OLD | LEDGER).items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    old_args = make_archive(tmp_path / "old.tar", OLD, "a" * 40)
    new_args = make_archive(tmp_path / "new.tar", NEW, "b" * 40)

    def run_cli(mode):
        monkeypatch.setattr(sys, "argv", [str(SCRIPT), mode, str(root), *old_args, *new_args])
        runpy.run_path(str(SCRIPT), run_name="__main__")

    return root, run_cli


def record_fsync(monkeypatch, fail_at=None):
    real_fsync = os.fsync
    calls = []

    def fsync(fd):
        info = os.fstat(fd)
        calls.append(info.st_ino)
        if stat.S_ISDIR(info.st_mode) and info.st_ino == fail_at:
            raise OSError(errno.EIO, "directory sync failed")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", fsync)
    return calls


def assert_directories_synced(root, calls):
    # 最后一次同步必须先完成新文件所在目录，再逐级确认其父目录的新增条目。
    last_sync = {inode: index for index, inode in enumerate(calls)}
    nested = last_sync[(root / "tools/sub").stat().st_ino]
    tools = last_sync[(root / "tools").stat().st_ino]
    assert nested < tools < last_sync[root.stat().st_ino]
    assert (root / "src").stat().st_ino in calls
    assert (root / "docs").stat().st_ino in calls
    assert (root / "data/forward").stat().st_ino not in calls


def test_check_is_read_only(release, monkeypatch):
    root, run_cli = release
    calls = record_fsync(monkeypatch)
    original_entries = {p.relative_to(root): p.stat().st_ino for p in root.rglob("*")}
    run_cli("check")
    assert calls == []
    assert file_contents(root) == OLD | LEDGER
    assert {p.relative_to(root): p.stat().st_ino for p in root.rglob("*")} == original_entries


def test_apply_syncs_created_replaced_and_removed_entries(release, monkeypatch):
    root, run_cli = release
    ledger_inode = (root / "data/forward/paper.sqlite3").stat().st_ino
    calls = record_fsync(monkeypatch)
    run_cli("apply")
    assert file_contents(root) == NEW | LEDGER
    assert (root / "data/forward/paper.sqlite3").stat().st_ino == ledger_inode
    assert_directories_synced(root, calls)
    for name in ("src/live.py", "tools/sub/new.py"):
        path = root / name
        assert calls.index(path.stat().st_ino) < calls.index(path.parent.stat().st_ino)


def test_recover_retries_directory_sync_after_all_contents_match(release, monkeypatch, capsys):
    root, run_cli = release
    with monkeypatch.context() as failed:
        record_fsync(failed, fail_at=root.stat().st_ino)
        with pytest.raises(OSError) as error:
            run_cli("apply")
        assert error.value.errno == errno.EIO
    assert "Verified installed source" not in capsys.readouterr().out
    assert file_contents(root) == NEW | LEDGER
    original_inodes = {p: p.stat().st_ino for p in root.rglob("*") if p.is_file()}

    calls = record_fsync(monkeypatch)
    run_cli("recover")
    assert "b" * 40 in capsys.readouterr().out
    assert_directories_synced(root, calls)
    assert file_contents(root) == NEW | LEDGER
    assert {p: p.stat().st_ino for p in root.rglob("*") if p.is_file()} == original_inodes
