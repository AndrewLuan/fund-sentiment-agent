"""测试 Dot 原地源码更新器的目录同步和中断恢复。

release 用带提交标记的两个 tar 包模拟签发端，并在临时项目中保留原模拟账本。
run_cli 执行部署、恢复和只读核验。测试检查 fsync 次序和账本身份，模拟旧版、
部分安装及回滚，核对 verify 的退出码、逐项摘要和读取失败记录。
"""

import errno
import hashlib
import io
import json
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

    def run_cli(mode, *, rollback=False):
        base, target = (new_args, old_args) if rollback else (old_args, new_args)
        monkeypatch.setattr(sys, "argv", [str(SCRIPT), mode, str(root), *base, *target])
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


def test_verify_collects_all_differences_without_writing(release, monkeypatch, capsys):
    root, run_cli = release
    keep = root / "docs/keep.md"
    keep.unlink()
    keep.symlink_to(root / next(iter(LEDGER)))
    original = file_contents(root)
    calls = record_fsync(monkeypatch)
    with pytest.raises(SystemExit) as error:
        run_cli("verify")
    assert error.value.code == 42
    report = json.loads(capsys.readouterr().out)
    assert report["target_commit"] == "b" * 40
    assert report["checked_paths"] == len(OLD.keys() | NEW.keys())
    assert report["failed_paths"] == 4
    entries = report["entries"]
    assert entries["docs/keep.md"]["status"] == "unreadable"
    assert "actual_sha256" not in entries["docs/keep.md"]
    assert entries["src/live.py"] == {
        "status": "different",
        "expected_sha256": hashlib.sha256(b"updated").hexdigest(),
        "actual_sha256": hashlib.sha256(b"previous").hexdigest(),
    }
    assert entries["docs/retired.md"]["status"] == "still_present"
    assert entries["tools/sub/new.py"]["status"] == "missing"
    assert entries["uv.lock"]["status"] == "match"
    assert calls == []
    assert keep.is_symlink()
    assert file_contents(root) == original


def test_verify_after_install_and_rollback(release, capsys):
    root, run_cli = release
    ledger = root / next(iter(LEDGER))
    inode = ledger.stat().st_ino
    for rollback, target, retired in [
        (False, NEW, "docs/retired.md"),
        (True, OLD, "tools/sub/new.py"),
    ]:
        run_cli("apply", rollback=rollback)
        capsys.readouterr()
        run_cli("verify", rollback=rollback)
        report = json.loads(capsys.readouterr().out)
        assert report["target_files"] == len(target)
        assert report["failed_paths"] == 0
        assert report["entries"][retired] == {
            "status": "removed",
            "expected_sha256": None,
            "actual_sha256": None,
        }
        for path, data in target.items():
            digest = hashlib.sha256(data).hexdigest()
            assert report["entries"][path] == {
                "status": "match",
                "expected_sha256": digest,
                "actual_sha256": digest,
            }
        assert file_contents(root) == target | LEDGER
        assert ledger.stat().st_ino == inode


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
