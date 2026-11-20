# 功能概述：保护本地账本前缀并核验显式允许的逐条追加。
# 主要职责：在既有账本锁域中固定 JSONL 文件集合、文件身份、前缀长度和内容摘要。
# 代码库关系：复用 Ledger 的 filelock 与目录身份保护；具体事件有效性由调用方验证。
# 输入输出与副作用：只读现有账本，不创建、修改或删除记录；不认证外部来源或时间。
# 非协作写入、写后恢复及跨文件原子性保持未知。

import hashlib
import io
import json
import os
import stat
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import jsonlines

from . import paired_portfolio_protocol as directories
from . import protected_sqlite_snapshot as databases

_CHUNK = 1024 * 1024


def _files(root):
    names = set()
    for path in root.iterdir():
        if path.name.endswith(".jsonl"):
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or path.is_symlink():
                raise ValueError("ledger snapshot requires ordinary files")
            names.add(path.name)
    return names


def _read_checked(path, *, prefix_size=None):
    if not hasattr(os, "O_NOFOLLOW"):
        raise ValueError("safe ledger opening unavailable")
    with databases.guarded_read_fd(path) as fd:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("ledger snapshot requires ordinary files")
        if prefix_size is not None and before.st_size < prefix_size:
            raise ValueError("ledger prefix was truncated")
        remaining = before.st_size if prefix_size is None else prefix_size
        digest = hashlib.sha256()
        last = b""
        while remaining:
            block = os.read(fd, min(_CHUNK, remaining))
            if not block:
                raise ValueError("ledger snapshot read incomplete")
            digest.update(block)
            last = block[-1:]
            remaining -= len(block)
        suffix = b""
        if prefix_size is not None:
            chunks = []
            while True:
                block = os.read(fd, _CHUNK)
                if not block:
                    break
                chunks.append(block)
            suffix = b"".join(chunks)
        after = os.fstat(fd)
        current = path.lstat()
        if (
            not stat.S_ISREG(current.st_mode)
            or (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
            != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
            or (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns)
            != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        ):
            raise ValueError("ledger file changed during snapshot")
        if prefix_size is None and before.st_size and last != b"\n":
            raise ValueError("ledger snapshot ends with incomplete line")
        return {
            "device": before.st_dev,
            "inode": before.st_ino,
            "size": before.st_size,
            "sha256": digest.hexdigest(),
        }, suffix


def _records(raw):
    if not raw:
        return []
    if not raw.endswith(b"\n"):
        raise ValueError("ledger append ends with incomplete line")
    try:
        with jsonlines.Reader(io.StringIO(raw.decode("utf-8"))) as reader:
            records = list(reader)
    except (UnicodeError, ValueError) as exc:
        raise ValueError("ledger append is invalid JSONL") from exc
    if any(not isinstance(row, dict) for row in records):
        raise ValueError("ledger append must contain objects")
    return records


class LedgerSnapshot:
    """仅在调用者保持账本锁期间验证冻结前缀与明确列出的追加。"""

    def __init__(self, ledger, check):
        self.ledger = ledger
        self.root = Path(ledger.root)
        self._check = check
        self._check()
        self.entries = {
            name: _read_checked(self.root / name)[0] for name in sorted(_files(self.root))
        }
        self._check()

    def proof(self):
        """返回可跨锁域复验的原始目录与前缀身份。"""
        self._check()
        info = self.root.stat()
        return {
            "schema": "protected_ledger_snapshot_v1",
            "root_device": info.st_dev,
            "root_inode": info.st_ino,
            "entries": deepcopy(self.entries),
        }

    def verify(self, *, expected_appends=None, baseline=None):
        """精确比对前缀；附加对象必须与调用者已验证的记录逐项相等。"""
        if not self.ledger.lock.is_locked:
            raise ValueError("ledger snapshot requires held lock")
        expected = {} if expected_appends is None else expected_appends
        if not isinstance(expected, dict) or any(
            not isinstance(name, str)
            or Path(name).name != name
            or not name.endswith(".jsonl")
            or not isinstance(rows, list)
            or any(not isinstance(row, dict) for row in rows)
            for name, rows in expected.items()
        ):
            raise ValueError("invalid expected ledger appends")
        self._check()
        frozen = self.proof() if baseline is None else baseline
        root = self.root.stat()
        if (
            not isinstance(frozen, dict)
            or set(frozen) != {"schema", "root_device", "root_inode", "entries"}
            or frozen["schema"] != "protected_ledger_snapshot_v1"
            or (frozen["root_device"], frozen["root_inode"]) != (root.st_dev, root.st_ino)
            or not isinstance(frozen["entries"], dict)
        ):
            raise ValueError("ledger snapshot baseline unavailable")
        entries = frozen["entries"]
        if any(
            not isinstance(name, str)
            or Path(name).name != name
            or not name.endswith(".jsonl")
            or not isinstance(item, dict)
            or set(item) != {"device", "inode", "size", "sha256"}
            or any(
                type(item[key]) is not int or item[key] < 0 for key in ("device", "inode", "size")
            )
            or not isinstance(item["sha256"], str)
            or len(item["sha256"]) != 64
            or any(char not in "0123456789abcdef" for char in item["sha256"])
            for name, item in entries.items()
        ):
            raise ValueError("invalid ledger snapshot entries")
        names = _files(self.root)
        if names != set(entries) | set(expected):
            raise ValueError("ledger file set changed")
        for name in sorted(names):
            if name in entries:
                prior = entries[name]
                current, suffix = _read_checked(self.root / name, prefix_size=prior["size"])
                if (current["device"], current["inode"], current["sha256"]) != (
                    prior["device"],
                    prior["inode"],
                    prior["sha256"],
                ):
                    raise ValueError("ledger prefix identity or content changed")
            else:
                current, _ = _read_checked(self.root / name)
                _, suffix = _read_checked(self.root / name, prefix_size=0)
                if current["size"] != len(suffix):
                    raise ValueError("ledger new file changed")
            observed = _records(suffix)
            try:
                observed_json = json.dumps(
                    observed, sort_keys=True, ensure_ascii=False, allow_nan=False
                )
                expected_json = json.dumps(
                    expected.get(name, []), sort_keys=True, ensure_ascii=False, allow_nan=False
                )
            except (TypeError, ValueError) as exc:
                raise ValueError("ledger append is not valid JSON") from exc
            if observed_json != expected_json:
                raise ValueError("ledger append differs from verified records")
        self._check()
        return {
            "status": "verified",
            "scope": "locked_local_ledger_prefixes",
            "noncooperative_write_authentication": "unknown",
            "independent_time_authentication": "unknown",
        }


@contextmanager
def reserve_ledger_snapshot(ledger):
    """按现有账本锁固定前缀，退出时释放锁。"""
    with databases._SETUP_LOCK:
        if ledger.lock.is_locked:
            raise ValueError("ledger lock already held by caller")
        previous = databases._safe_lock_identity(ledger.lock.lock_file)
        ledger.lock.acquire(timeout=0)
        try:
            identity = databases._safe_lock_identity(ledger.lock.lock_file)
            if identity is None or (previous is not None and previous != identity):
                raise ValueError("ledger lock identity changed")
            databases._claim_identity(identity)
        except BaseException:
            ledger.lock.release()
            raise
    try:
        with directories._pinned_root(ledger) as check:
            yield LedgerSnapshot(ledger, check)
    finally:
        with databases._SETUP_LOCK:
            try:
                ledger.lock.release()
            finally:
                databases._release_identity(identity)
