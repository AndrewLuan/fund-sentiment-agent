# 功能概述：在同一持锁周期内验证显式声明的资格证据文件是否变化。
# 主要职责：流式校验文件原内容及调用方已核验的逐字节追加，限制时钟与生命周期。
# 代码库关系：独立离线原语；资格、SQLite 事务及依赖清单完整性须由调用方另行验证。
# 输入输出与副作用：仅读取指定普通文件；不遍历目录、不打开数据库、不创建订单。

import hashlib
import os
import stat
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from . import main_strategy_lock_state as locks


def _instant(value):
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("checkpoint time must be timezone-aware")
    return value


def _relative(value):
    path = Path(value)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError("checkpoint path must be relative")
    if path.name.endswith((".sqlite", ".sqlite3", ".db", "-wal", "-shm", "-journal")):
        raise ValueError("SQLite evidence requires separate transaction verification")
    return path


def _read(root, relative, *, old=None, suffix=b""):
    path = root
    for part in relative.parts[:-1]:
        path = path / part
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode):
            raise ValueError("checkpoint parent unavailable")
    path = path / relative.name
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise ValueError("checkpoint file must be unaliased and regular")
        if old is not None and (
            (before.st_dev, before.st_ino) != old[:2] or before.st_size != old[2] + len(suffix)
        ):
            raise ValueError("checkpoint evidence changed")
        digest = hashlib.sha256()
        prefix = hashlib.sha256()
        position = 0
        while chunk := os.read(fd, 1024 * 1024):
            digest.update(chunk)
            if old is not None:
                prefix_end = max(0, min(len(chunk), old[2] - position))
                prefix.update(chunk[:prefix_end])
                tail_start = max(0, position - old[2])
                if chunk[prefix_end:] != suffix[tail_start : tail_start + len(chunk) - prefix_end]:
                    raise ValueError("checkpoint evidence changed")
            position += len(chunk)
        after = os.fstat(fd)
        current = path.lstat()

        def identity(s):
            return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_nlink

        if identity(before) != identity(after) or identity(after) != identity(current):
            raise ValueError("checkpoint file changed during read")
        if old is not None and prefix.hexdigest() != old[3]:
            raise ValueError("checkpoint evidence changed")
        return before.st_dev, before.st_ino, before.st_size, digest.hexdigest()
    finally:
        os.close(fd)


class EvidenceCheckpoint:
    """只表示调用方显式声明的文件快照，不表示资格或来源已认证。"""

    def __init__(self, session, paths, deadline):
        locks.require_session_locks(session)
        self.session = session
        self.pid = os.getpid()
        self.root = Path(session.root)
        self.deadline = _instant(deadline)
        self.last_observed = _instant(session.clock())
        if self.last_observed >= self.deadline:
            raise ValueError("checkpoint expired")
        relative = [_relative(value) for value in paths]
        if not relative or len(set(relative)) != len(relative):
            raise ValueError("checkpoint paths must be unique and nonempty")
        self.files = {path: _read(self.root, path) for path in relative}
        self.active = True

    def verify(self, *, expected_appends=None):
        """逐字节匹配调用方事先核验的追加；失败后本对象不可再用。"""
        if not self.active:
            raise ValueError("checkpoint inactive")
        try:
            locks.require_session_locks(self.session)
            now = _instant(self.session.clock())
            if os.getpid() != self.pid or not self.last_observed <= now < self.deadline:
                raise ValueError("checkpoint time or process changed")
            expected = {_relative(key): value for key, value in (expected_appends or {}).items()}
            if not set(expected).issubset(self.files):
                raise ValueError("checkpoint append path unavailable")
            if any(not isinstance(value, bytes) or not value for value in expected.values()):
                raise ValueError("checkpoint expected append invalid")
            updated = {}
            for path, old in self.files.items():
                updated[path] = _read(self.root, path, old=old, suffix=expected.get(path, b""))
            end = _instant(self.session.clock())
            locks.require_session_locks(self.session)
            if not now <= end < self.deadline:
                raise ValueError("checkpoint expired during validation")
            self.files = updated
            self.last_observed = end
            return {
                "status": "unchanged_or_expected_append",
                "dependency_scope_authentication": "caller_declared",
                "appended_record_authentication": "caller_declared",
                "sqlite_transaction_authentication": "not_checked",
                "lock_continuity_authentication": "unknown",
                "independent_time_authentication": "unknown",
                "noncooperative_write_authentication": "unknown",
            }
        except BaseException:
            self.active = False
            raise


@contextmanager
def evidence_checkpoint(session, paths, *, deadline):
    """调用者负责事前完成资格评价，且整个上下文内保持现有项目锁。"""
    checkpoint = EvidenceCheckpoint(session, paths, deadline)
    try:
        yield checkpoint
    finally:
        checkpoint.active = False
