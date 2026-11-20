# 功能概述：检查主策略持锁调用使用项目现有的会话锁和账本锁。
# 主要职责：支持原生 FileLock 与 CLI 既有目录锁包装，核对当前线程和锁文件路径。
# 代码库关系：供未来主计划与资格持锁读取器调用；不创建锁或打开数据库。
# 输入输出与副作用：成功返回 None；文件系统非协作替换和运行内存认证保持未知。

import os
from pathlib import Path

from filelock import BaseFileLock


def _same_path(value, expected):
    return Path(os.path.abspath(value)) == Path(os.path.abspath(expected))


def require_session_locks(session):
    """核对已持有的周期与账本锁；不在本函数中获取或释放。"""
    cycle = session.lock
    if (
        not isinstance(cycle, BaseFileLock)
        or not cycle.is_locked
        or not _same_path(cycle.lock_file, Path(session.root) / "cycle.lock")
    ):
        raise ValueError("main strategy session lock unavailable")
    ledger = session.ledger
    lock = ledger.lock
    if isinstance(lock, BaseFileLock):
        inner = lock
    else:
        cls = type(lock)
        if (
            cls.__module__ != "fund_research.cli"
            or cls.__qualname__ != "_existing_research_session.<locals>.ExistingDirectoryLock"
            or not isinstance(getattr(lock, "inner", None), BaseFileLock)
            or not _same_path(lock.path, ledger.root)
        ):
            raise ValueError("main strategy ledger lock unavailable")
        lock.check()
        inner = lock.inner
    if not inner.is_locked or not _same_path(inner.lock_file, Path(ledger.root) / ".ledger.lock"):
        raise ValueError("main strategy ledger lock unavailable")
