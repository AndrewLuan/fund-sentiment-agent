# 功能概述：为离线资格评价提供组合式本机依赖快照。
# 主要职责：按调用方指定顺序保持账本锁与 SQLite 保留锁，重验账本前缀、数据库及材料文件。
# 代码库关系：组合 protected_ledger_snapshot 与 protected_sqlite_snapshot；评价入口尚未接线。
# 输入输出与副作用：只接收调用方声明的依赖清单；不授权交易或认证依赖清单完整性。
# 跨文件非协作写入、恢复前状态和独立时间均保持未知。

import os
from contextlib import ExitStack, contextmanager
from pathlib import Path

from . import protected_ledger_snapshot as ledgers
from . import protected_sqlite_snapshot as databases


def _artifact_inventory(directories, protected_identities):
    """固定材料目录和当前所有普通文件，新增、删除或替换均可检测。"""
    result = {}
    for raw in directories:
        root = Path(raw).absolute()
        if root.is_symlink() or not root.is_dir() or root.resolve(strict=True) != root:
            raise ValueError("artifact directory unavailable or symlinked")
        if str(root) in result:
            raise ValueError("duplicate artifact directory")
        entries = {}
        before = root.stat()
        entries["."] = {"directory_device": before.st_dev, "directory_inode": before.st_ino}
        for path in sorted(root.rglob("*")):
            if path.is_symlink():
                raise ValueError("artifact symlink rejected")
            if path.is_dir():
                info = path.stat()
                entries[str(path.relative_to(root)) + "/"] = {
                    "directory_device": info.st_dev,
                    "directory_inode": info.st_ino,
                }
                continue
            info = path.stat(follow_symlinks=False)
            if (info.st_dev, info.st_ino) in protected_identities:
                raise ValueError("artifact aliases protected SQLite file")
            entries[str(path.relative_to(root))] = databases._file_state(path)
        after = os.stat(root, follow_symlinks=False)
        if (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino):
            raise ValueError("artifact directory changed during capture")
        result[str(root)] = entries
    return result


class ProtectedEvidence:
    """持有已按调用方顺序预约的连接，不自行解释业务真实性。"""

    def __init__(self, ledger, db, directories):
        self.ledger = ledger
        self.databases = db
        self.connections = db.connections
        self.directories = tuple(directories)

    def _protected_identities(self):
        identities = self.databases.protected_identities()
        for path in self.ledger.root.glob("*.jsonl"):
            info = path.stat(follow_symlinks=False)
            if (info.st_dev, info.st_ino) in identities:
                raise ValueError("ledger aliases protected SQLite file")
        return identities

    def capture(self):
        identities = self._protected_identities()
        self.ledger.verify()
        db = self.databases.capture()
        artifacts = _artifact_inventory(self.directories, identities)
        self._protected_identities()
        self.ledger.verify()
        self.databases.verify(db)
        if _artifact_inventory(self.directories, self._protected_identities()) != artifacts:
            raise ValueError("protected artifacts changed during capture")
        return {
            "ledger": self.ledger.proof(),
            "databases": db,
            "artifacts": artifacts,
            "scope": "caller_declared_local_dependency_set",
            "sqlite_physical_layout_may_change": True,
            "snapshot_origin_authentication": "unknown",
            "dependency_completeness_authentication": "unknown",
            "noncooperative_write_authentication": "unknown",
            "independent_time_authentication": "unknown",
        }

    def verify(self, snapshot, *, expected_ledger_appends=None, allow_checkpoint=False):
        identities = self._protected_identities()
        self.ledger.verify(expected_appends=expected_ledger_appends, baseline=snapshot["ledger"])
        self.databases.verify(snapshot["databases"], allow_checkpoint=allow_checkpoint)
        if _artifact_inventory(self.directories, identities) != snapshot["artifacts"]:
            raise ValueError("protected artifact set or content changed")
        self._protected_identities()
        self.ledger.verify(expected_appends=expected_ledger_appends, baseline=snapshot["ledger"])
        return {
            "status": "verified",
            "scope": "caller_declared_local_dependency_set",
            "sqlite_physical_layout_may_change": True,
            "sqlite_comparison": "logical_and_main_file_identity"
            if allow_checkpoint
            else "physical_and_logical",
            "snapshot_origin_authentication": "unknown",
            "dependency_completeness_authentication": "unknown",
            "noncooperative_write_authentication": "unknown",
            "independent_time_authentication": "unknown",
        }


@contextmanager
def reserve_evidence_snapshot(ledger, database_paths, *, artifact_directories=()):
    """保持账本锁并按给定顺序预约数据库，退出时释放所有资源。"""
    database_paths = tuple(database_paths)
    with databases._SETUP_LOCK:
        databases.preflight_evidence(ledger.lock.lock_file, database_paths)
        with ExitStack() as setup:
            ledger_snapshot = setup.enter_context(ledgers.reserve_ledger_snapshot(ledger))
            protected = setup.enter_context(databases.protected_databases(database_paths))
            resources = setup.pop_all()
    with resources:
        yield ProtectedEvidence(ledger_snapshot, protected, artifact_directories)
