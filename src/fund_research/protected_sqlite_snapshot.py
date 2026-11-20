# 功能概述：为已有 SQLite 数据库提供按调用方顺序保留写锁的受保护快照。
# 主要职责：protected_databases 打开并保留连接；ProtectedDatabases.capture 对
# schema、各表逻辑内容及主文件/WAL 字节与身份取指纹，verify 比较已捕获指纹。
# 代码库关系：独立基础模块，供后续评价流程传递已锁定连接；不读取项目配置。
# 输入输出与副作用：接受已有普通文件路径，可能创建 SQLite 的 WAL/SHM 配套文件；
# 所有退出路径回滚并关闭连接。文件系统非协作物理改写、写后恢复和独立时间
# 的认证状态均为 unknown；调用方负责祖先目录控制及其他资源的锁序。

import hashlib
import json
import os
import sqlite3
import stat
import threading
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path

BOUNDARIES = {
    "same_process_file_descriptor_discipline": "required",
    "forked_process_reservation_authentication": "unknown",
    "noncooperative_physical_write_authentication": "unknown",
    "connection_file_identity_authentication": "unknown",
    "connection_runtime_state_authentication": "unknown",
    "sqlite_physical_layout_may_change": True,
    "udf_collation_authentication": "unknown",
    "unordered_query_result_contract": "explicit_order_required",
    "write_then_restore_authentication": "unknown",
    "independent_time_authentication": "unknown",
}

_SETUP_LOCK = threading.RLock()
_CLAIMS_LOCK = threading.Lock()
_CLAIMED_IDENTITIES = set()


def _claim_identity(identity):
    with _CLAIMS_LOCK:
        if identity in _CLAIMED_IDENTITIES:
            raise ValueError("SQLite database already reserved in this process")
        _CLAIMED_IDENTITIES.add(identity)


def _safe_lock_identity(lock_path):
    """FileLock 会截断现存文件，先拒绝符号链接、硬链接及已预约身份。"""
    path = Path(os.path.abspath(lock_path))
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("ledger lock symlink rejected")
    try:
        info = os.stat(path, follow_symlinks=False)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != 0:
        raise ValueError("ledger lock must be an empty, unaliased regular file")
    identity = (info.st_dev, info.st_ino)
    with _CLAIMS_LOCK:
        if identity in _CLAIMED_IDENTITIES:
            raise ValueError("ledger lock aliases a reserved file")
    return identity


def preflight_evidence(lock_path, paths):
    """调用方持 setup 锁，打开任何文件前核对锁文件及全部数据库身份。"""
    lock_identity = _safe_lock_identity(lock_path)
    seen = set()
    for raw in paths:
        path = Path(os.path.abspath(raw))
        if any(part.is_symlink() for part in (path, *path.parents)):
            raise ValueError("SQLite symlink rejected")
        for suffix in ("", "-wal", "-shm", "-journal"):
            candidate = Path(str(path) + suffix)
            try:
                info = os.stat(candidate, follow_symlinks=False)
            except FileNotFoundError:
                if not suffix:
                    raise
                continue
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("SQLite file must be regular")
            if info.st_nlink != 1:
                raise ValueError("SQLite file must be unaliased")
            identity = (info.st_dev, info.st_ino)
            if identity == lock_identity or identity in seen:
                raise ValueError("protected file identity aliases another file")
            with _CLAIMS_LOCK:
                if identity in _CLAIMED_IDENTITIES:
                    raise ValueError("SQLite database already reserved in this process")
            seen.add(identity)


def _release_identity(identity):
    with _CLAIMS_LOCK:
        _CLAIMED_IDENTITIES.remove(identity)


def _release_identities(identities):
    with _CLAIMS_LOCK:
        for identity in identities:
            _CLAIMED_IDENTITIES.remove(identity)


def _claim_auxiliary_files(path, claimed, identities):
    for suffix in ("-wal", "-shm", "-journal"):
        try:
            info = os.stat(str(path) + suffix, follow_symlinks=False)
        except FileNotFoundError:
            if suffix in claimed and suffix != "-journal":
                raise ValueError("SQLite auxiliary file disappeared")
            continue
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("SQLite auxiliary file must be regular")
        if info.st_nlink != 1:
            raise ValueError("SQLite auxiliary file must be unaliased")
        identity = (info.st_dev, info.st_ino)
        if suffix in claimed:
            if claimed[suffix] != identity:
                raise ValueError("SQLite auxiliary identity changed")
            continue
        _claim_identity(identity)
        identities.append(identity)
        claimed[suffix] = identity


@contextmanager
def guarded_read_fd(path, *, optional=False, allowed_identity=None):
    """序列化受保护数据库注册与普通文件打开；只对调用方的 WAL 允许例外。"""
    with _SETUP_LOCK:
        try:
            info = os.stat(path, follow_symlinks=False)
        except FileNotFoundError:
            if optional:
                yield None
                return
            raise
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("snapshot file must be regular")
        identity = (info.st_dev, info.st_ino)
        with _CLAIMS_LOCK:
            if identity in _CLAIMED_IDENTITIES and identity != allowed_identity:
                raise ValueError("file aliases SQLite reserved in this process")
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            opened = os.fstat(fd)
            if (opened.st_dev, opened.st_ino) != identity:
                raise ValueError("snapshot file identity changed before opening")
            yield fd
        finally:
            os.close(fd)


class _ProtectedConnection(sqlite3.Connection):
    """阻止通过交付的连接提前结束保留事务或解除只读限制。"""

    _sealed = False

    def _seal(self):
        def authorize(action, first, second, _database, _source):
            if action in {
                sqlite3.SQLITE_TRANSACTION,
                sqlite3.SQLITE_SAVEPOINT,
                sqlite3.SQLITE_ATTACH,
                sqlite3.SQLITE_DETACH,
            }:
                return sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_PRAGMA:
                readonly = {
                    "table_list",
                    "table_xinfo",
                    "table_info",
                    "index_list",
                    "index_info",
                    "index_xinfo",
                    "foreign_key_list",
                    "database_list",
                    "data_version",
                    "query_only",
                    "schema_version",
                    "application_id",
                    "user_version",
                    "encoding",
                }
                with_argument = {
                    "table_xinfo",
                    "table_info",
                    "index_list",
                    "index_info",
                    "index_xinfo",
                    "foreign_key_list",
                }
                name = first.lower() if isinstance(first, str) else ""
                if name not in readonly or (second is not None and name not in with_argument):
                    return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        super().set_authorizer(authorize)
        self._sealed = True

    def commit(self):
        if self._sealed:
            raise sqlite3.OperationalError("protected transaction cannot be committed")
        return super().commit()

    def rollback(self):
        if self._sealed:
            raise sqlite3.OperationalError("protected transaction cannot be rolled back")
        return super().rollback()

    def close(self):
        if self._sealed:
            raise sqlite3.OperationalError("protected connection cannot be closed")
        return super().close()

    def set_authorizer(self, callback):
        if self._sealed:
            raise sqlite3.OperationalError("protected authorizer cannot be replaced")
        return super().set_authorizer(callback)

    def setconfig(self, *args, **kwargs):
        if self._sealed:
            raise sqlite3.OperationalError("protected configuration cannot be changed")
        return super().setconfig(*args, **kwargs)

    def create_function(self, *args, **kwargs):
        if self._sealed:
            raise sqlite3.OperationalError("protected functions cannot be changed")
        return super().create_function(*args, **kwargs)

    def create_collation(self, *args, **kwargs):
        if self._sealed:
            raise sqlite3.OperationalError("protected collations cannot be changed")
        return super().create_collation(*args, **kwargs)

    def create_aggregate(self, *args, **kwargs):
        if self._sealed:
            raise sqlite3.OperationalError("protected aggregates cannot be changed")
        return super().create_aggregate(*args, **kwargs)

    def create_window_function(self, *args, **kwargs):
        if self._sealed:
            raise sqlite3.OperationalError("protected window functions cannot be changed")
        return super().create_window_function(*args, **kwargs)

    def _release(self):
        self._sealed = False
        super().set_authorizer(None)
        if self.in_transaction:
            super().rollback()


def _digest(value):
    return hashlib.sha256(value).hexdigest()


def _file_state(path, *, optional=False, held_fd=None, allowed_identity=None):
    manager = (
        guarded_read_fd(path, optional=optional, allowed_identity=allowed_identity)
        if held_fd is None
        else nullcontext(held_fd)
    )
    with manager as fd:
        if fd is None:
            return None
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("SQLite file must be regular")
        h = hashlib.sha256()
        offset = 0
        while chunk := os.pread(fd, 1024 * 1024, offset):
            h.update(chunk)
            offset += len(chunk)
        after = os.fstat(fd)
        current = os.stat(path, follow_symlinks=False)

        def signature(s):
            return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)

        if signature(before) != signature(after) or signature(after) != signature(current):
            raise ValueError("SQLite file changed while reading")
        return {
            "device": after.st_dev,
            "inode": after.st_ino,
            "size": after.st_size,
            "sha256": h.hexdigest(),
        }


def _encoded(value):
    if value is None:
        return ["null"]
    if isinstance(value, int):
        return ["integer", str(value)]
    if isinstance(value, float):
        return ["real", value.hex()]
    if isinstance(value, str):
        return ["text", value]
    if isinstance(value, bytes):
        return ["blob", value.hex()]
    raise TypeError("unsupported SQLite value")


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _logical_digest(db):
    schema = db.execute(
        "SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY type, name"
    ).fetchall()
    listed = db.execute("PRAGMA main.table_list").fetchall()
    if any(len(row) < 5 for row in listed):
        raise ValueError("SQLite table metadata unavailable")
    metadata = {row[1]: row for row in listed if row[0] == "main"}
    tables = []
    for kind, name, _, _ in schema:
        if kind != "table":
            continue
        if name not in metadata or metadata[name][2] not in {"table", "shadow"}:
            raise ValueError("SQLite table semantics unavailable")
        without_rowid = metadata[name][4]
        if without_rowid not in (0, 1):
            raise ValueError("SQLite rowid metadata unavailable")
        escaped = name.replace('"', '""')
        columns = db.execute(f'PRAGMA main.table_xinfo("{escaped}")').fetchall()
        if not columns or any(len(row) < 7 or not isinstance(row[1], str) for row in columns):
            raise ValueError("SQLite column metadata unavailable")
        names = {row[1].casefold() for row in columns}
        expressions = ['"' + row[1].replace('"', '""') + '"' for row in columns]
        if not without_rowid:
            alias = next(
                (candidate for candidate in ("rowid", "_rowid_", "oid") if candidate not in names),
                None,
            )
            if alias is None:
                raise ValueError("SQLite rowid unavailable")
            expressions.insert(0, '"' + alias + '"')
        rows = sorted(
            _json([_encoded(value) for value in row])
            for row in db.execute(f'SELECT {", ".join(expressions)} FROM "{escaped}"')
        )
        tables.append([name, without_rowid, expressions, [row.decode("utf-8") for row in rows]])
    return _digest(
        _json({"schema": [[_encoded(v) for v in row] for row in schema], "tables": tables})
    )


@dataclass
class _Database:
    path: Path
    fd: int
    connection: sqlite3.Connection
    identity: tuple
    broken: bool = False
    wal_identity: tuple | None = None

    def check_identity(self):
        current = os.stat(self.path, follow_symlinks=False)
        held = os.fstat(self.fd)
        if (
            not stat.S_ISREG(current.st_mode)
            or current.st_nlink != 1
            or held.st_nlink != 1
            or (current.st_dev, current.st_ino) != self.identity
            or (held.st_dev, held.st_ino) != self.identity
        ):
            raise ValueError("SQLite database identity changed")

    def check(self):
        if self.broken or not self.connection.in_transaction:
            self.broken = True
            raise ValueError("SQLite protected transaction was released")
        self.check_identity()


class ProtectedDatabases:
    """持有按输入顺序获取的 SQLite 写保留锁，提供连接和内容核验。"""

    def __init__(self, databases):
        self._databases = databases
        self.connections = tuple(item.connection for item in databases)
        self.paths = tuple(item.path for item in databases)

    def protected_identities(self):
        identities = set()
        for item in self._databases:
            item.check()
            identities.add(item.identity)
            try:
                shm = os.stat(str(item.path) + "-shm", follow_symlinks=False)
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(shm.st_mode):
                raise ValueError("SQLite shared memory must be regular")
            identities.add((shm.st_dev, shm.st_ino))
        return identities

    def capture(self):
        result = []
        protected = self.protected_identities()
        for item in self._databases:
            try:
                wal = os.stat(str(item.path) + "-wal", follow_symlinks=False)
            except FileNotFoundError:
                continue
            if (wal.st_dev, wal.st_ino) in protected:
                raise ValueError("SQLite WAL aliases a protected file")
        for item in self._databases:
            item.check()
            before = (
                _file_state(item.path, held_fd=item.fd),
                _file_state(
                    str(item.path) + "-wal", optional=True, allowed_identity=item.wal_identity
                ),
            )
            logical = _logical_digest(item.connection)
            after = (
                _file_state(item.path, held_fd=item.fd),
                _file_state(
                    str(item.path) + "-wal", optional=True, allowed_identity=item.wal_identity
                ),
            )
            item.check()
            if before != after:
                raise ValueError("SQLite physical files changed during capture")
            result.append(
                {
                    "path": str(item.path),
                    "database": after[0],
                    "wal": after[1],
                    "logical_sha256": logical,
                }
            )
        return {"databases": result, "boundaries": dict(BOUNDARIES)}

    def verify(self, snapshot, *, allow_checkpoint=False):
        if type(allow_checkpoint) is not bool:
            raise ValueError("checkpoint comparison mode must be boolean")
        current = self.capture()
        if not allow_checkpoint:
            if current != snapshot:
                raise ValueError("SQLite protected snapshot changed")
            return True
        if not isinstance(snapshot, dict) or set(snapshot) != {"databases", "boundaries"}:
            raise ValueError("SQLite protected snapshot unavailable")
        before = snapshot["databases"]
        if (
            snapshot["boundaries"] != current["boundaries"]
            or not isinstance(before, list)
            or len(before) != len(current["databases"])
        ):
            raise ValueError("SQLite protected snapshot changed")
        for prior, actual in zip(before, current["databases"], strict=True):
            if (
                not isinstance(prior, dict)
                or set(prior) != {"path", "database", "wal", "logical_sha256"}
                or not isinstance(prior["database"], dict)
                or set(prior["database"]) != {"device", "inode", "size", "sha256"}
                or prior["path"] != actual["path"]
                or prior["logical_sha256"] != actual["logical_sha256"]
                or (prior["database"]["device"], prior["database"]["inode"])
                != (actual["database"]["device"], actual["database"]["inode"])
            ):
                raise ValueError("SQLite protected logical snapshot changed")
        return True


@contextmanager
def protected_databases(paths, *, timeout=0.1):
    """按 paths 顺序获取保留锁，失败和中断时释放全部已获取资源。"""
    with ExitStack() as stack:
        databases, identities, resolved = [], set(), set()
        with _SETUP_LOCK:
            try:
                for raw in paths:
                    path = Path(os.path.abspath(raw))
                    if any(part.is_symlink() for part in (path, *path.parents)):
                        raise ValueError("SQLite symlink rejected")
                    canonical = path.resolve(strict=True)
                    observed = os.stat(path, follow_symlinks=False)
                    if not stat.S_ISREG(observed.st_mode):
                        raise ValueError("SQLite database must be regular")
                    if observed.st_nlink != 1:
                        raise ValueError("SQLite database must be unaliased")
                    observed_identity = (observed.st_dev, observed.st_ino)
                    _claim_identity(observed_identity)
                    stack.callback(_release_identity, observed_identity)
                    auxiliary_identities = []
                    stack.callback(_release_identities, auxiliary_identities)
                    auxiliary = {}
                    _claim_auxiliary_files(path, auxiliary, auxiliary_identities)
                    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                    stack.callback(os.close, fd)
                    info = os.fstat(fd)
                    identity = (info.st_dev, info.st_ino)
                    if identity != observed_identity:
                        raise ValueError("SQLite database identity changed before opening")
                    if not stat.S_ISREG(info.st_mode):
                        raise ValueError("SQLite database must be regular")
                    if canonical in resolved or identity in identities:
                        raise ValueError("duplicate SQLite database")
                    identities.add(identity)
                    resolved.add(canonical)
                    db = sqlite3.connect(
                        canonical.as_uri() + "?mode=rw",
                        uri=True,
                        timeout=timeout,
                        isolation_level=None,
                        factory=_ProtectedConnection,
                    )
                    stack.callback(db.close)
                    item = _Database(path, fd, db, identity)
                    item.check_identity()
                    db.execute("BEGIN IMMEDIATE")
                    stack.callback(db._release)
                    db.execute("PRAGMA query_only = ON")
                    db._seal()
                    item.check()
                    _claim_auxiliary_files(path, auxiliary, auxiliary_identities)
                    item.wal_identity = auxiliary.get("-wal")
                    databases.append(item)
            except BaseException:
                stack.close()
                raise
        yield ProtectedDatabases(databases)
