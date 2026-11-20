# 功能概述：为单次本机评价观察 Python 层访问的项目证据。
# 主要职责：记录文件、缺失路径、目录枚举和 SQLite 连接，并在评价后核对本机内容。
# 代码库关系：独立研究原型，复用现有 SQLite 保护；尚未接入资格登记或交易。
# 输入输出与副作用：需调用者持周期/账本锁；不覆盖 C 层 I/O、其他线程或未执行分支。

import hashlib
import os
import stat
import sys
import threading
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from urllib.parse import unquote, urlsplit

from . import main_strategy_lock_state as locks
from . import paired_portfolio_protocol as directories
from . import protected_sqlite_snapshot as protected
from .paper import _instant

_LOCAL = threading.local()
_TRACE_LOCK = threading.RLock()
_HOOK_INSTALLED = False


def _safe_under_root(root, path):
    if not path.is_relative_to(root):
        raise ValueError("observed path outside project")
    current = root
    for part in path.relative_to(root).parts:
        current = current / part
        try:
            info = current.lstat()
        except FileNotFoundError:
            return
        if stat.S_ISLNK(info.st_mode):
            raise ValueError("observed path is a symlink")


def _path(raw):
    try:
        value = os.fsdecode(os.fspath(raw))
    except (TypeError, ValueError):
        return None
    if value.startswith("file:"):
        value = unquote(urlsplit(value).path)
    return Path(os.path.abspath(value))


def _digest_file(path):
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise ValueError("observed evidence is not an unaliased regular file")
        digest = hashlib.sha256()
        while chunk := os.read(fd, 1024 * 1024):
            digest.update(chunk)
        after = os.fstat(fd)

        def identity(item):
            return item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns

        if identity(before) != identity(after):
            raise ValueError("observed evidence changed during read")
        return {
            "device": before.st_dev,
            "inode": before.st_ino,
            "size": before.st_size,
            "mtime_ns": before.st_mtime_ns,
            "sha256": digest.hexdigest(),
        }
    finally:
        os.close(fd)


class _Trace:
    def __init__(self, session):
        self.session = session
        self.rawroot = Path(os.path.abspath(session.root))
        self.root = Path(session.root).resolve(strict=True)
        ledger_lock = getattr(session.ledger.lock, "inner", session.ledger.lock)
        self.ignored = {
            Path(os.path.abspath(session.lock.lock_file)),
            Path(os.path.abspath(ledger_lock.lock_file)),
        }
        self.files = {}
        self.absent = set()
        self.directories = {}
        self.sqlite = {}
        self.muted = False

    def eligible(self, raw):
        path = _path(raw)
        if path is None or path in self.ignored:
            return None
        if path.is_relative_to(self.rawroot):
            path = self.root / path.relative_to(self.rawroot)
        if not path.is_relative_to(self.root):
            return None
        if path.name.endswith(("-wal", "-shm", "-journal")):
            return None
        return path

    def observe(self, raw, kind):
        if self.muted:
            return
        path = self.eligible(raw)
        if path is None:
            return
        self.muted = True
        try:
            _safe_under_root(self.root, path)
            if not path.resolve(strict=False).is_relative_to(self.root):
                raise ValueError("observed path escapes project")
            try:
                info = os.lstat(path)
            except FileNotFoundError:
                if path in self.files or path in self.sqlite:
                    raise ValueError("observed path disappeared") from None
                self.absent.add(path)
                return
            if stat.S_ISLNK(info.st_mode):
                raise ValueError("observed path is a symlink")
            if path in self.absent:
                raise ValueError("observed missing path appeared")
            if kind == "sqlite":
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise ValueError("observed SQLite path unavailable")
                identity = (info.st_dev, info.st_ino)
                if path in self.sqlite and self.sqlite[path]["identity"] != identity:
                    raise ValueError("observed SQLite identity changed")
                if path not in self.sqlite:
                    ledger_lock = getattr(
                        self.session.ledger.lock, "inner", self.session.ledger.lock
                    )
                    protected.preflight_evidence(self.session.lock.lock_file, [path])
                    protected.preflight_evidence(ledger_lock.lock_file, [path])
                    with protected.protected_databases([path]) as database:
                        initial = database.capture()
                    self.sqlite[path] = {"identity": identity, "initial": initial}
            elif stat.S_ISREG(info.st_mode):
                if path.suffix in {".sqlite", ".sqlite3", ".db"}:
                    return
                previous = self.files.get(path)
                if previous is not None:
                    if (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) != (
                        previous["device"],
                        previous["inode"],
                        previous["size"],
                        previous["mtime_ns"],
                    ):
                        raise ValueError("observed evidence changed")
                    return
                value = _digest_file(path)
                self.files[path] = value
            elif stat.S_ISDIR(info.st_mode) and kind == "list":
                names = sorted(os.listdir(path))
                if path in self.directories and self.directories[path] != names:
                    raise ValueError("observed directory changed")
                self.directories[path] = names
            elif not stat.S_ISDIR(info.st_mode):
                raise ValueError("observed path is not regular")
        finally:
            self.muted = False


def _audit(event, args):
    trace = getattr(_LOCAL, "trace", None)
    if trace is None or trace.muted or not args:
        return
    if event == "sqlite3.connect":
        trace.observe(args[0], "sqlite")
    elif event in {"os.listdir", "os.scandir"}:
        trace.observe(args[0], "list")
    elif event == "open":
        path = trace.eligible(args[0])
        if path is None:
            return
        flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        mode = args[1] if len(args) > 1 else None
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND) or (
            isinstance(mode, str) and any(item in mode for item in "wax+")
        ):
            raise ValueError("evaluation attempted an observed file write")
        trace.observe(path, "open")


def initialize_worker_observer():
    """仅由短生命周期子进程显式调用；重复调用不会安装第二个 hook。"""
    global _HOOK_INSTALLED
    with _TRACE_LOCK:
        if not _HOOK_INSTALLED:
            sys.addaudithook(_audit)
            _HOOK_INSTALLED = True


@contextmanager
def _observe(session):
    """仅观测当前线程；os.stat 在上下文内透明转发，退出时恢复。"""
    with _TRACE_LOCK:
        if not _HOOK_INSTALLED:
            raise ValueError("worker observer has not been initialized")
        if getattr(_LOCAL, "trace", None) is not None:
            raise ValueError("nested evidence observation unavailable")
        trace = _Trace(session)
        original_stat = os.stat

        def traced_stat(path, *args, **kwargs):
            try:
                result = original_stat(path, *args, **kwargs)
            except FileNotFoundError:
                if getattr(_LOCAL, "trace", None) is trace:
                    trace.observe(path, "stat")
                raise
            if getattr(_LOCAL, "trace", None) is trace:
                trace.observe(path, "stat")
            return result

        _LOCAL.trace = trace
        os.stat = traced_stat
        try:
            yield trace
            if os.stat is not traced_stat:
                raise ValueError("stat observer changed")
        finally:
            os.stat = original_stat
            _LOCAL.trace = None


def _check_files(trace):
    for path, expected in trace.files.items():
        if _digest_file(path) != expected:
            raise ValueError("observed evidence changed")
    if any(os.path.lexists(path) for path in trace.absent):
        raise ValueError("observed missing evidence appeared")
    for path, expected in trace.directories.items():
        if sorted(os.listdir(path)) != expected:
            raise ValueError("observed directory changed")


class ObservedEvidenceSnapshot:
    """只复核本轮 Python 层已观察到的依赖，不宣称完整闭包。"""

    def __init__(
        self,
        session,
        result,
        manifest,
        trace,
        databases,
        sources,
        fingerprint,
        inputs,
        input_fingerprint,
        deadline,
    ):
        self.session, self.trace, self.databases = session, trace, databases
        self.sources, self.fingerprint, self.deadline = sources, fingerprint, deadline
        self.inputs, self.input_fingerprint = inputs, input_fingerprint
        self.result, self.manifest = deepcopy(result), manifest
        self.manifest_sha256 = directories._digest(manifest)
        self.last_observed = _instant(session.clock())
        self.active = True

    def verify(self):
        if not self.active:
            raise ValueError("observed snapshot inactive")
        try:
            locks.require_session_locks(self.session)
            now = _instant(self.session.clock())
            if not self.last_observed <= now < self.deadline:
                raise ValueError("observed snapshot expired or clock moved backwards")
            if (
                self.fingerprint() != self.sources
                or self.input_fingerprint() != self.inputs
                or directories._digest(self.manifest) != self.manifest_sha256
                or directories._digest(self.result) != self.manifest["result_sha256"]
            ):
                raise ValueError("observed snapshot identity changed")
            _check_files(self.trace)
            self.databases.verify(self.manifest["databases"], allow_checkpoint=True)
            end = _instant(self.session.clock())
            locks.require_session_locks(self.session)
            if not now <= end < self.deadline:
                raise ValueError("observed snapshot expired during verification")
            self.last_observed = end
            return {
                "status": "observed_paths_unchanged",
                "manifest_sha256": self.manifest_sha256,
                "dependency_closure_authentication": "unknown",
                "evaluation_input_authentication": "caller_declared",
                "manifest_authentication": "caller_declared",
                "native_io_authentication": "unknown",
                "other_threads_authentication": "unknown",
                "noncooperative_write_authentication": "unknown",
                "lock_continuity_authentication": "unknown",
            }
        except BaseException:
            self.active = False
            raise


@contextmanager
def observe_evaluation(session, *, evaluate, source_fingerprint, input_fingerprint, deadline):
    """自动观察一次评价，之后在受保护连接内提供只读本机快照。"""
    locks.require_session_locks(session)
    deadline = _instant(deadline)
    started = _instant(session.clock())
    if started >= deadline:
        raise ValueError("observed snapshot deadline passed")
    sources = deepcopy(source_fingerprint())
    inputs = deepcopy(input_fingerprint())
    with _observe(session) as trace:
        result = evaluate()
    locks.require_session_locks(session)
    if not started <= _instant(session.clock()) < deadline:
        raise ValueError("evaluation crossed observed snapshot deadline")
    if source_fingerprint() != sources or input_fingerprint() != inputs:
        raise ValueError("observed implementation changed")
    _check_files(trace)
    if not trace.sqlite:
        raise ValueError("evaluation observed no SQLite database")
    database_paths = sorted(trace.sqlite)
    ledger_lock = getattr(session.ledger.lock, "inner", session.ledger.lock)
    protected.preflight_evidence(session.lock.lock_file, database_paths)
    protected.preflight_evidence(ledger_lock.lock_file, database_paths)
    with protected.protected_databases(database_paths) as databases:
        state = databases.capture()
        for item in state["databases"]:
            path = Path(item["path"])
            expected = trace.sqlite[path]
            previous = expected["initial"]["databases"][0]
            if (item["database"]["device"], item["database"]["inode"]) != expected[
                "identity"
            ] or item["logical_sha256"] != previous["logical_sha256"]:
                raise ValueError("observed SQLite identity changed")
        _check_files(trace)
        manifest = {
            "schema": "qualification_observed_evidence_v1",
            "files": {str(k): v for k, v in sorted(trace.files.items())},
            "absent": sorted(str(item) for item in trace.absent),
            "directories": {str(k): v for k, v in sorted(trace.directories.items())},
            "databases": state,
            "source_fingerprint": sources,
            "input_fingerprint": inputs,
            "result_sha256": directories._digest(result),
            "observed_at": _instant(session.clock()).isoformat(),
            "deadline": deadline.isoformat(),
        }
        snapshot = ObservedEvidenceSnapshot(
            session,
            result,
            manifest,
            trace,
            databases,
            sources,
            source_fingerprint,
            inputs,
            input_fingerprint,
            deadline,
        )
        try:
            snapshot.verify()
            yield snapshot
        finally:
            snapshot.active = False


@contextmanager
def recheck_observed_manifest(
    session, *, manifest, manifest_sha256, result, source_fingerprint, input_fingerprint
):
    """重新持有 SQLite 并核对候选；来源、未观察分支及跨进程锁连续性仍未知。"""
    locks.require_session_locks(session)
    if (
        not isinstance(manifest, dict)
        or set(manifest)
        != {
            "schema",
            "files",
            "absent",
            "directories",
            "databases",
            "source_fingerprint",
            "input_fingerprint",
            "result_sha256",
            "observed_at",
            "deadline",
        }
        or manifest["schema"] != "qualification_observed_evidence_v1"
        or directories._digest(manifest) != manifest_sha256
        or directories._digest(result) != manifest["result_sha256"]
        or source_fingerprint() != manifest["source_fingerprint"]
        or input_fingerprint() != manifest["input_fingerprint"]
    ):
        raise ValueError("observed manifest identity unavailable")
    observed = _instant(manifest["observed_at"])
    deadline = _instant(manifest["deadline"])
    if not observed <= _instant(session.clock()) < deadline:
        raise ValueError("observed manifest expired or clock moved backwards")
    trace = _Trace(session)

    def checked(raw):
        path = Path(raw)
        if not path.is_absolute() or not path.is_relative_to(trace.root):
            raise ValueError("observed manifest path outside project")
        _safe_under_root(trace.root, path)
        if not path.resolve(strict=False).is_relative_to(trace.root):
            raise ValueError("observed manifest path escapes project")
        return path

    if not isinstance(manifest["files"], dict) or not isinstance(manifest["directories"], dict):
        raise ValueError("observed manifest paths unavailable")
    trace.files = {checked(path): value for path, value in manifest["files"].items()}
    trace.absent = {checked(path) for path in manifest["absent"]}
    trace.directories = {checked(path): value for path, value in manifest["directories"].items()}
    database_state = manifest["databases"]
    if not isinstance(database_state, dict) or not isinstance(
        database_state.get("databases"), list
    ):
        raise ValueError("observed manifest databases unavailable")
    paths = [checked(item["path"]) for item in database_state["databases"]]
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("observed manifest database paths unavailable")
    ledger_lock = getattr(session.ledger.lock, "inner", session.ledger.lock)
    protected.preflight_evidence(session.lock.lock_file, paths)
    protected.preflight_evidence(ledger_lock.lock_file, paths)
    with protected.protected_databases(paths) as databases:

        def check():
            locks.require_session_locks(session)
            if (
                directories._digest(manifest) != manifest_sha256
                or directories._digest(result) != manifest["result_sha256"]
                or source_fingerprint() != manifest["source_fingerprint"]
                or input_fingerprint() != manifest["input_fingerprint"]
                or not observed <= _instant(session.clock()) < deadline
            ):
                raise ValueError("observed manifest changed or expired")
            _check_files(trace)
            databases.verify(database_state, allow_checkpoint=True)

        check()
        yield (
            {
                "status": "observed_paths_unchanged",
                "result": deepcopy(result),
                "manifest_sha256": manifest_sha256,
                "dependency_closure_authentication": "unknown",
                "manifest_authentication": "caller_declared",
                "native_io_authentication": "unknown",
                "other_threads_authentication": "unknown",
                "noncooperative_write_authentication": "unknown",
                "cross_process_lock_continuity_authentication": "unknown",
            },
            check,
        )
        check()
