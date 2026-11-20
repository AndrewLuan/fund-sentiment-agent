# 功能概述：在同一前向周期内复用一次本机资格评价。
# 主要职责：持有项目周期与账本锁，验证证据文件和限定账本追加的变化。
# 代码库关系：组合 V3 资格读取器；账户事务仍需独立核验计划和账户。
# 输入输出与副作用：仅供协作入口使用，不认证外部进程、独立时间或依赖清单完整性。

import hashlib
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path

from . import main_strategy_eligibility_v3 as eligibility
from . import main_strategy_lock_state as locks
from . import paired_portfolio_protocol as directories
from . import protected_sqlite_snapshot as protected


def _files(root):
    """保守覆盖前向目录；主账户和账本由各自锁域验证。"""
    result = {}
    for path in sorted(Path(root).rglob("*")):
        relative = path.relative_to(root)
        if relative.parts[0] == "ledger" or relative.name in {"cycle.lock", "report.json"}:
            continue
        if relative.parts[0] in {"paper.sqlite3", "paper.sqlite3-wal", "paper.sqlite3-shm"}:
            continue
        if path.is_symlink():
            raise ValueError("qualification dependency symlink unavailable")
        if path.is_dir():
            continue
        before = path.stat()
        if not path.is_file():
            raise ValueError("qualification dependency is not a regular file")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        after = path.stat()
        if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ):
            raise ValueError("qualification dependency changed during capture")
        result[str(relative)] = (before.st_dev, before.st_ino, before.st_size, digest)
    return result


def _ledger_prefixes(ledger):
    result = {}
    for path in sorted(ledger.root.glob("*.jsonl")):
        if path.is_symlink():
            raise ValueError("qualification ledger symlink unavailable")
        raw = path.read_bytes()
        info = path.stat()
        result[path.name] = (info.st_dev, info.st_ino, len(raw), hashlib.sha256(raw).hexdigest())
    return result


class QualificationLease:
    def __init__(self, session, plan_id, eligibility_id, paired_path, proof):
        self.session, self.plan_id, self.eligibility_id = session, plan_id, eligibility_id
        self.paired_path, self.proof = str(paired_path), proof
        self.pid = os.getpid()
        self.source = eligibility._sources()
        self.files = _files(session.root)
        self.ledger = _ledger_prefixes(session.ledger)

    def verify(self, session, *, plan_id, eligibility_id, paired_path):
        locks.require_session_locks(session)
        if (
            session is not self.session
            or os.getpid() != self.pid
            or plan_id != self.plan_id
            or eligibility_id != self.eligibility_id
            or str(paired_path) != self.paired_path
            or eligibility._sources() != self.source
            or _files(session.root) != self.files
        ):
            raise ValueError("qualification lease dependency changed")
        current = _ledger_prefixes(session.ledger)
        if any(name not in current for name in self.ledger):
            raise ValueError("qualification ledger removed")
        for name, current_state in current.items():
            prior = self.ledger.get(name)
            if prior is None:
                raise ValueError("qualification ledger added")
            path = session.ledger.root / name
            if (
                current_state[:2] != prior[:2]
                or current_state[2] < prior[2]
                or hashlib.sha256(path.read_bytes()[: prior[2]]).hexdigest() != prior[3]
                or current_state[2] != prior[2]
            ):
                raise ValueError("qualification ledger changed")
        return self.proof


@contextmanager
def reserve_qualification(session, *, plan_id, eligibility_id, paired_path):
    """在同一锁域完整验证一次；上下文关闭后不允许复用。"""
    ledger_lock = getattr(session.ledger.lock, "inner", session.ledger.lock)
    with protected._SETUP_LOCK:
        databases = {Path(paired_path)}
        databases.update(
            path
            for path in Path(session.root).rglob("*")
            if path.suffix in {".sqlite3", ".sqlite", ".db"}
        )
        protected.preflight_evidence(session.lock.lock_file, sorted(databases))
        protected.preflight_evidence(ledger_lock.lock_file, sorted(databases))
        with ExitStack() as setup:
            setup.enter_context(session.lock)
            setup.enter_context(session.ledger.lock)
            check = setup.enter_context(directories._pinned_root(session.ledger))
            resources = setup.pop_all()
    with resources:
        locks.require_session_locks(session)
        proof = eligibility.read_main_strategy_eligibility(session, paired_path, eligibility_id)
        if proof.get("status") != "eligible" or proof["event"]["identity"]["plan_id"] != plan_id:
            raise ValueError("qualification unavailable")
        lease = QualificationLease(session, plan_id, eligibility_id, paired_path, proof)
        check()
        try:
            yield lease
        finally:
            lease.pid = None
