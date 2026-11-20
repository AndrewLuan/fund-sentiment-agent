# 功能概述：在计算后固定 SQLite 并复核显式证据，供资格增量验证的离线实验使用。
# 主要职责：调用一次评价，比较评价前后数据库逻辑状态，再持事务校验证据及合法追加。
# 代码库关系：组合既有 SQLite 保护和证据快照；未接入真实资格入口或自动交易。
# 输入输出与副作用：需调用方事先持周期与账本锁；依赖闭包、追加来源和锁连续性仍由调用方证明。

from contextlib import contextmanager
from copy import deepcopy

from . import main_strategy_lock_state as locks
from . import paired_portfolio_protocol as directories
from . import protected_sqlite_snapshot as protected
from .qualification_evidence_checkpoint import evidence_checkpoint


class QualificationSnapshotReuse:
    def __init__(self, session, result, evidence, databases, original_database_state):
        self.session = session
        self._result = deepcopy(result)
        self._result_digest = directories._digest(self._result)
        self.evidence = evidence
        self.databases = databases
        self.original_database_state = original_database_state
        self.active = True

    def verify(self, *, expected_appends=None):
        if not self.active:
            raise ValueError("qualification reuse inactive")
        try:
            locks.require_session_locks(self.session)
            if directories._digest(self._result) != self._result_digest:
                raise ValueError("qualification result changed")
            self.databases.verify(self.original_database_state, allow_checkpoint=True)
            boundary = self.evidence.verify(expected_appends=expected_appends)
            self.databases.verify(self.original_database_state, allow_checkpoint=True)
            return {"result": deepcopy(self._result), **boundary}
        except BaseException:
            self.active = False
            raise


@contextmanager
def compute_then_pin(session, *, evidence_paths, database_paths, deadline, compute):
    """只调用一次 compute；数据库按调用方明确的现有锁序保护。"""
    locks.require_session_locks(session)
    if not database_paths:
        raise ValueError("qualification database list unavailable")
    ledger_lock = getattr(session.ledger.lock, "inner", session.ledger.lock)
    protected.preflight_evidence(session.lock.lock_file, database_paths)
    protected.preflight_evidence(ledger_lock.lock_file, database_paths)
    # 先捕获并释放，再运行现有 evaluator；它内部会使用自己的 BEGIN IMMEDIATE。
    with protected.protected_databases(database_paths) as initial:
        database_state = initial.capture()
    with evidence_checkpoint(session, evidence_paths, deadline=deadline) as evidence:
        result = compute()
        evidence.verify()
        # 固定数据库后重验计算前后逻辑内容，再持有该事务直到上下文结束。
        with protected.protected_databases(database_paths) as databases:
            databases.verify(database_state, allow_checkpoint=True)
            evidence.verify()
            guard = QualificationSnapshotReuse(session, result, evidence, databases, database_state)
            try:
                yield guard
            finally:
                guard.active = False
