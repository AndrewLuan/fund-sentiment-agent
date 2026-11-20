# 功能概述：协调共享周期锁内的旧主账户 CLI 与未来主策略。
# 主要职责：识别冻结动作及持久账户回执，阻止旧分支覆盖同一机会。
# 代码库关系：供旧 CLI 入口在同一 session.lock 中调用；新入口也使用该锁。
# 输入输出与副作用：仅检查本机账本和模拟账户；直接 Python 或数据库调用不在此锁域内。

from contextlib import closing
from datetime import date

from . import forward_cycle_registry as cycles
from . import main_strategy_atomic_executor as executor
from . import main_strategy_atomic_guard as guard
from . import main_strategy_lock_state as locks
from . import main_strategy_policy as legacy
from . import main_strategy_rolling_action as rolling
from . import paired_portfolio_protocol as directories
from .paper import _instant


def require_legacy_cli_clear(session, *, target_date, fund_codes):
    """调用方须持有同一 session.lock，且在完成旧操作前保留该锁。"""
    if (
        not fund_codes
        or len(set(fund_codes)) != len(fund_codes)
        or any(not isinstance(code, str) or not code for code in fund_codes)
        or date.fromisoformat(target_date).isoformat() != target_date
    ):
        raise ValueError("legacy CLI fund identity unavailable")
    with session.ledger.lock, directories._pinned_root(session.ledger) as check:
        locks.require_session_locks(session)
        now = _instant(session.clock())
        actions, _, _ = rolling._records(session, now)
        if any(
            row["identity"]["fund_code"] in fund_codes
            and row["identity"]["target_date"] == target_date
            for row in actions.values()
        ):
            raise ValueError("frozen future action blocks legacy CLI action")
        path, info = cycles._paper_path(session.paper)
        with closing(session.paper._connect()) as db:
            db.execute("BEGIN")
            try:
                legacy._connection_identity(db, path, info)
                guard.inspect_legacy_write_tx(
                    db,
                    account_id="sentiment",
                    target_date=target_date,
                    observed_at=now,
                )
                if executor._table(db, create=False):
                    rows = db.execute(
                        "SELECT action_id, fund_code FROM main.main_strategy_atomic_executions_v1 "
                        "WHERE account_id='sentiment' AND target_date=?",
                        (target_date,),
                    ).fetchall()
                    for action_id, fund in rows:
                        receipt = executor._receipt(db, action_id)
                        if receipt is None or receipt["fund_code"] != fund:
                            raise ValueError("future execution receipt unavailable")
                        if fund in fund_codes:
                            raise ValueError("future execution blocks legacy CLI action")
                legacy._connection_identity(db, path, info)
                check()
            finally:
                db.rollback()
