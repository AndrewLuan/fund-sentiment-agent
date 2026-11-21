# 功能概述：协调共享周期锁内的舆情申请、缺证回退与未来主策略。
# 主要职责：require_legacy_cli_clear 识别目标日占位、逐基金冻结动作与账户回执；
# freeze_missing_under_interlock、apply_missing_under_interlock 持锁检查并调用原缺证流程。
# 代码库关系：供 CLI 和 LiveSession 舆情入口使用；调用现有 Ledger、PaperStore 和决策证明。
# 输入输出与副作用：核对本机账本及模拟账户；缺证入口可登记决策或推进对应模拟请求。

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


def freeze_missing_under_interlock(session, **request):
    """持周期锁核对该基金的机会，再调用缺证决策登记。"""
    from . import sentiment_missing_decision as missing

    fund_code = request["fund_code"]
    with session.lock:
        cycle, _, _ = missing._cycle_baseline(session, request["cycle_id"], fund_code)
        require_legacy_cli_clear(
            session, target_date=cycle["context"]["target_nav_date"], fund_codes=[fund_code]
        )
        return missing.freeze_missing_decision(session, **request)


def apply_missing_under_interlock(session, decision_id):
    """持周期锁核对已登记缺证决策，并按原身份应用或恢复。"""
    from . import sentiment_missing_apply as apply
    from . import sentiment_missing_decision as missing

    with session.lock:
        decision = missing.read_missing_decision(session, decision_id)
        if decision.get("status") == "recorded":
            identity = decision["event"]["identity"]
            require_legacy_cli_clear(
                session, target_date=identity["target_date"], fund_codes=[identity["fund_code"]]
            )
        return apply.apply_missing_decision(session, decision_id)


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
