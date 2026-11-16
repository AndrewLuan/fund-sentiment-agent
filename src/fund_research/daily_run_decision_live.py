"""从现有策略账户的只读一致视图生成保守日常提醒决策。"""

from decimal import Decimal, InvalidOperation

from . import daily_run_decision, trade_research, trade_success
from .daily_supervision import read_account_snapshots
from .live import ACCOUNT_NAMES
from .paper import _instant


def decide_live(live_session, account_id):
    """持周期锁及账本锁读取并复核账户视图；不发送提醒。"""
    if account_id not in ("frequency", "sentiment"):
        raise ValueError("explicit strategy account required")
    with live_session.lock:
        with live_session.ledger.lock:
            started = _instant(live_session.clock())
            view = read_account_snapshots(live_session.paper.path, account_id)
            state = view["state"]
            try:
                if (
                    state["account_id"] != account_id
                    or state["name"] != ACCOUNT_NAMES[account_id]
                    or state["policy"] != live_session._initial_policy()
                    or Decimal(str(state["initial_cash"]))
                    != Decimal(str(live_session.settings.initial_cash))
                ):
                    raise ValueError("strategy account configuration mismatch")
            except (KeyError, TypeError, InvalidOperation) as exc:
                raise ValueError("invalid strategy account") from exc
            audit = trade_success.audit_batches(account_id, view["snapshots"], state)
            current = read_account_snapshots(live_session.paper.path, account_id)
            finished = _instant(live_session.clock())
            if (
                trade_research._digest(view) != trade_research._digest(current)
                or finished < started
            ):
                raise ValueError("account view or clock changed")
            result = daily_run_decision.decide(account_id, audit)
            result.update(
                observed_at=finished.isoformat(), account_view_sha256=trade_research._digest(view)
            )
            return result
