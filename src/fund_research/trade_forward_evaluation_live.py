"""在前向周期锁及账本锁中认证信号与账户，生成只读开发评价。"""

from . import (
    trade_cases,
    trade_forward_evaluation,
    trade_forward_signals,
    trade_research,
    trade_signal_supervision,
)
from .daily_supervision import read_account_snapshots
from .paper import _instant


def evaluate_live(live_session, account_ids):
    """重建并交叉核验关联；账户视图变化时拒绝整个评价。"""
    if (
        not isinstance(account_ids, (list, tuple))
        or not account_ids
        or len(set(account_ids)) != len(account_ids)
        or any(a not in ("frequency", "sentiment") for a in account_ids)
    ):
        raise ValueError("explicit unique strategy accounts required")
    with live_session.lock:
        with live_session.ledger.lock:
            now = _instant(live_session.clock())
            before = {
                a: read_account_snapshots(live_session.paper.path, a, include_requests=True)
                for a in account_ids
            }
            supervised = trade_signal_supervision.supervise_live_signals(live_session, account_ids)
            cases = trade_cases.build_live_trade_cases(live_session, account_ids)
            signals = trade_forward_signals._records(
                live_session.ledger, _instant(live_session.clock())
            )
            models = live_session.ledger._read("trade_model_registry")
            after = {
                a: read_account_snapshots(live_session.paper.path, a, include_requests=True)
                for a in account_ids
            }
            finished = _instant(live_session.clock())
            if (
                trade_research._digest(before) != trade_research._digest(after)
                or finished < now
                or _instant(supervised["generated_at"]) > finished
                or _instant(cases["generated_at"]) > finished
            ):
                raise ValueError("account view or clock changed")
            index = {(c["account_id"], c["buy_order_id"]): c for c in cases["cases"]}
            if len(index) != len(cases["cases"]):
                raise ValueError("ambiguous case identity")
            signal_index = {s["signal_id"]: s for s in signals}
            if len(signal_index) != len(signals):
                raise ValueError("ambiguous signal identity")
            links, filtered = [], []
            seen = set()
            for row in supervised["signals"]:
                signal = signal_index.get(row["signal_id"])
                if not signal or signal["event_id"] != row["signal_event_id"]:
                    raise ValueError("supervision signal mismatch")
                for batch in row["batches"]:
                    key = (batch["account_id"], batch["buy_order_id"])
                    if key in seen or key[0] not in account_ids:
                        raise ValueError("ambiguous supervised buy identity")
                    seen.add(key)
                    case = index.get(key)
                    valid = bool(
                        case and batch["status"] == case["status"] and batch["status"] != "unknown"
                    )
                    if valid and batch["status"] == "completed":
                        valid = batch["reason"] is None and all(
                            batch.get(k) == case.get(k)
                            for k in ("label", "final_profit_exact", "label_available_at")
                        )
                    filtered.append(
                        case
                        if valid
                        else dict(
                            account_id=key[0],
                            buy_order_id=key[1],
                            status="unresolved",
                            label="unknown",
                        )
                    )
                    links.append(
                        dict(signal_id=row["signal_id"], account_id=key[0], buy_order_id=key[1])
                    )
            result = trade_forward_evaluation.evaluate(signals, filtered, links, models=models)
            result.update(
                generated_at=finished.isoformat(),
                account_ids=list(account_ids),
                account_view_sha256=trade_research._digest(before),
            )
            return result
