# 功能概述：核验逐建议影子买入的固定期限退出前置条件。
# 代码库关系：复用固定期限排程、净值版本批次、影子 FIFO 资金审计和 PaperStore。
# 输入输出与副作用：只读检查；订单提交、写后证明和到账净利由后续阶段完成。

import sqlite3
from contextlib import closing
from decimal import Decimal

from . import provisional_paired_refresh as nav_batches
from . import shadow_advice_horizon_binding as bindings
from . import shadow_advice_horizon_protocol as protocols
from . import shadow_advice_horizon_schedule as schedules
from . import shadow_counterfactual_audit as accounting
from . import versioned_nav_store as versions
from .paper import PaperStore, _close, _instant


def verify_order_nav(session, policy, item, buy, *, entry_batch, current_batch, now):
    """写后复查原始成交 NAV、当天 NAV 与完整版本链。"""
    entry = nav_batches._read_batch(session, entry_batch, policy.funds, now)
    current = nav_batches._read_batch(session, current_batch, policy.funds, now)
    chain = versions._validate_chain(session.ledger)
    latest = chain[1].get((item["fund_code"], buy["execution_date"]))
    matching = [
        row
        for row in entry[1]
        if row["fund_code"] == item["fund_code"]
        and str(row["nav_date"]) == buy["execution_date"]
        and Decimal(str(row["nav"])) == Decimal(str(buy["nav"]))
        and _instant(row["observed_at"]) == _instant(buy["nav_observed_at"])
    ]
    current_nav = current[2].get(item["fund_code"], {})
    day = _instant(now).astimezone(schedules._ZONE).date()
    if (
        len(matching) != 1
        or latest is None
        or Decimal(str(latest["unit_nav"])) != Decimal(str(buy["nav"]))
        or _instant(entry[0]["assembled_at"]) > _instant(buy["executed_recorded_at"])
        or current_nav.get("status") != "available"
        or current_nav.get("nav_date") != day.isoformat()
        or _instant(current_nav["observed_at"]) < _close(day)
        or _instant(current[0]["assembled_at"]).astimezone(schedules._ZONE).date() != day
    ):
        raise ValueError("exit raw NAV or version unavailable")
    if (
        nav_batches._read_batch(session, entry_batch, policy.funds, _instant(session.clock()))
        != entry
        or nav_batches._read_batch(session, current_batch, policy.funds, _instant(session.clock()))
        != current
        or versions._validate_chain(session.ledger) != chain
    ):
        raise ValueError("exit raw NAV changed during verification")
    return {
        "entry_provenance": entry[3][item["fund_code"]],
        "current_provenance": current[3][item["fund_code"]],
    }


def inspect_exit(session, binding_id, *, entry_batch, current_batch, redemption_status=None):
    """只读核对订单、两批净值及固定期限；保留未确认和无法验证状态。"""
    if redemption_status not in {None, "open", "closed", "unknown"}:
        raise ValueError("invalid redemption status")
    common = {
        "binding_id": binding_id,
        "execution_authorized": False,
        "main_account_win_rate": "excluded",
        "independent_time_authentication": "unknown",
        "corporate_action_coverage": "unknown",
    }
    if redemption_status in {"closed", "unknown"}:
        return {**common, "status": "waiting", "reason": f"redemption_{redemption_status}"}
    timing = schedules.schedule(session, binding_id)
    if timing["status"] != "scheduled":
        return {**common, "status": "unknown", "reason": "schedule_unavailable"}
    if timing["action"] != "buy":
        return {**common, "status": "waiting", "reason": "sell_control_account_required"}
    if timing["phase"] != "submission_window":
        return {**common, "status": "waiting", "reason": timing["phase"]}
    with session.lock, session.ledger.lock:
        now = _instant(session.clock())
        bound = bindings.read_binding(session, binding_id)
        if bound["status"] != "ready":
            return {**common, "status": "unknown", "reason": "binding_unavailable"}
        item = bound["event"]["identity"]["binding"]
        plan = protocols.read_historical_protocol(session, item["protocol_id"])
        if plan["status"] != "ready":
            return {**common, "status": "unknown", "reason": "protocol_unavailable"}
        policy = protocols._policy(plan["event"]["identity"]["policy"])
        fund = policy.funds[item["fund_code"]]
        if not fund.rules.redemption_allowed:
            return {**common, "status": "waiting", "reason": "redemption_closed"}
        try:
            path = session.root / "shadow.sqlite3"
            with closing(
                sqlite3.connect(
                    path.resolve(strict=True).as_uri() + "?mode=ro", uri=True, isolation_level=None
                )
            ) as db:
                version = db.execute("PRAGMA data_version").fetchone()[0]
                db.execute("BEGIN")
                state = PaperStore._load(db, item["scenario_id"])
                orders = [
                    order for order in state["orders"] if order["order_id"] == item["order_id"]
                ]
                if len(orders) != 1:
                    raise ValueError("entry order unavailable")
                if orders[0]["status"] in {"pending", "executed"}:
                    return {**common, "status": "waiting", "reason": "entry_confirmation_pending"}
                entry = accounting.precheck_entry_state(
                    state,
                    expected_account_id=item["scenario_id"],
                    buy_order_id=item["order_id"],
                    expected_amount=fund.buy_amount,
                    expected_rules=fund.rules,
                    observed_at=now,
                )
                if entry["status"] != "verified":
                    db.rollback()
                    return {
                        **common,
                        "status": "unknown",
                        "reason": "entry_evidence_unavailable",
                        "detail": entry["reason"],
                    }
                lots = [lot for lot in state["lots"] if lot.get("buy_order_id") == item["order_id"]]
                if (
                    len(lots) != 1
                    or lots[0]["available_date"]
                    > now.astimezone(schedules._ZONE).date().isoformat()
                ):
                    return {**common, "status": "waiting", "reason": "redemption_not_available"}
                buy = next(
                    order for order in state["orders"] if order["order_id"] == item["order_id"]
                )
                saved_entry, entry_history, entry_coverage, entry_provenance = (
                    nav_batches._read_batch(session, entry_batch, policy.funds, now)
                )
                saved_current, current_history, coverage, current_provenance = (
                    nav_batches._read_batch(session, current_batch, policy.funds, now)
                )
                chain = versions._validate_chain(session.ledger)
                latest = chain[1].get((item["fund_code"], buy["execution_date"]))
                matches = [
                    row
                    for row in entry_history
                    if row["fund_code"] == item["fund_code"]
                    and str(row["nav_date"]) == buy["execution_date"]
                    and Decimal(str(row["nav"])) == Decimal(str(buy["nav"]))
                    and _instant(row["observed_at"]) == _instant(buy["nav_observed_at"])
                ]
                if (
                    len(matches) != 1
                    or latest is None
                    or Decimal(str(latest["unit_nav"])) != Decimal(str(buy["nav"]))
                    or _instant(saved_entry["assembled_at"]) > _instant(buy["executed_recorded_at"])
                ):
                    raise ValueError("entry NAV version unavailable")
                if coverage.get(item["fund_code"], {}).get("status") != "available":
                    return {**common, "status": "waiting", "reason": "current_nav_unavailable"}
                current_nav = coverage[item["fund_code"]]
                if current_nav["nav_date"] != now.astimezone(schedules._ZONE).date().isoformat():
                    return {**common, "status": "waiting", "reason": "current_nav_date_unavailable"}
                if _instant(current_nav["observed_at"]) < _close(
                    now.astimezone(schedules._ZONE).date()
                ):
                    return {**common, "status": "waiting", "reason": "current_nav_before_close"}
                if (
                    _instant(saved_current["assembled_at"]).astimezone(schedules._ZONE).date()
                    != now.astimezone(schedules._ZONE).date()
                ):
                    return {**common, "status": "waiting", "reason": "current_batch_not_today"}
                after = _instant(session.clock())
                checked = bindings.read_binding(session, binding_id)
                after_local = after.astimezone(schedules._ZONE)
                if (
                    after < now
                    or after_local.date() != now.astimezone(schedules._ZONE).date()
                    or after_local.time().replace(tzinfo=None) >= policy.exit_submission_cutoff
                    or checked["status"] != "ready"
                    or checked["event"] != bound["event"]
                ):
                    raise ValueError("binding or clock changed")
                if nav_batches._read_batch(session, entry_batch, policy.funds, after) != (
                    saved_entry,
                    entry_history,
                    entry_coverage,
                    entry_provenance,
                ):
                    raise ValueError("entry NAV batch changed during inspection")
                if nav_batches._read_batch(session, current_batch, policy.funds, after) != (
                    saved_current,
                    current_history,
                    coverage,
                    current_provenance,
                ):
                    raise ValueError("current NAV batch changed during inspection")
                if versions._validate_chain(session.ledger) != chain:
                    raise ValueError("NAV version chain changed during inspection")
                final = _instant(session.clock())
                final_local = final.astimezone(schedules._ZONE)
                if (
                    final < after
                    or final_local.date() != after_local.date()
                    or final_local.time().replace(tzinfo=None) >= policy.exit_submission_cutoff
                ):
                    raise ValueError("exit submission cutoff passed during inspection")
                db.rollback()
                if db.execute("PRAGMA data_version").fetchone()[0] != version:
                    raise ValueError("shadow account changed")
                return {
                    **common,
                    "status": "ready_for_transaction_check",
                    "reason": None,
                    "entry": entry,
                    "schedule": timing,
                    "entry_provenance": entry_provenance[item["fund_code"]],
                    "current_provenance": current_provenance[item["fund_code"]],
                }
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, ArithmeticError) as exc:
            return {
                **common,
                "status": "unknown",
                "reason": "exit_evidence_unavailable",
                "detail": str(exc),
            }
