# 功能概述：逐条推进已登记买卖建议的固定期限影子监督。
# 代码库关系：复用已有场景绑定、净值批次、PaperStore、退出事务、日度视图和到账归档。
# 输入输出与副作用：仅对已登记影子场景创建期限退出；净值更新由既有刷新完成。
# 主账户胜率独立；来源、时钟和公司行为覆盖分别保持未知。

import json
import sqlite3
from contextlib import closing

from . import main_strategy_order_identity as order_identity
from . import shadow_advice_horizon_archive as archive
from . import shadow_advice_horizon_batches as batches
from . import shadow_advice_horizon_binding as bindings
from . import shadow_advice_horizon_control_execution as control_exit
from . import shadow_advice_horizon_coverage as coverage
from . import shadow_advice_horizon_daily as daily
from . import shadow_advice_horizon_delay as delays
from . import shadow_advice_horizon_discovery as discovery
from . import shadow_advice_horizon_execution as buy_exit
from . import shadow_advice_horizon_freshness as freshness
from . import shadow_advice_horizon_incremental as incremental
from . import shadow_advice_horizon_protocol as plans
from . import shadow_advice_horizon_schedule as schedules
from .live import atomic_json
from .paper import PaperStore, _instant


def _state(session, account, request_id):
    """读取现有订单与请求关联，业务写入入口会再次核验。"""
    path = session.root / "shadow.sqlite3"
    if path.is_symlink() or not path.is_file():
        raise ValueError("shadow store unavailable")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        state = PaperStore._load(db, account)
        request = db.execute(
            "SELECT payload, order_id FROM requests WHERE account=? AND request=?",
            (account, request_id),
        ).fetchone()
    if not request:
        return state, None
    rows = [order for order in state["orders"] if order["order_id"] == request[1]]
    if len(rows) != 1 or not order_identity.request_matches_order(json.loads(request[0]), rows[0]):
        raise ValueError("shadow order request association unavailable")
    return state, rows[0]


def _archived(session, binding_id, kind, *, pass_cache=None, **inputs):
    """真实重审旧进程的案例，保留原记录与新的实际观察时间。"""
    hint = incremental.existing_hint(session, binding_id, pass_cache=pass_cache)
    if hint.get("status") == "archived_unchanged" or hint.get("skip_revalidation") is True:
        return hint
    try:
        before = incremental.snapshot(session, binding_id, inputs)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, sqlite3.Error):
        before = None
    if kind == "buy":
        result = archive.record_buy(session, binding_id, **inputs)
        review = archive.fresh_review_buy
    else:
        result = archive.record_sell_comparison(session, binding_id, **inputs)
        review = archive.fresh_review_sell_comparison
    if result.get("status") == "unknown" and result.get("reason") in {
        "previous shadow case process completion unavailable",
        "previous shadow case completion unavailable",
    }:
        result = review(session, binding_id, **inputs)
    if before is not None and (
        result.get("status") == "observed"
        or result.get("detail") in incremental._DETERMINISTIC_CONFLICTS
    ):
        result["incremental_hint"] = incremental.save_hint(
            session, binding_id, result, before, inputs
        )
    return result


def _advance_one(session, row, current):
    binding_id = row["binding_id"]
    bound = bindings.read_binding(session, binding_id)
    if bound.get("status") != "ready":
        return {"status": "unknown", "reason": "binding_unavailable"}
    item = bound["event"]["identity"]["binding"]
    plan = plans.read_historical_protocol(session, item["protocol_id"])
    if plan.get("status") != "ready":
        return {"status": "unknown", "reason": "protocol_unavailable"}
    policy = plans._policy(plan["event"]["identity"]["policy"])
    timeline = daily.observations(session, binding_id)
    schedule = schedules.schedule(session, binding_id)
    context = {
        "binding_id": binding_id,
        "scenario_id": item["scenario_id"],
        "fund_code": item["fund_code"],
        "action": item["action"],
        "origin": item["origin"],
        "daily_supervision": timeline,
        "schedule": schedule,
    }
    if schedule.get("status") != "scheduled":
        return {**context, "status": "unknown", "reason": "schedule_unavailable"}

    def waiting(reason, **details):
        result = {**context, "status": "waiting", "reason": reason, **details}
        if schedule["phase"] == "submission_window" or schedule["would_be_delayed"]:
            result["delay_observation"] = delays.record_delay(
                session, binding_id, schedule, reason=reason
            )
        return result

    state, original = _state(session, item["scenario_id"], item["scenario_id"])
    if original is None:
        return {**context, "status": "unknown", "reason": "original_order_unavailable"}
    if item["action"] == "buy":
        _, exit_order = _state(session, item["scenario_id"], f"horizon-exit:{binding_id}")
        context["daily_freshness"] = freshness.assess_freshness(
            item, timeline, current, original, exit_order
        )
        context["daily_coverage"] = coverage.assess_coverage(
            item, timeline, current, original, exit_order, observed_at=session.clock()
        )
        if exit_order is None:
            if schedule["would_be_delayed"]:
                context["delay_observation"] = delays.record_delay(
                    session, binding_id, schedule, reason="exit_request_not_present_at_observation"
                )
            if schedule["phase"] != "submission_window":
                return waiting(schedule["phase"], entry_order_status=original["status"])
            if current.get("status") != "available":
                result = waiting(current.get("reason", "refresh_batch_unavailable"))
                result["status"] = current.get("status", "unknown")
                return result
            entry = batches.find_order_batch(session, policy, item, original)
            if entry.get("status") != "available":
                result = waiting(entry.get("reason", "entry_batch_unavailable"))
                result["status"] = entry.get("status", "unknown")
                return result
            exit_result = buy_exit.submit_exit(
                session, binding_id, entry_batch=entry["batch"], current_batch=current["batch"]
            )
            if exit_result["status"] != "submitted":
                result = waiting(exit_result.get("reason", "exit_unavailable"), exit=exit_result)
                result["status"] = exit_result["status"]
                return result
            return {
                **context,
                "status": exit_result["status"],
                "reason": exit_result.get("reason"),
                "exit": exit_result,
            }
        if exit_order["status"] != "paid":
            return {
                **context,
                "status": "waiting",
                "reason": "exit_payment_pending",
                "exit_order_status": exit_order["status"],
            }
        hint = incremental.existing_hint(
            session, binding_id, pass_cache=current["_incremental_pass_cache"]
        )
        if hint.get("status") == "archived_unchanged" or hint.get("skip_revalidation") is True:
            return {
                **context,
                "status": hint["status"],
                "reason": hint.get("reason"),
                "archive": hint,
            }
        sale = batches.find_order_batch(session, policy, item, exit_order)
        if sale.get("status") != "available":
            return {
                **context,
                "status": sale.get("status", "unknown"),
                "reason": sale.get("reason", "sale_batch_unavailable"),
            }
        result = _archived(
            session,
            binding_id,
            "buy",
            sale_batch=sale["batch"],
            pass_cache=current["_incremental_pass_cache"],
        )
        return {
            **context,
            "status": result.get("status", "unknown"),
            "reason": result.get("reason"),
            "archive": result,
        }
    control_id = row.get("control_id")
    if not control_id:
        return {**context, "status": "unknown", "reason": "holding_control_unavailable"}
    _, control_order = _state(session, control_id, f"control-exit:{binding_id}")
    context["daily_freshness"] = freshness.assess_freshness(
        item, timeline, current, original, None, control_order=control_order
    )
    context["daily_coverage"] = coverage.assess_coverage(
        item,
        timeline,
        current,
        original,
        None,
        observed_at=session.clock(),
        control_order=control_order,
    )
    if control_order is None:
        if schedule["would_be_delayed"]:
            context["delay_observation"] = delays.record_delay(
                session, binding_id, schedule, reason="exit_request_not_present_at_observation"
            )
        if schedule["phase"] != "submission_window":
            return waiting(schedule["phase"], original_order_status=original["status"])
        if current.get("status") != "available":
            result = waiting(current.get("reason", "refresh_batch_unavailable"))
            result["status"] = current.get("status", "unknown")
            return result
        exit_result = control_exit.submit_control_exit(
            session, binding_id, current_batch=current["batch"]
        )
        if exit_result["status"] != "submitted":
            result = waiting(
                exit_result.get("reason", "control_exit_unavailable"), exit=exit_result
            )
            result["status"] = exit_result["status"]
            return result
        return {
            **context,
            "status": exit_result["status"],
            "reason": exit_result.get("reason"),
            "exit": exit_result,
        }
    if original["status"] != "paid" or control_order["status"] != "paid":
        return {
            **context,
            "status": "waiting",
            "reason": "sale_or_control_payment_pending",
            "original_order_status": original["status"],
            "control_order_status": control_order["status"],
        }
    hint = incremental.existing_hint(
        session, binding_id, pass_cache=current["_incremental_pass_cache"]
    )
    if hint.get("status") == "archived_unchanged" or hint.get("skip_revalidation") is True:
        return {**context, "status": hint["status"], "reason": hint.get("reason"), "archive": hint}
    sale = batches.find_order_batch(session, policy, item, original)
    control_sale = batches.find_order_batch(session, policy, item, control_order)
    if sale.get("status") != "available" or control_sale.get("status") != "available":
        return {
            **context,
            "status": "unknown",
            "reason": "sale_or_control_batch_unavailable",
            "sale_batch": sale,
            "control_batch": control_sale,
        }
    result = _archived(
        session,
        binding_id,
        "sell",
        sale_batch=sale["batch"],
        control_sale_batch=control_sale["batch"],
        pass_cache=current["_incremental_pass_cache"],
    )
    return {
        **context,
        "status": result.get("status", "unknown"),
        "reason": result.get("reason"),
        "archive": result,
    }


def _publish_report(session, result):
    """以实际观察时间原子发布独立看板数据。"""
    with session.lock:
        report = {
            **result,
            "report_schema": "shadow_advice_horizon_report_v1",
            "report_observed_at": _instant(session.clock()).isoformat(),
        }
        atomic_json(session.root / "shadow-horizon-report.json", report)
    return report


def advance_registered_advice(session):
    """复用最后一次刷新批次，对已登记建议逐条推进；不采集净值。"""
    discovered = discovery.discover_registered_advice(session)
    if discovered.get("status") != "observed":
        return _publish_report(
            session,
            {
                "status": discovered.get("status", "unknown"),
                "reason": discovered.get("reason"),
                "items": [],
                "scope": "local_shadow_simulation",
                "main_account_win_rate": "excluded",
            },
        )
    current = batches.latest_refresh_batch(session)
    current["_incremental_pass_cache"] = {}
    items = []
    for row in discovered["items"]:
        if row.get("status") != "ready":
            items.append(row)
            continue
        try:
            items.append(_advance_one(session, row, current))
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            sqlite3.Error,
            ArithmeticError,
        ) as exc:
            items.append(
                {
                    **row,
                    "status": "unknown",
                    "reason": "shadow_advance_unavailable",
                    "detail": str(exc),
                }
            )
    return _publish_report(
        session,
        {
            "status": "observed",
            "scope": "local_shadow_simulation",
            "main_account_win_rate": "excluded",
            "independent_time_authentication": "unknown",
            "source_authentication": "unknown",
            "corporate_action_coverage": "unknown",
            "refresh_batch_status": current.get("status", "unknown"),
            "items": items,
        },
    )
