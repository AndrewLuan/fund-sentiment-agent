# 功能概述：比较卖出建议与同假设持仓继续持有的已到账模拟结果。
# 代码库关系：复用两条影子订单证明、原始净值批次、费用和账户守恒检查。
# 输入输出与副作用：只读计算；分红覆盖、外部来源和训练资格保留未知。

import hashlib
import importlib
import sqlite3
import types
from contextlib import closing
from datetime import date
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from pathlib import Path

from . import ledger_net_audit as ledger_audit
from . import main_strategy_policy as account_identity
from . import paired_portfolio_protocol as directories
from . import provisional_paired_refresh as nav_batches
from . import shadow_advice_horizon_audit as nav_audit
from . import shadow_advice_horizon_binding as bindings
from . import shadow_advice_horizon_control as controls
from . import shadow_advice_horizon_control_execution as control_exit
from . import shadow_advice_horizon_protocol as protocols
from . import shadow_advice_horizon_sell_audit as sell_audit
from . import shadow_sell_feedback as feedback
from . import versioned_nav_store as versions
from .paper import ALLOCATION_CONTEXT, PaperStore, _close, _instant, _offset

_SOURCE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _implementation():
    raw = Path(__file__).read_bytes()
    if hashlib.sha256(raw).hexdigest() != _SOURCE:
        raise ValueError("holding comparison source changed")
    code = compile(raw, __file__, "exec")
    for name in ("_implementation", "_stable", "compare_paid_sell"):
        found = [
            value
            for value in code.co_consts
            if isinstance(value, types.CodeType) and value.co_name == name
        ]
        if (
            len(found) != 1
            or getattr(globals()[name], "__code__", None) != found[0]
            or getattr(globals()[name], "__globals__", None) is not globals()
        ):
            raise ValueError("holding comparison loaded code changed")
    for module, name, functions in (
        (sell_audit, "shadow_advice_horizon_sell_audit", ("_implementation", "audit_paid_sell")),
        (nav_audit, "shadow_advice_horizon_audit", ("_implementation", "_nav")),
        (
            control_exit,
            "shadow_advice_horizon_control_execution",
            ("_implementation", "_saved_order", "_records"),
        ),
    ):
        if module is not importlib.import_module(f"fund_research.{name}"):
            raise ValueError("holding comparison module binding changed")
        source = Path(module.__file__).read_bytes()
        compiled = compile(source, module.__file__, "exec")
        for function in functions:
            found = [
                value
                for value in compiled.co_consts
                if isinstance(value, types.CodeType) and value.co_name == function
            ]
            actual = getattr(module, function)
            if (
                len(found) != 1
                or getattr(actual, "__code__", None) != found[0]
                or getattr(actual, "__globals__", None) is not vars(module)
            ):
                raise ValueError("holding comparison loaded dependency changed")
    paper = importlib.import_module("fund_research.paper")
    for module, name in (
        (bindings, "shadow_advice_horizon_binding"),
        (protocols, "shadow_advice_horizon_protocol"),
        (controls, "shadow_advice_horizon_control"),
        (ledger_audit, "ledger_net_audit"),
        (feedback, "shadow_sell_feedback"),
        (versions, "versioned_nav_store"),
        (nav_batches, "provisional_paired_refresh"),
        (account_identity, "main_strategy_policy"),
        (directories, "paired_portfolio_protocol"),
    ):
        if module is not importlib.import_module(f"fund_research.{name}"):
            raise ValueError("holding comparison dependency binding changed")
    if (
        PaperStore is not paper.PaperStore
        or _instant is not paper._instant
        or ALLOCATION_CONTEXT is not paper.ALLOCATION_CONTEXT
        or Decimal is not importlib.import_module("decimal").Decimal
        or _close is not paper._close
        or _offset is not paper._offset
        or localcontext is not importlib.import_module("decimal").localcontext
        or ALLOCATION_CONTEXT.prec != 28
        or ALLOCATION_CONTEXT.rounding != ROUND_HALF_EVEN
    ):
        raise ValueError("holding comparison decimal or paper binding changed")
    return {
        "module_sha256": _SOURCE,
        "sell": sell_audit._implementation(),
        "control_exit": control_exit._implementation(),
    }


def _stable(value):
    value = dict(value)
    value.pop("observation_time", None)
    return value


def compare_paid_sell(session, binding_id, *, sale_batch, control_sale_batch):
    """比较相同假设成本下已到账的立即卖出与固定期限持有卖出。"""
    common = {
        "binding_id": binding_id,
        "scope": "local_shadow_assumed_holding",
        "included_in_main_account_win_rate": False,
        "independent_time_authentication": "unknown",
        "source_authentication": "unknown",
        "corporate_action_coverage": "unknown",
        "final_observation_durability_authentication": "unknown",
        "comparison": None,
        "training_eligible": False,
    }
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            if _implementation is not _LOADED_IMPLEMENTATION:
                raise ValueError("holding comparison verifier changed")
            implementation = _implementation()
            original = sell_audit.audit_paid_sell(session, binding_id, sale_batch=sale_batch)
            if original["status"] != "observed":
                return {
                    **common,
                    "status": "waiting" if original["status"] == "waiting" else "unknown",
                    "reason": "original_sell_not_audited",
                }
            bound = bindings.read_binding(session, binding_id)
            if bound["status"] != "ready":
                raise ValueError("holding comparison binding unavailable")
            item = bound["event"]["identity"]["binding"]
            plan = protocols.read_historical_protocol(session, item["protocol_id"])
            if plan["status"] != "ready":
                raise ValueError("holding comparison protocol unavailable")
            policy = protocols._policy(plan["event"]["identity"]["policy"])
            control_id = controls.shadow_module.holding_control_identity(
                item["scenario_id"], binding_id
            )
            key = (str(session.ledger.root.absolute()), binding_id)
            if key in controls._UNCERTAIN or key in control_exit._UNCERTAIN:
                raise ValueError("holding comparison observation uncertain")
            path = session.root / "shadow.sqlite3"
            stat = path.stat()
            if path.is_symlink() or (stat.st_dev, stat.st_ino) != (
                item["shadow_device"],
                item["shadow_inode"],
            ):
                raise ValueError("holding comparison store changed")
            with closing(
                sqlite3.connect(
                    path.resolve().as_uri() + "?mode=ro", uri=True, isolation_level=None
                )
            ) as db:
                version = db.execute("PRAGMA data_version").fetchone()[0]
                db.execute("BEGIN")
                account_identity._connection_identity(db, path, stat)
                saved = control_exit._saved_order(
                    session, db, binding_id, bound, item, control_id, now
                )
                if saved["status"] != "submitted":
                    raise ValueError("holding control exit proof unavailable")
                state = PaperStore._load(db, control_id)
                orders = [
                    order
                    for order in state["orders"]
                    if order["order_id"] == saved["order_id"] and order["side"] == "sell"
                ]
                if (
                    len(state["orders"]) != 1
                    or len(orders) != 1
                    or len(state["lots"]) != 1
                    or state.get("cash_dividends")
                ):
                    raise ValueError("holding control account scope unavailable")
                sale = orders[0]
                if sale["status"] != "paid":
                    return {
                        **common,
                        "status": "waiting",
                        "reason": "holding_control_payment_pending",
                    }
                if ledger_audit._order_times(sale, now).model_dump(mode="json") != policy.funds[
                    item["fund_code"]
                ].rules.model_dump(mode="json"):
                    raise ValueError("holding control settlement rules changed")
                result = feedback.sell_feedback(
                    state, control_id, now, now.astimezone(protocols._ZONE).date(), None, None
                )
                if (
                    set(result["price_reasons"]) - {"nav_unknown_or_invalid"}
                    or len(result["sales"]) != 1
                    or result["sales"][0]["status"] != "paid"
                    or result["sales"][0]["order_id"] != sale["order_id"]
                    or Decimal(result["remaining_units_exact"]) != 0
                    or Decimal(result["sale_receivable_exact"]) != 0
                ):
                    raise ValueError("holding control FIFO or payment unavailable")
                paid, cost = (
                    Decimal(result["sale_paid_exact"]),
                    Decimal(state["initial_holding"]["cost"]),
                )
                if (
                    cost != Decimal(original["assumed_cost_exact"])
                    or Decimal(state["initial_cash"]) != cost
                    or Decimal(state["cash"]) != paid
                    or Decimal(state["fees_paid"]) != Decimal(sale["fee"])
                ):
                    raise ValueError("holding control cash or assumed cost mismatch")
                intents = control_exit._records(session, now)[0]
                intent = next(
                    event
                    for event in intents.values()
                    if event["event_sha256"]
                    == saved["completion_event"]["identity"]["intent_sha256"]
                )
                terms = intent["identity"]
                planned = _offset(
                    date.fromisoformat(item["target_date"]),
                    policy.holding_sessions,
                    policy.funds[item["fund_code"]].rules,
                ).isoformat()
                if (
                    terms["planned_exit_date"] != planned
                    or sale["execution_date"] != terms["target_date"]
                    or sale["execution_date"] < planned
                    or terms["delayed"] != (sale["execution_date"] > terms["planned_exit_date"])
                ):
                    raise ValueError("holding control exit timing unavailable")
                latest = versions._validate_chain(session.ledger)
                submitted = _instant(sale["submitted_at"])
                submission_day = submitted.astimezone(protocols._ZONE).date()
                prebatch = nav_batches._read_batch(
                    session, terms["current_batch"], policy.funds, submitted
                )
                source = prebatch[2].get(item["fund_code"], {})
                current_version = latest[1].get((item["fund_code"], submission_day.isoformat()))
                if (
                    source.get("status") != "available"
                    or source.get("nav_date") != submission_day.isoformat()
                    or _instant(source["observed_at"]) < _close(submission_day)
                    or _instant(prebatch[0]["assembled_at"]) > submitted
                    or current_version is None
                    or current_version["version_id"] != prebatch[3][item["fund_code"]]["version_id"]
                ):
                    raise ValueError("holding control pre-exit NAV unavailable")
                nav = nav_audit._nav(
                    session, policy, item, sale, control_sale_batch, latest[1], now
                )
                with localcontext(ALLOCATION_CONTEXT):
                    hold_profit = paid - cost
                    sell_profit = Decimal(original["label"]["net_profit_exact"])
                    difference = sell_profit - hold_profit
                after = _instant(session.clock())
                if (
                    after < now
                    or _implementation is not _LOADED_IMPLEMENTATION
                    or _implementation() != implementation
                    or key in controls._UNCERTAIN
                    or key in control_exit._UNCERTAIN
                    or _stable(
                        sell_audit.audit_paid_sell(session, binding_id, sale_batch=sale_batch)
                    )
                    != _stable(original)
                    or control_exit._saved_order(
                        session, db, binding_id, bound, item, control_id, after
                    )
                    != saved
                    or control_exit._records(session, after)[0].get(intent["event_id"]) != intent
                    or versions._validate_chain(session.ledger) != latest
                    or nav_batches._read_batch(session, terms["current_batch"], policy.funds, after)
                    != prebatch
                    or nav_audit._nav(
                        session, policy, item, sale, control_sale_batch, latest[1], after
                    )
                    != nav
                ):
                    raise ValueError("holding comparison evidence changed")
                check()
                db.rollback()
                if db.execute("PRAGMA data_version").fetchone()[0] != version:
                    raise ValueError("holding control account changed during comparison")
                return {
                    **common,
                    "status": "observed",
                    "reason": None,
                    "comparison": {
                        "sell_now_net_profit_exact": str(sell_profit),
                        "hold_then_sell_net_profit_exact": str(hold_profit),
                        "sell_minus_hold_exact": str(difference),
                        "assumed_cost_exact": str(cost),
                        "control_exit_delayed": terms["delayed"],
                    },
                    "original_sale": original,
                    "control_sale_nav": nav,
                    "control_sale_fee_exact": sale["fee"],
                    "observation_time": after.isoformat(),
                }
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        StopIteration,
        ArithmeticError,
        sqlite3.Error,
    ) as exc:
        return {
            **common,
            "status": "unknown",
            "reason": "holding_comparison_evidence_unavailable",
            "detail": str(exc),
        }


_LOADED_IMPLEMENTATION = _implementation
