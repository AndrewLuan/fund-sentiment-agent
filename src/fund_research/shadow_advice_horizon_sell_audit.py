# 功能概述：只读核验卖出建议的假设持仓及已到账模拟净利。
# 代码库关系：复用建议绑定、初始持仓卖出反馈和原始净值版本批次。
# 输入输出与副作用：只读计算；继续持有对照、归档及训练资格分别处理。
# 原始持仓是事前声明的假设，来源、公司行为覆盖与独立时钟保持未知。

import hashlib
import importlib
import sqlite3
import types
from contextlib import closing
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from pathlib import Path

from . import ledger_net_audit as ledger_audit
from . import main_strategy_policy as account_identity
from . import paired_portfolio_protocol as directories
from . import shadow_advice_horizon_audit as nav_audit
from . import shadow_advice_horizon_binding as bindings
from . import shadow_advice_horizon_protocol as protocols
from . import shadow_sell_feedback as feedback
from . import versioned_nav_store as versions
from .paper import ALLOCATION_CONTEXT, PaperStore, _instant

_SOURCE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _implementation():
    raw = Path(__file__).read_bytes()
    if hashlib.sha256(raw).hexdigest() != _SOURCE:
        raise ValueError("shadow sell audit source changed")
    code = compile(raw, __file__, "exec")
    for name in ("_implementation", "audit_paid_sell"):
        matches = [
            value
            for value in code.co_consts
            if isinstance(value, types.CodeType) and value.co_name == name
        ]
        if (
            len(matches) != 1
            or getattr(globals()[name], "__code__", None) != matches[0]
            or getattr(globals()[name], "__globals__", None) is not globals()
        ):
            raise ValueError("shadow sell audit loaded code changed")
    for module, name in (
        (feedback, "shadow_sell_feedback"),
        (bindings, "shadow_advice_horizon_binding"),
        (protocols, "shadow_advice_horizon_protocol"),
        (nav_audit, "shadow_advice_horizon_audit"),
        (versions, "versioned_nav_store"),
        (directories, "paired_portfolio_protocol"),
        (account_identity, "main_strategy_policy"),
        (ledger_audit, "ledger_net_audit"),
    ):
        if module is not importlib.import_module(f"fund_research.{name}"):
            raise ValueError("shadow sell audit dependency changed")
    paper = importlib.import_module("fund_research.paper")
    nav_source = Path(nav_audit.__file__).read_bytes()
    nav_code = compile(nav_source, nav_audit.__file__, "exec")
    for name in ("_implementation", "_nav"):
        found = [
            value
            for value in nav_code.co_consts
            if isinstance(value, types.CodeType) and value.co_name == name
        ]
        actual = getattr(nav_audit, name)
        if (
            len(found) != 1
            or getattr(actual, "__code__", None) != found[0]
            or getattr(actual, "__globals__", None) is not vars(nav_audit)
        ):
            raise ValueError("sell NAV audit loaded implementation changed")
    source = Path(feedback.__file__).read_bytes()
    compiled = compile(source, feedback.__file__, "exec")
    found = [
        value
        for value in compiled.co_consts
        if isinstance(value, types.CodeType) and value.co_name == "sell_feedback"
    ]
    if (
        len(found) != 1
        or feedback.sell_feedback.__code__ != found[0]
        or feedback.sell_feedback.__globals__ is not vars(feedback)
        or feedback.Decimal is not Decimal
        or feedback.localcontext is not localcontext
        or feedback.ALLOCATION_CONTEXT is not paper.ALLOCATION_CONTEXT
        or feedback.FundRules is not paper.FundRules
        or feedback._instant is not paper._instant
        or feedback._offset is not paper._offset
        or feedback._close is not paper._close
        or feedback._day is not paper._day
        or PaperStore is not paper.PaperStore
        or _instant is not paper._instant
        or ALLOCATION_CONTEXT is not paper.ALLOCATION_CONTEXT
    ):
        raise ValueError("shadow sell feedback implementation unavailable")
    if ALLOCATION_CONTEXT.prec != 28 or ALLOCATION_CONTEXT.rounding != ROUND_HALF_EVEN:
        raise ValueError("shadow sell decimal context unavailable")
    return {
        "module_sha256": _SOURCE,
        "feedback_sha256": hashlib.sha256(source).hexdigest(),
        "nav_audit": nav_audit._implementation(),
        "execution_dependencies": nav_audit.execution._implementation(),
        "binding": bindings._source(),
        "protocol": protocols._source(),
    }


def audit_paid_sell(session, binding_id, *, sale_batch):
    """按假设持仓成本与已到账卖款计算本机模拟净利。"""
    common = {
        "binding_id": binding_id,
        "scope": "local_shadow_assumed_holding",
        "included_in_main_account_win_rate": False,
        "independent_time_authentication": "unknown",
        "source_authentication": "unknown",
        "corporate_action_coverage": "unknown",
        "final_observation_durability_authentication": "unknown",
        "label": None,
        "training_eligible": False,
    }
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            if _implementation is not _LOADED_IMPLEMENTATION:
                raise ValueError("shadow sell audit verifier binding changed")
            implementation = _implementation()
            bound = bindings.read_binding(session, binding_id)
            if bound["status"] != "ready":
                raise ValueError("sell advice binding unavailable")
            item = bound["event"]["identity"]["binding"]
            if item["action"] != "sell":
                return {**common, "status": "waiting", "reason": "sell_advice_required"}
            plan = protocols.read_historical_protocol(session, item["protocol_id"])
            if plan["status"] != "ready":
                raise ValueError("sell protocol unavailable")
            policy = protocols._policy(plan["event"]["identity"]["policy"])
            path = session.root / "shadow.sqlite3"
            stat = path.stat()
            if path.is_symlink() or (stat.st_dev, stat.st_ino) != (
                item["shadow_device"],
                item["shadow_inode"],
            ):
                raise ValueError("sell shadow account identity changed")
            with closing(
                sqlite3.connect(
                    path.resolve().as_uri() + "?mode=ro", uri=True, isolation_level=None
                )
            ) as db:
                version = db.execute("PRAGMA data_version").fetchone()[0]
                db.execute("BEGIN")
                account_identity._connection_identity(db, path, stat)
                state = PaperStore._load(db, item["scenario_id"])
                sales = [
                    value
                    for value in state["orders"]
                    if value["order_id"] == item["order_id"] and value["side"] == "sell"
                ]
                if len(state["orders"]) != 1 or len(sales) != 1:
                    raise ValueError("sell shadow order scope unavailable")
                sale = sales[0]
                if sale["status"] != "paid":
                    return {**common, "status": "waiting", "reason": "sale_payment_pending"}
                if ledger_audit._order_times(sale, now).model_dump(mode="json") != policy.funds[
                    item["fund_code"]
                ].rules.model_dump(mode="json"):
                    raise ValueError("sell settlement rule changed")
                assumption = item["sell_assumption"]
                initial = state.get("initial_holding", {})
                verified = db.execute(
                    "SELECT verified_at FROM shadow_advice_verified WHERE id=?",
                    (item["scenario_id"],),
                ).fetchone()
                if (
                    state.get("account_id") != item["scenario_id"]
                    or state.get("name") != item["scenario_id"]
                    or state.get("policy")
                    != {"kind": "shadow", "distribution_mode": assumption.get("distribution_mode")}
                    or not isinstance(state.get("lots"), list)
                    or len(state["lots"]) != 1
                    or state["lots"][0].get("initial_holding_id") != item["scenario_id"]
                    or state["lots"][0].get("fund_code") != item["fund_code"]
                    or initial.get("initial_holding_id") != item["scenario_id"]
                    or initial.get("fund_code") != item["fund_code"]
                    or verified is None
                    or not _instant(verified[0]) < _instant(initial["created_at"])
                    or any(
                        str(initial.get(name)) != str(assumption[name])
                        for name in (
                            "units",
                            "cost",
                            "confirm_date",
                            "available_date",
                            "nav_source",
                        )
                    )
                    or str(initial.get("nav")) != str(assumption["nav_observation"]["nav"])
                    or initial.get("nav_date") != assumption["nav_observation"]["nav_date"]
                    or _instant(initial["observed_at"])
                    != _instant(assumption["nav_observation"]["observed_at"])
                    or not _instant(initial["observed_at"])
                    <= _instant(initial["created_at"])
                    <= _instant(sale["submitted_at"])
                ):
                    raise ValueError("sell assumed holding differs from frozen binding")
                if state.get("cash_dividends"):
                    raise ValueError("registered distributions require separate audit")
                day = now.astimezone(protocols._ZONE).date()
                result = feedback.sell_feedback(state, item["scenario_id"], now, day, None, None)
                if set(result["price_reasons"]) - {"nav_unknown_or_invalid"}:
                    raise ValueError("sell FIFO or fee audit incomplete")
                if (
                    len(result["sales"]) != 1
                    or result["sales"][0]["order_id"] != sale["order_id"]
                    or result["sales"][0]["status"] != "paid"
                    or Decimal(result["remaining_units_exact"]) != 0
                    or Decimal(result["sale_receivable_exact"]) != 0
                ):
                    raise ValueError("sell payment or share conservation unavailable")
                paid, cost = (
                    Decimal(result["sale_paid_exact"]),
                    Decimal(state["initial_holding"]["cost"]),
                )
                if (
                    Decimal(state["cash"]) != paid
                    or Decimal(state["initial_cash"]) != cost
                    or Decimal(state["fees_paid"]) != Decimal(sale["fee"])
                ):
                    raise ValueError("sell cash or fee conservation unavailable")
                latest = versions._validate_chain(session.ledger)
                nav = nav_audit._nav(session, policy, item, sale, sale_batch, latest[1], now)
                with localcontext(ALLOCATION_CONTEXT):
                    profit = paid - cost
                after = _instant(session.clock())
                if (
                    after < now
                    or _implementation is not _LOADED_IMPLEMENTATION
                    or _implementation() != implementation
                    or bindings.read_binding(session, binding_id).get("event") != bound["event"]
                    or versions._validate_chain(session.ledger) != latest
                    or nav_audit._nav(session, policy, item, sale, sale_batch, latest[1], after)
                    != nav
                ):
                    raise ValueError("sell audit evidence changed")
                check()
                db.rollback()
                if db.execute("PRAGMA data_version").fetchone()[0] != version:
                    raise ValueError("sell shadow account changed")
                return {
                    **common,
                    "status": "observed",
                    "reason": None,
                    "label": {
                        "net_profit_exact": str(profit),
                        "outcome": "profit" if profit > 0 else "loss" if profit < 0 else "zero",
                        "profitable": profit > 0 if profit else None,
                        "cost_basis": "hypothetical_initial_holding",
                    },
                    "paid_proceeds_exact": str(paid),
                    "assumed_cost_exact": str(cost),
                    "sale_fee_exact": sale["fee"],
                    "sale_nav": nav,
                    "observation_time": after.isoformat(),
                    "hold_control_comparison": "waiting",
                }
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, sqlite3.Error) as exc:
        return {
            **common,
            "status": "unknown",
            "reason": "sell_audit_evidence_unavailable",
            "detail": str(exc),
        }


_LOADED_IMPLEMENTATION = _implementation
