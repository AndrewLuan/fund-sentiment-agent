# 功能概述：只读复核单条买入影子建议的已到账扣费净利。
# 代码库关系：复用退出订单证明、原始净值批次和版本链、FIFO 与现金守恒审计。
# 输入输出与副作用：仅读取账本；历史修订、待到账或缺少原件时不生成收益标签。
# 来源真实性、公司行为覆盖、独立时钟和最终持久性保持未知。

import hashlib
import importlib
import sqlite3
import types
from contextlib import closing
from datetime import date
from decimal import Decimal
from pathlib import Path

from . import ledger_net_audit as ledger_audit
from . import main_strategy_policy as account_identity
from . import paired_portfolio_protocol as directories
from . import provisional_paired_refresh as nav_batches
from . import shadow_advice_horizon_binding as bindings
from . import shadow_advice_horizon_execution as execution
from . import shadow_advice_horizon_exit_check as exit_checks
from . import shadow_advice_horizon_protocol as protocols
from . import shadow_counterfactual_audit as accounting
from . import versioned_nav_store as versions
from .paper import PaperStore, _instant, _offset

_SOURCE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _implementation():
    """验证本审计器及其直接模块绑定；独立认证边界维持未知。"""
    raw = Path(__file__).read_bytes()
    if hashlib.sha256(raw).hexdigest() != _SOURCE:
        raise ValueError("shadow audit source changed")
    code = compile(raw, __file__, "exec")
    for name in ("_implementation", "_nav", "_accounting_identity", "audit_paid_buy"):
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
            raise ValueError("shadow audit loaded implementation changed")
    for module, name in (
        (execution, "shadow_advice_horizon_execution"),
        (bindings, "shadow_advice_horizon_binding"),
        (protocols, "shadow_advice_horizon_protocol"),
        (exit_checks, "shadow_advice_horizon_exit_check"),
        (ledger_audit, "ledger_net_audit"),
        (nav_batches, "provisional_paired_refresh"),
        (accounting, "shadow_counterfactual_audit"),
        (versions, "versioned_nav_store"),
        (account_identity, "main_strategy_policy"),
        (directories, "paired_portfolio_protocol"),
    ):
        if module is not importlib.import_module(f"fund_research.{name}"):
            raise ValueError("shadow audit dependency binding changed")
    paper = importlib.import_module("fund_research.paper")
    if (
        PaperStore is not paper.PaperStore
        or _instant is not paper._instant
        or _offset is not paper._offset
        or Decimal is not importlib.import_module("decimal").Decimal
    ):
        raise ValueError("shadow audit primitive binding changed")
    return _SOURCE


def _nav(session, policy, item, order, batch, latest, now):
    saved, history, coverage, provenance = nav_batches._read_batch(
        session, batch, policy.funds, now
    )
    row = latest.get((item["fund_code"], order["execution_date"]))
    found = [
        value
        for value in history
        if value["fund_code"] == item["fund_code"]
        and str(value["nav_date"]) == order["execution_date"]
        and Decimal(str(value["nav"])) == Decimal(str(order["nav"]))
        and _instant(value["observed_at"]) == _instant(order["nav_observed_at"])
    ]
    if (
        len(found) != 1
        or row is None
        or Decimal(str(row["unit_nav"])) != Decimal(str(order["nav"]))
        or _instant(saved["assembled_at"]) > _instant(order["executed_recorded_at"])
    ):
        raise ValueError("execution NAV original or current version unavailable")
    return {
        "batch_id": batch["batch_id"],
        "manifest_sha256": batch["manifest"]["sha256"],
        "coverage": coverage[item["fund_code"]],
        "provenance": provenance[item["fund_code"]],
        "version_id": row["version_id"],
    }


def _accounting_identity():
    """约束复用的现金守恒函数与实际加载源码。"""
    raw = Path(accounting.__file__).read_bytes()
    compiled = compile(raw, accounting.__file__, "exec")
    found = [
        code
        for code in compiled.co_consts
        if isinstance(code, types.CodeType) and code.co_name == "_accounting"
    ]
    if (
        len(found) != 1
        or accounting._accounting.__code__ != found[0]
        or accounting._accounting.__globals__ is not vars(accounting)
    ):
        raise ValueError("shadow cash audit implementation unavailable")
    return {
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "function": account_identity._function_identity(accounting._accounting),
    }


def audit_paid_buy(session, binding_id, *, sale_batch):
    """核验一笔实际影子赎回到账；返回暂定模拟净利及不可用原因。"""
    common = {
        "binding_id": binding_id,
        "scope": "local_shadow_simulation",
        "included_in_main_account_win_rate": False,
        "independent_time_authentication": "unknown",
        "source_authentication": "unknown",
        "corporate_action_coverage": "unknown",
        "final_observation_durability_authentication": "unknown",
        "label": None,
    }
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            if _implementation is not _LOADED_IMPLEMENTATION:
                raise ValueError("shadow audit verifier binding changed")
            audit_implementation = _implementation()
            uncertainty_key = (str(session.ledger.root.absolute()), binding_id)
            if uncertainty_key in execution._UNCERTAIN:
                raise ValueError("exit order observation remains uncertain")
            bound = bindings.read_binding(session, binding_id)
            if bound["status"] != "ready":
                raise ValueError("advice binding unavailable")
            item = bound["event"]["identity"]["binding"]
            if item["action"] != "buy":
                return {
                    **common,
                    "status": "waiting",
                    "reason": "sell_control_audit_not_implemented",
                }
            plan = protocols.read_historical_protocol(session, item["protocol_id"])
            if plan["status"] != "ready":
                raise ValueError("horizon protocol unavailable")
            policy = protocols._policy(plan["event"]["identity"]["policy"])
            implementation, accounting_implementation = (
                execution._implementation(),
                _accounting_identity(),
            )
            path = session.root / "shadow.sqlite3"
            stat = path.stat()
            if path.is_symlink() or (stat.st_dev, stat.st_ino) != (
                item["shadow_device"],
                item["shadow_inode"],
            ):
                raise ValueError("shadow account identity changed")
            with closing(
                sqlite3.connect(
                    path.resolve().as_uri() + "?mode=ro", uri=True, isolation_level=None
                )
            ) as db:
                version = db.execute("PRAGMA data_version").fetchone()[0]
                db.execute("BEGIN")
                account_identity._connection_identity(db, path, stat)
                saved = execution._saved_order(session, db, binding_id, bound, item, now)
                if saved["status"] != "submitted":
                    raise ValueError("exit order proof unavailable")
                state = PaperStore._load(db, item["scenario_id"])
                orders = state["orders"]
                buys = [
                    order
                    for order in orders
                    if order["order_id"] == item["order_id"] and order["side"] == "buy"
                ]
                sales = [
                    order
                    for order in orders
                    if order["order_id"] == saved["order_id"] and order["side"] == "sell"
                ]
                if len(orders) != 2 or len(buys) != 1 or len(sales) != 1:
                    raise ValueError("shadow order scope unavailable")
                buy, sale = buys[0], sales[0]
                if buy["status"] != "confirmed" or sale["status"] != "paid":
                    return {
                        **common,
                        "status": "waiting",
                        "reason": "payment_or_confirmation_pending",
                    }
                intent_events = execution._records(session, now)[0]
                intent = next(
                    value
                    for value in intent_events.values()
                    if value["event_sha256"]
                    == saved["completion_event"]["identity"]["intent_sha256"]
                )
                terms = intent["identity"]
                planned = _offset(
                    date.fromisoformat(buy["execution_date"]),
                    policy.holding_sessions,
                    policy.funds[item["fund_code"]].rules,
                ).isoformat()
                if (
                    terms["planned_exit_date"] != planned
                    or sale["execution_date"] != terms["target_date"]
                    or sale["execution_date"] < planned
                    or terms["delayed"] != (sale["execution_date"] > planned)
                ):
                    raise ValueError("fixed holding period identity invalid")
                latest = versions._validate_chain(session.ledger)
                preconditions = exit_checks.verify_order_nav(
                    session,
                    policy,
                    item,
                    buy,
                    entry_batch=terms["entry_batch"],
                    current_batch=terms["current_batch"],
                    now=_instant(sale["submitted_at"]),
                )
                entry_nav = _nav(session, policy, item, buy, terms["entry_batch"], latest[1], now)
                sale_nav = _nav(session, policy, item, sale, sale_batch, latest[1], now)
                audit = ledger_audit._audit_shadow_ledger(item["scenario_id"], state, now)
                matches = [
                    row for row in audit["batches"] if row["buy_order_id"] == buy["order_id"]
                ]
                if len(matches) != 1 or matches[0]["status"] != "completed":
                    raise ValueError("shadow FIFO or payment audit incomplete")
                amounts = accounting._accounting(state, matches[0], buy, sale)
                after = _instant(session.clock())
                if (
                    after < now
                    or _implementation is not _LOADED_IMPLEMENTATION
                    or _implementation() != audit_implementation
                    or execution._implementation() != implementation
                    or _accounting_identity() != accounting_implementation
                    or bindings.read_binding(session, binding_id).get("event") != bound["event"]
                    or execution._saved_order(session, db, binding_id, bound, item, after) != saved
                    or execution._records(session, after)[0].get(intent["event_id"]) != intent
                    or versions._validate_chain(session.ledger) != latest
                    or uncertainty_key in execution._UNCERTAIN
                    or exit_checks.verify_order_nav(
                        session,
                        policy,
                        item,
                        buy,
                        entry_batch=terms["entry_batch"],
                        current_batch=terms["current_batch"],
                        now=_instant(sale["submitted_at"]),
                    )
                    != preconditions
                    or _nav(session, policy, item, buy, terms["entry_batch"], latest[1], after)
                    != entry_nav
                    or _nav(session, policy, item, sale, sale_batch, latest[1], after) != sale_nav
                ):
                    raise ValueError("shadow audit evidence changed")
                check()
                db.rollback()
                if db.execute("PRAGMA data_version").fetchone()[0] != version:
                    raise ValueError("shadow account changed during audit")
                profit = Decimal(amounts["net_profit"])
                return {
                    **common,
                    "status": "observed",
                    "reason": None,
                    "label": {
                        "net_profit_exact": str(profit),
                        "profitable": profit > 0 if profit else None,
                        "outcome": "profit" if profit > 0 else "loss" if profit < 0 else "zero",
                        "delayed": terms["delayed"],
                    },
                    "accounting": amounts,
                    "entry_nav": entry_nav,
                    "sale_nav": sale_nav,
                    "exit_preconditions": preconditions,
                    "observation_time": after.isoformat(),
                    "training_eligible": False,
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
            "reason": "audit_evidence_unavailable",
            "detail": str(exc),
        }


_LOADED_IMPLEMENTATION = _implementation
