# 功能概述：核验卖出建议的持有对照在固定期限前的退出条件。
# 代码库关系：复用事前对照证明、基金日历、PaperStore 和净值版本批次。
# 输入输出与副作用：只读检查，卖出申请和到账净利由后续事务及审计处理。

import hashlib
import importlib
import sqlite3
import types
from contextlib import closing
from decimal import Decimal
from pathlib import Path

from . import main_strategy_policy as account_identity
from . import paired_portfolio_protocol as directories
from . import provisional_paired_refresh as nav_batches
from . import shadow_advice_horizon_binding as bindings
from . import shadow_advice_horizon_control as controls
from . import shadow_advice_horizon_execution as execution
from . import shadow_advice_horizon_protocol as protocols
from . import shadow_advice_horizon_schedule as schedules
from . import versioned_nav_store as versions
from .paper import PaperStore, _close, _instant

_SOURCE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _implementation():
    raw = Path(__file__).read_bytes()
    if hashlib.sha256(raw).hexdigest() != _SOURCE:
        raise ValueError("holding control check source changed")
    code = compile(raw, __file__, "exec")
    for name in ("_implementation", "_holding", "inspect_control_exit"):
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
            raise ValueError("holding control check loaded code changed")
    for module, name in (
        (controls, "shadow_advice_horizon_control"),
        (execution, "shadow_advice_horizon_execution"),
        (bindings, "shadow_advice_horizon_binding"),
        (protocols, "shadow_advice_horizon_protocol"),
        (schedules, "shadow_advice_horizon_schedule"),
        (nav_batches, "provisional_paired_refresh"),
        (versions, "versioned_nav_store"),
        (account_identity, "main_strategy_policy"),
        (directories, "paired_portfolio_protocol"),
    ):
        if module is not importlib.import_module(f"fund_research.{name}"):
            raise ValueError("holding control check dependency binding changed")
    paper = importlib.import_module("fund_research.paper")
    if (
        PaperStore is not paper.PaperStore
        or _instant is not paper._instant
        or _close is not paper._close
        or Decimal is not importlib.import_module("decimal").Decimal
    ):
        raise ValueError("holding control check primitive binding changed")
    control_code = compile(Path(controls.__file__).read_bytes(), controls.__file__, "exec")
    for name in ("_implementation", "_read_existing", "_records"):
        found = [
            value
            for value in control_code.co_consts
            if isinstance(value, types.CodeType) and value.co_name == name
        ]
        actual = getattr(controls, name)
        if (
            len(found) != 1
            or getattr(actual, "__code__", None) != found[0]
            or getattr(actual, "__globals__", None) is not vars(controls)
        ):
            raise ValueError("holding control loaded verifier changed")
    return {
        "module_sha256": _SOURCE,
        "control": controls._implementation(),
        "execution": execution._implementation(),
    }


def _holding(state, item, control_id):
    """核对假设初始份额、成本、静态规则与现金守恒。"""
    assumption = item["sell_assumption"]
    initial = state["initial_holding"]
    lots = state["lots"]
    if (
        state["account_id"] != control_id
        or state["name"] != control_id
        or state["policy"]
        != {"kind": "shadow", "distribution_mode": assumption.get("distribution_mode")}
        or state["orders"]
        or len(lots) != 1
        or state.get("cash_dividends")
        or initial["initial_holding_id"] != control_id
        or initial["fund_code"] != item["fund_code"]
        or any(
            str(initial[key]) != str(assumption[key])
            for key in ("units", "cost", "confirm_date", "available_date", "nav_source")
        )
        or str(initial["nav"]) != str(assumption["nav_observation"]["nav"])
        or initial["nav_date"] != assumption["nav_observation"]["nav_date"]
        or _instant(initial["observed_at"])
        != _instant(assumption["nav_observation"]["observed_at"])
        or Decimal(state["initial_cash"]) != Decimal(initial["cost"])
        or Decimal(state["cash"]) != 0
        or Decimal(state["fees_paid"]) != 0
    ):
        raise ValueError("holding control assumption or account changed")
    lot = lots[0]
    if (
        lot.get("initial_holding_id") != control_id
        or lot.get("fund_code") != item["fund_code"]
        or Decimal(lot["units"]) != Decimal(initial["units"])
        or Decimal(lot["initial_units_exact"]) != Decimal(initial["units"])
        or Decimal(lot["initial_cost_exact"]) != Decimal(initial["cost"])
        or Decimal(lot["cost_remaining_exact"]) != Decimal(initial["cost"])
        or lot["confirm_date"] != initial["confirm_date"]
        or lot["available_date"] != initial["available_date"]
    ):
        raise ValueError("holding control lot or cost changed")
    return {
        "units_exact": initial["units"],
        "cost_exact": initial["cost"],
        "available_date": initial["available_date"],
    }


def inspect_control_exit(session, binding_id, *, current_batch, redemption_status=None):
    """只读检查到期对照持仓及当日可用净值。"""
    if redemption_status not in {None, "open", "closed", "unknown"}:
        raise ValueError("invalid redemption status")
    common = {
        "binding_id": binding_id,
        "scope": "local_shadow_assumed_holding",
        "execution_authorized": False,
        "main_account_win_rate": "excluded",
        "independent_time_authentication": "unknown",
        "corporate_action_coverage": "unknown",
    }
    try:
        if _implementation is not _LOADED_IMPLEMENTATION:
            raise ValueError("holding control check verifier changed")
        implementation = _implementation()
        timing = schedules.schedule(session, binding_id)
        if timing["status"] != "scheduled":
            raise ValueError("holding control schedule unavailable")
        if timing["action"] != "sell":
            return {**common, "status": "waiting", "reason": "sell_advice_required"}
        if timing["phase"] != "submission_window":
            return {**common, "status": "waiting", "reason": timing["phase"]}
        if redemption_status in {"closed", "unknown"}:
            return {**common, "status": "waiting", "reason": f"redemption_{redemption_status}"}
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            uncertainty_key = (str(session.ledger.root.absolute()), binding_id)
            if uncertainty_key in controls._UNCERTAIN:
                raise ValueError("holding control observation remains uncertain")
            bound = bindings.read_binding(session, binding_id)
            if bound["status"] != "ready":
                raise ValueError("holding control binding unavailable")
            item = bound["event"]["identity"]["binding"]
            plan = protocols.read_historical_protocol(session, item["protocol_id"])
            if plan["status"] != "ready":
                raise ValueError("holding control protocol unavailable")
            policy = protocols._policy(plan["event"]["identity"]["policy"])
            rules = policy.funds[item["fund_code"]].rules
            if not rules.redemption_allowed:
                return {**common, "status": "waiting", "reason": "redemption_closed"}
            control_id = controls.shadow_module.holding_control_identity(
                item["scenario_id"], binding_id
            )
            path = session.root / "shadow.sqlite3"
            stat = path.stat()
            if path.is_symlink() or (stat.st_dev, stat.st_ino) != (
                item["shadow_device"],
                item["shadow_inode"],
            ):
                raise ValueError("holding control database changed")
            with closing(
                sqlite3.connect(
                    path.resolve().as_uri() + "?mode=ro", uri=True, isolation_level=None
                )
            ) as db:
                version = db.execute("PRAGMA data_version").fetchone()[0]
                db.execute("BEGIN")
                account_identity._connection_identity(db, path, stat)
                proof = controls._read_existing(session, db, bound, control_id, now)
                if proof["status"] != "created":
                    raise ValueError("holding control creation proof unavailable")
                state = PaperStore._load(db, control_id)
                holding = _holding(state, item, control_id)
                if holding["available_date"] > now.astimezone(protocols._ZONE).date().isoformat():
                    return {**common, "status": "waiting", "reason": "redemption_not_available"}
                batch = nav_batches._read_batch(session, current_batch, policy.funds, now)
                coverage = batch[2].get(item["fund_code"], {})
                day = now.astimezone(protocols._ZONE).date()
                if (
                    coverage.get("status") != "available"
                    or coverage.get("nav_date") != day.isoformat()
                    or _instant(coverage["observed_at"]) < _close(day)
                    or _instant(batch[0]["assembled_at"]).astimezone(protocols._ZONE).date() != day
                ):
                    return {**common, "status": "waiting", "reason": "current_nav_unavailable"}
                chain = versions._validate_chain(session.ledger)
                latest = chain[1].get((item["fund_code"], day.isoformat()))
                if (
                    latest is None
                    or Decimal(str(latest["unit_nav"])) != Decimal(str(coverage["nav"]))
                    or latest["version_id"] != batch[3][item["fund_code"]]["version_id"]
                ):
                    raise ValueError("holding control current NAV version changed")
                after = _instant(session.clock())
                rebound = bindings.read_binding(session, binding_id)
                after_local = after.astimezone(protocols._ZONE)
                if (
                    after < now
                    or after_local.date() != day
                    or after_local.time().replace(tzinfo=None) >= policy.exit_submission_cutoff
                    or rebound.get("event") != bound["event"]
                    or controls._read_existing(session, db, bound, control_id, after) != proof
                    or nav_batches._read_batch(session, current_batch, policy.funds, after) != batch
                    or versions._validate_chain(session.ledger) != chain
                    or uncertainty_key in controls._UNCERTAIN
                    or _implementation is not _LOADED_IMPLEMENTATION
                    or _implementation() != implementation
                ):
                    raise ValueError("holding control exit evidence changed")
                check()
                db.rollback()
                if db.execute("PRAGMA data_version").fetchone()[0] != version:
                    raise ValueError("holding control account changed during read")
                return {
                    **common,
                    "status": "ready_for_transaction_check",
                    "reason": None,
                    "control_id": control_id,
                    "holding": holding,
                    "schedule": timing,
                    "current_provenance": batch[3][item["fund_code"]],
                }
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, sqlite3.Error) as exc:
        return {
            **common,
            "status": "unknown",
            "reason": "holding_control_evidence_unavailable",
            "detail": str(exc),
        }


_LOADED_IMPLEMENTATION = _implementation
