# 功能概述：为买入建议的独立影子账户提交固定期限退出申请。
# 代码库关系：复用退出检查、PaperStore 事务、事件写后证明及已冻结协议。
# 输入输出与副作用：只在影子库登记卖出建议和订单；到账由既有刷新流程处理。
# 运行边界：仅处理已登记建议，独立时间和来源认证保持未知。

import hashlib
import importlib
import json
import sqlite3
import types
from contextlib import closing
from datetime import datetime
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from pathlib import Path

from . import forward_cycle_registry as cycles
from . import local_event_proofs as proofs
from . import main_strategy_policy as account_identity
from . import paired_portfolio_protocol as directories
from . import shadow_advice_horizon_binding as bindings
from . import shadow_advice_horizon_exit_check as checks
from . import shadow_advice_horizon_protocol as protocols
from .paper import AdviceIntent, PaperStore, _instant

_EVENTS = "shadow_advice_horizon_exit_intents"
_OBSERVATIONS = "shadow_advice_horizon_exit_intent_observations"
_FINALS = "shadow_advice_horizon_exit_intent_finals"
_ORDERS = "shadow_advice_horizon_exit_orders"
_ORDER_OBSERVATIONS = "shadow_advice_horizon_exit_order_observations"
_ORDER_FINALS = "shadow_advice_horizon_exit_order_finals"
_SOURCE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
_CHECK_SOURCE = hashlib.sha256(Path(checks.__file__).read_bytes()).hexdigest()
_IDENTITY = account_identity._function_identity
_CHECK_ID = _IDENTITY(checks.inspect_exit)
_PAPER_FUNCS = {
    name: _IDENTITY(getattr(PaperStore, name))
    for name in ("_record_advice_batch_tx", "_submit_order_tx", "_resolve_advice_tx", "_save")
}
_UNCERTAIN = set()
_FUNCTIONS = {
    "shadow_advice_horizon_binding": ("_source", "_records", "_linked", "read_binding"),
    "shadow_advice_horizon_protocol": (
        "_source",
        "_records",
        "_policy",
        "read_historical_protocol",
    ),
    "shadow_advice_horizon_exit_check": ("inspect_exit", "verify_order_nav"),
    "shadow_counterfactual_audit": ("precheck_entry_state",),
    "ledger_net_audit": (
        "_number",
        "_order_rules",
        "_order_times",
        "_check_open_buy",
        "_check_fund",
        "_dividends",
        "_audit_shadow_ledger",
        "_audit_ledger",
    ),
    "provisional_paired_refresh": ("_read_batch",),
    "versioned_nav_store": ("_hash", "_validate_chain"),
    "trusted_model_bytes": ("read_bytes",),
    "provisional_paired_store": ("_read_json",),
    "ledger": ("validate_history",),
    "lot_feedback": ("lot_feedback",),
    "trade_success": ("_pending_payment",),
    "live": ("LiveSession._paper_history",),
    "shadow_advice_horizon_schedule": ("schedule",),
    "paper": (
        "_close",
        "_instant",
        "_offset",
        "PaperStore._record_advice_batch_tx",
        "PaperStore._submit_order_tx",
        "PaperStore._resolve_advice_tx",
        "PaperStore._save",
    ),
    "local_event_proofs": ("_save", "_records", "_sync"),
}


def _implementation():
    raw = Path(__file__).read_bytes()
    if (
        hashlib.sha256(raw).hexdigest() != _SOURCE
        or account_identity._function_identity is not _IDENTITY
        or hashlib.sha256(Path(checks.__file__).read_bytes()).hexdigest() != _CHECK_SOURCE
        or _IDENTITY(checks.inspect_exit) != _CHECK_ID
        or {name: _IDENTITY(getattr(PaperStore, name)) for name in _PAPER_FUNCS} != _PAPER_FUNCS
    ):
        raise ValueError("shadow exit implementation unavailable")
    compiled = compile(raw, __file__, "exec")
    for name in (
        "_implementation",
        "_no_triggers",
        "_stable",
        "_records",
        "_saved_order",
        "_submit_exit",
        "submit_exit",
    ):
        matches = [
            value
            for value in compiled.co_consts
            if isinstance(value, types.CodeType) and value.co_name == name
        ]
        if (
            len(matches) != 1
            or getattr(globals()[name], "__code__", None) != matches[0]
            or getattr(globals()[name], "__globals__", None) is not globals()
        ):
            raise ValueError("shadow exit loaded implementation changed")
    accounting = importlib.import_module("fund_research.shadow_counterfactual_audit")
    audit = importlib.import_module("fund_research.ledger_net_audit")
    nav = importlib.import_module("fund_research.provisional_paired_refresh")
    versions = importlib.import_module("fund_research.versioned_nav_store")
    schedule = importlib.import_module("fund_research.shadow_advice_horizon_schedule")
    paper = importlib.import_module("fund_research.paper")
    ledger = importlib.import_module("fund_research.ledger")
    trusted = importlib.import_module("fund_research.trusted_model_bytes")
    paired = importlib.import_module("fund_research.provisional_paired_store")
    live = importlib.import_module("fund_research.live")
    feedback = importlib.import_module("fund_research.lot_feedback")
    success = importlib.import_module("fund_research.trade_success")
    if (
        checks.accounting is not accounting
        or accounting.ledger_audit is not audit
        or checks.nav_batches is not nav
        or checks.versions is not versions
        or checks.schedules is not schedule
        or checks.bindings is not bindings
        or checks.protocols is not protocols
        or checks.PaperStore is not paper.PaperStore
        or checks.Decimal is not Decimal
        or checks._instant is not paper._instant
        or checks._close is not paper._close
        or accounting._instant is not paper._instant
        or accounting.FundRules is not paper.FundRules
        or PaperStore is not paper.PaperStore
        or AdviceIntent is not paper.AdviceIntent
        or _instant is not paper._instant
        or accounting.Decimal is not Decimal
        or accounting.localcontext is not localcontext
        or accounting.ALLOCATION_CONTEXT is not paper.ALLOCATION_CONTEXT
        or audit.Decimal is not Decimal
        or audit.localcontext is not localcontext
        or audit.ALLOCATION_CONTEXT is not paper.ALLOCATION_CONTEXT
        or audit.FundRules is not paper.FundRules
        or audit.PaperStore is not paper.PaperStore
        or audit._instant is not paper._instant
        or audit._close is not paper._close
        or audit._day is not paper._day
        or audit._offset is not paper._offset
        or audit.lot_feedback is not feedback.lot_feedback
        or audit._pending_payment is not success._pending_payment
        or nav.versions is not versions
        or nav.Decimal is not Decimal
        or nav.trusted_model_bytes is not trusted
        or nav.paired is not paired
        or nav.validate_history is not ledger.validate_history
        or nav.LiveSession is not live.LiveSession
        or nav._instant is not paper._instant
        or versions.directories is not directories
        or versions.Decimal is not Decimal
        or versions._instant is not paper._instant
        or paper.ALLOCATION_CONTEXT.prec != 28
        or paper.ALLOCATION_CONTEXT.rounding != ROUND_HALF_EVEN
    ):
        raise ValueError("shadow exit dependency binding changed")
    loaded = {}
    for module_name, names in _FUNCTIONS.items():
        module = importlib.import_module(f"fund_research.{module_name}")
        source = Path(module.__file__).read_bytes()
        compiled_module = compile(source, module.__file__, "exec")
        for qualified in names:
            obj, code = module, compiled_module
            for part in qualified.split("."):
                found = [
                    value
                    for value in code.co_consts
                    if isinstance(value, types.CodeType) and value.co_name == part
                ]
                if len(found) != 1:
                    raise ValueError("shadow exit dependency unavailable")
                obj, code = getattr(obj, part, None), found[0]
            if getattr(obj, "__code__", None) != code or getattr(
                obj, "__globals__", None
            ) is not vars(module):
                raise ValueError("shadow exit loaded dependency differs from source")
            loaded[f"{module_name}.{qualified}"] = _IDENTITY(obj)
        loaded[f"{module_name}.source_sha256"] = hashlib.sha256(source).hexdigest()
    return {
        "module_sha256": _SOURCE,
        "precheck_sha256": _CHECK_SOURCE,
        "precheck_function": _CHECK_ID,
        "paper_functions": _PAPER_FUNCS,
        "loaded_dependencies": loaded,
        "binding": bindings._source(),
        "protocol": protocols._source(),
    }


def _stable(check):
    """比较资金、净值和退出窗口，观察时刻由每次调用单独检查。"""
    check = json.loads(json.dumps(check, sort_keys=True))
    check.get("schedule", {}).pop("observed_at", None)
    return check


def _no_triggers(db):
    """拒绝能够改写申请、账户或场景的 SQLite 触发器。"""
    for table in ("sqlite_master", "sqlite_temp_master"):
        if db.execute(
            f"SELECT 1 FROM {table} WHERE type='trigger' AND tbl_name IN ('accounts','requests','scenarios') LIMIT 1"
        ).fetchone():
            raise ValueError("shadow order database trigger unavailable")


def _records(session, now, *, order=False):
    names = (
        (_ORDERS, _ORDER_OBSERVATIONS, _ORDER_FINALS)
        if order
        else (_EVENTS, _OBSERVATIONS, _FINALS)
    )
    return proofs._records(session.ledger, now, *names)


def _saved_order(session, db, binding_id, binding, item, now):
    """恢复已完成写后证明的订单；不为中断补写观察。"""
    if _implementation is not _LOADED_IMPLEMENTATION:
        return {"status": "unknown", "reason": "exit_verifier_binding_changed"}
    intents, intent_observations, intent_finals = _records(session, now)
    orders, observations, finals = _records(session, now, order=True)
    matches = [
        value for value in orders.values() if value["identity"].get("binding_id") == binding_id
    ]
    if len(matches) != 1:
        return {"status": "unknown", "reason": "order_proof_unavailable"}
    event = matches[0]
    identity = event["identity"]
    candidates = [
        value
        for value in intents.values()
        if value["event_sha256"] == identity.get("intent_sha256")
    ]
    intent = candidates[0] if len(candidates) == 1 else None
    if (
        event["event_id"] not in observations
        or event["event_id"] not in finals
        or len(candidates) != 1
        or candidates[0]["event_id"] not in intent_observations
        or candidates[0]["event_id"] not in intent_finals
        or intent["identity"]["binding_id"] != binding_id
        or intent["identity"]["binding_sha256"] != binding["event"]["event_sha256"]
        or intent["identity"]["entry_order_id"] != item["order_id"]
        or intent["identity"]["implementation"] != identity.get("implementation")
        or not protocols.historical_implementation_matches(
            session,
            binding,
            identity.get("implementation"),
            _implementation(),
            intent["identity"].get("implementation_contract"),
            "shadow_advice_horizon_execution",
        )
    ):
        return {"status": "unknown", "reason": "order_proof_incomplete"}
    request_id = f"horizon-exit:{binding_id}"
    request = db.execute(
        "SELECT payload,order_id FROM requests WHERE account=? AND request=?",
        (item["scenario_id"], request_id),
    ).fetchone()
    state = PaperStore._load(db, item["scenario_id"])
    matching = [value for value in state["orders"] if value["order_id"] == identity.get("order_id")]
    advice = [value for value in state["advices"] if value["intent"]["request_id"] == request_id]
    if request is None or len(matching) != 1 or request[1] != identity["order_id"]:
        return {"status": "unknown", "reason": "order_or_request_missing"}
    actual = matching[0]
    payload = json.loads(request[0])
    fixed = identity["order"]
    keys = (
        "order_id",
        "fund_code",
        "side",
        "execution_date",
        "rules",
        "units",
        "amount",
        "prediction_id",
        "submitted_at",
    )
    if (
        request[0] != json.dumps(payload, sort_keys=True)
        or any(actual.get(key) != fixed.get(key) for key in keys)
        or any(
            payload.get(key) != fixed.get(key)
            for key in keys
            if key not in {"order_id", "submitted_at"}
        )
        or fixed["fund_code"] != item["fund_code"]
        or fixed["side"] != "sell"
        or fixed["prediction_id"] != item["prediction_id"]
        or fixed["execution_date"] != intent["identity"]["target_date"]
        or fixed["units"] != intent["identity"]["units"]
        or len(advice) != 1
        or advice[0]["status"] != "submitted"
        or (advice[0].get("result") or {}).get("order_id") != fixed["order_id"]
        or advice[0]["intent"]["fund_code"] != fixed["fund_code"]
        or advice[0]["intent"]["prediction_id"] != fixed["prediction_id"]
        or advice[0]["intent"]["action"] != "sell"
        or advice[0]["intent"]["execution_date"] != fixed["execution_date"]
        or advice[0]["intent"]["probability"] != item["probability"]
        or _instant(advice[0]["intent"]["deadline"])
        != _instant(intent["identity"]["decision"]["deadline"])
    ):
        return {"status": "unknown", "reason": "order_or_request_changed"}
    sync = [
        value
        for value in session.ledger._read(_FINALS + "_sync_observations")
        if value["event_id"] == intent["event_id"]
    ]
    if len(sync) != 1 or _instant(fixed["submitted_at"]) <= _instant(sync[0]["observed_at"]):
        return {"status": "unknown", "reason": "order_timing_unavailable"}
    return {
        "status": "submitted",
        "created": False,
        "order_id": fixed["order_id"],
        "order_state_observation": {"value": actual["status"], "authentication": "unverified"},
        "paid_net_profit": "unknown",
        "exit_prerequisite_revalidation": "not_checked_on_recovery",
        "source_authentication": "unknown",
        "final_observation_durability_authentication": "unknown",
        "completion_event": event,
    }


def _submit_exit(session, binding_id, *, entry_batch, current_batch, redemption_status=None):
    """在受控本机影子账户提交退出，已有请求只读恢复。"""
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check_root:
        if _implementation is not _LOADED_IMPLEMENTATION:
            return {"status": "unknown", "reason": "exit_verifier_binding_changed"}
        key = (str(session.ledger.root.absolute()), binding_id)
        if key in _UNCERTAIN:
            return {
                "status": "unknown",
                "reason": "in_process_exit_observation_uncertain",
                "final_observation_durability_authentication": "unknown",
            }
        _implementation()
        binding = bindings.read_binding(session, binding_id)
        if binding["status"] != "ready":
            return {"status": "unknown", "reason": "binding_unavailable"}
        item = binding["event"]["identity"]["binding"]
        if item["action"] != "buy":
            return {"status": "waiting", "reason": "sell_control_account_required"}
        path = session.root / "shadow.sqlite3"
        stat = path.stat()
        if path.is_symlink() or (stat.st_dev, stat.st_ino) != (
            item["shadow_device"],
            item["shadow_inode"],
        ):
            return {"status": "unknown", "reason": "shadow_store_changed"}
        main_path, main_stat = cycles._paper_path(session.paper)
        with (
            closing(session.paper._connect()) as main,
            closing(
                sqlite3.connect(
                    path.resolve().as_uri() + "?mode=rw", uri=True, isolation_level=None
                )
            ) as db,
        ):
            main.execute("BEGIN IMMEDIATE")
            db.execute("BEGIN IMMEDIATE")
            try:
                account_identity._connection_identity(main, main_path, main_stat)
                account_identity._connection_identity(db, path, stat)
                _no_triggers(db)
                now = _instant(session.clock())
                prior = db.execute(
                    "SELECT order_id FROM requests WHERE account=? AND request=?",
                    (item["scenario_id"], f"horizon-exit:{binding_id}"),
                ).fetchone()
                if prior:
                    return _saved_order(session, db, binding_id, binding, item, now)
                intents = _records(session, now)[0]
                if any(
                    value["identity"].get("binding_id") == binding_id for value in intents.values()
                ):
                    return {"status": "unknown", "reason": "exit_intent_incomplete"}
                current = checks.inspect_exit(
                    session,
                    binding_id,
                    entry_batch=entry_batch,
                    current_batch=current_batch,
                    redemption_status=redemption_status,
                )
                if current["status"] != "ready_for_transaction_check":
                    return {"status": current["status"], "reason": current["reason"]}
                plan = protocols.read_historical_protocol(session, item["protocol_id"])
                policy = protocols._policy(plan["event"]["identity"]["policy"])
                fund = policy.funds[item["fund_code"]]
                local = _instant(session.clock()).astimezone(protocols._ZONE)
                deadline = datetime.combine(
                    local.date(), policy.exit_submission_cutoff, protocols._ZONE
                )
                implementation = _implementation()
                implementation_contract = protocols.implementation_proof.freeze_implementation(
                    session, plan, implementation, "shadow_advice_horizon_execution"
                )
                identity = {
                    "policy_id": binding_id,
                    "fund_code": item["fund_code"],
                    "target_date": current["schedule"]["possible_execution_date"],
                    "decision": {
                        "observed_at": now.isoformat(),
                        "deadline": _instant(deadline).isoformat(),
                    },
                    "binding_id": binding_id,
                    "binding_sha256": binding["event"]["event_sha256"],
                    "entry_order_id": item["order_id"],
                    "units": current["entry"]["units_exact"],
                    "planned_exit_date": current["schedule"]["planned_exit_date"],
                    "delayed": current["schedule"]["would_be_delayed"],
                    "entry_batch": entry_batch,
                    "current_batch": current_batch,
                    "implementation": implementation,
                }
                if implementation_contract is not None:
                    identity["implementation_contract"] = implementation_contract

                def validate():
                    if _implementation is not _LOADED_IMPLEMENTATION:
                        raise ValueError("shadow exit verifier binding changed")
                    if path.is_symlink() or (path.stat().st_dev, path.stat().st_ino) != (
                        stat.st_dev,
                        stat.st_ino,
                    ):
                        raise ValueError("shadow exit store changed")
                    if _implementation() != implementation or _instant(session.clock()) >= _instant(
                        deadline
                    ):
                        raise ValueError("shadow exit method or timing changed")
                    again = checks.inspect_exit(
                        session,
                        binding_id,
                        entry_batch=entry_batch,
                        current_batch=current_batch,
                        redemption_status=redemption_status,
                    )
                    if _stable(again) != _stable(current):
                        raise ValueError("shadow exit prerequisites changed")
                    account_identity._connection_identity(main, main_path, main_stat)
                    account_identity._connection_identity(db, path, stat)
                    _no_triggers(db)
                    check_root()

                intent_proof = proofs._save(
                    session,
                    _EVENTS,
                    _OBSERVATIONS,
                    _FINALS,
                    identity,
                    deadline,
                    check_root,
                    validate,
                )
                if intent_proof["status"] != "observed":
                    return {"status": "unknown", "reason": "exit_intent_incomplete"}
                if _instant(session.clock()) <= _instant(
                    intent_proof["final_sync_observation"]["observed_at"]
                ):
                    return {"status": "unknown", "reason": "exit_order_time_not_after_intent"}
                state = PaperStore._load(db, item["scenario_id"])
                advice = [
                    value
                    for value in state["advices"]
                    if value["intent"]["request_id"] == item["scenario_id"]
                ]
                if len(advice) != 1:
                    raise ValueError("entry advice unavailable")
                request_id = f"horizon-exit:{binding_id}"
                request = AdviceIntent(
                    request_id=request_id,
                    fund_code=item["fund_code"],
                    prediction_id=item["prediction_id"],
                    execution_date=identity["target_date"],
                    deadline=deadline,
                    probability=item["probability"],
                    action="sell",
                )
                store = object.__new__(PaperStore)
                store.path, store.clock = str(path), session.clock
                store._record_advice_batch_tx(db, item["scenario_id"], [request])
                order = store._submit_order_tx(
                    db,
                    item["scenario_id"],
                    request_id,
                    item["fund_code"],
                    "sell",
                    request.execution_date,
                    fund.rules,
                    units=identity["units"],
                    prediction_id=item["prediction_id"],
                )
                store._resolve_advice_tx(
                    db,
                    item["scenario_id"],
                    request_id,
                    status="submitted",
                    reason="fixed_horizon_exit",
                    order_id=order["order_id"],
                )
                if _instant(order["submitted_at"]) <= _instant(
                    intent_proof["final_sync_observation"]["observed_at"]
                ):
                    raise ValueError("exit order predates intent proof")
                validate()
                db.commit()
                db.execute("BEGIN IMMEDIATE")
                order_identity = {
                    "policy_id": binding_id,
                    "fund_code": item["fund_code"],
                    "target_date": identity["target_date"],
                    "decision": {
                        "observed_at": order["submitted_at"],
                        "deadline": _instant(deadline).isoformat(),
                    },
                    "binding_id": binding_id,
                    "intent_sha256": intent_proof["event"]["event_sha256"],
                    "order_id": order["order_id"],
                    "order": order,
                    "implementation": implementation,
                }

                def validate_order():
                    if _implementation is not _LOADED_IMPLEMENTATION:
                        raise ValueError("shadow exit verifier binding changed")
                    _no_triggers(db)
                    state_after = PaperStore._load(db, item["scenario_id"])
                    actual = [
                        value
                        for value in state_after["orders"]
                        if value["order_id"] == order["order_id"]
                    ]
                    advice_after = [
                        value
                        for value in state_after["advices"]
                        if value["intent"]["request_id"] == request_id
                    ]
                    row = db.execute(
                        "SELECT payload,order_id FROM requests WHERE account=? AND request=?",
                        (item["scenario_id"], request_id),
                    ).fetchone()
                    payload = json.loads(row[0]) if row else {}
                    payload_keys = (
                        "fund_code",
                        "side",
                        "execution_date",
                        "rules",
                        "amount",
                        "units",
                        "prediction_id",
                    )
                    initial_order = next(
                        value for value in state["orders"] if value["order_id"] == item["order_id"]
                    )
                    initial_after = [
                        value
                        for value in state_after["orders"]
                        if value["order_id"] == item["order_id"]
                    ]
                    raw_nav = checks.verify_order_nav(
                        session,
                        policy,
                        item,
                        initial_order,
                        entry_batch=entry_batch,
                        current_batch=current_batch,
                        now=_instant(session.clock()),
                    )
                    rebound = bindings.read_binding(session, binding_id)
                    replanned = protocols.read_historical_protocol(session, item["protocol_id"])
                    if (
                        actual != [order]
                        or rebound.get("status") != "ready"
                        or any(
                            rebound.get(name) != binding.get(name)
                            for name in ("event", "observation", "final", "final_sync_observation")
                        )
                        or replanned.get("status") != "ready"
                        or any(
                            replanned.get(name) != plan.get(name)
                            for name in ("event", "observation", "final", "final_sync_observation")
                        )
                        or initial_after != [initial_order]
                        or any(
                            state_after.get(field) != state.get(field)
                            for field in (
                                "cash",
                                "fees_paid",
                                "lots",
                                "cash_dividends",
                                "initial_cash",
                            )
                        )
                        or raw_nav["entry_provenance"] != current["entry_provenance"]
                        or raw_nav["current_provenance"] != current["current_provenance"]
                        or len(advice_after) != 1
                        or advice_after[0]["status"] != "submitted"
                        or (advice_after[0].get("result") or {}).get("order_id")
                        != order["order_id"]
                        or row is None
                        or row[1] != order["order_id"]
                        or row[0] != json.dumps(payload, sort_keys=True)
                        or any(payload.get(key) != order.get(key) for key in payload_keys)
                        or _instant(session.clock()) >= _instant(deadline)
                        or _implementation() != implementation
                    ):
                        raise ValueError("exit order observation unavailable")
                    check_root()

                try:
                    receipt = proofs._save(
                        session,
                        _ORDERS,
                        _ORDER_OBSERVATIONS,
                        _ORDER_FINALS,
                        order_identity,
                        deadline,
                        check_root,
                        validate_order,
                    )
                except (
                    OSError,
                    ValueError,
                    KeyError,
                    TypeError,
                    sqlite3.Error,
                    RuntimeError,
                ) as exc:
                    _UNCERTAIN.add(key)
                    return {
                        "status": "unknown",
                        "reason": "exit_order_observation_failed",
                        "detail": f"{type(exc).__name__}: {exc}",
                        "final_observation_durability_authentication": "unknown",
                    }
                except BaseException:
                    _UNCERTAIN.add(key)
                    raise
                if receipt["status"] != "observed":
                    _UNCERTAIN.add(key)
                    return {"status": "unknown", "reason": "exit_order_observation_incomplete"}
                return {
                    "status": "submitted",
                    "created": True,
                    "order_id": order["order_id"],
                    "order_state_observation": {
                        "value": order["status"],
                        "authentication": "unverified",
                    },
                    "paid_net_profit": "unknown",
                    "exit_prerequisite_revalidation": "matched_before_commit",
                    "source_authentication": "unknown",
                    "final_observation_durability_authentication": "unknown",
                    "completion_event": receipt["event"],
                }
            finally:
                db.rollback()
                main.rollback()


def submit_exit(session, binding_id, *, entry_batch, current_batch, redemption_status=None):
    """提交经核验的已登记买入建议退出，异常状态保留 unknown。"""
    try:
        return _submit_exit(
            session,
            binding_id,
            entry_batch=entry_batch,
            current_batch=current_batch,
            redemption_status=redemption_status,
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError, sqlite3.Error) as exc:
        return {"status": "unknown", "reason": "exit_execution_unavailable", "detail": str(exc)}


_LOADED_IMPLEMENTATION = _implementation
