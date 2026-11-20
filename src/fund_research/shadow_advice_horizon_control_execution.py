# 功能概述：为事前建立的卖出建议持有对照提交固定期限退出。
# 代码库关系：复用对照检查、PaperStore 原子建议订单及本地写后证明。
# 输入输出与副作用：仅修改指定影子对照账户，成交及到账交由既有刷新处理。
# 运行边界：仅处理已登记的对照账户，独立时间和来源认证保持未知。

import hashlib
import importlib
import sqlite3
import types
from contextlib import closing
from datetime import datetime
from pathlib import Path

from . import forward_cycle_registry as cycles
from . import local_event_proofs as proofs
from . import main_strategy_policy as account_identity
from . import paired_portfolio_protocol as directories
from . import provisional_paired_refresh as nav_batches
from . import shadow_advice_horizon_binding as bindings
from . import shadow_advice_horizon_control as controls
from . import shadow_advice_horizon_control_check as checks
from . import shadow_advice_horizon_execution as execution
from . import shadow_advice_horizon_protocol as protocols
from . import versioned_nav_store as versions
from .paper import AdviceIntent, PaperStore, _instant

_EVENTS = "shadow_advice_control_exit_intents"
_OBSERVATIONS = "shadow_advice_control_exit_intent_observations"
_FINALS = "shadow_advice_control_exit_intent_finals"
_ORDERS = "shadow_advice_control_exit_orders"
_ORDER_OBSERVATIONS = "shadow_advice_control_exit_order_observations"
_ORDER_FINALS = "shadow_advice_control_exit_order_finals"
_SOURCE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
_UNCERTAIN = set()


def _implementation():
    raw = Path(__file__).read_bytes()
    if hashlib.sha256(raw).hexdigest() != _SOURCE:
        raise ValueError("control exit source changed")
    for module, name in (
        (checks, "shadow_advice_horizon_control_check"),
        (controls, "shadow_advice_horizon_control"),
        (execution, "shadow_advice_horizon_execution"),
        (bindings, "shadow_advice_horizon_binding"),
        (protocols, "shadow_advice_horizon_protocol"),
        (versions, "versioned_nav_store"),
        (nav_batches, "provisional_paired_refresh"),
        (proofs, "local_event_proofs"),
        (cycles, "forward_cycle_registry"),
        (account_identity, "main_strategy_policy"),
        (directories, "paired_portfolio_protocol"),
    ):
        if module is not importlib.import_module(f"fund_research.{name}"):
            raise ValueError("control exit dependency binding changed")
    paper = importlib.import_module("fund_research.paper")
    if (
        PaperStore is not paper.PaperStore
        or AdviceIntent is not paper.AdviceIntent
        or _instant is not paper._instant
    ):
        raise ValueError("control exit paper binding changed")
    code = compile(raw, __file__, "exec")
    for name in (
        "_implementation",
        "_records",
        "_control_proof_snapshot",
        "_saved_order",
        "_submit_control_exit",
        "submit_control_exit",
    ):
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
            raise ValueError("control exit loaded code changed")
    source = Path(checks.__file__).read_bytes()
    compiled = compile(source, checks.__file__, "exec")
    for name in ("_implementation", "_holding", "inspect_control_exit"):
        found = [
            value
            for value in compiled.co_consts
            if isinstance(value, types.CodeType) and value.co_name == name
        ]
        actual = getattr(checks, name)
        if (
            len(found) != 1
            or getattr(actual, "__code__", None) != found[0]
            or getattr(actual, "__globals__", None) is not vars(checks)
        ):
            raise ValueError("control exit precheck loaded code changed")
    return {
        "module_sha256": _SOURCE,
        "control_check_sha256": hashlib.sha256(source).hexdigest(),
        "control_check": checks._implementation(),
        "order_core": execution._implementation(),
    }


def _records(session, now, *, order=False):
    names = (
        (_ORDERS, _ORDER_OBSERVATIONS, _ORDER_FINALS)
        if order
        else (_EVENTS, _OBSERVATIONS, _FINALS)
    )
    return proofs._records(session.ledger, now, *names)


def _control_proof_snapshot(session, proof, now):
    created, observed, final = controls._records(session, now, created=True)
    events, event_observed, event_final = controls._records(session, now)
    result = proof["event"]
    creation_id = result["event_id"]
    matches = [
        event
        for event in events.values()
        if event["event_sha256"] == result["identity"]["intent_sha256"]
    ]
    if len(matches) != 1 or created.get(creation_id) != result:
        raise ValueError("control creation proof changed")
    intent_id = matches[0]["event_id"]
    csync = [
        row
        for row in session.ledger._read(controls._CREATION_FINALS + "_sync_observations")
        if row["event_id"] == creation_id
    ]
    isync = [
        row
        for row in session.ledger._read(controls._FINALS + "_sync_observations")
        if row["event_id"] == intent_id
    ]
    if (
        creation_id not in observed
        or creation_id not in final
        or intent_id not in event_observed
        or intent_id not in event_final
        or len(csync) != 1
        or len(isync) != 1
    ):
        raise ValueError("control creation proof incomplete")
    return {
        "creation": result,
        "observation": observed[creation_id],
        "final": final[creation_id],
        "sync": csync[0],
        "intent": matches[0],
        "intent_observation": event_observed[intent_id],
        "intent_final": event_final[intent_id],
        "intent_sync": isync[0],
    }


def _saved_order(session, db, binding_id, bound, item, control_id, now):
    if _implementation is not _LOADED_IMPLEMENTATION:
        return {"status": "unknown", "reason": "control_exit_verifier_changed"}
    controls_proof = controls._read_existing(session, db, bound, control_id, now)
    if controls_proof["status"] != "created":
        return {"status": "unknown", "reason": "control_creation_proof_unavailable"}
    intents, intent_observations, intent_finals = _records(session, now)
    events, observations, finals = _records(session, now, order=True)
    found = [
        value for value in events.values() if value["identity"].get("binding_id") == binding_id
    ]
    if len(found) != 1:
        return {"status": "unknown", "reason": "control_exit_order_proof_unavailable"}
    event = found[0]
    identity = event["identity"]
    candidates = [
        value
        for value in intents.values()
        if value["event_sha256"] == identity.get("intent_sha256")
    ]
    if (
        event["event_id"] not in observations
        or event["event_id"] not in finals
        or len(candidates) != 1
        or candidates[0]["event_id"] not in intent_observations
        or candidates[0]["event_id"] not in intent_finals
        or candidates[0]["identity"]["binding_sha256"] != bound["event"]["event_sha256"]
        or candidates[0]["identity"]["control_event_sha256"]
        != controls_proof["event"]["event_sha256"]
        or candidates[0]["identity"]["implementation"] != identity["implementation"]
        or not protocols.historical_implementation_matches(
            session,
            bound,
            identity["implementation"],
            _implementation(),
            candidates[0]["identity"].get("implementation_contract"),
            "shadow_advice_horizon_control_execution",
        )
    ):
        return {"status": "unknown", "reason": "control_exit_order_proof_incomplete"}
    state = PaperStore._load(db, control_id)
    orders = [value for value in state["orders"] if value["order_id"] == identity["order_id"]]
    request_id = f"control-exit:{binding_id}"
    request = db.execute(
        "SELECT payload,order_id FROM requests WHERE account=? AND request=?",
        (control_id, request_id),
    ).fetchone()
    advice = [value for value in state["advices"] if value["intent"]["request_id"] == request_id]
    if (
        len(orders) != 1
        or request is None
        or request[1] != identity["order_id"]
        or len(advice) != 1
    ):
        return {"status": "unknown", "reason": "control_exit_order_unavailable"}
    import json

    payload, actual, fixed = json.loads(request[0]), orders[0], identity["order"]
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
        or fixed["execution_date"] != candidates[0]["identity"]["target_date"]
        or fixed["units"] != candidates[0]["identity"]["units"]
        or advice[0]["status"] != "submitted"
        or (advice[0].get("result") or {}).get("order_id") != fixed["order_id"]
        or advice[0]["intent"]["probability"] != item["probability"]
        or advice[0]["intent"]["action"] != "sell"
        or advice[0]["intent"]["fund_code"] != item["fund_code"]
        or advice[0]["intent"]["prediction_id"] != item["prediction_id"]
        or advice[0]["intent"]["execution_date"] != fixed["execution_date"]
        or _instant(advice[0]["intent"]["deadline"])
        != _instant(candidates[0]["identity"]["decision"]["deadline"])
    ):
        return {"status": "unknown", "reason": "control_exit_order_changed"}
    sync = [
        value
        for value in session.ledger._read(_FINALS + "_sync_observations")
        if value["event_id"] == candidates[0]["event_id"]
    ]
    if len(sync) != 1 or _instant(fixed["submitted_at"]) <= _instant(sync[0]["observed_at"]):
        return {"status": "unknown", "reason": "control_exit_order_timing_unavailable"}
    return {
        "status": "submitted",
        "created": False,
        "order_id": fixed["order_id"],
        "order_state_observation": {"value": actual["status"], "authentication": "unverified"},
        "paid_net_profit": "unknown",
        "exit_prerequisite_revalidation": "not_checked_on_recovery",
        "final_observation_durability_authentication": "unknown",
        "completion_event": event,
    }


def _submit_control_exit(session, binding_id, *, current_batch, redemption_status=None):
    """在独立影子持有对照账户提交固定期退出。"""
    import json

    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check_root:
        if _implementation is not _LOADED_IMPLEMENTATION:
            return {"status": "unknown", "reason": "control_exit_verifier_changed"}
        key = (str(session.ledger.root.absolute()), binding_id)
        if key in _UNCERTAIN or key in controls._UNCERTAIN:
            return {
                "status": "unknown",
                "reason": "in_process_control_exit_observation_uncertain",
                "final_observation_durability_authentication": "unknown",
            }
        implementation = _implementation()
        bound = bindings.read_binding(session, binding_id)
        if bound["status"] != "ready":
            return {"status": "unknown", "reason": "binding_unavailable"}
        item = bound["event"]["identity"]["binding"]
        if item["action"] != "sell":
            return {"status": "waiting", "reason": "sell_advice_required"}
        control_id = controls.shadow_module.holding_control_identity(
            item["scenario_id"], binding_id
        )
        path = session.root / "shadow.sqlite3"
        stat = path.stat()
        if path.is_symlink() or (stat.st_dev, stat.st_ino) != (
            item["shadow_device"],
            item["shadow_inode"],
        ):
            return {"status": "unknown", "reason": "control_store_changed"}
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
                execution._no_triggers(db)
                now = _instant(session.clock())
                request_id = f"control-exit:{binding_id}"
                previous = db.execute(
                    "SELECT order_id FROM requests WHERE account=? AND request=?",
                    (control_id, request_id),
                ).fetchone()
                if previous:
                    return _saved_order(session, db, binding_id, bound, item, control_id, now)
                if any(
                    event["identity"].get("binding_id") == binding_id
                    for event in _records(session, now)[0].values()
                ):
                    return {"status": "unknown", "reason": "control_exit_intent_incomplete"}
                current = checks.inspect_control_exit(
                    session,
                    binding_id,
                    current_batch=current_batch,
                    redemption_status=redemption_status,
                )
                if current["status"] != "ready_for_transaction_check":
                    return {"status": current["status"], "reason": current["reason"]}
                plan = protocols.read_historical_protocol(session, item["protocol_id"])
                policy = protocols._policy(plan["event"]["identity"]["policy"])
                rule = policy.funds[item["fund_code"]].rules
                control_proof = controls._read_existing(session, db, bound, control_id, now)
                control_snapshot = _control_proof_snapshot(
                    session, control_proof, _instant(session.clock())
                )
                nav_chain = versions._validate_chain(session.ledger)
                local = _instant(session.clock()).astimezone(protocols._ZONE)
                deadline = datetime.combine(
                    local.date(), policy.exit_submission_cutoff, protocols._ZONE
                )
                implementation_contract = protocols.implementation_proof.freeze_implementation(
                    session, plan, implementation, "shadow_advice_horizon_control_execution"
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
                    "binding_sha256": bound["event"]["event_sha256"],
                    "control_id": control_id,
                    "control_event_sha256": control_proof["event"]["event_sha256"],
                    "units": current["holding"]["units_exact"],
                    "planned_exit_date": current["schedule"]["planned_exit_date"],
                    "delayed": current["schedule"]["would_be_delayed"],
                    "current_batch": current_batch,
                    "implementation": implementation,
                }
                if implementation_contract is not None:
                    identity["implementation_contract"] = implementation_contract

                def validate():
                    if (
                        _implementation is not _LOADED_IMPLEMENTATION
                        or _implementation() != implementation
                        or _instant(session.clock()) >= _instant(deadline)
                    ):
                        raise ValueError("control exit method or deadline changed")
                    account_identity._connection_identity(main, main_path, main_stat)
                    account_identity._connection_identity(db, path, stat)
                    execution._no_triggers(db)
                    again = checks.inspect_control_exit(
                        session,
                        binding_id,
                        current_batch=current_batch,
                        redemption_status=redemption_status,
                    )
                    if execution._stable(again) != execution._stable(current):
                        raise ValueError("control exit prerequisites changed")
                    if (
                        _control_proof_snapshot(session, control_proof, _instant(session.clock()))
                        != control_snapshot
                        or versions._validate_chain(session.ledger) != nav_chain
                    ):
                        raise ValueError("control exit proof or NAV version changed")
                    check_root()

                intent = proofs._save(
                    session,
                    _EVENTS,
                    _OBSERVATIONS,
                    _FINALS,
                    identity,
                    deadline,
                    check_root,
                    validate,
                )
                if intent["status"] != "observed":
                    return {"status": "unknown", "reason": "control_exit_intent_incomplete"}
                if _instant(session.clock()) <= _instant(
                    intent["final_sync_observation"]["observed_at"]
                ):
                    return {"status": "unknown", "reason": "control_exit_timing_unavailable"}
                before = PaperStore._load(db, control_id)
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
                store._record_advice_batch_tx(db, control_id, [request])
                order = store._submit_order_tx(
                    db,
                    control_id,
                    request_id,
                    item["fund_code"],
                    "sell",
                    request.execution_date,
                    rule,
                    units=identity["units"],
                    prediction_id=item["prediction_id"],
                )
                store._resolve_advice_tx(
                    db,
                    control_id,
                    request_id,
                    status="submitted",
                    reason="fixed_horizon_control_exit",
                    order_id=order["order_id"],
                )
                if _instant(order["submitted_at"]) <= _instant(
                    intent["final_sync_observation"]["observed_at"]
                ):
                    raise ValueError("control exit order predates intent")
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
                    "intent_sha256": intent["event"]["event_sha256"],
                    "order_id": order["order_id"],
                    "order": order,
                    "implementation": implementation,
                }

                def validate_order():
                    if (
                        _implementation is not _LOADED_IMPLEMENTATION
                        or _implementation() != implementation
                        or _instant(session.clock()) >= _instant(deadline)
                    ):
                        raise ValueError("control exit method or deadline changed")
                    execution._no_triggers(db)
                    state = PaperStore._load(db, control_id)
                    actual = [
                        value for value in state["orders"] if value["order_id"] == order["order_id"]
                    ]
                    advice = [
                        value
                        for value in state["advices"]
                        if value["intent"]["request_id"] == request_id
                    ]
                    row = db.execute(
                        "SELECT payload,order_id FROM requests WHERE account=? AND request=?",
                        (control_id, request_id),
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
                    rebound = bindings.read_binding(session, binding_id)
                    replanned = protocols.read_historical_protocol(session, item["protocol_id"])
                    control_again = controls._read_existing(
                        session, db, bound, control_id, _instant(session.clock())
                    )
                    fresh_batch = nav_batches._read_batch(
                        session, current_batch, policy.funds, _instant(session.clock())
                    )
                    if (
                        actual != [order]
                        or len(advice) != 1
                        or advice[0]["status"] != "submitted"
                        or (advice[0].get("result") or {}).get("order_id") != order["order_id"]
                        or row is None
                        or row[1] != order["order_id"]
                        or row[0] != json.dumps(payload, sort_keys=True)
                        or any(payload.get(name) != order.get(name) for name in payload_keys)
                        or any(
                            state.get(name) != before.get(name)
                            for name in (
                                "initial_holding",
                                "initial_cash",
                                "cash",
                                "fees_paid",
                                "lots",
                                "cash_dividends",
                            )
                        )
                        or rebound.get("status") != "ready"
                        or any(
                            rebound.get(name) != bound.get(name)
                            for name in ("event", "observation", "final", "final_sync_observation")
                        )
                        or replanned.get("status") != "ready"
                        or any(
                            replanned.get(name) != plan.get(name)
                            for name in ("event", "observation", "final", "final_sync_observation")
                        )
                        or control_again != control_proof
                        or _control_proof_snapshot(
                            session, control_proof, _instant(session.clock())
                        )
                        != control_snapshot
                        or versions._validate_chain(session.ledger) != nav_chain
                        or key in controls._UNCERTAIN
                        or fresh_batch[3][item["fund_code"]] != current["current_provenance"]
                    ):
                        raise ValueError("control exit write observation unavailable")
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
                        "reason": "control_exit_observation_failed",
                        "detail": f"{type(exc).__name__}: {exc}",
                        "final_observation_durability_authentication": "unknown",
                    }
                except BaseException:
                    _UNCERTAIN.add(key)
                    raise
                if receipt["status"] != "observed":
                    _UNCERTAIN.add(key)
                    return {"status": "unknown", "reason": "control_exit_observation_incomplete"}
                return {
                    "status": "submitted",
                    "created": True,
                    "order_id": order["order_id"],
                    "order_state_observation": {
                        "value": order["status"],
                        "authentication": "unverified",
                    },
                    "paid_net_profit": "unknown",
                    "final_observation_durability_authentication": "unknown",
                    "completion_event": receipt["event"],
                }
            finally:
                db.rollback()
                main.rollback()


def submit_control_exit(session, binding_id, *, current_batch, redemption_status=None):
    """提交经核验的持有对照退出，已有请求只读恢复。"""
    try:
        return _submit_control_exit(
            session,
            binding_id,
            current_batch=current_batch,
            redemption_status=redemption_status,
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError, sqlite3.Error) as exc:
        return {"status": "unknown", "reason": "control_exit_unavailable", "detail": str(exc)}


_LOADED_IMPLEMENTATION = _implementation
