# 功能概述：为逐条卖出影子建议事前登记独立持有对照。
# 代码库关系：复用已验证建议绑定、ShadowStore 假设持仓及本地写后证明。
# 输入输出与副作用：只创建影子持仓；后续期限退出与到账另行推进。
# 缺少写后观察、截止或时钟未知时不补造记录。

import hashlib
import importlib
import sqlite3
import types
from contextlib import closing
from pathlib import Path

from . import forward_cycle_registry as cycles
from . import local_event_proofs as proofs
from . import main_strategy_policy as account_identity
from . import paired_portfolio_protocol as directories
from . import shadow as shadow_module
from . import shadow_advice_horizon_binding as bindings
from . import shadow_advice_horizon_protocol as protocols
from .paper import _instant

_EVENTS = "shadow_advice_holding_control_intents"
_OBSERVATIONS = "shadow_advice_holding_control_observations"
_FINALS = "shadow_advice_holding_control_finals"
_CREATIONS = "shadow_advice_holding_control_creations"
_CREATION_OBSERVATIONS = "shadow_advice_holding_control_creation_observations"
_CREATION_FINALS = "shadow_advice_holding_control_creation_finals"
_SOURCE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
_UNCERTAIN = set()


def _implementation():
    raw = Path(__file__).read_bytes()
    if hashlib.sha256(raw).hexdigest() != _SOURCE:
        raise ValueError("holding control source changed")
    code = compile(raw, __file__, "exec")
    for name in (
        "_implementation",
        "_records",
        "_validate_fresh_control",
        "_read_existing",
        "_create_control",
        "create_control",
    ):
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
            raise ValueError("holding control loaded code changed")
    dependencies = {
        "shadow_advice_horizon_binding": ("_source", "_linked", "_records", "read_binding"),
        "shadow_advice_horizon_protocol": (
            "_source",
            "_policy",
            "_records",
            "read_historical_protocol",
        ),
        "shadow": (
            "holding_control_identity",
            "ShadowStore._create_hold_control_tx",
            "ShadowStore._initial_holding_state",
        ),
        "local_event_proofs": ("_save", "_records", "_sync"),
        "main_strategy_policy": ("_connection_identity",),
        "forward_cycle_registry": ("_paper_path",),
    }
    expected = {
        "shadow_advice_horizon_binding": bindings,
        "shadow_advice_horizon_protocol": protocols,
        "shadow": shadow_module,
        "local_event_proofs": proofs,
        "main_strategy_policy": account_identity,
        "forward_cycle_registry": cycles,
    }
    loaded = {}
    for name, names in dependencies.items():
        module = importlib.import_module(f"fund_research.{name}")
        if module is not expected[name]:
            raise ValueError("holding control module binding changed")
        source = Path(module.__file__).read_bytes()
        compiled = compile(source, module.__file__, "exec")
        for qualified in names:
            obj, current = module, compiled
            for part in qualified.split("."):
                found = [
                    value
                    for value in current.co_consts
                    if isinstance(value, types.CodeType) and value.co_name == part
                ]
                if len(found) != 1:
                    raise ValueError("holding control dependency unavailable")
                obj, current = getattr(obj, part, None), found[0]
            if getattr(obj, "__code__", None) != current or getattr(
                obj, "__globals__", None
            ) is not vars(module):
                raise ValueError("holding control loaded dependency changed")
            loaded[f"{name}.{qualified}"] = account_identity._function_identity(obj)
        loaded[f"{name}.sha256"] = hashlib.sha256(source).hexdigest()
    return {
        "module_sha256": _SOURCE,
        "binding": bindings._source(),
        "protocol": protocols._source(),
        "loaded_dependencies": loaded,
    }


def _records(session, now, *, created=False):
    names = (
        (_CREATIONS, _CREATION_OBSERVATIONS, _CREATION_FINALS)
        if created
        else (_EVENTS, _OBSERVATIONS, _FINALS)
    )
    return proofs._records(session.ledger, now, *names)


def _validate_fresh_control(state, item, control_id):
    """比较首次持有账户与事前冻结假设及完整零订单初始状态。"""
    assumption = item["sell_assumption"]
    initial = state.get("initial_holding", {})
    nav = assumption["nav_observation"]
    if (
        initial.get("initial_holding_id") != control_id
        or initial.get("fund_code") != item["fund_code"]
        or any(
            str(initial.get(name)) != str(assumption[name])
            for name in ("units", "cost", "confirm_date", "available_date", "nav_source")
        )
        or str(initial.get("nav")) != str(nav["nav"])
        or initial.get("nav_date") != nav["nav_date"]
        or _instant(initial["observed_at"]) != _instant(nav["observed_at"])
    ):
        raise ValueError("holding control initial assumption changed")
    if state != shadow_module.ShadowStore._initial_holding_state(
        control_id, initial, assumption.get("distribution_mode")
    ):
        raise ValueError("holding control initial account changed")


def _read_existing(session, db, binding, control_id, now):
    events, observations, finals = _records(session, now, created=True)
    matches = [
        event for event in events.values() if event["identity"].get("control_id") == control_id
    ]
    if len(matches) != 1:
        return {"status": "unknown", "reason": "control_creation_proof_unavailable"}
    event = matches[0]
    if event["event_id"] not in observations or event["event_id"] not in finals:
        return {"status": "unknown", "reason": "control_creation_proof_incomplete"}
    identity = event["identity"]
    binding_identity = binding["event"]["identity"]["binding"]
    intent_events, intent_observations, intent_finals = _records(session, now)
    intents = [
        value
        for value in intent_events.values()
        if value["event_sha256"] == identity["intent_sha256"]
    ]
    if (
        len(intents) != 1
        or intents[0]["event_id"] not in intent_observations
        or intents[0]["event_id"] not in intent_finals
        or intents[0]["identity"]["binding_sha256"] != binding["event"]["event_sha256"]
        or intents[0]["identity"]["binding_id"] != binding["binding_id"]
        or intents[0]["identity"]["control_id"] != control_id
        or intents[0]["identity"]["source_scenario_id"] != binding_identity["scenario_id"]
        or intents[0]["identity"]["sell_assumption"] != binding_identity["sell_assumption"]
        or intents[0]["identity"]["implementation"] != identity["implementation"]
        or not protocols.historical_implementation_matches(
            session,
            binding,
            identity["implementation"],
            _implementation(),
            intents[0]["identity"].get("implementation_contract"),
            "shadow_advice_horizon_control",
        )
    ):
        return {"status": "unknown", "reason": "control_intent_proof_unavailable"}
    scenario = db.execute("SELECT payload FROM scenarios WHERE id=?", (control_id,)).fetchone()
    account = db.execute("SELECT state FROM accounts WHERE id=?", (control_id,)).fetchone()
    if scenario is None or account is None:
        return {"status": "unknown", "reason": "control_account_unavailable"}
    import json

    state = json.loads(account[0])
    intent_sync = [
        value
        for value in session.ledger._read(_FINALS + "_sync_observations")
        if value["event_id"] == intents[0]["event_id"]
    ]
    assumption = binding_identity["sell_assumption"]
    initial = identity["initial_holding"]
    if (
        hashlib.sha256(scenario[0].encode()).hexdigest() != identity["scenario_sha256"]
        or state.get("account_id") != control_id
        or state.get("initial_holding") != identity["initial_holding"]
        or len(intent_sync) != 1
        or identity["policy_id"] != binding["binding_id"]
        or identity["fund_code"] != binding_identity["fund_code"]
        or identity["target_date"] != binding_identity["target_date"]
        or _instant(identity["decision"]["deadline"]) != _instant(binding_identity["deadline"])
        or _instant(identity["decision"]["observed_at"]) != _instant(initial["created_at"])
        or _instant(event["recorded_at"]) < _instant(initial["created_at"])
        or _instant(event["recorded_at"]) > now
        or _instant(initial["created_at"]) <= _instant(intent_sync[0]["observed_at"])
        or _instant(initial["created_at"]) >= _instant(binding_identity["deadline"])
        or initial["initial_holding_id"] != control_id
        or initial["fund_code"] != binding_identity["fund_code"]
        or any(
            str(initial[name]) != str(assumption[name])
            for name in ("units", "cost", "confirm_date", "available_date", "nav_source")
        )
        or initial["nav"] != str(assumption["nav_observation"]["nav"])
        or initial["nav_date"] != assumption["nav_observation"]["nav_date"]
        or _instant(initial["observed_at"])
        != _instant(assumption["nav_observation"]["observed_at"])
    ):
        return {"status": "unknown", "reason": "control_account_changed"}
    return {
        "status": "created",
        "created": False,
        "control_id": control_id,
        "event": event,
        "independent_time_authentication": "unknown",
        "final_observation_durability_authentication": "unknown",
        "current_holding_authentication": "unknown",
    }


def _create_control(session, binding_id):
    """在真实截止前先固定意图，再原子创建对照并取得写后证明。"""
    import json

    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        if _implementation is not _LOADED_IMPLEMENTATION:
            return {"status": "unknown", "reason": "control_verifier_binding_changed"}
        key = (str(session.ledger.root.absolute()), binding_id)
        if key in _UNCERTAIN:
            return {"status": "unknown", "reason": "in_process_control_observation_uncertain"}
        implementation = _implementation()
        binding = bindings.read_binding(session, binding_id)
        if binding["status"] != "ready":
            return {"status": "unknown", "reason": "binding_unavailable"}
        item = binding["event"]["identity"]["binding"]
        if item["action"] != "sell":
            return {"status": "waiting", "reason": "sell_advice_required"}
        plan = protocols.read_historical_protocol(session, item["protocol_id"])
        if plan["status"] != "ready":
            return {"status": "unknown", "reason": "protocol_unavailable"}
        control_id = shadow_module.holding_control_identity(item["scenario_id"], binding_id)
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
                now = _instant(session.clock())
                existing = db.execute(
                    "SELECT 1 FROM scenarios WHERE id=?", (control_id,)
                ).fetchone()
                if existing:
                    return _read_existing(session, db, binding, control_id, now)
                intents = _records(session, now)[0]
                if any(
                    event["identity"].get("control_id") == control_id for event in intents.values()
                ):
                    return {"status": "unknown", "reason": "control_intent_incomplete"}
                if now >= _instant(item["deadline"]) or now <= _instant(
                    binding["final_sync_observation"]["observed_at"]
                ):
                    return {"status": "unknown", "reason": "control_timing_unavailable"}
                current = bindings._linked(session, main, db, plan, item["scenario_id"], now)
                if any(item.get(name) != value for name, value in current.items()):
                    raise ValueError("source sell binding changed")
                implementation_contract = protocols.implementation_proof.freeze_implementation(
                    session, plan, implementation, "shadow_advice_horizon_control"
                )
                identity = {
                    "policy_id": binding_id,
                    "fund_code": item["fund_code"],
                    "target_date": item["target_date"],
                    "decision": {"observed_at": now.isoformat(), "deadline": item["deadline"]},
                    "binding_id": binding_id,
                    "binding_sha256": binding["event"]["event_sha256"],
                    "control_id": control_id,
                    "source_scenario_id": item["scenario_id"],
                    "sell_assumption": item["sell_assumption"],
                    "implementation": implementation,
                }
                if implementation_contract is not None:
                    identity["implementation_contract"] = implementation_contract

                def validate():
                    if (
                        _implementation is not _LOADED_IMPLEMENTATION
                        or _implementation() != implementation
                        or _instant(session.clock()) >= _instant(item["deadline"])
                    ):
                        raise ValueError("holding control method or deadline changed")
                    if path.is_symlink() or (path.stat().st_dev, path.stat().st_ino) != (
                        stat.st_dev,
                        stat.st_ino,
                    ):
                        raise ValueError("holding control database changed")
                    account_identity._connection_identity(main, main_path, main_stat)
                    account_identity._connection_identity(db, path, stat)
                    checked_at = _instant(session.clock())
                    bevents, bobservations, bfinals = bindings._records(session, checked_at)
                    bid = binding["event"]["event_id"]
                    bsync = [
                        value
                        for value in session.ledger._read(bindings._FINALS + "_sync_observations")
                        if value["event_id"] == bid
                    ]
                    pevents, pobservations, pfinals = protocols._records(session, checked_at)
                    pid = plan["event"]["event_id"]
                    psync = [
                        value
                        for value in session.ledger._read(protocols._FINALS + "_sync_observations")
                        if value["event_id"] == pid
                    ]
                    if (
                        bevents.get(bid) != binding["event"]
                        or bobservations.get(bid) != binding["observation"]
                        or bfinals.get(bid) != binding["final"]
                        or bsync != [binding["final_sync_observation"]]
                        or pevents.get(pid) != plan["event"]
                        or pobservations.get(pid) != plan["observation"]
                        or pfinals.get(pid) != plan["final"]
                        or psync != [plan["final_sync_observation"]]
                    ):
                        raise ValueError("holding control protocol proof changed")
                    if (
                        bindings._linked(
                            session, main, db, plan, item["scenario_id"], _instant(session.clock())
                        )
                        != current
                    ):
                        raise ValueError("source sell evidence changed")
                    check()

                intent = proofs._save(
                    session,
                    _EVENTS,
                    _OBSERVATIONS,
                    _FINALS,
                    identity,
                    item["deadline"],
                    check,
                    validate,
                )
                if intent["status"] != "observed":
                    return {"status": "unknown", "reason": "control_intent_incomplete"}
                if _instant(session.clock()) <= _instant(
                    intent["final_sync_observation"]["observed_at"]
                ):
                    return {"status": "unknown", "reason": "control_creation_order_unknown"}
                store = object.__new__(shadow_module.ShadowStore)
                store.path, store.clock = str(path), session.clock
                control = store._create_hold_control_tx(
                    db, source_scenario_id=item["scenario_id"], binding_id=binding_id
                )
                if not control["created"]:
                    raise ValueError("unexpected existing control")
                raw = db.execute(
                    "SELECT payload FROM scenarios WHERE id=?", (control_id,)
                ).fetchone()[0]
                state = json.loads(
                    db.execute("SELECT state FROM accounts WHERE id=?", (control_id,)).fetchone()[0]
                )
                _validate_fresh_control(state, item, control_id)
                if _instant(state["initial_holding"]["created_at"]) <= _instant(
                    intent["final_sync_observation"]["observed_at"]
                ):
                    raise ValueError("control creation predates intent observation")
                validate()
                db.commit()
                db.execute("BEGIN IMMEDIATE")
                completion = {
                    "policy_id": binding_id,
                    "fund_code": item["fund_code"],
                    "target_date": item["target_date"],
                    "decision": {
                        "observed_at": state["initial_holding"]["created_at"],
                        "deadline": item["deadline"],
                    },
                    "intent_sha256": intent["event"]["event_sha256"],
                    "control_id": control_id,
                    "scenario_sha256": hashlib.sha256(raw.encode()).hexdigest(),
                    "initial_holding": state["initial_holding"],
                    "implementation": implementation,
                }

                def validate_created():
                    observed = db.execute(
                        "SELECT payload FROM scenarios WHERE id=?", (control_id,)
                    ).fetchone()
                    account = db.execute(
                        "SELECT state FROM accounts WHERE id=?", (control_id,)
                    ).fetchone()
                    if observed != (raw,) or account is None or json.loads(account[0]) != state:
                        raise ValueError("holding control changed after commit")
                    _validate_fresh_control(json.loads(account[0]), item, control_id)
                    validate()

                try:
                    result = proofs._save(
                        session,
                        _CREATIONS,
                        _CREATION_OBSERVATIONS,
                        _CREATION_FINALS,
                        completion,
                        item["deadline"],
                        check,
                        validate_created,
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
                        "reason": "control_creation_observation_failed",
                        "detail": f"{type(exc).__name__}: {exc}",
                        "final_observation_durability_authentication": "unknown",
                    }
                except BaseException:
                    _UNCERTAIN.add(key)
                    raise
                if result["status"] != "observed":
                    _UNCERTAIN.add(key)
                    return {"status": "unknown", "reason": "control_creation_proof_incomplete"}
                return {
                    "status": "created",
                    "created": True,
                    "control_id": control_id,
                    "event": result["event"],
                    "independent_time_authentication": "unknown",
                    "final_observation_durability_authentication": "unknown",
                    "current_holding_authentication": "unknown",
                }
            finally:
                db.rollback()
                main.rollback()


def create_control(session, binding_id):
    """为已登记卖出建议建立独立的假设持有对照。"""
    try:
        return _create_control(session, binding_id)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, sqlite3.Error) as exc:
        return {"status": "unknown", "reason": "holding_control_unavailable", "detail": str(exc)}


_LOADED_IMPLEMENTATION = _implementation
