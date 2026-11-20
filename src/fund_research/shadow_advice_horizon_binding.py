# 功能概述：把逐条已有影子买卖订单绑定到事前固定期限协议。
# 主要职责：register_binding 核验主账户建议、周期、预测、影子订单和协议时序；
# read_binding 对现有事件只读重验，供后续退出、到账和标签审计引用。
# 代码库关系：复用 shadow_advice、周期及缺证/舆情冻结证明、Ledger 本地写后证明。
# 输入输出与副作用：仅登记关联证明；未登记、迟到、冲突或来源不可核验保持未知。
# 影子场景属于本机模拟；独立时钟、外部来源和最终持久性仍为未知。

import hashlib
import importlib
import json
import sqlite3
import types
from contextlib import closing
from datetime import timedelta
from decimal import Decimal, localcontext
from pathlib import Path
from types import SimpleNamespace

from filelock import Timeout

from . import forward_cycle_registry as cycles
from . import ledger as ledger_module
from . import local_event_proofs as proofs
from . import main_strategy_policy as account_identity
from . import paired_action_rules as actions
from . import paired_portfolio_protocol as directories
from . import sentiment_advice_freeze as freezes
from . import sentiment_missing_apply as missing_apply
from . import sentiment_missing_history as missing_history
from . import shadow as shadow_module
from . import shadow_advice
from . import shadow_advice_horizon_protocol as protocols
from .models import Forecast
from .paper import (
    ALLOCATION_CONTEXT,
    AdviceIntent,
    FundRules,
    PaperStore,
    _close,
    _instant,
    _offset,
)
from .shadow import scenario_identity

_EVENTS = "shadow_advice_horizon_bindings"
_OBSERVATIONS = "shadow_advice_horizon_binding_observations"
_FINALS = "shadow_advice_horizon_binding_finals"
_SCHEMA = "shadow_advice_horizon_binding_v1"
_LOADED_SOURCE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
_IDENTITY_FN = account_identity._function_identity


def _source():
    """固定直接实现身份；外部来源、历史运行环境认证仍为未知。"""
    raw = Path(__file__).read_bytes()
    if (
        hashlib.sha256(raw).hexdigest() != _LOADED_SOURCE
        or account_identity._function_identity is not _IDENTITY_FN
    ):
        raise ValueError("shadow binding source unavailable")
    compiled = compile(raw, __file__, "exec")
    for name in (
        "_source",
        "_v3_source",
        "_linked",
        "_validate_current_plan",
        "_records",
        "_result",
        "_register_binding",
        "register_binding",
        "read_binding",
    ):
        found = [
            item
            for item in compiled.co_consts
            if isinstance(item, types.CodeType) and item.co_name == name
        ]
        if (
            len(found) != 1
            or getattr(globals()[name], "__code__", None) != found[0]
            or getattr(globals()[name], "__globals__", None) is not globals()
        ):
            raise ValueError("shadow binding loaded code changed")
    shadow_code = compile(Path(shadow_module.__file__).read_bytes(), shadow_module.__file__, "exec")
    for name, actual in (
        ("scenario_identity", scenario_identity),
        ("holding_control_identity", shadow_module.holding_control_identity),
    ):
        found = [
            item
            for item in shadow_code.co_consts
            if isinstance(item, types.CodeType) and item.co_name == name
        ]
        if (
            len(found) != 1
            or getattr(actual, "__code__", None) != found[0]
            or getattr(actual, "__globals__", None) is not vars(shadow_module)
        ):
            raise ValueError("shadow identity loaded source changed")
    if scenario_identity is not shadow_module.scenario_identity:
        raise ValueError("shadow identity binding changed")
    classes = [
        item
        for item in shadow_code.co_consts
        if isinstance(item, types.CodeType) and item.co_name == "ShadowStore"
    ]
    if len(classes) != 1:
        raise ValueError("shadow holding class unavailable")
    for name in ("_create_hold_control_tx", "_initial_holding_state"):
        found = [
            item
            for item in classes[0].co_consts
            if isinstance(item, types.CodeType) and item.co_name == name
        ]
        actual = getattr(shadow_module.ShadowStore, name)
        if (
            len(found) != 1
            or getattr(actual, "__code__", None) != found[0]
            or getattr(actual, "__globals__", None) is not vars(shadow_module)
        ):
            raise ValueError("shadow holding loaded source changed")
    functions = {
        "shadow.identity": scenario_identity,
        "shadow.control_identity": shadow_module.holding_control_identity,
        "shadow.control_create": shadow_module.ShadowStore._create_hold_control_tx,
        "shadow.holding_state": shadow_module.ShadowStore._initial_holding_state,
        "shadow.order": shadow_advice.find_verified_order,
        "cycle.read": cycles.read_cycle,
        "historical_missing.read": missing_history.read_historical_missing_decision,
        "missing.advice": missing_apply._advice,
        "sentiment_freeze.records": freezes._records,
        "sentiment_freeze.verify": freezes._verified,
        "paper.load": PaperStore._load,
        "paper.close": _close,
        "paper.offset": _offset,
        "ledger.snapshot": ledger_module._forecast_snapshot_history,
        "action.nav_intent": actions.nav_intent,
    }
    current = {name: _IDENTITY_FN(fn) for name, fn in functions.items()}
    if current != _LOADED_FUNCTIONS:
        raise ValueError("shadow binding dependency changed")
    files = (
        "shadow.py",
        "shadow_advice.py",
        "forward_cycle_registry.py",
        "sentiment_missing_history.py",
        "sentiment_missing_apply.py",
        "sentiment_advice_freeze.py",
        "paper.py",
        "ledger.py",
        "paired_action_rules.py",
    )
    return {
        "module_sha256": _LOADED_SOURCE,
        "dependency_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in files
        },
        "loaded_functions": current,
    }


def _v3_source(session, *, archive=False):
    """独立冻结 V3 来源核验，频率和旧舆情场景保持原身份。"""
    shadow_v3_link = importlib.import_module(".shadow_v3_link", package=__package__)
    source = shadow_v3_link.source_identity
    verifier = shadow_v3_link.verify_v3_link_locked
    capture = shadow_v3_link.capture_source
    historical = shadow_v3_link.verify_historical_source
    if (
        Path(shadow_v3_link.__file__).resolve()
        != Path(__file__).with_name("shadow_v3_link.py").resolve()
        or getattr(source, "__globals__", None) is not vars(shadow_v3_link)
        or getattr(verifier, "__globals__", None) is not vars(shadow_v3_link)
        or getattr(capture, "__globals__", None) is not vars(shadow_v3_link)
        or getattr(historical, "__globals__", None) is not vars(shadow_v3_link)
    ):
        raise ValueError("V3 shadow verifier binding changed")
    _IDENTITY_FN(source)
    _IDENTITY_FN(verifier)
    _IDENTITY_FN(capture)
    _IDENTITY_FN(historical)
    return capture(session) if archive else source()


def _linked(session, main, shadow_db, protocol, scenario_id, now):
    """从主账本与影子库同时核验一笔已提交场景的不可变输入。"""
    row = shadow_db.execute(
        "SELECT payload,status,detail FROM shadow_advice WHERE id=?", (scenario_id,)
    ).fetchone()
    verified = shadow_db.execute(
        "SELECT payload_sha256,proof,verified_at FROM shadow_advice_verified WHERE id=?",
        (scenario_id,),
    ).fetchone()
    if row is None or verified is None or row[1] != "submitted":
        raise ValueError("shadow advice or verified order unavailable")
    raw, _, order_id = row
    if hashlib.sha256(raw.encode()).hexdigest() != verified[0]:
        raise ValueError("shadow advice payload changed")
    payload, frozen = json.loads(raw), json.loads(verified[1])
    intent = AdviceIntent.model_validate(payload["intent"])
    account = payload["strategy_account"]
    if (
        account not in {"frequency", "sentiment"}
        or intent.action not in {"buy", "sell"}
        or scenario_id != scenario_identity(account, intent.request_id, payload["scenario_version"])
        or payload["scenario_version"]
        != protocol["event"]["identity"]["configuration"]["shadow_version"]
    ):
        raise ValueError("shadow advice identity unavailable")
    plan = protocols._policy(protocol["event"]["identity"]["policy"])
    fund = plan.funds.get(intent.fund_code)
    if fund is None or FundRules.model_validate(payload["rules"]) != fund.rules:
        raise ValueError("shadow advice fund rules differ from protocol")
    order = shadow_advice.find_verified_order(
        shadow_db,
        store=SimpleNamespace(paper=PaperStore),
        scenario_id=scenario_id,
        payload=raw,
        strategy_account=account,
        intent=intent,
        scenario_version=payload["scenario_version"],
        snapshot_sha256=payload["snapshot_sha256"],
        method_id=payload["method_id"],
        rules=fund.rules,
        buy_amount=payload["buy_amount"],
        sell_assumption=payload["sell_assumption"],
    )
    if order != order_id:
        raise ValueError("shadow order identity unavailable")
    state = PaperStore._load(shadow_db, scenario_id)
    orders = [item for item in state["orders"] if item["order_id"] == order_id]
    if len(orders) != 1:
        raise ValueError("shadow order unavailable")
    actual_order = orders[0]
    request = shadow_db.execute(
        "SELECT payload,order_id FROM requests WHERE account=? AND request=?",
        (scenario_id, scenario_id),
    ).fetchone()
    if request is None or request[1] != order_id:
        raise ValueError("shadow request association unavailable")
    requested = json.loads(request[0])
    if (
        set(requested)
        != {"fund_code", "side", "execution_date", "rules", "amount", "units", "prediction_id"}
        or request[0] != json.dumps(requested, sort_keys=True)
        or any(
            requested[key] != actual_order[key]
            for key in ("fund_code", "side", "execution_date", "rules", "amount", "prediction_id")
        )
        or (
            requested["units"] is not None
            if intent.action == "buy"
            else requested["units"] != actual_order["units"]
        )
    ):
        raise ValueError("shadow request and order differ")
    predictions = [
        Forecast.model_validate(item)
        for item in session.ledger._read("predictions")
        if item.get("prediction_id") == intent.prediction_id
    ]
    if len(predictions) != 1:
        raise ValueError("registered prediction unavailable")
    prediction = predictions[0]
    session.ledger.validate_forecast_dependencies([prediction])
    manifest = frozen["cycle"]
    cycle = cycles.read_cycle(session.ledger, manifest["registry"]["cycle_id"])
    context = cycle["context"]
    if (
        manifest["registry"]["context"] != context
        or frozen["prediction"] != prediction.model_dump(mode="json")
        or prediction.fund_code != intent.fund_code
        or prediction.target_nav_date != intent.execution_date
        or prediction.method_id != payload["method_id"]
        or prediction.data_snapshot_sha256 != payload["snapshot_sha256"]
        or prediction.data_snapshot_sha256 != context["snapshot_sha256"]
        or prediction.p_up != intent.probability
        or _instant(prediction.deadline) != _instant(intent.deadline)
        or prediction.mode != "forward"
        or prediction.late
        or not _instant(plan.start_at)
        <= _instant(prediction.information_cutoff)
        < _instant(intent.deadline)
        or _instant(prediction.information_cutoff).astimezone(protocols._ZONE).date()
        > plan.end_date
        or not _instant(protocol["final_sync_observation"]["observed_at"])
        < _instant(prediction.information_cutoff)
        or not _instant(prediction.issued_at)
        <= _instant(verified[2])
        <= _instant(actual_order["submitted_at"])
        <= _instant(intent.deadline)
        or _instant(actual_order["submitted_at"]) > now
    ):
        raise ValueError("shadow prediction or precommit timing unavailable")
    state_main = session.paper._load(main, account)
    advice = [
        item
        for item in state_main.get("advices", [])
        if item["intent"]["request_id"] == intent.request_id
    ]
    if (
        len(advice) != 1
        or advice[0]["intent"] != intent.model_dump(mode="json")
        or advice[0]["status"] not in {"submitted", "blocked"}
        or frozen["original_advice"] != advice[0]
    ):
        raise ValueError("main account advice association unavailable")
    if _instant(advice[0]["recorded_at"]) > _instant(actual_order["submitted_at"]):
        raise ValueError("shadow order predates main advice")
    origin = "frequency"
    if account == "frequency":
        if (
            prediction.method_id != context["method_id"]
            or payload.get("missing_decision_id") is not None
            or intent.action != actions.nav_intent(prediction.p_up, **context["thresholds"])
        ):
            raise ValueError("frequency prediction origin unavailable")
    elif payload.get("missing_decision_id") is not None:
        origin = "missing_evidence_fallback"
        decision = missing_history.read_historical_missing_decision(
            session, payload["missing_decision_id"], db=main
        )
        if decision.get("status") != "recorded" or missing_apply._advice(
            decision["event"]["identity"]
        ) != intent.model_dump(mode="json"):
            raise ValueError("missing-evidence decision association unavailable")
        if frozen.get("missing_decision", {}).get("event") != decision["event"]:
            raise ValueError("missing-evidence shadow proof changed")
    elif frozen.get("origin") == "main_strategy_v3":
        if _instant(frozen["writer_source"]["captured_at"]) > _instant(verified[2]):
            raise ValueError("V3 writer observation follows shadow verification")
        _v3_source(session)
        shadow_v3_link = importlib.import_module(".shadow_v3_link", package=__package__)
        verifier = shadow_v3_link.verify_v3_link_locked
        if getattr(verifier, "__globals__", None) is not vars(shadow_v3_link):
            raise ValueError("V3 shadow verifier binding changed")
        _IDENTITY_FN(verifier)
        outcome = advice[0].get("result") or {}
        main_order_id = outcome.get("order_id")
        main_orders = [
            order for order in state_main.get("orders", []) if order["order_id"] == main_order_id
        ]
        if advice[0]["status"] == "submitted":
            if main_order_id is None or len(main_orders) != 1:
                raise ValueError("V3 main account order unavailable")
            main_order = main_orders[0]
        elif advice[0]["status"] == "blocked" and main_order_id is None:
            main_order = None
        else:
            raise ValueError("V3 main account advice outcome unavailable")
        verified_v3 = verifier(
            session,
            main,
            prediction=prediction,
            intent=intent,
            order=main_order,
            advice=advice[0],
            proof=frozen,
            protocol=protocol,
        )
        origin = verified_v3["origin"]
    else:
        origin = "sentiment"
        supplied = frozen.get("sentiment_advice_freeze") or {}
        event = supplied.get("event") or {}
        events, completions, receipts = freezes._records(session.ledger, now)
        freeze_id = event.get("freeze_id")
        if (
            events.get(freeze_id) != event
            or completions.get(freeze_id) != supplied.get("completion")
            or receipts.get(freeze_id) != supplied.get("completion_receipt")
        ):
            raise ValueError("sentiment advice proof unavailable")
        checked = freezes._verified(
            session.ledger, session.paper, event, completions[freeze_id], db=main
        )
        if checked["advice"] != intent or _instant(receipts[freeze_id]["observed_at"]) >= _instant(
            actual_order["submitted_at"]
        ):
            raise ValueError("sentiment advice proof or timing unavailable")
    if intent.action == "buy":
        if Decimal(str(payload["buy_amount"])) != fund.buy_amount:
            raise ValueError("shadow buy amount differs from protocol")
    else:
        assumption = payload["sell_assumption"]
        policy = fund.sell_holding
        nav = assumption["nav_observation"]
        history = ledger_module._forecast_snapshot_history(session.ledger, prediction, now)
        rows = history[
            (history.fund_code == intent.fund_code) & (history.nav_date == prediction.base_nav_date)
        ]
        if len(rows) != 1:
            raise ValueError("shadow sell snapshot NAV unavailable")
        actual_nav = rows.iloc[0]
        expected_confirm = _offset(
            intent.execution_date, fund.rules.confirmation_sessions, fund.rules
        ) - timedelta(days=policy.holding_days)
        with localcontext(ALLOCATION_CONTEXT):
            cost = Decimal(str(policy.units)) * Decimal(str(nav["nav"]))
        if (
            Decimal(str(assumption["units"])) != policy.units
            or Decimal(str(assumption["cost"])) != cost
            or assumption["confirm_date"] != expected_confirm.isoformat()
            or assumption["available_date"] != expected_confirm.isoformat()
            or assumption["nav_source"] != policy.nav_source
            or nav["fund_code"] != intent.fund_code
            or nav["nav_date"] != prediction.base_nav_date.isoformat()
            or Decimal(str(nav["nav"])) != Decimal(str(actual_nav.unit_nav))
            or _instant(nav["observed_at"]) != _instant(actual_nav.observed_at.to_pydatetime())
            or actual_nav.source != policy.nav_source
            or _instant(nav["observed_at"]) < _close(prediction.base_nav_date)
            or _instant(nav["observed_at"]) > _instant(prediction.information_cutoff)
        ):
            raise ValueError("shadow sell holding assumption differs from protocol")
    return {
        "scenario_id": scenario_id,
        "strategy_account": account,
        "request_id": intent.request_id,
        "fund_code": intent.fund_code,
        "target_date": intent.execution_date.isoformat(),
        "action": intent.action,
        "prediction_id": intent.prediction_id,
        "probability": prediction.p_up,
        "information_cutoff": _instant(prediction.information_cutoff).isoformat(),
        "deadline": _instant(intent.deadline).isoformat(),
        "origin": origin,
        "sentiment_success_eligible": origin == "sentiment",
        "cycle_id": cycle["cycle_id"],
        "order_id": order_id,
        "order_submitted_at": _instant(actual_order["submitted_at"]).isoformat(),
        "payload_sha256": verified[0],
        "shadow_proof_sha256": hashlib.sha256(verified[1].encode()).hexdigest(),
        "main_advice_sha256": directories._digest(advice[0]),
        "sell_assumption": payload["sell_assumption"] if intent.action == "sell" else None,
    }


def _validate_current_plan(session, db, protocol):
    """在账户事务中复核新绑定所需的当前配置及完整计划证明。"""
    event = protocol["event"]
    now = _instant(session.clock())
    events, observations, finals = protocols._records(session, now)
    event_id = event["event_id"]
    policy = protocols._policy(event["identity"]["policy"])
    semantic = policy.schema_version == "shadow_advice_horizon_v2"
    current_source = protocols._source()
    current_configuration = protocols._configuration(session, db, policy)
    if semantic:
        current_configuration = {
            **current_configuration,
            "account_source": event["identity"]["configuration"]["account_source"],
        }
        source_valid = (
            protocols.contract.verify_compatible(
                event["identity"]["semantic_contract"], session.root / "shadow-horizon-sources"
            )["status"]
            == "compatible"
        )
    else:
        source_valid = current_source == event["identity"]["source"]
    syncs = [
        row
        for row in session.ledger._read(protocols._FINALS + "_sync_observations")
        if row["event_id"] == event_id
    ]
    if (
        events.get(event_id) != event
        or observations.get(event_id) != protocol["observation"]
        or finals.get(event_id) != protocol["final"]
        or syncs != [protocol["final_sync_observation"]]
        or not source_valid
        or current_configuration != event["identity"]["configuration"]
    ):
        raise ValueError("current shadow protocol or configuration changed")


def _records(session, now):
    events, observations, finals = proofs._records(
        session.ledger, now, _EVENTS, _OBSERVATIONS, _FINALS
    )
    seen = set()
    for event in events.values():
        identity = event["identity"]
        item = identity["binding"]
        scenario_id = item["scenario_id"]
        keys = {"policy_id", "fund_code", "target_date", "decision", "schema", "binding", "source"}
        if item["origin"] == "main_strategy_v3":
            keys.add("v3_source")
        if (
            set(identity) != keys
            or set(identity["decision"]) != {"observed_at", "deadline"}
            or identity["schema"] != _SCHEMA
            or identity["policy_id"] != f"{item['protocol_id']}:{scenario_id}"
            or identity["fund_code"] != item["fund_code"]
            or identity["target_date"] != item["target_date"]
            or identity["decision"]["deadline"] != item["deadline"]
            or item["origin"]
            not in {"frequency", "sentiment", "missing_evidence_fallback", "main_strategy_v3"}
            or item["sentiment_success_eligible"] is not (item["origin"] == "sentiment")
            or scenario_id in seen
        ):
            raise ValueError("shadow binding identity invalid")
        seen.add(scenario_id)
    return events, observations, finals


def _result(status, **fields):
    return {
        "status": status,
        **fields,
        "scope": "local_shadow_simulation",
        "execution_authorized": False,
        "included_in_main_account_win_rate": False,
        "independent_time_authentication": "unknown",
        "source_authentication": "unknown",
        "final_observation_durability_authentication": "unknown",
    }


def _register_binding(session, *, protocol_id, scenario_id):
    """截止前固定已有影子订单关联；不创建场景或订单。"""
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        if _source is not _LOADED_SOURCE_FN:
            return _result("unknown", reason="binding_verifier_binding_changed")
        now = _instant(session.clock())
        events, observations, finals = _records(session, now)
        same = [
            event
            for event in events.values()
            if event["identity"].get("binding", {}).get("scenario_id") == scenario_id
        ]
        if len(same) > 1:
            raise ValueError("shadow horizon binding identity ambiguous")
        if same:
            event = same[0]
            if (
                event["identity"]["binding"]["protocol_id"] != protocol_id
                or event["event_id"] not in observations
                or event["event_id"] not in finals
            ):
                return _result("unknown", reason="binding_identity_or_observation_unavailable")
            return read_binding(session, event["record_id"])
        protocol = protocols.read_protocol(session, protocol_id)
        if protocol["status"] != "ready":
            return _result("unknown", reason="protocol_unavailable")
        path = session.root / "shadow.sqlite3"
        if not path.is_file() or path.is_symlink():
            return _result("waiting", reason="shadow_store_unavailable")
        stat = path.stat()
        main_path, main_stat = cycles._paper_path(session.paper)
        with (
            closing(session.paper._connect()) as main,
            closing(
                sqlite3.connect(
                    path.resolve().as_uri() + "?mode=rw", uri=True, isolation_level=None
                )
            ) as shadow_db,
        ):
            main.execute("BEGIN IMMEDIATE")
            shadow_db.execute("BEGIN IMMEDIATE")
            try:
                account_identity._connection_identity(main, main_path, main_stat)
                account_identity._connection_identity(shadow_db, path, stat)
                _validate_current_plan(session, main, protocol)
                if shadow_db.execute(
                    "SELECT value FROM shadow_meta WHERE key='kind'"
                ).fetchone() != ("shadow-v1",):
                    raise ValueError("shadow database identity unavailable")
                linked = _linked(session, main, shadow_db, protocol, scenario_id, now)
                if now >= _instant(linked["deadline"]):
                    return _result("unknown", reason="binding_deadline_passed")
                binding = {
                    **linked,
                    "protocol_id": protocol_id,
                    "protocol_event_sha256": protocol["event"]["event_sha256"],
                    "protocol_final_sync_sha256": protocol["final_sync_observation"][
                        "sync_observation_sha256"
                    ],
                    "shadow_device": stat.st_dev,
                    "shadow_inode": stat.st_ino,
                }
                source = _source()
                identity = {
                    "policy_id": f"{protocol_id}:{scenario_id}",
                    "fund_code": linked["fund_code"],
                    "target_date": linked["target_date"],
                    "decision": {"observed_at": now.isoformat(), "deadline": linked["deadline"]},
                    "schema": _SCHEMA,
                    "binding": binding,
                    "source": source,
                }
                v3_source = (
                    _v3_source(session, archive=True)
                    if linked["origin"] == "main_strategy_v3"
                    else None
                )
                if v3_source is not None:
                    identity["v3_source"] = v3_source

                def validate():
                    if _source is not _LOADED_SOURCE_FN:
                        raise ValueError("shadow binding verifier changed")
                    current = _instant(session.clock())
                    if (
                        current < now
                        or current >= _instant(linked["deadline"])
                        or path.is_symlink()
                        or (path.stat().st_dev, path.stat().st_ino) != (stat.st_dev, stat.st_ino)
                    ):
                        raise ValueError("shadow binding clock or store changed")
                    account_identity._connection_identity(main, main_path, main_stat)
                    account_identity._connection_identity(shadow_db, path, stat)
                    _validate_current_plan(session, main, protocol)
                    if _source() != source:
                        raise ValueError("shadow binding implementation changed")
                    if v3_source is not None and _v3_source(session) != v3_source:
                        raise ValueError("V3 shadow binding implementation changed")
                    if _linked(session, main, shadow_db, protocol, scenario_id, current) != linked:
                        raise ValueError("shadow binding dependencies changed")
                    check()

                saved = proofs._save(
                    session,
                    _EVENTS,
                    _OBSERVATIONS,
                    _FINALS,
                    identity,
                    linked["deadline"],
                    check,
                    validate,
                )
                return _result(
                    "ready" if saved["status"] == "observed" else "unknown",
                    binding_id=saved["event"]["record_id"],
                    event=saved["event"],
                    created=saved["created"],
                )
            finally:
                shadow_db.rollback()
                main.rollback()


def register_binding(session, *, protocol_id, scenario_id):
    """登记已有影子场景；锁竞争时返回等待，调用方可重试同一身份。"""
    try:
        return _register_binding(session, protocol_id=protocol_id, scenario_id=scenario_id)
    except Timeout:
        return _result("waiting", reason="binding_lock_busy")


def read_binding(session, binding_id):
    """只读核验原绑定、协议与当前订单；缺失或变动保持 unknown。"""
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        if _source is not _LOADED_SOURCE_FN:
            return _result(
                "unknown", reason="binding_verifier_binding_changed", binding_id=binding_id
            )
        now = _instant(session.clock())
        events, observations, finals = _records(session, now)
        matches = [event for event in events.values() if event["record_id"] == binding_id]
        if len(matches) != 1:
            raise ValueError("shadow horizon binding unavailable")
        event = matches[0]
        if event["event_id"] not in observations or event["event_id"] not in finals:
            return _result(
                "unknown", reason="binding_observation_unavailable", binding_id=binding_id
            )
        syncs = [
            item
            for item in session.ledger._read(_FINALS + "_sync_observations")
            if item["event_id"] == event["event_id"]
        ]
        if len(syncs) != 1:
            return _result(
                "unknown", reason="binding_sync_observation_unavailable", binding_id=binding_id
            )
        saved = event["identity"]["binding"]
        try:
            current_source = _source()
            v3_source = _v3_source(session) if saved["origin"] == "main_strategy_v3" else None
            if v3_source is not None:
                shadow_v3_link = importlib.import_module(".shadow_v3_link", package=__package__)
                shadow_v3_link.verify_historical_source(
                    session, event["identity"].get("v3_source"), v3_source
                )
        except (OSError, ValueError, AttributeError) as exc:
            return _result(
                "unknown",
                reason="binding_source_unavailable",
                detail=str(exc),
                binding_id=binding_id,
            )
        protocol = protocols.read_historical_protocol(session, saved["protocol_id"])
        if (
            protocol["status"] != "ready"
            or protocol["event"]["event_sha256"] != saved["protocol_event_sha256"]
            or protocol["final_sync_observation"]["sync_observation_sha256"]
            != saved["protocol_final_sync_sha256"]
        ):
            return _result("unknown", reason="binding_protocol_changed", binding_id=binding_id)
        try:
            semantic = (
                protocols._policy(protocol["event"]["identity"]["policy"]).schema_version
                == "shadow_advice_horizon_v2"
            )
            if not semantic and current_source != event["identity"]["source"]:
                raise ValueError("shadow binding implementation changed")
        except (OSError, ValueError, AttributeError) as exc:
            return _result(
                "unknown",
                reason="binding_source_unavailable",
                detail=str(exc),
                binding_id=binding_id,
            )
        path = session.root / "shadow.sqlite3"
        try:
            if path.is_symlink() or (path.stat().st_dev, path.stat().st_ino) != (
                saved["shadow_device"],
                saved["shadow_inode"],
            ):
                raise ValueError("shadow binding store changed")
            main_path, main_stat = cycles._paper_path(session.paper)
            with (
                closing(session.paper._connect()) as main,
                closing(
                    sqlite3.connect(
                        path.resolve().as_uri() + "?mode=ro", uri=True, isolation_level=None
                    )
                ) as shadow_db,
            ):
                main_version = main.execute("PRAGMA data_version").fetchone()[0]
                shadow_version = shadow_db.execute("PRAGMA data_version").fetchone()[0]
                main.execute("BEGIN")
                shadow_db.execute("BEGIN")
                try:
                    account_identity._connection_identity(main, main_path, main_stat)
                    account_identity._connection_identity(shadow_db, path, path.stat())
                    current = _linked(session, main, shadow_db, protocol, saved["scenario_id"], now)
                    if any(saved.get(key) != value for key, value in current.items()):
                        raise ValueError("shadow binding state changed")
                    after = _instant(session.clock())
                    reread, reobserved, refinals = _records(session, after)
                    if (
                        after < now
                        or reread.get(event["event_id"]) != event
                        or reobserved.get(event["event_id"]) != observations[event["event_id"]]
                        or refinals.get(event["event_id"]) != finals[event["event_id"]]
                        or _source() != current_source
                        or v3_source is not None
                        and _v3_source(session) != v3_source
                        or [
                            row
                            for row in session.ledger._read(_FINALS + "_sync_observations")
                            if row["event_id"] == event["event_id"]
                        ]
                        != syncs
                    ):
                        raise ValueError("shadow binding proof changed during read")
                    account_identity._connection_identity(main, main_path, main_stat)
                    if path.is_symlink() or (path.stat().st_dev, path.stat().st_ino) != (
                        saved["shadow_device"],
                        saved["shadow_inode"],
                    ):
                        raise ValueError("shadow binding store changed during read")
                    check()
                finally:
                    shadow_db.rollback()
                    main.rollback()
                if (
                    main.execute("PRAGMA data_version").fetchone()[0] != main_version
                    or shadow_db.execute("PRAGMA data_version").fetchone()[0] != shadow_version
                ):
                    raise ValueError("shadow binding database changed during read")
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
            return _result(
                "unknown",
                reason="binding_dependencies_unavailable",
                detail=str(exc),
                binding_id=binding_id,
            )
        return _result(
            "ready",
            binding_id=binding_id,
            event=event,
            observation=observations[event["event_id"]],
            final=finals[event["event_id"]],
            final_sync_observation=syncs[0],
        )


_LOADED_FUNCTIONS = {
    name: _IDENTITY_FN(fn)
    for name, fn in {
        "shadow.identity": scenario_identity,
        "shadow.control_identity": shadow_module.holding_control_identity,
        "shadow.control_create": shadow_module.ShadowStore._create_hold_control_tx,
        "shadow.holding_state": shadow_module.ShadowStore._initial_holding_state,
        "shadow.order": shadow_advice.find_verified_order,
        "cycle.read": cycles.read_cycle,
        "historical_missing.read": missing_history.read_historical_missing_decision,
        "missing.advice": missing_apply._advice,
        "sentiment_freeze.records": freezes._records,
        "sentiment_freeze.verify": freezes._verified,
        "paper.load": PaperStore._load,
        "paper.close": _close,
        "paper.offset": _offset,
        "ledger.snapshot": ledger_module._forecast_snapshot_history,
        "action.nav_intent": actions.nav_intent,
    }.items()
}
_LOADED_SOURCE_FN = _source
