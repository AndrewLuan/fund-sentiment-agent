"""为准时 NAV 买入预测创建独立固定期限影子场景。

create_scenario 验证事前协议回执、预测及可选收益信号，先固定逐基金目标日决策，
然后在固定文件身份的独立影子库事务内复用 PaperStore 生成买入订单。
在主账户保留锁内复验模型，配置停用或源码变化后以只读方式恢复已有订单；
订单事务提交前再次检查配置，停用时回滚。
已观察订单丢失时直接报错。缺少收益信号仍创建场景；
收益概率保留原模型目标，供描述而非固定期限标签评分。事件、场景库设备身份和
买单观察分别追加账本，重试复用原身份；错过截止只观察已存在订单，不补造订单。
锁顺序为周期、Ledger、主账户保留锁与独立影子库；场景库打开、提交前后核验 inode。
不读取主账户持仓或候选动作。
模块不负责退出、到账或标签，也不调用外部 LLM。独立时钟、来源真实性和回执自身
持久化时序仍为未知。发生库创建后、绑定前中断时，保留未知文件并拒绝自动接管。
v2 无模型协议要求 signal_id 为空并固定 model_not_bound，v1 信号语义保持不变。
"""

import json
import os
import sqlite3
import stat
import uuid
from contextlib import closing, contextmanager
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from . import paired_portfolio_protocol as directories
from . import paper, shadow
from . import provisional_comparison_policy as comparison
from . import provisional_comparison_registry as registry
from . import provisional_future_signal as signals
from . import provisional_trade_cases as cases
from . import sentiment_forecast_intent as forecasts
from . import shadow_counterfactual_protocol as plans
from .paper import _instant, _offset, _session

_EVENTS = "shadow_counterfactual_scenario_events"
_RECEIPTS = "shadow_counterfactual_scenario_receipts"
_BINDINGS = "shadow_counterfactual_store_bindings"
_OBSERVATIONS = "shadow_counterfactual_order_observations"
_CONFIRMATIONS = "shadow_counterfactual_order_confirmations"
_ZONE = ZoneInfo("Asia/Shanghai")


def _source_hash():
    import hashlib

    digest = hashlib.sha256()
    for path in (
        Path(__file__),
        Path(shadow.__file__),
        Path(comparison.__file__),
        Path(paper.__file__),
        Path(forecasts.__file__),
    ):
        raw = path.read_bytes()
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


_LOADED_SOURCE = _source_hash()


def _read(ledger, now):
    events, receipts, bindings, observations, confirmations = {}, {}, {}, {}, {}
    event_ids = set()
    for item in ledger._read(_EVENTS):
        try:
            ident = item["identity"]
            uuid.UUID(item["event_id"])
            key = directories._digest([ident["plan_id"], ident["fund_code"], ident["target_date"]])
            request_id = f"{ident['plan_id']}:{ident['fund_code']}:{ident['target_date']}"
            if (
                item["schema"] != "shadow_counterfactual_scenario_v1"
                or set(ident)
                != {
                    "plan_id",
                    "fund_code",
                    "target_date",
                    "intent_id",
                    "prediction_id",
                    "signal_id",
                }
                or len(ident["fund_code"]) != 6
                or not ident["fund_code"].isascii()
                or not ident["fund_code"].isdigit()
                or date.fromisoformat(ident["target_date"]).isoformat() != ident["target_date"]
                or item["scenario_id"]
                != shadow.scenario_identity("counterfactual", request_id, "fixed-horizon-v1")
                or item["scenario_key"] != key
                or key in events
                or item["event_id"] in event_ids
                or item["event_sha256"]
                != directories._digest({k: v for k, v in item.items() if k != "event_sha256"})
                or _instant(item["recorded_at"]) > now
                or _instant(item["recorded_at"]) > _instant(item["deadline"])
            ):
                raise ValueError("scenario event identity invalid")
            events[key] = item
            event_ids.add(item["event_id"])
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError("invalid counterfactual scenario ledger") from exc
    for name, target, schema in (
        (_RECEIPTS, receipts, "shadow_counterfactual_scenario_receipt_v1"),
        (_BINDINGS, bindings, "shadow_counterfactual_store_binding_v1"),
        (_OBSERVATIONS, observations, "shadow_counterfactual_order_observation_v1"),
        (_CONFIRMATIONS, confirmations, "shadow_counterfactual_order_confirmation_v1"),
    ):
        for item in ledger._read(name):
            try:
                event = events[item["scenario_key"]]
                if (
                    item["schema"] != schema
                    or item["scenario_key"] in target
                    or item["event_id"] != event["event_id"]
                    or item["event_sha256"] != event["event_sha256"]
                    or item["sha256"]
                    != directories._digest({k: v for k, v in item.items() if k != "sha256"})
                    or not _instant(event["recorded_at"]) <= _instant(item["observed_at"]) <= now
                ):
                    raise ValueError("scenario proof identity invalid")
                if name == _RECEIPTS and _instant(item["observed_at"]) > _instant(
                    event["deadline"]
                ):
                    raise ValueError("scenario receipt late")
                if name == _BINDINGS and (
                    item["scenario_key"] not in receipts
                    or _instant(item["observed_at"])
                    < _instant(receipts[item["scenario_key"]]["observed_at"])
                ):
                    raise ValueError("store binding precedes scenario receipt")
                if name == _OBSERVATIONS and (
                    item["scenario_key"] not in bindings
                    or _instant(item["observed_at"]) < _instant(item["order_submitted_at"])
                ):
                    raise ValueError("order observation timing invalid")
                if name == _CONFIRMATIONS and (
                    item["scenario_key"] not in observations
                    or item["observation_sha256"] != observations[item["scenario_key"]]["sha256"]
                    or _instant(item["observed_at"])
                    < _instant(observations[item["scenario_key"]]["observed_at"])
                    or _instant(item["observed_at"]) > _instant(event["deadline"])
                ):
                    raise ValueError("order confirmation timing invalid")
                target[item["scenario_key"]] = item
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                raise ValueError("invalid counterfactual scenario proof ledger") from exc
    return events, receipts, bindings, observations, confirmations


def _append(ledger, name, record, check):
    record["sha256"] = directories._digest(record)
    ledger._append(name, record)
    registry._sync(ledger, name, check)


def _signal(
    ledger, signal_id, plan, prediction, proof, now, model_status, check, *, evaluate_at=None
):
    if isinstance(plan["policy"], plans.CounterfactualColdProtocol):
        if signal_id is not None or plan["model"] is not None or model_status != "not_bound":
            raise ValueError("model-free counterfactual cannot accept a model signal")
        return {"status": "model_not_bound", "signal_id": None, "probability": None, "source": None}
    if signal_id is None:
        return {"status": "signal_missing", "signal_id": None, "probability": None, "source": None}
    events, receipts = signals._records(ledger, now)
    matches = [event for event in events if event["signal_id"] == signal_id]
    if len(matches) != 1:
        return {
            "status": "signal_unavailable",
            "signal_id": signal_id,
            "probability": None,
            "source": None,
        }
    event = matches[0]
    receipt = receipts.get(event["event_id"])
    signals._sync(ledger, signals._NAME, check)
    if receipt:
        signals._sync(ledger, signals._RECEIPTS, check)
    packaged = {
        **event,
        "durability_receipt": receipt,
        "timing_status": "within_deadline"
        if receipt and _instant(receipt["observed_at"]) <= _instant(event["deadline"])
        else "unknown",
    }
    probability, status, _ = comparison._signal_probability(
        packaged,
        prediction,
        plan["policy"],
        {"model_id": plan["policy"].candidate_model_id, "status": model_status},
        evaluate_at or now,
    )
    result = event["result"]
    if probability is not None and (
        result.get("prediction_observation_sha256") != proof["proof_sha256"]
        or result.get("model_event_id") != plan["model"]["event_id"]
        or result.get("model_receipt_sha256") != plan["model"]["receipt_sha256"]
    ):
        probability, status = None, "signal_identity_mismatch"
    return {
        "status": status,
        "signal_id": signal_id,
        "probability": probability,
        "source": {
            "event_sha256": event["event_sha256"],
            "receipt_sha256": receipt["receipt_sha256"] if receipt else None,
            "source_independence": result.get("source_independence"),
            "training_prior_probability": result.get("training_prior_probability"),
            "probability_target": result.get("probability_target"),
            "model_input_sha256": result.get("model_input_sha256"),
        },
    }


def _verified(session, plan, intent_id, prediction_id, now):
    linked = forecasts.verify_forecast_prediction(
        session.ledger, session.paper, intent_id=intent_id, prediction_id=prediction_id
    )
    prediction = linked["prediction"]
    proof = linked["persistence_observation"]
    policy = plan["policy"]
    fund = policy.funds.get(prediction.fund_code)
    local = now.astimezone(_ZONE)
    deadline = _instant(prediction.deadline)
    cutoff = datetime.combine(local.date(), policy.observation_cutoff, _ZONE)
    if (
        fund is None
        or prediction.method_id != policy.nav_method_id
        or prediction.mode != "forward"
        or prediction.late
        or prediction.p_up < policy.buy_threshold
        or prediction.target_nav_date > policy.end_date
        or not _instant(policy.start_at) <= _instant(prediction.information_cutoff)
        or not _instant(plan["receipt"]["observed_at"]) < _instant(prediction.information_cutoff)
        or not _instant(plan["confirmation"]["confirmed_at"])
        < _instant(prediction.information_cutoff)
        or proof is None
        or linked["prediction_persistence_status"] != "within_deadline"
        or linked["authenticated_timing_score_eligibility"] != "eligible_if_other_checks_pass"
        or not _instant(prediction.issued_at) <= _instant(proof["observed_at"]) < now <= deadline
        or deadline > _instant(cutoff)
        or deadline.astimezone(_ZONE).date() != local.date()
        or not _session(prediction.base_nav_date, fund.rules)
        or _offset(prediction.base_nav_date, 1, fund.rules) != prediction.target_nav_date
        or _offset(local.date(), 1, fund.rules) != prediction.target_nav_date
    ):
        raise ValueError("forecast does not meet future counterfactual eligibility")
    return linked


def _verify_cold_signal(policy, event):
    """防止无模型协议的场景事后附加模型身份或收益概率。"""
    if isinstance(policy, plans.CounterfactualColdProtocol) and (
        event["identity"]["signal_id"] is not None
        or event["signal"]
        != {
            "status": "model_not_bound",
            "signal_id": None,
            "probability": None,
            "source": None,
        }
    ):
        raise ValueError("model-free counterfactual signal proof invalid")


def _verify_historical(session, plan, event, now, check):
    """以当下账本复核历史预测和已声明可用的信号，不创建新预测。"""
    _verify_cold_signal(plan["policy"], event)
    identity = event["identity"]
    linked = forecasts.verify_forecast_prediction(
        session.ledger,
        session.paper,
        intent_id=identity["intent_id"],
        prediction_id=identity["prediction_id"],
    )
    if (
        linked["prediction"].model_dump(mode="json") != event["forecast"]
        or linked["persistence_observation"] != event["forecast_observation"]
        or linked["prediction_persistence_status"] != "within_deadline"
        or linked["authenticated_timing_score_eligibility"] != "eligible_if_other_checks_pass"
    ):
        raise ValueError("counterfactual historical forecast proof changed")
    if event["signal"]["status"] == "signal_available":
        signal = _signal(
            session.ledger,
            identity["signal_id"],
            plan,
            linked["prediction"],
            linked["persistence_observation"],
            now,
            "available",
            check,
            evaluate_at=_instant(event["recorded_at"]),
        )
        if signal != event["signal"]:
            raise ValueError("counterfactual historical signal proof changed")


@contextmanager
def _bound_database(path, binding, *, write=False):
    """固定已绑定文件，并在同一 SQLite 事务中核对路径和打开的文件身份。"""
    path = Path(path)
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("counterfactual store symlink rejected")
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
    try:
        initial = os.fstat(descriptor)
        target = path.resolve(strict=True)
        if not stat.S_ISREG(initial.st_mode) or (initial.st_dev, initial.st_ino) != (
            binding["device"],
            binding["inode"],
        ):
            raise ValueError("counterfactual store identity changed")

        def check_file():
            current, held = os.lstat(path), os.fstat(descriptor)
            if (
                path.is_symlink()
                or path.parent.is_symlink()
                or path.resolve(strict=True) != target
                or not stat.S_ISREG(current.st_mode)
                or (current.st_dev, current.st_ino) != (initial.st_dev, initial.st_ino)
                or (held.st_dev, held.st_ino) != (initial.st_dev, initial.st_ino)
            ):
                raise ValueError("counterfactual store identity changed")

        check_file()
        mode = "rw" if write else "ro"
        with closing(
            sqlite3.connect(target.as_uri() + f"?mode={mode}", uri=True, isolation_level=None)
        ) as db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            try:
                check_file()
                yield db, check_file
                check_file()
            finally:
                if db.in_transaction:
                    db.rollback()
        check_file()
    finally:
        os.close(descriptor)


def _read_order(path, event, binding, *, db=None):
    """核对专库、场景、账户及原买单；默认使用固定文件的只读事务。"""
    if db is None:
        with _bound_database(path, binding) as (connection, check_file):
            result = _read_order(path, event, binding, db=connection)
            check_file()
            return result
    marker = db.execute("SELECT value FROM shadow_meta WHERE key='kind'").fetchone()
    if marker != ("shadow-v1",):
        raise ValueError("counterfactual store marker invalid")
    scenario_id = event["scenario_id"]
    row = db.execute("SELECT payload FROM scenarios WHERE id=?", (scenario_id,)).fetchone()
    account = db.execute("SELECT state FROM accounts WHERE id=?", (scenario_id,)).fetchone()
    if row is None or account is None:
        return None
    payload = json.loads(row[0])
    state = json.loads(account[0])
    request = db.execute(
        "SELECT payload,order_id FROM requests WHERE account=? AND request=?",
        (scenario_id, scenario_id),
    ).fetchone()
    if request is None:
        return None
    req = json.loads(request[0])
    matched = [order for order in state["orders"] if order["order_id"] == request[1]]
    expected = event["scenario"]
    if (
        len(matched) != 1
        or state["account_id"] != scenario_id
        or state["name"] != scenario_id
        or state["policy"] != {"kind": "shadow"}
        or str(state["initial_cash"]) != expected["amount"]
        or any(
            payload.get(k) != expected[k]
            for k in (
                "advice_id",
                "fund_code",
                "execution_date",
                "cutoff",
                "amount",
                "probability",
                "rules",
            )
        )
        or payload["identity"] != expected["identity"]
        or any(
            req.get(k) != matched[0].get(k)
            for k in (
                "fund_code",
                "side",
                "execution_date",
                "rules",
                "amount",
                "prediction_id",
            )
        )
        or req["fund_code"] != expected["fund_code"]
        or req["execution_date"] != expected["execution_date"]
        or req["rules"] != expected["rules"]
        or req["amount"] != expected["amount"]
        or req["units"] is not None
        or req["side"] != "buy"
        or req["prediction_id"] != expected["advice_id"]
        or _instant(matched[0]["submitted_at"]) > _instant(event["deadline"])
    ):
        raise ValueError("counterfactual order identity mismatch")
    return matched[0]


def _initialize_store(path):
    """独占建立空影子库，并在初始化事务内固定文件身份。"""
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        initial = os.fstat(descriptor)
        binding = {"device": initial.st_dev, "inode": initial.st_ino}
        with _bound_database(path, binding, write=True) as (db, check_file):
            db.execute("CREATE TABLE shadow_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.execute("INSERT INTO shadow_meta VALUES ('kind', 'shadow-v1')")
            db.execute("CREATE TABLE scenarios (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            db.execute("CREATE TABLE accounts (id TEXT PRIMARY KEY, state TEXT NOT NULL)")
            db.execute(
                "CREATE TABLE requests (account TEXT, request TEXT, payload TEXT, order_id TEXT, PRIMARY KEY(account, request))"
            )
            check_file()
            db.commit()
            check_file()
        os.fsync(descriptor)
        directories._sync_ledger_directory(SimpleNamespace(root=path.parent))
        return binding
    finally:
        os.close(descriptor)


def _create_buy_tx(db, event, clock):
    """在已绑定的事务中复用 PaperStore 申请意图与买单。"""
    scenario = event["scenario"]
    scenario_id = event["scenario_id"]
    expected = json.dumps(scenario, sort_keys=True)
    row = db.execute("SELECT payload FROM scenarios WHERE id=?", (scenario_id,)).fetchone()
    if row is not None and row[0] != expected:
        raise ValueError("counterfactual scenario identity conflict")
    if row is None:
        db.execute("INSERT INTO scenarios VALUES (?, ?)", (scenario_id, expected))
    account = db.execute("SELECT state FROM accounts WHERE id=?", (scenario_id,)).fetchone()
    if account is None:
        state = dict(
            account_id=scenario_id,
            name=scenario_id,
            initial_cash=scenario["amount"],
            cash=scenario["amount"],
            policy={"kind": "shadow"},
            orders=[],
            lots=[],
            fees_paid="0",
            equity_curve=[],
        )
        db.execute("INSERT INTO accounts VALUES (?, ?)", (scenario_id, json.dumps(state)))
    else:
        state = json.loads(account[0])
        if (
            state["account_id"] != scenario_id
            or state["name"] != scenario_id
            or state["initial_cash"] != scenario["amount"]
            or state["policy"] != {"kind": "shadow"}
            or state["orders"]
            or state["lots"]
            or state["cash"] != scenario["amount"]
        ):
            raise ValueError("counterfactual partial account identity invalid")
    intent = paper.AdviceIntent(
        request_id=scenario_id,
        fund_code=scenario["fund_code"],
        prediction_id=scenario["advice_id"],
        execution_date=scenario["execution_date"],
        deadline=scenario["cutoff"],
        probability=scenario["probability"],
        action="buy",
    )
    store = object.__new__(paper.PaperStore)
    store.clock = clock
    store._record_advice_batch_tx(db, scenario_id, [intent])
    return store._submit_order_tx(
        db,
        scenario_id,
        scenario_id,
        scenario["fund_code"],
        "buy",
        scenario["execution_date"],
        scenario["rules"],
        amount=scenario["amount"],
        prediction_id=scenario["advice_id"],
    )


def _require_enabled(session):
    if session.settings.enabled is not True:
        raise ValueError("forward configuration is disabled")


def create_scenario(session, *, plan_id, intent_id, prediction_id, signal_id=None):
    """冻结并提交影子买入；截止后仅核验已有订单并保留实际观察时刻。"""
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        events, receipts, bindings, observations, confirmations = _read(session.ledger, now)
        for name, records in (
            (_EVENTS, events),
            (_RECEIPTS, receipts),
            (_BINDINGS, bindings),
            (_OBSERVATIONS, observations),
            (_CONFIRMATIONS, confirmations),
        ):
            if records:
                registry._sync(session.ledger, name, check)
        current = plans.read_plan(session, plan_id)
        plan_events, _, _ = plans._records(session.ledger, now)
        plan_event = plan_events[plan_id]
        plan_receipt = current["durability_receipt"]
        if (
            current["timing_status"] != "before_start"
            or plan_receipt is None
            or current["confirmation"] is None
        ):
            raise ValueError("counterfactual plan observation unavailable")
        policy = plans.parse_protocol(plan_event["identity"]["policy"])
        if isinstance(policy, plans.CounterfactualColdProtocol) and signal_id is not None:
            raise ValueError("model-free counterfactual cannot accept a model signal")
        plan = {
            "policy": policy,
            "receipt": plan_receipt,
            "confirmation": current["confirmation"],
            "model": plan_event["identity"]["model"],
        }
        with cases._reserve_account(session) as reserved:
            current = plans._result(
                session,
                plan_event,
                plan_receipt,
                current["confirmation"],
                created=False,
                reserved=reserved,
            )
            dependencies_match = (
                current["current_configuration_status"] == "matching"
                and current["current_source_status"] == "matching"
            )
            existing = [
                event
                for event in events.values()
                if event["identity"]["plan_id"] == plan_id
                and event["identity"]["prediction_id"] == prediction_id
            ]
            if len(existing) > 1:
                raise ValueError("counterfactual prediction identity ambiguous")
            if existing:
                event = existing[0]
                identity = event["identity"]
                if identity["intent_id"] != intent_id or identity["signal_id"] != signal_id:
                    raise ValueError("counterfactual scenario identity conflict")
                if (
                    event["plan_event_sha256"] != plan_event["event_sha256"]
                    or event["plan_receipt_sha256"] != plan_receipt["receipt_sha256"]
                    or event["plan_confirmation_sha256"]
                    != current["confirmation"]["confirmation_sha256"]
                ):
                    raise ValueError("counterfactual plan proof changed")
                _verify_historical(session, plan, event, now, check)
            else:
                _require_enabled(session)
                if not dependencies_match:
                    raise ValueError("counterfactual plan dependencies changed")
                if _source_hash() != _LOADED_SOURCE:
                    raise RuntimeError("counterfactual scenario source changed")
                linked = _verified(session, plan, intent_id, prediction_id, now)
                prediction, proof = linked["prediction"], linked["persistence_observation"]
                model_signal = _signal(
                    session.ledger,
                    signal_id,
                    plan,
                    prediction,
                    proof,
                    now,
                    current["current_model_status"],
                    check,
                )
                fund = policy.funds[prediction.fund_code]
                target = prediction.target_nav_date.isoformat()
                request_id = f"{plan_id}:{prediction.fund_code}:{target}"
                scenario_id = shadow.scenario_identity(
                    "counterfactual", request_id, "fixed-horizon-v1"
                )
                identity = {
                    "plan_id": plan_id,
                    "fund_code": prediction.fund_code,
                    "target_date": target,
                    "intent_id": intent_id,
                    "prediction_id": prediction_id,
                    "signal_id": signal_id,
                }
                key = directories._digest([plan_id, prediction.fund_code, target])
                if key in events:
                    raise ValueError("counterfactual target already has another prediction")
                scenario = {
                    "advice_id": prediction_id,
                    "fund_code": prediction.fund_code,
                    "execution_date": target,
                    "cutoff": _instant(prediction.deadline).isoformat(),
                    "amount": str(fund.amount),
                    "probability": prediction.p_up,
                    "rules": fund.rules.model_dump(mode="json"),
                    "identity": {
                        "strategy_account": "counterfactual",
                        "advice_request_id": request_id,
                        "scenario_version": "fixed-horizon-v1",
                        "snapshot_sha256": prediction.data_snapshot_sha256,
                        "method_id": prediction.method_id,
                    },
                }
                recorded = _instant(session.clock())
                if recorded < now or recorded > _instant(prediction.deadline):
                    raise ValueError("counterfactual scenario deadline passed")
                event = {
                    "schema": "shadow_counterfactual_scenario_v1",
                    "scenario_key": key,
                    "event_id": uuid.uuid4().hex,
                    "identity": identity,
                    "scenario_id": scenario_id,
                    "scenario": scenario,
                    "forecast": prediction.model_dump(mode="json"),
                    "forecast_observation": proof,
                    "plan_event_sha256": plan_event["event_sha256"],
                    "plan_receipt_sha256": plan_receipt["receipt_sha256"],
                    "plan_confirmation_sha256": current["confirmation"]["confirmation_sha256"],
                    "signal": model_signal,
                    "source_sha256": _LOADED_SOURCE,
                    "recorded_at": recorded.isoformat(),
                    "deadline": _instant(prediction.deadline).isoformat(),
                }
                event["event_sha256"] = directories._digest(event)
                _require_enabled(session)
                session.ledger._append(_EVENTS, event)
                registry._sync(session.ledger, _EVENTS, check)
            scenario_source_status = (
                "matching"
                if _source_hash() == _LOADED_SOURCE == event["source_sha256"]
                else "changed"
            )
            dependencies_match = dependencies_match and scenario_source_status == "matching"
            key = event["scenario_key"]
            receipt = receipts.get(key)
            binding = bindings.get(key)
            observation = observations.get(key)
            confirmation = confirmations.get(key)
            if receipt is None:
                _require_enabled(session)
                if not dependencies_match:
                    raise ValueError("counterfactual plan dependencies changed")
                if _source_hash() != _LOADED_SOURCE or event["source_sha256"] != _LOADED_SOURCE:
                    raise ValueError("counterfactual source changed during recovery")
                if _instant(session.clock()) > _instant(event["deadline"]):
                    return {
                        "status": "expired",
                        "reason": "scenario_observation_missing",
                        "event": event,
                    }
                linked = _verified(
                    session, plan, intent_id, prediction_id, _instant(session.clock())
                )
                if (
                    linked["persistence_observation"] != event["forecast_observation"]
                    or linked["prediction"].model_dump(mode="json") != event["forecast"]
                ):
                    raise ValueError("counterfactual forecast changed during recovery")
                receipt = {
                    "schema": "shadow_counterfactual_scenario_receipt_v1",
                    "scenario_key": key,
                    "event_id": event["event_id"],
                    "event_sha256": event["event_sha256"],
                    "observed_at": _instant(session.clock()).isoformat(),
                }
                if _instant(receipt["observed_at"]) > _instant(event["deadline"]):
                    raise ValueError("counterfactual scenario receipt late")
                _require_enabled(session)
                _append(session.ledger, _RECEIPTS, receipt, check)
            folder = session.root / "shadow-counterfactual"
            if folder.is_symlink():
                raise ValueError("counterfactual directory symlink rejected")
            if binding is None and _instant(session.clock()) > _instant(event["deadline"]):
                return {"status": "expired", "reason": "store_not_created", "event": event}
            if binding is None and not dependencies_match:
                raise ValueError("counterfactual plan dependencies changed")
            if binding is None:
                _require_enabled(session)
                folder.mkdir(mode=0o700, exist_ok=True)
            elif not folder.is_dir():
                raise ValueError("bound counterfactual directory unavailable")
            path = folder / f"{event['scenario_id']}.sqlite3"
            if binding is None:
                if path.exists() or path.is_symlink():
                    raise ValueError("unbound counterfactual store cannot be adopted")
                if _instant(session.clock()) > _instant(event["deadline"]):
                    return {"status": "expired", "reason": "store_not_created", "event": event}
                _require_enabled(session)
                store_identity = _initialize_store(path)
                binding = {
                    "schema": "shadow_counterfactual_store_binding_v1",
                    "scenario_key": key,
                    "event_id": event["event_id"],
                    "event_sha256": event["event_sha256"],
                    "device": store_identity["device"],
                    "inode": store_identity["inode"],
                    "observed_at": _instant(session.clock()).isoformat(),
                }
                _require_enabled(session)
                _append(session.ledger, _BINDINGS, binding, check)
            with _bound_database(path, binding, write=True) as (db, check_store):
                if not dependencies_match or session.settings.enabled is not True:
                    db.execute("PRAGMA query_only = ON")
                order = _read_order(path, event, binding, db=db)
                if order is None:
                    if observation is not None or confirmation is not None:
                        raise ValueError("observed counterfactual order unavailable")
                    _require_enabled(session)
                    if not dependencies_match:
                        raise ValueError("counterfactual plan dependencies changed")
                    if _source_hash() != _LOADED_SOURCE or event["source_sha256"] != _LOADED_SOURCE:
                        raise ValueError("counterfactual source changed before order")
                    if _instant(session.clock()) > _instant(event["deadline"]):
                        return {"status": "expired", "reason": "order_not_created", "event": event}
                    verify_now = _instant(session.clock())
                    if (
                        _instant(receipt["observed_at"]) >= verify_now
                        or _instant(binding["observed_at"]) >= verify_now
                    ):
                        raise ValueError(
                            "counterfactual decision or binding was not observed before order"
                        )
                    linked = _verified(session, plan, intent_id, prediction_id, verify_now)
                    if event["signal"]["status"] == "signal_available":
                        current_signal = _signal(
                            session.ledger,
                            signal_id,
                            plan,
                            linked["prediction"],
                            linked["persistence_observation"],
                            verify_now,
                            current["current_model_status"],
                            check,
                        )
                        if current_signal != event["signal"]:
                            raise ValueError("counterfactual signal changed before order")
                    _require_enabled(session)
                    _create_buy_tx(db, event, session.clock)
                    order = _read_order(path, event, binding, db=db)
                    if order is None:
                        raise ValueError("counterfactual order unavailable after creation")
                    _require_enabled(session)
                    check_store()
                    db.commit()
                    check_store()
            if _instant(receipt["observed_at"]) >= _instant(order["submitted_at"]) or _instant(
                binding["observed_at"]
            ) >= _instant(order["submitted_at"]):
                raise ValueError("counterfactual decision or binding was not observed before order")
            if observation is None and dependencies_match and session.settings.enabled is True:
                observation = {
                    "schema": "shadow_counterfactual_order_observation_v1",
                    "scenario_key": key,
                    "event_id": event["event_id"],
                    "event_sha256": event["event_sha256"],
                    "order_id": order["order_id"],
                    "order_submitted_at": order["submitted_at"],
                    "observed_at": _instant(session.clock()).isoformat(),
                }
                _require_enabled(session)
                _append(session.ledger, _OBSERVATIONS, observation, check)
                confirmed = _instant(session.clock())
                if confirmed <= _instant(event["deadline"]) and session.settings.enabled is True:
                    confirmation = {
                        "schema": "shadow_counterfactual_order_confirmation_v1",
                        "scenario_key": key,
                        "event_id": event["event_id"],
                        "event_sha256": event["event_sha256"],
                        "observation_sha256": observation["sha256"],
                        "observed_at": confirmed.isoformat(),
                    }
                    _append(session.ledger, _CONFIRMATIONS, confirmation, check)
            if observation is not None and (
                observation["order_id"] != order["order_id"]
                or observation["order_submitted_at"] != order["submitted_at"]
            ):
                raise ValueError("counterfactual order observation changed")
            if _read_order(path, event, binding) != order:
                raise ValueError("counterfactual order changed during observation")
            check()
            return {
                "status": "submitted" if confirmation is not None else "timing_unknown",
                "event": event,
                "scenario_path": str(path),
                "order": order,
                "decision_receipt": receipt,
                "binding": binding,
                "order_observation": observation,
                "order_confirmation": confirmation,
                "current_configuration_status": current["current_configuration_status"],
                "current_source_status": current["current_source_status"],
                "scenario_source_status": scenario_source_status,
                "forward_enabled": session.settings.enabled is True,
                "independent_time_authentication": "unknown",
                "formal_model_authorization": False,
            }
