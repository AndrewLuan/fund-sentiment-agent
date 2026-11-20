"""固定并提交暂定配对组合的逐基金动作。

freeze_action 验证已登记比较协议、前向预测及可选净盈利信号，将两臂动作先写入
Ledger 并记录同步后的观察；缺失或不可用的信号使用 NAV 基线。freeze_skip 固定
协调者决定暂不处理的基金及原因，为有序分配留出位置。abandon_decision 将依赖失效
或已过期且尚未执行的冻结动作记为独立终态，保留原决策并供后续基金继续处理。
apply_decision 使用相同的
协议、基金和目标日键，在独立配对 SQLite 的单个事务内写入两臂建议、订单及结果。

本模块复用 provisional_comparison_registry、provisional_paired_store、
provisional_comparison_policy 和 PaperStore 的事务 helper；锁顺序是周期、Ledger、
主账户和配对账户。两臂共享基金规则及排序，买入金额使用冻结预算与可用现金的较小值。
重试核验并复用已有结果；截止后已有结果可读取，并标注当前受控绑定的核验状态。
绑定丢失或库被复制时保留历史结果并标注身份未知；待处理决策保持过期。文件和数据库
身份变化、账本冲突及异常事务直接报错；依赖比较协议前重新同步其事件与写后回执，
并核验协议观察早于配对账户初始化；收益信号事件和可用回执在消费前也重新同步。
同步失败或先后不可区分时保留记录并拒绝操作。
本机时钟、资料来源及正式模型认证仍为未知；账户初始化计划由后续控制层绑定。
本模块不获取行情、不修改主账户，也不使用真实资金。
固定期限配对载体由 fixed_horizon_paired_guard 隔离；旧冻结、跳过、执行与放弃
入口在持有账本和配对库写事务时检查 guard 与 claim，发现隔离证据即拒绝写入。
"""

import json
import os
import sqlite3
import uuid
from contextlib import closing, contextmanager
from datetime import date
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

from . import fixed_horizon_paired_guard as fixed_guard
from . import forward_cycle_registry as cycles
from . import paired_portfolio_protocol as directories
from . import provisional_comparison_policy as comparison
from . import provisional_comparison_registry as registry
from . import provisional_future_signal as signals
from . import provisional_model_registry as models
from . import provisional_paired_control as control
from . import provisional_paired_store as paired
from . import provisional_trade_cases as cases
from . import sentiment_forecast_intent as forecasts
from .paired_portfolio_protocol import _digest
from .paper import AdviceIntent, FundRules, PaperStore, _instant, _offset

_EVENTS = "provisional_paired_daily_events"
_RECEIPTS = "provisional_paired_daily_receipts"
_SCHEMA = "provisional_paired_daily_v1"
_TABLE = "paired_daily_results"


def _sync(ledger, name, check):
    check()
    path = ledger.root / f"{name}.jsonl"
    with path.open("rb") as stream:
        os.fsync(stream.fileno())
    directories._sync_ledger_directory(ledger)
    check()


def _read_events(ledger, now):
    """检查业务键、事件及写后观察的唯一性、哈希和时间。"""
    by_id, keys, event_ids = {}, set(), set()
    for event in ledger._read(_EVENTS):
        try:
            if set(event) != {
                "schema",
                "decision_id",
                "event_id",
                "identity",
                "kind",
                "deadline",
                "recorded_at",
                "decision",
                "event_sha256",
            }:
                raise ValueError("daily event fields invalid")
            identity = event["identity"]
            if set(identity) != {
                "protocol_id",
                "store_sha256",
                "target_date",
                "fund_code",
                "intent_id",
                "prediction_id",
                "signal_id",
            }:
                raise ValueError("daily identity invalid")
            key = (identity["protocol_id"], identity["target_date"], identity["fund_code"])
            uuid.UUID(event["event_id"])
            date.fromisoformat(identity["target_date"])
            if (
                event["schema"] != _SCHEMA
                or event["kind"] not in {"action", "skip"}
                or key in keys
                or event["event_id"] in event_ids
                or event["decision_id"] != _digest(list(key))
                or event["event_sha256"]
                != _digest({k: v for k, v in event.items() if k != "event_sha256"})
                or _instant(event["recorded_at"]) > _instant(event["deadline"])
                or _instant(event["recorded_at"]) > now
            ):
                raise ValueError("daily event invalid")
            if event["kind"] == "skip":
                if any(
                    identity[k] is not None for k in ("intent_id", "prediction_id", "signal_id")
                ):
                    raise ValueError("skip identity invalid")
                if set(event["decision"]) != {"reason", "cycle_id", "cycle_sha256"}:
                    raise ValueError("skip decision invalid")
            elif not identity["intent_id"] or not identity["prediction_id"]:
                raise ValueError("action identity invalid")
            keys.add(key)
            event_ids.add(event["event_id"])
            by_id[event["decision_id"]] = event
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ValueError("invalid paired daily event") from exc
    receipts = {}
    by_event = {event["event_id"]: event for event in by_id.values()}
    for receipt in ledger._read(_RECEIPTS):
        try:
            event = by_event[receipt["event_id"]]
            if (
                set(receipt)
                != {"event_id", "decision_id", "event_sha256", "observed_at", "receipt_sha256"}
                or receipt["event_id"] in receipts
                or receipt["decision_id"] != event["decision_id"]
                or receipt["event_sha256"] != event["event_sha256"]
                or receipt["receipt_sha256"]
                != _digest({k: v for k, v in receipt.items() if k != "receipt_sha256"})
                or not _instant(event["recorded_at"]) <= _instant(receipt["observed_at"]) <= now
            ):
                raise ValueError("daily receipt invalid")
            receipts[receipt["event_id"]] = receipt
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ValueError("invalid paired daily receipt") from exc
    return by_id, receipts


@contextmanager
def _paired_database(path, clock):
    """固定普通文件身份并持有 SQLite 写事务。"""
    original = Path(path)
    if original.is_symlink():
        raise ValueError("symlink paired database rejected")
    target = original.resolve(strict=True)
    descriptor = os.open(target, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        initial = os.fstat(descriptor)

        def check():
            current = target.stat()
            if (
                original.is_symlink()
                or original.resolve(strict=True) != target
                or (current.st_dev, current.st_ino) != (initial.st_dev, initial.st_ino)
            ):
                raise ValueError("paired database identity changed")

        check()
        with closing(
            sqlite3.connect(target.as_uri() + "?mode=rw", uri=True, isolation_level=None)
        ) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                view = paired._inspect_db(db, now=_instant(clock()))
                yield db, view, check
            finally:
                if db.in_transaction:
                    db.rollback()
    finally:
        os.close(descriptor)


def _protocol(session, protocol_id, reserved, view, *, require_current=True):
    now = _instant(session.clock())
    events, receipts = registry._records(session.ledger, now)
    event = events.get(protocol_id)
    if event is None:
        raise ValueError("comparison protocol unavailable")
    receipt = receipts.get(event["event_id"])
    with directories._pinned_root(session.ledger) as check_root:
        registry._sync(session.ledger, registry._EVENTS, check_root)
        if receipt is not None:
            registry._sync(session.ledger, registry._RECEIPTS, check_root)
    registry._verify_bound_records(session, event, now)
    result = registry._with_current_status(
        session, event, registry._result(event, receipt, created=False), reserved
    )
    if (
        result["timing_status"] != "before_start"
        or _instant(view["started_at"]) <= _instant(receipt["observed_at"])
        or (
            require_current
            and (
                result["current_configuration_status"] != "matching"
                or result["current_source_status"] != "matching"
            )
        )
        or view["timing_status"] != "before_start"
        or view["identity"]["protocol_event_id"] != event["event_id"]
        or view["identity"]["protocol_event_sha256"] != event["event_sha256"]
        or view["identity"]["protocol"] != result["protocol"]
    ):
        raise ValueError("comparison protocol or paired account identity unavailable")
    return result


def _signal(ledger, signal_id, now):
    if signal_id is None:
        return None
    events, receipts = signals._records(ledger, now)
    matches = [event for event in events if event["signal_id"] == signal_id]
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError("signal identity ambiguous")
    event = matches[0]
    receipt = receipts.get(event["event_id"])
    with directories._pinned_root(ledger) as check_root:
        signals._sync(ledger, signals._NAME, check_root)
        if receipt is not None:
            signals._sync(ledger, signals._RECEIPTS, check_root)
    return {
        **event,
        "durability_receipt": receipt,
        "timing_status": "unknown"
        if receipt is None
        else "within_deadline"
        if _instant(receipt["observed_at"]) <= _instant(event["deadline"])
        else "after_deadline",
    }


def _action(session, protocol, intent_id, prediction_id, signal_id):
    verified = forecasts.verify_forecast_prediction(
        session.ledger, session.paper, intent_id=intent_id, prediction_id=prediction_id
    )
    now = _instant(session.clock())
    proof = verified["persistence_observation"]
    if (
        verified["prediction_persistence_status"] != "within_deadline"
        or proof is None
        or (_instant(proof["observed_at"]) >= now)
    ):
        raise ValueError("forecast persistence unavailable or not yet observed")
    model_status = {
        "model_id": protocol["protocol"]["candidate_model_id"],
        "status": protocol["current_model_status"],
    }
    signal = _signal(session.ledger, signal_id, now)
    decision = comparison.compare_actions(
        protocol["protocol"],
        verified["prediction"],
        signal=signal,
        model_status=model_status,
        observed_at=now,
    )
    return verified, decision, signal


def _receipt(ledger, event, check):
    observed = _instant(ledger.clock())
    if observed < _instant(event["recorded_at"]):
        raise ValueError("daily observation clock moved backwards")
    receipt = {
        "event_id": event["event_id"],
        "decision_id": event["decision_id"],
        "event_sha256": event["event_sha256"],
        "observed_at": observed.isoformat(),
    }
    receipt["receipt_sha256"] = _digest(receipt)
    ledger._append(_RECEIPTS, receipt)
    _sync(ledger, _RECEIPTS, check)
    return receipt


def _save_event(session, check, events, receipts, identity, kind, deadline, decision):
    key = (identity["protocol_id"], identity["target_date"], identity["fund_code"])
    decision_id = _digest(list(key))
    prior = events.get(decision_id)
    if prior:
        if prior["identity"] != identity or prior["kind"] != kind:
            raise ValueError("daily decision identity conflict")
        if prior["decision"] != decision:
            raise ValueError("daily decision changed during recovery")
        _sync(session.ledger, _EVENTS, check)
        receipt = receipts.get(prior["event_id"])
        if receipt is None and _instant(session.clock()) <= _instant(prior["deadline"]):
            receipt = _receipt(session.ledger, prior, check)
        elif receipt is not None:
            _sync(session.ledger, _RECEIPTS, check)
        return {**prior, "durability_receipt": receipt, "created": False}
    now = _instant(session.clock())
    if now > _instant(deadline):
        raise ValueError("daily decision deadline passed")
    event = {
        "schema": _SCHEMA,
        "decision_id": decision_id,
        "event_id": uuid.uuid4().hex,
        "identity": identity,
        "kind": kind,
        "deadline": _instant(deadline).isoformat(),
        "recorded_at": now.isoformat(),
        "decision": decision,
    }
    event["event_sha256"] = _digest(event)
    session.ledger._append(_EVENTS, event)
    _sync(session.ledger, _EVENTS, check)
    receipt = _receipt(session.ledger, event, check)
    return {**event, "durability_receipt": receipt, "created": True}


def freeze_action(session, paired_path, *, protocol_id, intent_id, prediction_id, signal_id=None):
    """固定一只基金的两臂动作，信号不可用时保留原 NAV 动作。"""
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        _require_enabled(session)
        with (
            cases._reserve_account(session) as reserved,
            _paired_database(paired_path, session.clock) as (db, view, check_pair),
        ):
            fixed_guard.require_legacy_carrier(session, db, protocol_id)
            protocol = _protocol(session, protocol_id, reserved, view)
            _require_control(session, paired_path, protocol_id, reserved, db)
            verified, decision, signal = _action(
                session, protocol, intent_id, prediction_id, signal_id
            )
            prediction = verified["prediction"]
            identity = {
                "protocol_id": protocol_id,
                "store_sha256": view["identity_sha256"],
                "target_date": prediction.target_nav_date.isoformat(),
                "fund_code": prediction.fund_code,
                "intent_id": intent_id,
                "prediction_id": prediction_id,
                "signal_id": signal_id,
            }
            frozen = {
                "comparison": decision,
                "forecast_observation": verified["persistence_observation"],
                "signal_event_sha256": signal["event_sha256"] if signal else None,
                "signal_receipt_sha256": signal["durability_receipt"]["receipt_sha256"]
                if signal and signal.get("durability_receipt")
                else None,
                "protocol_event_sha256": protocol["event_sha256"],
                "protocol_receipt_sha256": protocol["durability_receipt"]["receipt_sha256"],
            }
            events, receipts = _read_events(session.ledger, _instant(session.clock()))
            prior = events.get(
                _digest([protocol_id, identity["target_date"], identity["fund_code"]])
            )
            if prior and prior["kind"] == "action":
                # 调用时间随重试变化；固定动作的其余内容必须一致。
                frozen["comparison"]["observed_at"] = prior["decision"]["comparison"]["observed_at"]
            final_control = _require_control(session, paired_path, protocol_id, reserved, db)
            if (
                final_control["protocol"]["current_model_status"]
                != protocol["current_model_status"]
            ):
                raise ValueError("model status changed while freezing daily decision")
            _require_enabled(session)
            fixed_guard.require_legacy_carrier(session, db, protocol_id)
            check_pair()
            return _save_event(
                session, check, events, receipts, identity, "action", prediction.deadline, frozen
            )


def freeze_skip(session, paired_path, *, protocol_id, fund_code, target_date, reason):
    """协调者在截止前固定缺失基金及原因，供后续基金按既定顺序处理。"""
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("skip reason required")
    target = date.fromisoformat(str(target_date))
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        _require_enabled(session)
        with (
            cases._reserve_account(session) as reserved,
            _paired_database(paired_path, session.clock) as (db, view, check_pair),
        ):
            fixed_guard.require_legacy_carrier(session, db, protocol_id)
            protocol = _protocol(session, protocol_id, reserved, view)
            _require_control(session, paired_path, protocol_id, reserved, db)
            policy = protocol["protocol"]
            if fund_code not in policy["funds"]:
                raise ValueError("fund outside comparison")
            raw = (session.root / "cycle-latest.json").read_bytes()
            cycle = json.loads(raw)
            registered = cycles.read_cycle(session.ledger, cycle["registry"]["cycle_id"])
            now = _instant(session.clock())
            deadline = _instant(cycle["deadline"])
            if (
                cycle["target_nav_date"] != target.isoformat()
                or registered["context"]["target_nav_date"] != target.isoformat()
                or _instant(registered["context"]["deadline"]) != deadline
                or not _instant(policy["start_at"]) <= now <= deadline
                or target > date.fromisoformat(policy["end_date"])
                or _offset(
                    now.astimezone(ZoneInfo(policy["timezone"])).date(),
                    1,
                    FundRules.model_validate(policy["funds"][fund_code]["rules"]),
                )
                != target
            ):
                raise ValueError("skip is outside the current comparison window")
            identity = {
                "protocol_id": protocol_id,
                "store_sha256": view["identity_sha256"],
                "target_date": target.isoformat(),
                "fund_code": fund_code,
                "intent_id": None,
                "prediction_id": None,
                "signal_id": None,
            }
            decision = {
                "reason": reason,
                "cycle_id": cycle["registry"]["cycle_id"],
                "cycle_sha256": _digest(cycle),
            }
            events, receipts = _read_events(session.ledger, now)
            _require_enabled(session)
            fixed_guard.require_legacy_carrier(session, db, protocol_id)
            check_pair()
            return _save_event(
                session, check, events, receipts, identity, "skip", deadline, decision
            )


def _daily_table(db):
    db.execute(
        f"CREATE TABLE IF NOT EXISTS {_TABLE} (protocol_id TEXT NOT NULL, target_date TEXT NOT NULL, "
        "fund_code TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(protocol_id,target_date,fund_code))"
    )
    columns = db.execute(f"PRAGMA table_info({_TABLE})").fetchall()
    if [(x[1], x[5]) for x in columns] != [
        ("protocol_id", 1),
        ("target_date", 2),
        ("fund_code", 3),
        ("payload", 0),
    ]:
        raise ValueError("invalid paired daily table")
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='trigger' AND tbl_name=?", (_TABLE,)
    ).fetchone():
        raise ValueError("paired daily table triggers are not supported")


def _require_control(session, paired_path, protocol_id, reserved, db):
    binding = control.verify_controlled_binding(
        session, paired_path, protocol_id, reserved_account=reserved, db=db
    )
    if binding["status"] != "ready":
        raise ValueError("paired control binding is not ready")
    return binding


def _require_enabled(session):
    if session.settings.enabled is not True:
        raise ValueError("forward configuration is disabled")


def _prior_result(db, event, view):
    identity = event["identity"]
    row = db.execute(
        f"SELECT payload FROM {_TABLE} WHERE protocol_id=? AND target_date=? AND fund_code=?",
        (identity["protocol_id"], identity["target_date"], identity["fund_code"]),
    ).fetchone()
    if row is None:
        return None
    payload = paired._read_json(row[0])
    if (
        payload.get("decision_id") != event["decision_id"]
        or payload.get("event_sha256") != event["event_sha256"]
        or payload.get("payload_sha256")
        != _digest({k: v for k, v in payload.items() if k != "payload_sha256"})
    ):
        raise ValueError("paired daily result identity invalid")
    if event["kind"] == "skip":
        if (
            set(payload) != {"decision_id", "event_sha256", "status", "reason", "payload_sha256"}
            or payload["status"] != "skipped"
            or payload["reason"] != event["decision"]["reason"]
        ):
            raise ValueError("paired daily skip mismatch")
    elif payload.get("status") == "abandoned":
        if (
            set(payload)
            != {"decision_id", "event_sha256", "status", "reason", "observed_at", "payload_sha256"}
            or payload["reason"]
            not in {
                "deadline_expired",
                "configuration_disabled",
                "configuration_changed",
                "source_changed",
                "model_unavailable",
                "dependencies_unavailable",
                "decision_observation_unavailable",
            }
            or _instant(payload["observed_at"]) < _instant(event["recorded_at"])
        ):
            raise ValueError("paired abandoned decision invalid")
        for account_id, state in view["accounts"].items():
            request_id = f"{account_id}:{identity['fund_code']}:{identity['target_date']}"
            if any(a["intent"]["request_id"] == request_id for a in state.get("advices", [])):
                raise ValueError("abandoned decision has an existing advice")
    else:
        if (
            set(payload) != {"decision_id", "event_sha256", "status", "arms", "payload_sha256"}
            or payload["status"] != "applied"
            or set(payload.get("arms", {})) != {"baseline", "candidate"}
        ):
            raise ValueError("paired daily arm results invalid")
        decision = event["decision"]["comparison"]
        for arm, item in payload["arms"].items():
            if set(item) != {"account_id", "intent", "advice"}:
                raise ValueError("paired daily arm result invalid")
            state = view["accounts"][item["account_id"]]
            if state["policy"]["arm"] != arm:
                raise ValueError("paired daily account mismatch")
            expected = AdviceIntent(
                request_id=f"{item['account_id']}:{identity['fund_code']}:{identity['target_date']}",
                fund_code=identity["fund_code"],
                prediction_id=identity["prediction_id"],
                execution_date=identity["target_date"],
                deadline=decision["deadline"],
                probability=decision["nav_p_up"],
                action=decision[f"{arm}_action"],
            ).model_dump(mode="json")
            matches = [
                a
                for a in state.get("advices", [])
                if a["intent"]["request_id"] == item["intent"]["request_id"]
            ]
            if (
                len(matches) != 1
                or matches[0] != item["advice"]
                or matches[0]["intent"] != item["intent"]
                or item["intent"] != expected
            ):
                raise ValueError("paired daily advice mismatch")
    return payload


def _execute_arm(store, db, account_id, arm, event, state, policy):
    decision = event["decision"]["comparison"]
    code = decision["fund_code"]
    action = decision[f"{arm}_action"]
    request = f"{account_id}:{code}:{decision['target_nav_date']}"
    intent = AdviceIntent(
        request_id=request,
        fund_code=code,
        prediction_id=decision["prediction_id"],
        execution_date=decision["target_nav_date"],
        deadline=decision["deadline"],
        probability=decision["nav_p_up"],
        action=action,
    )
    advice = store._record_advice_batch_tx(db, account_id, [intent])[request]
    if advice["status"] != "pending":
        raise ValueError("unexpected existing paired advice")
    report = store._report_state(state, [], _instant(store.clock()))
    orders = [o for o in report["orders"] if o["fund_code"] == code]
    position = next((p for p in report["positions"] if p["fund_code"] == code), None)
    units = Decimal(position["units_exact"]) if position else Decimal(0)
    available = Decimal(position["available_units_exact"]) if position else Decimal(0)
    reason = None
    if action == "hold":
        status, reason = (
            "hold",
            decision["candidate_reason"] if arm == "candidate" else "nav_threshold",
        )
    elif any(order["status"] not in ("confirmed", "paid") for order in orders):
        status, reason = "blocked", "pending_order"
    elif any(order["execution_date"] == decision["target_nav_date"] for order in orders):
        status, reason = "blocked", "already_ordered"
    elif action == "buy" and units > 0:
        status, reason = "blocked", "already_holding"
    elif action == "sell" and available <= 0:
        status, reason = "blocked", "no_available_units"
    else:
        buy_limit = (
            policy["equal_sleeve_cap"]
            if policy.get("schema_version") == "generic_paired_carrier_v3"
            else policy["funds"][code]["initial_budget"]
        )
        if action != "buy":
            amount = None
        elif policy.get("schema_version") == "generic_paired_carrier_v3":
            from . import main_strategy_sizing_v2 as sizing

            if policy["sizing_rule"] != sizing.RULE:
                raise ValueError("paired sizing rule unavailable")
            amount = sizing.exact_order_amount(buy_limit, state["cash"])
        else:
            amount = min(Decimal(buy_limit), Decimal(state["cash"])).quantize(Decimal("0.01"))
        if action == "buy" and amount < Decimal("1"):
            status, reason = "blocked", "insufficient_cash"
        else:
            try:
                order = store._submit_order_tx(
                    db,
                    account_id,
                    request,
                    code,
                    action,
                    intent.execution_date,
                    policy["funds"][code]["rules"],
                    amount=str(amount) if amount is not None else None,
                    units=str(available) if action == "sell" else None,
                    prediction_id=intent.prediction_id,
                )
                status, reason = "submitted", "order_submitted"
            except ValueError as exc:
                known = {
                    "fund is closed to this transaction": "transaction_closed",
                    "fund has a pending order": "pending_order",
                    "insufficient cash": "insufficient_cash",
                    "insufficient confirmed units": "no_available_units",
                }
                if str(exc) not in known:
                    raise
                status, reason = "blocked", known[str(exc)]
    resolved = store._resolve_advice_tx(
        db,
        account_id,
        request,
        status=status,
        reason=reason,
        order_id=order["order_id"] if status == "submitted" else None,
    )
    return {"account_id": account_id, "intent": intent.model_dump(mode="json"), "advice": resolved}


def _revalidate_action(session, protocol, event):
    frozen = event["decision"]["comparison"]
    uses_signal = (
        frozen["baseline_action"] == "buy" and frozen["signal_status"] == "signal_available"
    )
    verified, current, signal = _action(
        session,
        protocol,
        event["identity"]["intent_id"],
        event["identity"]["prediction_id"],
        event["identity"]["signal_id"] if uses_signal else None,
    )
    current["observed_at"] = frozen["observed_at"]
    if not uses_signal:
        # 非买入动作或已固定的 NAV 回退不依赖后续到达的收益信号。
        for key in ("signal_status", "signal_id", "net_profit_probability", "candidate_reason"):
            current[key] = frozen[key]
    if (
        current != frozen
        or verified["persistence_observation"] != event["decision"]["forecast_observation"]
        or (
            uses_signal
            and (
                (signal["event_sha256"] if signal else None)
                != event["decision"]["signal_event_sha256"]
                or (
                    signal["durability_receipt"]["receipt_sha256"]
                    if signal and signal.get("durability_receipt")
                    else None
                )
                != event["decision"]["signal_receipt_sha256"]
            )
        )
    ):
        raise ValueError("daily decision dependencies changed")


def _verified_unavailable_model(session, protocol, reserved):
    """单独核验模型失效，区分缺失文件与检查期间的 I/O 和账本错误。"""
    model_id = protocol["protocol"]["candidate_model_id"]
    digest = protocol["protocol"]["candidate_model_sha256"]
    try:
        inspected = models.inspect_provisional_candidate(
            session, model_id, _reserved_account=reserved
        )
    except FileNotFoundError:
        model_root = session.root / "provisional-trade-models"
        directory = os.open(model_root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            try:
                os.stat(f"{digest}.bin", dir_fd=directory, follow_symlinks=False)
            except FileNotFoundError:
                return True
        finally:
            os.close(directory)
        raise
    events, _ = registry._records(session.ledger, _instant(session.clock()))
    registered = events[protocol["protocol_id"]]["identity"]["model"]
    if inspected["model_event_id"] != registered["event_id"]:
        raise ValueError("model inspection identity changed")
    status = inspected["status"]
    if status == "available":
        raise ValueError("model unavailable status not authenticated")
    if status not in {"training_case_changed", "source_changed", "timing_unknown"}:
        raise ValueError("model unavailable status not authenticated")
    return True


def _abandon_reason(session, protocol, event, receipt, reserved):
    """判断冻结动作当前为何不能安全执行；可执行时返回 None。"""
    now = _instant(session.clock())
    if now > _instant(event["deadline"]):
        return "deadline_expired"
    if session.settings.enabled is not True:
        return "configuration_disabled"
    if protocol["current_configuration_status"] != "matching":
        return "configuration_changed"
    if protocol["current_source_status"] != "matching":
        return "source_changed"
    if receipt is None or _instant(receipt["observed_at"]) > _instant(event["deadline"]):
        return "decision_observation_unavailable"
    if now <= _instant(receipt["observed_at"]):
        return None
    frozen = event["decision"]["comparison"]
    if (
        frozen["baseline_action"] == "buy"
        and frozen["signal_status"] == "signal_available"
        and protocol["current_model_status"] != "available"
    ):
        _verified_unavailable_model(session, protocol, reserved)
        return "model_unavailable"
    _revalidate_action(session, protocol, event)
    return None


def _verify_abandon_dependencies(session, event, protocol):
    """复核冻结动作引用的预测与已引用信号；完整性或 I/O 异常直接传播。"""
    identity = event["identity"]
    decision = event["decision"]
    frozen = decision["comparison"]
    if (
        decision["protocol_event_sha256"] != protocol["event_sha256"]
        or protocol["durability_receipt"] is None
        or decision["protocol_receipt_sha256"] != protocol["durability_receipt"]["receipt_sha256"]
        or (
            frozen["signal_status"] == "signal_available"
            and (
                identity["signal_id"] is None
                or decision["signal_event_sha256"] is None
                or decision["signal_receipt_sha256"] is None
            )
        )
    ):
        raise ValueError("frozen protocol or signal proof changed")
    verified = forecasts.verify_forecast_prediction(
        session.ledger,
        session.paper,
        intent_id=identity["intent_id"],
        prediction_id=identity["prediction_id"],
    )
    prediction = verified["prediction"]
    if (
        verified["prediction_persistence_status"] != "within_deadline"
        or verified["persistence_observation"] != decision["forecast_observation"]
        or prediction.prediction_id != frozen["prediction_id"]
        or prediction.fund_code != frozen["fund_code"]
        or prediction.target_nav_date.isoformat() != frozen["target_nav_date"]
        or prediction.method_id != frozen["nav_method_id"]
        or prediction.p_up != frozen["nav_p_up"]
        or prediction.data_snapshot_sha256 != frozen["data_snapshot_sha256"]
        or prediction.evidence_ids != frozen["evidence_ids"]
        or _instant(prediction.information_cutoff) != _instant(frozen["information_cutoff"])
        or _instant(prediction.deadline) != _instant(frozen["deadline"])
    ):
        raise ValueError("frozen forecast dependencies changed")
    if decision["signal_event_sha256"] is not None:
        signal = _signal(session.ledger, identity["signal_id"], _instant(session.clock()))
        if (
            signal is None
            or signal["event_sha256"] != decision["signal_event_sha256"]
            or (
                signal["durability_receipt"]["receipt_sha256"]
                if signal.get("durability_receipt")
                else None
            )
            != decision["signal_receipt_sha256"]
        ):
            raise ValueError("frozen signal dependencies changed")


def abandon_decision(session, paired_path, *, decision_id):
    """为未执行且无法执行的冻结动作记录可恢复终态，不创建建议或订单。"""
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        events, receipts = _read_events(session.ledger, _instant(session.clock()))
        if events:
            _sync(session.ledger, _EVENTS, check)
        if receipts:
            _sync(session.ledger, _RECEIPTS, check)
        event = events.get(decision_id)
        if event is None or event["kind"] != "action":
            raise ValueError("frozen action unavailable")
        with (
            cases._reserve_account(session) as reserved,
            _paired_database(paired_path, session.clock) as (db, view, check_pair),
        ):
            fixed_guard.require_legacy_carrier(session, db, event["identity"]["protocol_id"])
            protocol = _protocol(
                session, event["identity"]["protocol_id"], reserved, view, require_current=False
            )
            if view["identity_sha256"] != event["identity"]["store_sha256"]:
                raise ValueError("paired account identity changed")
            _daily_table(db)
            prior = _prior_result(db, event, view)
            if prior is not None:
                if prior["status"] != "abandoned":
                    raise ValueError("executed decision cannot be abandoned")
                return {**prior, "created": False}
            binding = control.verify_controlled_binding(
                session, paired_path, protocol["protocol_id"], reserved_account=reserved, db=db
            )
            if binding["timing_status"] != "before_start":
                raise ValueError("paired control binding was not established before start")
            identity = event["identity"]
            for account_id, state in view["accounts"].items():
                request_id = f"{account_id}:{identity['fund_code']}:{identity['target_date']}"
                if any(a["intent"]["request_id"] == request_id for a in state.get("advices", [])):
                    raise ValueError("decision already has an advice")
            _verify_abandon_dependencies(session, event, binding["protocol"])
            reason = _abandon_reason(
                session, binding["protocol"], event, receipts.get(event["event_id"]), reserved
            )
            if reason is None:
                raise ValueError("decision dependencies are still available")
            payload = {
                "decision_id": decision_id,
                "event_sha256": event["event_sha256"],
                "status": "abandoned",
                "reason": reason,
                "observed_at": _instant(session.clock()).isoformat(),
            }
            payload["payload_sha256"] = _digest(payload)
            db.execute(
                f"INSERT INTO {_TABLE} VALUES (?, ?, ?, ?)",
                (
                    identity["protocol_id"],
                    identity["target_date"],
                    identity["fund_code"],
                    json.dumps(payload, sort_keys=True),
                ),
            )
            final_binding = control.verify_controlled_binding(
                session, paired_path, protocol["protocol_id"], reserved_account=reserved, db=db
            )
            if final_binding["timing_status"] != "before_start":
                raise ValueError("paired control binding was not established before start")
            _verify_abandon_dependencies(session, event, final_binding["protocol"])
            final_events, final_receipts = _read_events(session.ledger, _instant(session.clock()))
            if final_events != events or final_receipts != receipts:
                raise ValueError("daily decision records changed during abandonment")
            if (
                _abandon_reason(
                    session,
                    final_binding["protocol"],
                    event,
                    final_receipts.get(event["event_id"]),
                    reserved,
                )
                != reason
            ):
                raise ValueError("decision abandonment reason changed")
            check_pair()
            fixed_guard.require_legacy_carrier(session, db, protocol["protocol_id"])
            check()
            db.commit()
            return {**payload, "created": True}


def apply_decision(session, paired_path, *, decision_id):
    """提交一只基金的双臂动作；同事务保存结果并支持截止后的只读重试。"""
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        events, receipts = _read_events(session.ledger, now)
        if events:
            _sync(session.ledger, _EVENTS, check)
        if receipts:
            _sync(session.ledger, _RECEIPTS, check)
        event = events.get(decision_id)
        if event is None:
            raise ValueError("daily decision unavailable")
        with (
            cases._reserve_account(session) as reserved,
            _paired_database(paired_path, session.clock) as (db, view, check_pair),
        ):
            fixed_guard.require_legacy_carrier(session, db, event["identity"]["protocol_id"])
            protocol = _protocol(
                session, event["identity"]["protocol_id"], reserved, view, require_current=False
            )
            if view["identity_sha256"] != event["identity"]["store_sha256"]:
                raise ValueError("paired account identity changed")
            _daily_table(db)
            prior = _prior_result(db, event, view)
            if prior is not None:
                identity_authentication = "unknown"
                try:
                    binding = control.verify_controlled_binding(
                        session,
                        paired_path,
                        event["identity"]["protocol_id"],
                        reserved_account=reserved,
                        db=db,
                    )
                    if binding["timing_status"] == "before_start":
                        check_pair()
                        check()
                        identity_authentication = binding["identity_authentication"]
                except (ValueError, OSError, sqlite3.Error):
                    pass
                db.rollback()
                return {
                    **prior,
                    "created": False,
                    "identity_authentication": identity_authentication,
                }
            _require_enabled(session)
            protocol = _protocol(session, event["identity"]["protocol_id"], reserved, view)
            _require_control(session, paired_path, protocol["protocol_id"], reserved, db)
            receipt = receipts.get(event["event_id"])
            if receipt is None or _instant(receipt["observed_at"]) > _instant(event["deadline"]):
                raise ValueError("daily decision observation unavailable or late")
            if now <= _instant(receipt["observed_at"]) or now > _instant(event["deadline"]):
                raise ValueError("daily decision is outside its execution window")
            code, target = event["identity"]["fund_code"], event["identity"]["target_date"]
            order = protocol["allocation"]["fund_order"]
            for previous in order[: order.index(code)]:
                previous_id = _digest([protocol["protocol_id"], target, previous])
                previous_event = events.get(previous_id)
                if previous_event is None or _prior_result(db, previous_event, view) is None:
                    raise ValueError("earlier fund must be applied or explicitly skipped")
            if event["kind"] == "skip":
                payload = {
                    "decision_id": decision_id,
                    "event_sha256": event["event_sha256"],
                    "status": "skipped",
                    "reason": event["decision"]["reason"],
                }
            else:
                _revalidate_action(session, protocol, event)
                store = object.__new__(PaperStore)
                store.path, store.clock = str(Path(paired_path).resolve()), session.clock
                arms = {}
                for account_id, state in view["accounts"].items():
                    arm = state["policy"]["arm"]
                    arms[arm] = _execute_arm(
                        store, db, account_id, arm, event, state, protocol["protocol"]
                    )
                protocol_after = _protocol(session, protocol["protocol_id"], reserved, view)
                _revalidate_action(session, protocol_after, event)
                payload = {
                    "decision_id": decision_id,
                    "event_sha256": event["event_sha256"],
                    "status": "applied",
                    "arms": arms,
                }
            if _instant(session.clock()) > _instant(event["deadline"]):
                raise ValueError("daily transaction crossed deadline")
            payload["payload_sha256"] = _digest(payload)
            db.execute(
                f"INSERT INTO {_TABLE} VALUES (?, ?, ?, ?)",
                (protocol["protocol_id"], target, code, json.dumps(payload, sort_keys=True)),
            )
            final_control = _require_control(
                session, paired_path, protocol["protocol_id"], reserved, db
            )
            if event["kind"] == "action":
                _revalidate_action(session, final_control["protocol"], event)
            _require_enabled(session)
            fixed_guard.require_legacy_carrier(session, db, protocol["protocol_id"])
            check_pair()
            check()
            db.commit()
            return {
                **payload,
                "created": True,
                "identity_authentication": final_control["identity_authentication"],
            }
