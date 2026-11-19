# 功能概述：为受控暂定配对协议事前登记独立的到期清算条款及真实写后回执。
# 主要职责：LiquidationTerms 固定清算触发、范围、日历、等待和评价口径；
# register_liquidation_terms 写入或恢复开始前的同一条款和回执；
# read_liquidation_terms 校验已登记协议、绑定、条款身份和时间，缺条款返回 legacy。
# 代码库关系：复用比较协议账本、受控账户绑定与配对库事务；锁顺序为周期锁、
# 账本锁、主账户保留锁、配对库写保留锁。条款关联协议回执和账户绑定的原始哈希。
# 输入输出与副作用：登记只追加本地账本事件及实际回执，读取同步已有证明文件；
# 自动交接计划存在时核验已观察的固定版本、条款及账户初始化先后顺序；
# 无条款的旧协议保持原样。本模块不提交订单、不采集行情、不进行清算或评价。

import uuid
from typing import Literal

from pydantic import BaseModel, ConfigDict

from . import paired_portfolio_protocol as directories
from . import provisional_comparison_registry as registry
from . import provisional_paired_control as control
from . import provisional_paired_refresh as refresh
from . import provisional_trade_cases as cases
from .paired_portfolio_protocol import _digest
from .paper import _instant

_EVENTS = "provisional_liquidation_terms"
_RECEIPTS = "provisional_liquidation_term_receipts"
_SCHEMA = "provisional_liquidation_terms_v1"
_RECEIPT_SCHEMA = "provisional_liquidation_terms_receipt_v1"


class LiquidationTerms(BaseModel):
    """当前支持的清算契约，具体基金、日历、费用与窗口由绑定协议固定。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["provisional_liquidation_terms_v1"] = _SCHEMA
    trigger: Literal["after_end_date"] = "after_end_date"
    position_scope: Literal["all_available_units_per_fund_and_arm"] = (
        "all_available_units_per_fund_and_arm"
    )
    execution_date: Literal["next_open_session_after_actual_submission"] = (
        "next_open_session_after_actual_submission"
    )
    pending_buys: Literal["wait_for_confirmation_and_availability"] = (
        "wait_for_confirmation_and_availability"
    )
    blocked_redemptions: Literal["wait_and_report"] = "wait_and_report"
    fee_and_calendar: Literal["frozen_protocol_fund_rules"] = "frozen_protocol_fund_rules"
    terminal_evaluation: Literal["separate_from_original_window"] = "separate_from_original_window"


def _records(ledger, protocols, protocol_receipts, now):
    """核验所有事件和唯一回执，损坏时拒绝将其视为缺失。"""
    events, event_ids = {}, {}
    for event in ledger._read(_EVENTS):
        try:
            identity = event["identity"]
            protocol = protocols[identity["protocol_id"]]
            protocol_receipt = protocol_receipts[protocol["event_id"]]
            terms = LiquidationTerms.model_validate(identity["terms"]).model_dump(mode="json")
            uuid.UUID(event["event_id"])
            started = _instant(protocol["identity"]["policy"]["start_at"])
            if (
                set(event)
                != {"schema", "event_id", "terms_id", "identity", "recorded_at", "sha256"}
                or set(identity)
                != {
                    "protocol_id",
                    "protocol_event_id",
                    "protocol_event_sha256",
                    "protocol_receipt_sha256",
                    "binding_sha256",
                    "terms",
                }
                or event["schema"] != _SCHEMA
                or terms != identity["terms"]
                or identity["protocol_event_id"] != protocol["event_id"]
                or identity["protocol_event_sha256"] != protocol["event_sha256"]
                or identity["protocol_receipt_sha256"] != protocol_receipt["receipt_sha256"]
                or not isinstance(identity["binding_sha256"], str)
                or len(identity["binding_sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in identity["binding_sha256"])
                or event["terms_id"] != _digest(identity)
                or event["sha256"] != _digest({k: v for k, v in event.items() if k != "sha256"})
                or identity["protocol_id"] in events
                or event["event_id"] in event_ids
                or not _instant(protocol_receipt["observed_at"])
                <= _instant(event["recorded_at"])
                < started
                or _instant(event["recorded_at"]) > now
            ):
                raise ValueError("liquidation terms event invalid")
            events[identity["protocol_id"]] = event
            event_ids[event["event_id"]] = event
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ValueError("invalid liquidation terms registry") from exc
    receipts = {}
    for receipt in ledger._read(_RECEIPTS):
        try:
            event = event_ids[receipt["event_id"]]
            protocol_id = event["identity"]["protocol_id"]
            start = _instant(protocols[protocol_id]["identity"]["policy"]["start_at"])
            uuid.UUID(receipt["receipt_id"])
            if (
                set(receipt)
                != {
                    "schema",
                    "receipt_id",
                    "event_id",
                    "terms_id",
                    "event_sha256",
                    "observed_at",
                    "sha256",
                }
                or receipt["schema"] != _RECEIPT_SCHEMA
                or receipt["terms_id"] != event["terms_id"]
                or receipt["event_sha256"] != event["sha256"]
                or receipt["sha256"] != _digest({k: v for k, v in receipt.items() if k != "sha256"})
                or protocol_id in receipts
                or not _instant(event["recorded_at"]) <= _instant(receipt["observed_at"]) < start
                or _instant(receipt["observed_at"]) > now
            ):
                raise ValueError("liquidation terms receipt invalid")
            receipts[protocol_id] = receipt
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ValueError("invalid liquidation terms receipt") from exc
    return events, receipts


def _protocol(session, protocol_id, now):
    protocols, receipts = registry._records(session.ledger, now)
    # 保留两类载体的原始事件与观察回执；泛型完成观察只附在内存视图中。
    from . import generic_paired_carrier_registry as generic

    generic_events, generic_receipts, completions = generic._records(session.ledger, now)
    for raw in generic_events.values():
        key = raw["protocol_id"]
        if key in protocols:
            raise ValueError("comparison protocol identity collision")
        matches = [
            (obs, completions[attempt])
            for attempt, obs in generic_receipts.items()
            if obs["event_id"] == raw["event_id"] and attempt in completions
        ]
        if not matches:
            continue
        observation, completion = matches[0]
        post_sync = completion["completion_observation"]["post_sync_observation"]
        protocols[key] = {**raw, "_generic_post_sync": post_sync}
        receipts[raw["event_id"]] = observation
    event = protocols.get(protocol_id)
    if event is None:
        raise ValueError("registered comparison unavailable")
    if event["event_id"] not in receipts:
        raise ValueError("comparison protocol observation unavailable")
    if "_generic_post_sync" in event:
        identity = event["identity"]
        plan = generic._preplan(session, identity["policy"], identity["preplan"]["plan_id"], now)
        if plan != identity["preplan"]:
            raise ValueError("generic carrier preplan unavailable")
    else:
        registry._verify_bound_records(session, event, now)
    return event, protocols, receipts


def _result(protocol_id, event, receipt, *, created=False):
    if event is None:
        return {"status": "legacy", "protocol_id": protocol_id, "terms": None}
    return {
        "status": "ready" if receipt else "receipt_missing",
        "protocol_id": protocol_id,
        "terms_id": event["terms_id"],
        "terms": event["identity"]["terms"],
        "event": event,
        "durability_receipt": receipt,
        "identity_authentication": "local_controlled_records",
        "independent_time_authentication": "unknown",
        "created": created,
    }


def _binding(session, protocol_id, event, reserved, db, path):
    binding = control.verify_controlled_binding(
        session, path, protocol_id, reserved_account=reserved, db=db
    )
    if binding["timing_status"] != "before_start":
        raise ValueError("paired control binding was not established before start")
    if event is not None and event["identity"]["binding_sha256"] != binding["binding"]["sha256"]:
        raise ValueError("liquidation terms control binding changed")
    if event is not None and _instant(event["recorded_at"]) < _instant(
        binding["binding"]["recorded_at"]
    ):
        raise ValueError("liquidation terms predate control binding")
    return binding


def read_liquidation_terms(session, protocol_id):
    """读取事前条款；原协议无事件时返回 legacy，未写回执保持缺失。"""
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        _, protocols, protocol_receipts = _protocol(session, protocol_id, now)
        events, receipts = _records(session.ledger, protocols, protocol_receipts, now)
        event = events.get(protocol_id)
        if event is None:
            check()
            return _result(protocol_id, None, None)
        path = session.root / "provisional-paired" / f"{protocol_id}.sqlite3"
        with (
            cases._reserve_account(session) as reserved,
            refresh._database(path, session.clock) as (db, _, check_pair),
        ):
            db.execute("PRAGMA query_only = ON")
            _binding(session, protocol_id, event, reserved, db, path)
            control._sync(session.ledger, _EVENTS, check)
            if protocol_id in receipts:
                control._sync(session.ledger, _RECEIPTS, check)
            check_pair()
            check()
            return _result(protocol_id, event, receipts.get(protocol_id))


def _reject_lot_terms(session, protocol_id, protocols, protocol_receipts, now):
    """在共用账本锁内拒绝同协议已登记的逐批清算条款。"""
    from . import provisional_paired_lot_liquidation as lot_liquidation

    events, _ = lot_liquidation._records(session, protocols, protocol_receipts, now)
    if protocol_id in events:
        raise ValueError("lot liquidation terms already exist")


def _require_auto_plan(session, protocol_id, version, content, now, check):
    """自动交接已存在时，核验事前观察、固定版本与完整条款；手工协议直接通过。"""
    from . import provisional_auto_liquidation_plan as automatic

    _, events, observations = automatic._records(session, now)
    event = events.get(protocol_id)
    if event is None:
        return
    receipt = observations.get(event["event_id"])
    if receipt is None:
        raise ValueError("automatic liquidation plan observation unavailable")
    if automatic.plan_version(event) != version:
        raise ValueError("automatic liquidation plan version conflict")
    if event["identity"]["terms"] != content:
        raise ValueError("automatic liquidation plan terms conflict")
    plans, _, _ = control._records(session.ledger, now)
    matching = [p for p in plans.values() if p["identity"]["protocol_id"] == protocol_id]
    if len(matching) != 1 or _instant(receipt["observed_at"]) >= _instant(
        matching[0]["recorded_at"]
    ):
        raise ValueError("automatic liquidation plan observation order unavailable")
    control._sync(session.ledger, automatic._EVENTS, check)
    control._sync(session.ledger, automatic._RECEIPTS, check)


def register_liquidation_terms(session, protocol_id, terms):
    """在窗口开始前固定条款，按实际时钟写入或恢复观察回执。"""
    content = LiquidationTerms.model_validate(terms).model_dump(mode="json")
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        protocol, protocols, protocol_receipts = _protocol(session, protocol_id, now)
        if "_generic_post_sync" in protocol:
            raise ValueError("generic carrier requires lot liquidation terms")
        _reject_lot_terms(session, protocol_id, protocols, protocol_receipts, now)
        _require_auto_plan(session, protocol_id, "v1", content, now, check)
        events, receipts = _records(session.ledger, protocols, protocol_receipts, now)
        event = events.get(protocol_id)
        receipt = receipts.get(protocol_id)
        if event is not None and event["identity"]["terms"] != content:
            raise ValueError("liquidation terms already fixed")
        path = session.root / "provisional-paired" / f"{protocol_id}.sqlite3"
        with (
            cases._reserve_account(session) as reserved,
            refresh._database(path, session.clock) as (db, _, check_pair),
        ):
            db.execute("PRAGMA query_only = ON")
            binding = _binding(session, protocol_id, event, reserved, db, path)
            start = _instant(protocol["identity"]["policy"]["start_at"])
            if receipt is not None:
                control._sync(session.ledger, _EVENTS, check)
                control._sync(session.ledger, _RECEIPTS, check)
                check_pair()
                return _result(protocol_id, event, receipt)
            if binding["status"] != "ready" or binding["current_model_status"] != "available":
                raise ValueError("comparison dependencies unavailable for liquidation terms")
            recorded = _instant(session.clock())
            if recorded >= start:
                raise ValueError("liquidation terms must be observed before comparison start")
            created = event is None
            if event is None:
                identity = {
                    "protocol_id": protocol_id,
                    "protocol_event_id": protocol["event_id"],
                    "protocol_event_sha256": protocol["event_sha256"],
                    "protocol_receipt_sha256": protocol_receipts[protocol["event_id"]][
                        "receipt_sha256"
                    ],
                    "binding_sha256": binding["binding"]["sha256"],
                    "terms": content,
                }
                event = {
                    "schema": _SCHEMA,
                    "event_id": uuid.uuid4().hex,
                    "terms_id": _digest(identity),
                    "identity": identity,
                    "recorded_at": recorded.isoformat(),
                }
                event["sha256"] = _digest(event)
                session.ledger._append(_EVENTS, event)
            control._sync(session.ledger, _EVENTS, check)
            current = _binding(session, protocol_id, event, reserved, db, path)
            if current["status"] != "ready" or current["current_model_status"] != "available":
                raise ValueError("comparison dependencies changed during liquidation registration")
            observed = _instant(session.clock())
            _reject_lot_terms(session, protocol_id, protocols, protocol_receipts, observed)
            _require_auto_plan(session, protocol_id, "v1", content, observed, check)
            if observed < _instant(event["recorded_at"]) or observed >= start:
                raise ValueError("liquidation terms must be observed before comparison start")
            receipt = {
                "schema": _RECEIPT_SCHEMA,
                "receipt_id": uuid.uuid4().hex,
                "event_id": event["event_id"],
                "terms_id": event["terms_id"],
                "event_sha256": event["sha256"],
                "observed_at": observed.isoformat(),
            }
            receipt["sha256"] = _digest(receipt)
            session.ledger._append(_RECEIPTS, receipt)
            control._sync(session.ledger, _RECEIPTS, check)
            check_pair()
            check()
            return _result(protocol_id, event, receipt, created=created)
