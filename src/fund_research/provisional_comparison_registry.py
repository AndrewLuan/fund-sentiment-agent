"""登记暂定双组合比较协议，并保留实际写后观察。

register 接收已有 LiveSession 和 ProvisionalComparisonPolicy，在周期锁、Ledger 锁
及主账户 SQLite 写保留锁下核对用户配置的基金与规则、NAV 方法、暂定模型事件及
回执。协议身份固定两臂共同的基金顺序、预算与资金分配规则，先同步登记事件，再
以实际时钟追加写后观察；观察在比较窗口开始后的记录标为迟到。相同协议重复登记
复用原身份；缺观察时的恢复使用实际恢复时间，不改变历史事件。

read_protocol 只读取并同步已有事件和回执，返回协议 event_id/event_sha256 供
provisional_paired_store 初始化，并比较当前磁盘、已加载源码与登记指纹，展示当前配置与模型状态。已存在的调用方声明
账户不由本模块追认。该登记服务本机暂定模拟，不获取行情、不创建账户或订单；
协议模型、来源真实性及独立时钟的正式认证状态沿用既有模块。
"""

import hashlib
import os
import re
import uuid
from decimal import Decimal
from pathlib import Path

from . import ledger as ledger_module
from . import paired_portfolio_protocol as directories
from . import paired_store
from . import provisional_comparison_policy as comparison
from . import provisional_model_registry as model_registry
from . import provisional_trade_cases as cases
from .models import Method, method_content_id
from .paired_portfolio_protocol import _digest
from .paper import _instant

_EVENTS = "provisional_comparison_protocols"
_RECEIPTS = "provisional_comparison_protocol_receipts"
_SCHEMA = "provisional_comparison_registry_v1"
_RECEIPT_SCHEMA = "provisional_comparison_protocol_receipt_v1"
_ALLOCATION = "sorted_funds_min_budget_available_cash_cent_half_even_v1"
_MINIMUM_AMOUNT = "1.00"


def _source_hash():
    digest = hashlib.sha256()
    for path in (
        Path(__file__),
        Path(comparison.__file__),
        Path(paired_store.__file__),
        Path(directories.__file__),
        Path(ledger_module.__file__),
    ):
        raw = path.read_bytes()
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    digest.update(model_registry._source_hash().encode())
    return digest.hexdigest()


_LOADED_SOURCE_HASH = _source_hash()


def _policy(value):
    return comparison.ProvisionalComparisonPolicy.model_validate(value).model_dump(mode="json")


def _allocation(policy):
    # paired_store 已在 Decimal 高精度上下文中汇总各基金预算。
    probe = {
        "protocol": policy,
        "protocol_event_id": "allocation-probe",
        "protocol_event_sha256": "0" * 64,
    }
    total = paired_store._states(probe)[0]["initial_cash"]
    return {
        "fund_order": sorted(policy["funds"]),
        "initial_cash": str(Decimal(total)),
        "sizing": _ALLOCATION,
        "minimum_buy_amount": _MINIMUM_AMOUNT,
    }


def _configuration(session, policy):
    if set(policy["funds"]) != set(session.funds):
        raise ValueError("comparison funds do not match configured funds")
    for code, fund in session.funds.items():
        if policy["funds"][code]["rules"] != fund.rules.model_dump(mode="json"):
            raise ValueError(f"comparison rules do not match configured fund: {code}")
    return {
        "funds": sorted(session.funds),
        "rules": {code: policy["funds"][code]["rules"] for code in sorted(session.funds)},
    }


def _method(session, policy, now):
    rows = [
        row
        for row in session.ledger.records("methods")
        if row.get("method_id") == policy["nav_method_id"]
    ]
    if len(rows) != 1:
        raise ValueError("comparison NAV method unavailable or ambiguous")
    method = Method.model_validate(rows[0])
    if (
        method_content_id(
            name=method.name,
            hypothesis=method.hypothesis,
            files=method.files,
            parent_method_id=method.parent_method_id,
        )
        != method.method_id
        or _instant(method.recorded_at) > now
    ):
        raise ValueError("comparison NAV method identity or time invalid")
    return method.model_dump(mode="json")


def _model(session, policy, now, reserved):
    events, receipts = model_registry._records(session.ledger, now)
    matches = [item for item in events if item["model_id"] == policy["candidate_model_id"]]
    if len(matches) != 1:
        raise ValueError("comparison model unavailable or ambiguous")
    event = matches[0]
    receipt = receipts.get(event["event_id"])
    if (
        receipt is None
        or event["model_sha256"] != policy["candidate_model_sha256"]
        or _instant(receipt["observed_at"]) > now
    ):
        raise ValueError("comparison model identity or receipt unavailable")
    status = model_registry.inspect_provisional_candidate(
        session, event["model_id"], _reserved_account=reserved
    )
    if status["status"] != "available" or status["model_event_id"] != event["event_id"]:
        raise ValueError("comparison model status unavailable")
    return {
        "model_id": event["model_id"],
        "model_sha256": event["model_sha256"],
        "event_id": event["event_id"],
        "event_sha256": event["event_sha256"],
        "receipt_id": receipt["receipt_id"],
        "receipt_sha256": receipt["receipt_sha256"],
        "receipt_observed_at": receipt["observed_at"],
    }


def _sync(ledger, name, check_root):
    check_root()
    with (ledger.root / f"{name}.jsonl").open("rb") as handle:
        os.fsync(handle.fileno())
    directories._sync_ledger_directory(ledger)
    check_root()


def _verify_bound_records(session, event, now):
    """将已登记的 NAV 与模型事件、回执重新关联至原账本。"""
    identity = event["identity"]
    policy = identity["policy"]
    if _method(session, policy, now) != identity["nav_method"]:
        raise ValueError("comparison NAV method record changed")
    events, receipts = model_registry._records(session.ledger, now)
    model = identity["model"]
    matches = [item for item in events if item["event_id"] == model["event_id"]]
    if len(matches) != 1:
        raise ValueError("comparison model event unavailable")
    current = matches[0]
    receipt = receipts.get(current["event_id"])
    if (
        current["model_id"] != model["model_id"]
        or current["model_sha256"] != model["model_sha256"]
        or current["event_sha256"] != model["event_sha256"]
        or receipt is None
        or receipt["receipt_id"] != model["receipt_id"]
        or receipt["receipt_sha256"] != model["receipt_sha256"]
        or receipt["observed_at"] != model["receipt_observed_at"]
    ):
        raise ValueError("comparison model event or receipt changed")
    model_registry._sync_ledger(session.ledger, model_registry._NAME)
    model_registry._sync_ledger(session.ledger, model_registry._RECEIPTS)


def _records(ledger, now):
    """校验全部协议及其唯一回执，出现损坏时保留原记录并报错。"""
    events, receipts = ledger._read(_EVENTS), ledger._read(_RECEIPTS)
    by_id, policies, by_event = {}, set(), {}
    for event in events:
        try:
            if set(event) != {
                "schema",
                "protocol_id",
                "event_id",
                "identity",
                "policy_sha256",
                "recorded_at",
                "event_sha256",
            }:
                raise ValueError("comparison event fields invalid")
            identity = event["identity"]
            if set(identity) != {
                "policy",
                "allocation",
                "configuration",
                "nav_method",
                "model",
                "source_sha256",
            }:
                raise ValueError("comparison event identity invalid")
            policy = _policy(identity["policy"])
            recorded = _instant(event["recorded_at"])
            uuid.UUID(event["event_id"])
            source = identity["source_sha256"]
            nav = Method.model_validate(identity["nav_method"])
            model = identity["model"]
            if (
                event["schema"] != _SCHEMA
                or policy != identity["policy"]
                or event["event_id"] in by_event
                or event["protocol_id"] in by_id
                or event["policy_sha256"] in policies
                or event["protocol_id"] != _digest(identity)
                or event["policy_sha256"] != _digest(policy)
                or event["event_sha256"]
                != _digest({k: v for k, v in event.items() if k != "event_sha256"})
                or identity["allocation"] != _allocation(policy)
                or identity["configuration"]
                != {
                    "funds": sorted(policy["funds"]),
                    "rules": {
                        code: policy["funds"][code]["rules"] for code in sorted(policy["funds"])
                    },
                }
                or not isinstance(source, str)
                or re.fullmatch(r"[a-f0-9]{64}", source) is None
                or nav.method_id != policy["nav_method_id"]
                or method_content_id(
                    name=nav.name,
                    hypothesis=nav.hypothesis,
                    files=nav.files,
                    parent_method_id=nav.parent_method_id,
                )
                != nav.method_id
                or _instant(nav.recorded_at) > recorded
                or set(model)
                != {
                    "model_id",
                    "model_sha256",
                    "event_id",
                    "event_sha256",
                    "receipt_id",
                    "receipt_sha256",
                    "receipt_observed_at",
                }
                or model["model_id"] != policy["candidate_model_id"]
                or model["model_sha256"] != policy["candidate_model_sha256"]
                or _instant(model["receipt_observed_at"]) > recorded
                or not _instant(policy["frozen_at"]) <= recorded < _instant(policy["start_at"])
                or recorded > now
            ):
                raise ValueError("comparison event identity or time invalid")
            uuid.UUID(model["event_id"])
            uuid.UUID(model["receipt_id"])
            for key in ("event_sha256", "receipt_sha256"):
                if re.fullmatch(r"[a-f0-9]{64}", model[key]) is None:
                    raise ValueError("comparison model proof invalid")
            by_id[event["protocol_id"]] = event
            by_event[event["event_id"]] = event
            policies.add(event["policy_sha256"])
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ValueError("invalid provisional comparison registry") from exc
    observations, seen = {}, set()
    for receipt in receipts:
        try:
            event = by_event[receipt["event_id_ref"]]
            if (
                set(receipt)
                != {
                    "schema",
                    "receipt_id",
                    "event_id_ref",
                    "protocol_id",
                    "event_sha256_ref",
                    "observed_at",
                    "receipt_sha256",
                }
                or receipt["schema"] != _RECEIPT_SCHEMA
                or receipt["receipt_id"] in seen
                or event["event_id"] in observations
                or receipt["protocol_id"] != event["protocol_id"]
                or receipt["event_sha256_ref"] != event["event_sha256"]
                or receipt["receipt_sha256"]
                != _digest({k: v for k, v in receipt.items() if k != "receipt_sha256"})
                or not _instant(event["recorded_at"]) <= _instant(receipt["observed_at"]) <= now
            ):
                raise ValueError("comparison receipt identity or time invalid")
            uuid.UUID(receipt["receipt_id"])
            seen.add(receipt["receipt_id"])
            observations[event["event_id"]] = receipt
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ValueError("invalid provisional comparison receipt") from exc
    return by_id, observations


def _result(event, receipt, *, created):
    before = receipt is not None and _instant(receipt["observed_at"]) < _instant(
        event["identity"]["policy"]["start_at"]
    )
    return {
        "protocol_id": event["protocol_id"],
        "event_id": event["event_id"],
        "event_sha256": event["event_sha256"],
        "protocol": event["identity"]["policy"],
        "allocation": event["identity"]["allocation"],
        "recorded_at": event["recorded_at"],
        "durability_receipt": receipt,
        "timing_status": "unknown"
        if receipt is None
        else "before_start"
        if before
        else "after_start",
        "identity_authentication": "local_registered_records",
        "independent_time_authentication": "unknown",
        "formal_model_authorization": False,
        "created": created,
    }


def _with_current_status(session, event, result, reserved=None):
    """历史登记和当前依赖分别展示，供后续执行入口再次检查。"""
    identity = event["identity"]
    try:
        configuration = (
            "matching"
            if _configuration(session, identity["policy"]) == identity["configuration"]
            else "changed"
        )
    except (ValueError, KeyError, TypeError):
        configuration = "changed"
    try:
        inspected = model_registry.inspect_provisional_candidate(
            session, identity["model"]["model_id"], _reserved_account=reserved
        )
        model_status = (
            inspected["status"]
            if inspected["model_event_id"] == identity["model"]["event_id"]
            else "changed"
        )
    except (OSError, ValueError, RuntimeError, KeyError):
        model_status = "unavailable"
    result["current_configuration_status"] = configuration
    result["current_model_status"] = model_status
    result["current_source_status"] = (
        "matching"
        if _source_hash() == _LOADED_SOURCE_HASH == identity["source_sha256"]
        else "changed"
    )
    return result


def _append_observation(session, event, check, *, created):
    """同步协议事件后按实际时钟写观察，调用方负责保持账户写保留锁。"""
    observed = _instant(session.clock())
    if observed < _instant(event["recorded_at"]):
        raise ValueError("comparison observation clock moved backwards")
    receipt = {
        "schema": _RECEIPT_SCHEMA,
        "receipt_id": uuid.uuid4().hex,
        "event_id_ref": event["event_id"],
        "protocol_id": event["protocol_id"],
        "event_sha256_ref": event["event_sha256"],
        "observed_at": observed.isoformat(),
    }
    receipt["receipt_sha256"] = _digest(receipt)
    session.ledger._append(_RECEIPTS, receipt)
    _sync(session.ledger, _RECEIPTS, check)
    if _instant(session.clock()) < observed:
        raise ValueError("comparison receipt clock moved backwards")
    return _result(event, receipt, created=created)


def register(session, protocol):
    """登记新协议，或以实际时钟恢复已有事件的写后观察。"""
    policy = _policy(protocol)
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        events, observations = _records(session.ledger, now)
        policy_sha = _digest(policy)
        matches = [event for event in events.values() if event["policy_sha256"] == policy_sha]
        if len(matches) > 1:
            raise ValueError("comparison policy identity ambiguous")
        if matches:
            event = matches[0]
            _sync(session.ledger, _EVENTS, check)
            _verify_bound_records(session, event, _instant(session.clock()))
            receipt = observations.get(event["event_id"])
            if receipt is not None:
                _sync(session.ledger, _RECEIPTS, check)
                return _with_current_status(session, event, _result(event, receipt, created=False))
            with cases._reserve_account(session) as reserved:
                if _instant(session.clock()) < _instant(policy["start_at"]):
                    identity = event["identity"]
                    if (
                        _source_hash() != identity["source_sha256"]
                        or _configuration(session, policy) != identity["configuration"]
                        or _method(session, policy, _instant(session.clock()))
                        != identity["nav_method"]
                        or _model(session, policy, _instant(session.clock()), reserved)
                        != identity["model"]
                    ):
                        raise ValueError("comparison dependencies changed during recovery")
                return _with_current_status(
                    session,
                    event,
                    _append_observation(session, event, check, created=False),
                    reserved,
                )
        else:
            if _instant(policy["frozen_at"]) > now or now >= _instant(policy["start_at"]):
                raise ValueError("comparison registration is outside the future window")
            if _source_hash() != _LOADED_SOURCE_HASH:
                raise RuntimeError("comparison registry source changed; reload modules")
            with cases._reserve_account(session) as reserved:
                config = _configuration(session, policy)
                nav = _method(session, policy, now)
                model = _model(session, policy, now, reserved)
                recorded = _instant(session.clock())
                if recorded < now or recorded >= _instant(policy["start_at"]):
                    raise ValueError("comparison registration is outside the future window")
                identity = {
                    "policy": policy,
                    "allocation": _allocation(policy),
                    "configuration": config,
                    "nav_method": nav,
                    "model": model,
                    "source_sha256": _LOADED_SOURCE_HASH,
                }
                event = {
                    "schema": _SCHEMA,
                    "protocol_id": _digest(identity),
                    "event_id": uuid.uuid4().hex,
                    "identity": identity,
                    "policy_sha256": policy_sha,
                    "recorded_at": recorded.isoformat(),
                }
                event["event_sha256"] = _digest(event)
                session.ledger._append(_EVENTS, event)
                _sync(session.ledger, _EVENTS, check)
                # 在受控写锁内复验模型、方法和配置，避免登记与依赖不一致。
                if (
                    _configuration(session, policy) != config
                    or _method(session, policy, _instant(session.clock())) != nav
                    or _model(session, policy, _instant(session.clock()), reserved) != model
                    or _source_hash() != _LOADED_SOURCE_HASH
                ):
                    raise ValueError("comparison dependencies changed during registration")
                return _with_current_status(
                    session,
                    event,
                    _append_observation(session, event, check, created=True),
                    reserved,
                )


def read_protocol(session, protocol_id):
    """只读查看已登记协议和实际观察，保留缺回执及迟到状态。"""
    if not isinstance(protocol_id, str) or re.fullmatch(r"[a-f0-9]{64}", protocol_id) is None:
        raise ValueError("invalid comparison protocol identity")
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        events, receipts = _records(session.ledger, now)
        event = events.get(protocol_id)
        if event is None:
            raise ValueError("comparison protocol unavailable")
        _sync(session.ledger, _EVENTS, check)
        _verify_bound_records(session, event, _instant(session.clock()))
        receipt = receipts.get(event["event_id"])
        if receipt:
            _sync(session.ledger, _RECEIPTS, check)
        return _with_current_status(session, event, _result(event, receipt, created=False))
