"""登记无旧模型依赖的通用配对载体及事前本机观察。

依赖已观察的自动前置计划、现有 NAV 方法与当前基金配置；独立维护 v2
账本，重试恢复使用实际时钟。v3 配置验证本金及等额买入资金，
v2 保留原预算总额语义。该模块不创建账户、订单或模型。
"""

import hashlib
import platform
import sqlite3
import uuid
from importlib import metadata
from pathlib import Path

from . import generic_paired_carrier_policy as carrier_policy
from . import models as model_module
from . import paired_action_rules, paired_store, paper
from . import paired_portfolio_protocol as directories
from . import provisional_comparison_registry as legacy
from .paper import _instant

_EVENTS = "generic_paired_carrier_events"
_OBSERVATIONS = "generic_paired_carrier_observations"
_COMPLETIONS = "generic_paired_carrier_completions"
_ACKS = "generic_paired_carrier_completion_observations"
_ACK_CONFIRMATIONS = "generic_paired_carrier_completion_sync_observations"
_UNCERTAINTIES = "generic_paired_carrier_uncertainties"
_SCHEMA = "generic_paired_carrier_registry_v2"


def _source():
    paths = (
        Path(__file__),
        Path(carrier_policy.__file__),
        Path(carrier_policy.sizing.__file__),
        Path(legacy.__file__),
        Path(directories.__file__),
        Path(paired_store.__file__),
        Path(paper.__file__),
        Path(model_module.__file__),
        Path(paired_action_rules.__file__),
        Path(__file__).with_name("fixed_horizon_paired_auto_plan.py"),
    )
    identity = {
        "modules": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        "runtime": {
            "python_implementation": platform.python_implementation(),
            "python_version": platform.python_version(),
            "sqlite_version": sqlite3.sqlite_version,
            "distributions": {
                name: metadata.version(name)
                for name in ("pydantic", "exchange-calendars", "pandas", "numpy")
            },
        },
    }
    return directories._digest(identity)


_LOADED_SOURCE = _source()


def _policy(value):
    return carrier_policy.parse_generic_policy(value).model_dump(mode="json")


def _records(ledger, now):
    events, observations, completions, hashes = {}, {}, {}, set()
    for event in ledger._read(_EVENTS):
        uuid.UUID(event["event_id"])
        ident = event["identity"]
        policy = _policy(ident["policy"])
        if (
            set(event)
            != {
                "schema",
                "event_id",
                "protocol_id",
                "identity",
                "policy_sha256",
                "recorded_at",
                "event_sha256",
            }
            or set(ident)
            != {"policy", "allocation", "configuration", "nav_method", "preplan", "source_sha256"}
            or event["schema"] != _SCHEMA
            or event["event_id"] in events
            or policy != ident["policy"]
            or event["policy_sha256"] != directories._digest(policy)
            or event["protocol_id"] != directories._digest(ident)
            or event["event_sha256"]
            != directories._digest({k: v for k, v in event.items() if k != "event_sha256"})
            or event["policy_sha256"] in hashes
            or set(ident["preplan"])
            != {"plan_id", "event_id", "event_sha256", "confirmation_sha256", "confirmed_at"}
            or not _instant(ident["preplan"]["confirmed_at"]) < _instant(event["recorded_at"])
            or not _instant(policy["frozen_at"])
            <= _instant(event["recorded_at"])
            < _instant(policy["start_at"])
            or _instant(event["recorded_at"]) > now
        ):
            raise ValueError("generic carrier event invalid")
        hashes.add(event["policy_sha256"])
        events[event["event_id"]] = event
    for row in ledger._read(_OBSERVATIONS):
        event = events[row["event_id"]]
        uuid.UUID(row["attempt_id"])
        if (
            set(row)
            != {
                "event_id",
                "attempt_id",
                "protocol_id",
                "event_sha256",
                "observed_at",
                "receipt_sha256",
            }
            or row["attempt_id"] in observations
            or row["protocol_id"] != event["protocol_id"]
            or row["event_sha256"] != event["event_sha256"]
            or row["receipt_sha256"]
            != directories._digest({k: v for k, v in row.items() if k != "receipt_sha256"})
            or not _instant(event["recorded_at"])
            <= _instant(row["observed_at"])
            < _instant(event["identity"]["policy"]["start_at"])
            or _instant(row["observed_at"]) > now
        ):
            raise ValueError("generic carrier observation invalid")
        observations[row["attempt_id"]] = row
    for row in ledger._read(_COMPLETIONS):
        obs = observations[row["attempt_id"]]
        event = events[obs["event_id"]]
        if (
            set(row)
            != {"event_id", "attempt_id", "receipt_sha256", "observed_at", "completion_sha256"}
            or row["attempt_id"] in completions
            or row["event_id"] != obs["event_id"]
            or row["receipt_sha256"] != obs["receipt_sha256"]
            or row["completion_sha256"]
            != directories._digest({k: v for k, v in row.items() if k != "completion_sha256"})
            or not _instant(obs["observed_at"])
            <= _instant(row["observed_at"])
            < _instant(event["identity"]["policy"]["start_at"])
            or _instant(row["observed_at"]) > now
        ):
            raise ValueError("generic carrier completion invalid")
        completions[row["attempt_id"]] = row
    uncertain = set()
    for marker in ledger._read(_UNCERTAINTIES):
        attempt = marker["attempt_id"]
        if (
            set(marker) != {"event_id", "attempt_id", "reason", "recorded_at", "sha256"}
            or attempt in uncertain
            or attempt not in observations
            or marker["event_id"] != observations[attempt]["event_id"]
            or marker["reason"]
            not in {
                "observation_sync_failed",
                "completion_sync_failed",
                "ack_sync_failed",
                "ack_confirmation_sync_failed",
                "dependency_changed",
                "deadline_crossed",
            }
            or marker["sha256"]
            != directories._digest({k: v for k, v in marker.items() if k != "sha256"})
            or _instant(marker["recorded_at"]) > now
        ):
            raise ValueError("generic carrier uncertainty invalid")
        uncertain.add(attempt)
    acknowledgements = {}
    for row in ledger._read(_ACKS):
        attempt = row["attempt_id"]
        completion = completions[attempt]
        event = events[completion["event_id"]]
        if (
            set(row) != {"event_id", "attempt_id", "completion_sha256", "observed_at", "sha256"}
            or attempt in acknowledgements
            or row["event_id"] != completion["event_id"]
            or row["completion_sha256"] != completion["completion_sha256"]
            or row["sha256"] != directories._digest({k: v for k, v in row.items() if k != "sha256"})
            or not _instant(completion["observed_at"])
            <= _instant(row["observed_at"])
            < _instant(event["identity"]["policy"]["start_at"])
            or _instant(row["observed_at"]) > now
        ):
            raise ValueError("generic carrier completion observation invalid")
        acknowledgements[attempt] = row
    ack_confirmations = {}
    for row in ledger._read(_ACK_CONFIRMATIONS):
        attempt = row["attempt_id"]
        ack = acknowledgements[attempt]
        event = events[ack["event_id"]]
        if (
            set(row) != {"event_id", "attempt_id", "ack_sha256", "observed_at", "sha256"}
            or attempt in ack_confirmations
            or row["event_id"] != ack["event_id"]
            or row["ack_sha256"] != ack["sha256"]
            or row["sha256"] != directories._digest({k: v for k, v in row.items() if k != "sha256"})
            or not _instant(ack["observed_at"])
            <= _instant(row["observed_at"])
            < _instant(event["identity"]["policy"]["start_at"])
            or _instant(row["observed_at"]) > now
        ):
            raise ValueError("generic carrier completion sync observation invalid")
        ack_confirmations[attempt] = row
    completions = {
        key: {
            **row,
            "completion_observation": {
                **acknowledgements[key],
                "post_sync_observation": ack_confirmations[key],
            },
        }
        for key, row in completions.items()
        if key in acknowledgements and key in ack_confirmations and key not in uncertain
    }
    for event in events.values():
        if (
            sum(
                obs["event_id"] == event["event_id"] and key in completions
                for key, obs in observations.items()
            )
            > 1
        ):
            raise ValueError("generic carrier completion ambiguous")
    return events, observations, completions


def _preplan(session, policy, preplan_id, now):
    # 延迟导入避免通用载体与固定策略准备模块循环初始化。
    from . import fixed_horizon_paired_auto_plan as automatic

    plans = automatic.read_plans(session, now=now)
    found = [item for item in plans if item["plan_id"] == preplan_id]
    if not found:
        return None
    if len(found) != 1:
        raise ValueError("generic carrier preplan ambiguous")
    item = found[0]
    event, proof = item["event"], item["observation"]
    if proof is None:
        return None
    identity = event["identity"]
    if (
        event not in session.ledger._read(automatic._EVENTS)
        or event["record_id"] != preplan_id
        or event["record_id"] != directories._digest(identity)
        or event["sha256"] != directories._digest({k: v for k, v in event.items() if k != "sha256"})
        or identity["carrier_policy"] != policy
        or identity["carrier_policy_sha256"] != directories._digest(policy)
        or identity["fixed_policy_template_sha256"] != policy["fixed_template_sha256"]
        or identity["liquidation_version"] != "v2"
    ):
        raise ValueError("generic carrier preplan identity mismatch")
    obs, completion, synced = proof["observation"], proof["completion"], proof["sync_observation"]
    confirmation = synced["confirmation"]
    post_sync = synced["post_sync_observation"]
    raw_sync = {
        k: v for k, v in synced.items() if k not in {"confirmation", "post_sync_observation"}
    }
    if (
        any(
            row.get("event_id") != event["event_id"]
            for row in (obs, completion, raw_sync, confirmation, post_sync)
        )
        or len(
            {row.get("attempt_id") for row in (obs, completion, raw_sync, confirmation, post_sync)}
        )
        != 1
        or obs.get("event_sha256") != event["sha256"]
        or completion.get("observation_sha256") != obs.get("sha256")
        or raw_sync.get("completion_sha256") != completion.get("sha256")
        or confirmation.get("sync_sha256") != raw_sync.get("sha256")
        or post_sync.get("confirmation_sha256") != confirmation.get("sha256")
        or any(
            row.get("sha256")
            != directories._digest({k: v for k, v in row.items() if k != "sha256"})
            for row in (obs, completion, raw_sync, confirmation, post_sync)
        )
        or any(
            row.get("attempt_id") == obs.get("attempt_id")
            for row in session.ledger._read(automatic._SYNCS + "_uncertainties")
        )
        or obs not in session.ledger._read(automatic._OBSERVATIONS)
        or completion not in session.ledger._read(automatic._COMPLETIONS)
        or raw_sync not in session.ledger._read(automatic._SYNCS)
        or confirmation not in session.ledger._read(automatic._SYNCS + "_confirmations")
        or post_sync
        not in session.ledger._read(automatic._SYNCS + "_confirmation_sync_observations")
        or not _instant(event["recorded_at"])
        <= _instant(obs["observed_at"])
        <= _instant(completion["observed_at"])
        <= _instant(synced["observed_at"])
        <= _instant(confirmation["observed_at"])
        <= _instant(post_sync["observed_at"])
        < _instant(policy["start_at"])
        or _instant(post_sync["observed_at"]) > now
    ):
        raise ValueError("generic carrier preplan observation invalid")
    return {
        "plan_id": preplan_id,
        "event_id": event["event_id"],
        "event_sha256": event["sha256"],
        "confirmation_sha256": post_sync["sha256"],
        "confirmed_at": post_sync["observed_at"],
    }


def _configuration(session, policy):
    from decimal import Decimal

    if policy.get("schema_version") == "generic_paired_carrier_v3":
        policy = carrier_policy.parse_generic_policy(policy).model_dump(mode="json")
    base = legacy._configuration(session, policy)
    settings = session.settings
    if (
        settings.enabled is not True
        or policy["buy_threshold"] != settings.buy_threshold
        or policy["sell_threshold"] != settings.sell_threshold
        or (
            Decimal(policy["initial_cash"])
            if policy.get("schema_version") == "generic_paired_carrier_v3"
            else sum(
                (Decimal(item["initial_budget"]) for item in policy["funds"].values()), Decimal(0)
            )
        )
        != Decimal(str(settings.initial_cash))
    ):
        raise ValueError("generic carrier configuration mismatch")
    return {
        **base,
        "buy_threshold": settings.buy_threshold,
        "sell_threshold": settings.sell_threshold,
        "initial_cash": str(settings.initial_cash),
        "forecast_time": settings.forecast_time,
    }


def _same_configuration(current, frozen):
    """本金按精确数值比较，其他冻结配置保留逐字段身份。"""
    from decimal import Decimal, InvalidOperation

    if not isinstance(current, dict) or not isinstance(frozen, dict) or set(current) != set(frozen):
        return False
    try:
        left, right = Decimal(current["initial_cash"]), Decimal(frozen["initial_cash"])
        return (
            left.is_finite()
            and right.is_finite()
            and left == right
            and {k: v for k, v in current.items() if k != "initial_cash"}
            == {k: v for k, v in frozen.items() if k != "initial_cash"}
        )
    except (KeyError, TypeError, InvalidOperation):
        return False


def _result(event, receipt, completion, *, created):
    return {
        "status": "ready" if completion else "unknown",
        "protocol_id": event["protocol_id"],
        "event_id": event["event_id"],
        "event_sha256": event["event_sha256"],
        "protocol": event["identity"]["policy"],
        "allocation": event["identity"]["allocation"],
        "preplan": event["identity"]["preplan"],
        "durability_receipt": receipt,
        "completion": completion,
        "timing_status": "before_start" if completion else "unknown",
        "created": created,
        "preplan_authentication": "local_ledger_records",
        "independent_time_authentication": "unknown",
        "observation_durability_authentication": "unknown",
        "formal_model_authorization": False,
        "execution_authorized": False,
        "identity_authentication": "local_registered_records",
        "current_model_status": "not_applicable",
    }


def register_carrier(session, policy, *, preplan_id):
    """在窗口前登记或恢复同身份载体；缺真实前置计划时等待。"""
    policy = _policy(policy)
    if (
        not isinstance(preplan_id, str)
        or len(preplan_id) != 64
        or any(c not in "0123456789abcdef" for c in preplan_id)
    ):
        raise ValueError("invalid generic carrier preplan identity")
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        if session.settings.enabled is not True:
            return {"status": "waiting", "reason": "forward_configuration_disabled"}
        if _source() != _LOADED_SOURCE:
            return {"status": "waiting", "reason": "generic_carrier_source_changed"}
        try:
            preplan = _preplan(session, policy, preplan_id, now)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            return {"status": "unknown", "reason": "preplan_invalid", "detail": str(exc)}
        if preplan is None:
            return {"status": "waiting", "reason": "preplan_observation_unavailable"}
        events, receipts, completions = _records(session.ledger, now)
        matches = [x for x in events.values() if x["policy_sha256"] == directories._digest(policy)]
        if len(matches) > 1:
            raise ValueError("generic carrier policy ambiguous")
        if now >= _instant(policy["start_at"]):
            return {"status": "waiting", "reason": "generic_carrier_window_unavailable"}
        config = _configuration(session, policy)
        method = legacy._method(session, policy, now)
        identity = {
            "policy": policy,
            "allocation": legacy._allocation(policy),
            "configuration": config,
            "nav_method": method,
            "preplan": preplan,
            "source_sha256": _LOADED_SOURCE,
        }
        if matches:
            event = matches[0]
            if event["identity"] != identity:
                raise ValueError("generic carrier identity changed")
            done = [
                (obs, completions[key])
                for key, obs in receipts.items()
                if obs["event_id"] == event["event_id"] and key in completions
            ]
            if done:
                return _result(event, *done[0], created=False)
        else:
            recorded = _instant(session.clock())
            if not _instant(preplan["confirmed_at"]) < recorded < _instant(policy["start_at"]):
                raise ValueError("generic carrier preplan timing unavailable")
            event = {
                "schema": _SCHEMA,
                "event_id": str(uuid.uuid4()),
                "identity": identity,
                "policy_sha256": directories._digest(policy),
                "protocol_id": directories._digest(identity),
                "recorded_at": recorded.isoformat(),
            }
            event["event_sha256"] = directories._digest(event)
            session.ledger._append(_EVENTS, event)
        legacy._sync(session.ledger, _EVENTS, check)

        def validate():
            current = _instant(session.clock())
            if (
                not now <= current < _instant(policy["start_at"])
                or _source() != _LOADED_SOURCE
                or _configuration(session, policy) != config
                or legacy._method(session, policy, current) != method
                or _preplan(session, policy, preplan_id, current) != preplan
            ):
                raise ValueError("generic carrier dependencies changed")
            check()

        validate()
        observed = _instant(session.clock())
        if observed >= _instant(policy["start_at"]):
            return _result(event, None, None, created=not bool(matches))
        receipt = {
            "event_id": event["event_id"],
            "attempt_id": str(uuid.uuid4()),
            "protocol_id": event["protocol_id"],
            "event_sha256": event["event_sha256"],
            "observed_at": observed.isoformat(),
        }
        receipt["receipt_sha256"] = directories._digest(receipt)

        def mark_unknown(reason):
            marker = {
                "event_id": event["event_id"],
                "attempt_id": receipt["attempt_id"],
                "reason": reason,
                "recorded_at": _instant(session.clock()).isoformat(),
            }
            marker["sha256"] = directories._digest(marker)
            session.ledger._append(_UNCERTAINTIES, marker)
            legacy._sync(session.ledger, _UNCERTAINTIES, check)

        session.ledger._append(_OBSERVATIONS, receipt)
        try:
            legacy._sync(session.ledger, _OBSERVATIONS, check)
        except (OSError, ValueError, RuntimeError):
            mark_unknown("observation_sync_failed")
            raise
        try:
            validate()
        except (OSError, KeyError, TypeError, ValueError, RuntimeError):
            mark_unknown("dependency_changed")
            raise
        done_at = _instant(session.clock())
        if done_at >= _instant(policy["start_at"]):
            mark_unknown("deadline_crossed")
            return _result(event, receipt, None, created=not bool(matches))
        completion = {
            "event_id": event["event_id"],
            "attempt_id": receipt["attempt_id"],
            "receipt_sha256": receipt["receipt_sha256"],
            "observed_at": done_at.isoformat(),
        }
        completion["completion_sha256"] = directories._digest(completion)
        session.ledger._append(_COMPLETIONS, completion)
        try:
            legacy._sync(session.ledger, _COMPLETIONS, check)
        except (OSError, ValueError, RuntimeError):
            mark_unknown("completion_sync_failed")
            raise
        try:
            validate()
        except (OSError, KeyError, TypeError, ValueError, RuntimeError):
            mark_unknown("dependency_changed")
            raise
        checked_at = _instant(session.clock())
        if not done_at <= checked_at < _instant(policy["start_at"]):
            mark_unknown("deadline_crossed")
            return _result(event, receipt, None, created=not bool(matches))
        acknowledgement = {
            "event_id": event["event_id"],
            "attempt_id": receipt["attempt_id"],
            "completion_sha256": completion["completion_sha256"],
            "observed_at": checked_at.isoformat(),
        }
        acknowledgement["sha256"] = directories._digest(acknowledgement)
        try:
            session.ledger._append(_ACKS, acknowledgement)
            legacy._sync(session.ledger, _ACKS, check)
        except (OSError, ValueError, RuntimeError):
            mark_unknown("ack_sync_failed")
            raise
        try:
            validate()
        except (OSError, KeyError, TypeError, ValueError, RuntimeError):
            mark_unknown("dependency_changed")
            raise
        after_ack = _instant(session.clock())
        if not checked_at <= after_ack < _instant(policy["start_at"]):
            mark_unknown("deadline_crossed")
            return _result(event, receipt, None, created=not bool(matches))
        confirmation = {
            "event_id": event["event_id"],
            "attempt_id": receipt["attempt_id"],
            "ack_sha256": acknowledgement["sha256"],
            "observed_at": after_ack.isoformat(),
        }
        confirmation["sha256"] = directories._digest(confirmation)
        try:
            session.ledger._append(_ACK_CONFIRMATIONS, confirmation)
            legacy._sync(session.ledger, _ACK_CONFIRMATIONS, check)
        except (OSError, ValueError, RuntimeError):
            mark_unknown("ack_confirmation_sync_failed")
            raise
        finished = _instant(session.clock())
        if not after_ack <= finished < _instant(policy["start_at"]):
            mark_unknown("deadline_crossed")
            return _result(event, receipt, None, created=not bool(matches))
        return _result(
            event,
            receipt,
            {
                **completion,
                "completion_observation": {
                    **acknowledgement,
                    "post_sync_observation": confirmation,
                },
            },
            created=not bool(matches),
        )


def read_carrier(session, protocol_id):
    """读取已有 v2 载体并重新核对前置计划与当前依赖。"""
    if (
        not isinstance(protocol_id, str)
        or len(protocol_id) != 64
        or any(c not in "0123456789abcdef" for c in protocol_id)
    ):
        raise ValueError("invalid generic carrier identity")
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        events, receipts, completions = _records(session.ledger, now)
        matches = [event for event in events.values() if event["protocol_id"] == protocol_id]
        if len(matches) != 1:
            raise ValueError("generic carrier unavailable or ambiguous")
        event = matches[0]
        identity = event["identity"]
        done = [
            (obs, completions[key])
            for key, obs in receipts.items()
            if obs["event_id"] == event["event_id"] and key in completions
        ]
        receipt, completion = done[0] if done else (None, None)
        result = _result(event, receipt, completion, created=False)
        try:
            current = _preplan(session, identity["policy"], identity["preplan"]["plan_id"], now)
            if current != identity["preplan"]:
                raise ValueError("generic carrier preplan changed")
            result["preplan_status"] = "verified"
        except (OSError, KeyError, TypeError, ValueError) as exc:
            result.update(
                status="unknown", preplan_status="unknown", reason=f"{type(exc).__name__}: {exc}"
            )
        try:
            configuration = _configuration(session, identity["policy"])
            result["current_configuration_status"] = (
                "matching"
                if _same_configuration(configuration, identity["configuration"])
                else "changed"
            )
        except (KeyError, TypeError, ValueError):
            result["current_configuration_status"] = "changed"
        try:
            method = legacy._method(session, identity["policy"], now)
            result["current_method_status"] = (
                "matching" if method == identity["nav_method"] else "changed"
            )
        except (KeyError, TypeError, ValueError):
            result["current_method_status"] = "changed"
        result["current_source_status"] = (
            "matching" if _source() == _LOADED_SOURCE == identity["source_sha256"] else "changed"
        )
        check()
        return result
