# 功能概述：为本地事件登记提供一致的实际写后观察与同步证明。
# 主要职责：验证事件链、逻辑身份及时间，并保留未完成与不确定状态。
# 代码库关系：复用 Ledger、规范哈希和目录同步；由固定策略与缺证决策共同调用。
# 输入输出与副作用：调用方持锁并提供实际时钟、身份、截止及业务依赖校验。
# 独立时钟与最后一层持久化认证保持未知。

import os
import uuid

from . import paired_portfolio_protocol as directories
from .paper import _instant

_POLICIES = "fixed_horizon_paired_policies"


def _sync(ledger, name, check):
    check()
    with (ledger.root / f"{name}.jsonl").open("rb") as stream:
        os.fsync(stream.fileno())
    directories._sync_ledger_directory(ledger)
    check()


def _records(
    ledger, now, events_name, observations_name, finals_name, *, policy_event_name=_POLICIES
):
    events, observations, finals, logical = {}, {}, {}, set()
    for event in ledger._read(events_name):
        uuid.UUID(event["event_id"])
        ident = event["identity"]
        if (
            set(event) != {"event_id", "record_id", "identity", "recorded_at", "event_sha256"}
            or event["event_id"] in events
            or event["record_id"] != directories._digest(ident)
            or event["event_sha256"]
            != directories._digest({k: v for k, v in event.items() if k != "event_sha256"})
            or _instant(event["recorded_at"]) > now
            or _instant(event["recorded_at"])
            < _instant(
                ident["policy"]["frozen_at"]
                if events_name == policy_event_name
                else ident["decision"]["observed_at"]
            )
        ):
            raise ValueError("fixed-horizon paired event invalid")
        key = (
            ident["carrier_protocol_id"]
            if events_name == policy_event_name
            else (ident["policy_id"], ident["fund_code"], ident["target_date"])
        )
        if key in logical:
            raise ValueError("fixed-horizon paired identity conflict")
        logical.add(key)
        events[event["event_id"]] = event
    for observation in ledger._read(observations_name):
        event = events[observation["event_id"]]
        if (
            set(observation) != {"event_id", "event_sha256", "observed_at", "observation_sha256"}
            or observation["event_id"] in observations
            or observation["event_sha256"] != event["event_sha256"]
            or observation["observation_sha256"]
            != directories._digest(
                {k: v for k, v in observation.items() if k != "observation_sha256"}
            )
            or not _instant(event["recorded_at"]) <= _instant(observation["observed_at"]) <= now
        ):
            raise ValueError("fixed-horizon paired observation invalid")
        observations[observation["event_id"]] = observation
    for final in ledger._read(finals_name):
        event = events[final["event_id"]]
        observation = observations[final["event_id"]]
        deadline = (
            event["identity"]["policy"]["start_at"]
            if events_name == policy_event_name
            else event["identity"]["decision"]["deadline"]
        )
        if (
            set(final) != {"event_id", "observation_sha256", "observed_at", "final_sha256"}
            or final["event_id"] in finals
            or final["observation_sha256"] != observation["observation_sha256"]
            or final["final_sha256"]
            != directories._digest({k: v for k, v in final.items() if k != "final_sha256"})
            or not _instant(observation["observed_at"])
            <= _instant(final["observed_at"])
            < _instant(deadline)
            or _instant(final["observed_at"]) > now
        ):
            raise ValueError("fixed-horizon paired final observation invalid")
        finals[final["event_id"]] = final
    final_sync = {}
    for observation in ledger._read(finals_name + "_sync_observations"):
        event = events[observation["event_id"]]
        final = finals[observation["event_id"]]
        deadline = (
            event["identity"]["policy"]["start_at"]
            if events_name == policy_event_name
            else event["identity"]["decision"]["deadline"]
        )
        if (
            set(observation)
            != {"event_id", "final_sha256", "observed_at", "sync_observation_sha256"}
            or observation["event_id"] in final_sync
            or observation["final_sha256"] != final["final_sha256"]
            or observation["sync_observation_sha256"]
            != directories._digest(
                {k: v for k, v in observation.items() if k != "sync_observation_sha256"}
            )
            or not _instant(final["observed_at"])
            <= _instant(observation["observed_at"])
            < _instant(deadline)
            or _instant(observation["observed_at"]) > now
        ):
            raise ValueError("fixed-horizon paired final sync observation invalid")
        final_sync[observation["event_id"]] = observation
    finals = {key: value for key, value in finals.items() if key in final_sync}
    seen_uncertain = set()
    for marker in ledger._read(finals_name + "_uncertainties"):
        event_id = marker["event_id"]
        if (
            set(marker) != {"event_id", "event_sha256", "reason", "recorded_at", "marker_sha256"}
            or event_id not in events
            or event_id in seen_uncertain
            or marker["event_sha256"] != events[event_id]["event_sha256"]
            or marker["reason"]
            not in {"final_sync_failed", "deadline_or_clock_after_sync", "final_validation_failed"}
            or marker["marker_sha256"]
            != directories._digest({k: v for k, v in marker.items() if k != "marker_sha256"})
            or _instant(marker["recorded_at"]) > now
        ):
            raise ValueError("fixed-horizon paired uncertainty invalid")
        seen_uncertain.add(event_id)
        finals.pop(event_id, None)
    return events, observations, finals


def _save(
    session,
    name,
    observation_name,
    final_name,
    identity,
    deadline,
    check,
    validate,
    *,
    policy_event_name=_POLICIES,
    sync=None,
):
    sync = sync or _sync
    now = _instant(session.clock())
    lower = (
        identity["policy"]["frozen_at"]
        if name == policy_event_name
        else identity["decision"]["observed_at"]
    )
    if now < _instant(lower):
        raise ValueError("fixed-horizon observation clock moved backwards")
    events, observations, finals = _records(
        session.ledger, now, name, observation_name, final_name, policy_event_name=policy_event_name
    )
    identity_id = directories._digest(identity)
    key = (
        identity["carrier_protocol_id"]
        if name == policy_event_name
        else (identity["policy_id"], identity["fund_code"], identity["target_date"])
    )
    for item in events.values():
        current = item["identity"]
        current_key = (
            current["carrier_protocol_id"]
            if name == policy_event_name
            else (current["policy_id"], current["fund_code"], current["target_date"])
        )
        if current_key == key and item["record_id"] != identity_id:
            raise ValueError("fixed-horizon paired identity conflict")
    matching = [item for item in events.values() if item["record_id"] == identity_id]
    if matching:
        event = matching[0]
        observation = observations.get(event["event_id"])
        final = finals.get(event["event_id"])
        sync_observation = (
            next(
                (
                    item
                    for item in session.ledger._read(final_name + "_sync_observations")
                    if item["event_id"] == event["event_id"]
                ),
                None,
            )
            if final
            else None
        )
        return {
            "status": "observed" if final else "unknown",
            "event": event,
            "observation": observation,
            "final_observation": final,
            "final_sync_observation": sync_observation,
            "created": False,
        }
    if now >= _instant(deadline):
        raise ValueError("fixed-horizon observation deadline passed")
    event = {
        "event_id": str(uuid.uuid4()),
        "record_id": identity_id,
        "identity": identity,
        "recorded_at": now.isoformat(),
    }
    event["event_sha256"] = directories._digest(event)
    session.ledger._append(name, event)
    sync(session.ledger, name, check)
    validate()
    observed = _instant(session.clock())
    if not now <= observed < _instant(deadline):
        return {
            "status": "unknown",
            "event": event,
            "observation": None,
            "final_observation": None,
            "created": True,
        }
    observation = {
        "event_id": event["event_id"],
        "event_sha256": event["event_sha256"],
        "observed_at": observed.isoformat(),
    }
    observation["observation_sha256"] = directories._digest(observation)
    session.ledger._append(observation_name, observation)
    sync(session.ledger, observation_name, check)
    validate()
    completed = _instant(session.clock())
    if not observed <= completed < _instant(deadline):
        return {
            "status": "unknown",
            "event": event,
            "observation": observation,
            "final_observation": None,
            "created": True,
        }
    checked_events, checked_observations, _ = _records(
        session.ledger,
        completed,
        name,
        observation_name,
        final_name,
        policy_event_name=policy_event_name,
    )
    if (
        checked_events.get(event["event_id"]) != event
        or checked_observations.get(event["event_id"]) != observation
    ):
        raise ValueError("fixed-horizon paired observation changed")
    final = {
        "event_id": event["event_id"],
        "observation_sha256": observation["observation_sha256"],
        "observed_at": completed.isoformat(),
    }
    final["final_sha256"] = directories._digest(final)
    session.ledger._append(final_name, final)

    def uncertain(reason):
        marker = {
            "event_id": event["event_id"],
            "event_sha256": event["event_sha256"],
            "reason": reason,
            "recorded_at": _instant(session.clock()).isoformat(),
        }
        marker["marker_sha256"] = directories._digest(marker)
        session.ledger._append(final_name + "_uncertainties", marker)
        sync(session.ledger, final_name + "_uncertainties", check)

    try:
        sync(session.ledger, final_name, check)
    except (OSError, ValueError, RuntimeError):
        uncertain("final_sync_failed")
        raise
    after_sync = _instant(session.clock())
    if not completed <= after_sync < _instant(deadline):
        uncertain("deadline_or_clock_after_sync")
        return {
            "status": "unknown",
            "event": event,
            "observation": observation,
            "final_observation": None,
            "created": True,
        }
    try:
        validate()
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        uncertain("final_validation_failed")
        raise
    verified_at = _instant(session.clock())
    if not after_sync <= verified_at < _instant(deadline):
        uncertain("deadline_or_clock_after_sync")
        return {
            "status": "unknown",
            "event": event,
            "observation": observation,
            "final_observation": None,
            "created": True,
        }
    sync_observation = {
        "event_id": event["event_id"],
        "final_sha256": final["final_sha256"],
        "observed_at": verified_at.isoformat(),
    }
    sync_observation["sync_observation_sha256"] = directories._digest(sync_observation)
    try:
        session.ledger._append(final_name + "_sync_observations", sync_observation)
        sync(session.ledger, final_name + "_sync_observations", check)
        after_observation = _instant(session.clock())
        if not verified_at <= after_observation < _instant(deadline):
            uncertain("deadline_or_clock_after_sync")
            return {
                "status": "unknown",
                "event": event,
                "observation": observation,
                "final_observation": None,
                "final_sync_observation": None,
                "created": True,
            }
        validate()
        proof_checked = _instant(session.clock())
        if not after_observation <= proof_checked < _instant(deadline):
            uncertain("deadline_or_clock_after_sync")
            return {
                "status": "unknown",
                "event": event,
                "observation": observation,
                "final_observation": None,
                "final_sync_observation": None,
                "created": True,
            }
        current_events, current_observations, current_finals = _records(
            session.ledger,
            proof_checked,
            name,
            observation_name,
            final_name,
            policy_event_name=policy_event_name,
        )
        stored_sync = [
            item
            for item in session.ledger._read(final_name + "_sync_observations")
            if item["event_id"] == event["event_id"]
        ]
        if (
            current_events.get(event["event_id"]) != event
            or current_observations.get(event["event_id"]) != observation
            or current_finals.get(event["event_id"]) != final
            or stored_sync != [sync_observation]
        ):
            raise ValueError("fixed-horizon paired final proof changed")
        if not proof_checked <= _instant(session.clock()) < _instant(deadline):
            uncertain("deadline_or_clock_after_sync")
            return {
                "status": "unknown",
                "event": event,
                "observation": observation,
                "final_observation": None,
                "final_sync_observation": None,
                "created": True,
            }
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        uncertain("final_validation_failed")
        raise
    return {
        "status": "observed",
        "event": event,
        "observation": observation,
        "final_observation": final,
        "final_sync_observation": sync_observation,
        "created": True,
    }
