# 功能概述：在独立配对账户创建前固定采用研究与通用载体的绑定计划。
# 主要职责：register_plan 固定买卖方向的研究存证和未来载体；read_plan 复核依赖及写后观察。
# 代码库关系：复用 generic_paired_carrier_registry、adoption_archive 和 local_event_proofs。
# 输入输出与副作用：只写本地计划证明，不创建账户或订单；独立时钟与非协作写入保持未知。

import hashlib
import sqlite3
from copy import deepcopy
from pathlib import Path

from . import generic_paired_carrier_registry as carriers
from . import local_event_proofs as proofs
from . import paid_shadow_adoption_archive as archives
from . import paid_shadow_adoption_policy as policies
from . import paid_shadow_future as future
from . import paired_portfolio_protocol as directories
from .paper import _instant

_EVENTS = (
    "paid_adoption_carrier_plans",
    "paid_adoption_carrier_plan_observations",
    "paid_adoption_carrier_plan_finals",
)
_UNCERTAIN = set()


def _source():
    path = Path(__file__)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _result(status, **values):
    return {
        "status": status,
        **values,
        "scope": "independent_simulation_research",
        "order_authorized": False,
        "main_strategy_authorized": False,
        "independent_time_authentication": "unknown",
        "noncooperative_write_authentication": "unknown",
        "loaded_runtime_equivalence": "unknown",
    }


def _dependencies(session, carrier_id, selected):
    """重验载体和每个已选方向的研究政策、观察时间及基金范围。"""
    if not isinstance(selected, dict) or set(selected) != {"buy", "sell"}:
        raise ValueError("buy and sell archive selections required")
    if not any(value is not None for value in selected.values()) or any(
        value is not None and (not isinstance(value, str) or not value)
        for value in selected.values()
    ):
        raise ValueError("at least one archive identity required")
    carrier = carriers.read_carrier(session, carrier_id)
    if (
        carrier.get("status") != "ready"
        or carrier.get("timing_status") != "before_start"
        or carrier.get("preplan_status") != "verified"
        or carrier.get("current_configuration_status") != "matching"
        or carrier.get("current_source_status") != "matching"
        or carrier.get("current_method_status") != "matching"
    ):
        raise ValueError("carrier_unavailable")
    protocol = carrier["protocol"]
    start = _instant(protocol["start_at"])
    carrier_seen = _instant(
        carrier["completion"]["completion_observation"]["post_sync_observation"]["observed_at"]
    )
    if carrier_seen >= start:
        raise ValueError("carrier_observation_late")
    bound = {}
    observed = [carrier_seen]
    for action, archive_id in selected.items():
        if archive_id is None:
            bound[action] = None
            continue
        checked = archives.read_assessment(session, archive_id)
        if checked.get("status") != "locally_recorded":
            raise ValueError("assessment_unavailable")
        event = checked["event"]
        identity = event["identity"]
        policy = policies.read_policy(session, identity["policy_id"])
        if policy.get("status") != "locally_recorded":
            raise ValueError("assessment_policy_unavailable")
        old = future.FuturePlan.model_validate(policy["event"]["identity"]["plan"])
        if (
            old.action != action
            or identity["fund_code"] != action
            or set(old.fund_codes) != set(protocol["funds"])
            or _instant(identity["target_date"]) != start
        ):
            raise ValueError("assessment_carrier_scope_mismatch")
        sync = [
            row
            for row in session.ledger._read(archives._EVENTS[2] + "_sync_observations")
            if row["event_id"] == event["event_id"]
        ]
        if len(sync) != 1 or _instant(sync[0]["observed_at"]) >= start:
            raise ValueError("assessment_observation_unavailable")
        observed.append(_instant(sync[0]["observed_at"]))
        bound[action] = {
            "assessment_id": archive_id,
            "event_sha256": event["event_sha256"],
            "policy_id": identity["policy_id"],
            "model_id": old.model_id,
            "target": old.target,
        }
    return {"carrier": carrier, "archives": bound, "observed_through": max(observed).isoformat()}


def read_plan(session, plan_id):
    """重验已完成的计划及其载体和方向证据。"""
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            events, observations, finals = proofs._records(
                session.ledger, _instant(session.clock()), *_EVENTS
            )
            matches = [event for event in events.values() if event["record_id"] == plan_id]
            if len(matches) != 1:
                return _result("waiting", reason="plan_unavailable")
            event = matches[0]
            identity = event["identity"]
            if (
                (str(session.ledger.root.resolve()), identity["carrier_id"]) in _UNCERTAIN
                or event["event_id"] not in observations
                or event["event_id"] not in finals
            ):
                raise ValueError("plan_completion_unavailable")
            if (
                identity["source_sha256"] != _source()
                or identity["policy_id"] != identity["carrier_id"]
                or identity["fund_code"] != "all"
            ):
                raise ValueError("plan_source_changed")
            current = _dependencies(session, identity["carrier_id"], identity["archives_by_action"])
            if current != identity["dependencies"]:
                raise ValueError("plan_dependency_changed")
            start = _instant(current["carrier"]["protocol"]["start_at"])
            if (
                _instant(identity["decision"]["deadline"]) != start
                or _instant(identity["target_date"]) != start
                or _instant(identity["decision"]["observed_at"])
                <= _instant(current["observed_through"])
            ):
                raise ValueError("plan_time_invalid")
            check()
            return _result("locally_recorded", plan_id=plan_id, event=event)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RuntimeError,
        ArithmeticError,
        sqlite3.Error,
    ) as exc:
        return _result(
            "unknown", reason="plan_read_unavailable", detail=f"{type(exc).__name__}: {exc}"
        )


def register_plan(session, carrier_id, archives_by_action):
    """载体开始前固定采用研究来源；相同已完成计划幂等复用。"""
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            events, _, _ = proofs._records(session.ledger, now, *_EVENTS)
            matches = [
                event for event in events.values() if event["identity"]["carrier_id"] == carrier_id
            ]
            if len(matches) > 1:
                raise ValueError("carrier_plan_ambiguous")
            if matches:
                if matches[0]["identity"]["archives_by_action"] != archives_by_action:
                    return _result("conflict", reason="carrier_plan_already_fixed")
                return read_plan(session, matches[0]["record_id"])
            deps = _dependencies(session, carrier_id, archives_by_action)
            deps = deepcopy(deps)
            start = _instant(deps["carrier"]["protocol"]["start_at"])
            now = _instant(session.clock())
            if now >= start:
                return _result("waiting", reason="carrier_window_started")
            if now <= _instant(deps["observed_through"]):
                return _result("waiting", reason="dependencies_not_yet_observed")
            source = _source()
            identity = {
                "policy_id": carrier_id,
                "carrier_id": carrier_id,
                "fund_code": "all",
                "target_date": start.isoformat(),
                "decision": {"observed_at": now.isoformat(), "deadline": start.isoformat()},
                "archives_by_action": dict(archives_by_action),
                "dependencies": deps,
                "source_sha256": source,
            }

            def validate():
                check()
                if (
                    _source() != source
                    or _dependencies(session, carrier_id, archives_by_action) != deps
                ):
                    raise ValueError("carrier_plan_dependency_changed")

            key = (str(session.ledger.root.resolve()), carrier_id)
            _UNCERTAIN.add(key)
            saved = proofs._save(session, *_EVENTS, identity, start, check, validate)
            if saved["status"] != "observed":
                return _result("unknown", reason="carrier_plan_write_incomplete")
            _UNCERTAIN.discard(key)
            return _result(
                "locally_recorded", plan_id=saved["event"]["record_id"], event=saved["event"]
            )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RuntimeError,
        ArithmeticError,
        sqlite3.Error,
    ) as exc:
        return _result(
            "unknown", reason="plan_registration_unavailable", detail=f"{type(exc).__name__}: {exc}"
        )
