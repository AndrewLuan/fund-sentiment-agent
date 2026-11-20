# 功能概述：冻结独立配对账户中使用 NAV 基线的回退动作。
# 主要职责：绑定账户和前向预测，在截止前固定两臂相同的买入、卖出或持有。
# 代码库关系：复用账户绑定、预测依赖校验、时间范围和本地事件证明。
# 输入输出与副作用：追加回退动作证明；模拟账户执行由独立事务入口完成。

import hashlib
import sqlite3
from pathlib import Path

from . import local_event_proofs as proofs
from . import paid_shadow_adoption_carrier as carriers
from . import paid_shadow_adoption_scope as scope
from . import paired_portfolio_protocol as directories
from .models import Forecast
from .paper import _instant

_EVENTS = (
    "paid_adoption_fallback_actions",
    "paid_adoption_fallback_observations",
    "paid_adoption_fallback_finals",
)
_UNCERTAIN = set()


def _source():
    root = Path(__file__).parent
    return {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in ("paid_shadow_adoption_fallback.py", "paid_shadow_adoption_scope.py")
    }


def _result(status, **values):
    return {
        "status": status,
        **values,
        "order_authorized": False,
        "main_strategy_authorized": False,
        "independent_time_authentication": "unknown",
    }


def _dependencies(session, binding_id, prediction_id, decision):
    carrier = carriers.read_carrier(session, binding_id)
    if carrier.get("status") != "locally_recorded":
        raise ValueError("carrier_unavailable")
    rows = [
        x for x in session.ledger.records("predictions") if x.get("prediction_id") == prediction_id
    ]
    if len(rows) != 1:
        raise ValueError("prediction_unavailable_or_ambiguous")
    prediction = Forecast.model_validate(rows[0])
    session.ledger.validate_forecast_dependencies([prediction])
    plan = carriers.plans.read_plan(session, carrier["event"]["identity"]["plan_id"])
    if plan.get("status") != "locally_recorded":
        raise ValueError("plan_unavailable")
    policy = plan["event"]["identity"]["dependencies"]["carrier"]["protocol"]
    direction = scope.validate_forecast(
        policy, prediction, decision_at=decision, deadline=prediction.deadline
    )
    if direction != "hold" and carrier["archives_by_action"][direction] is not None:
        raise ValueError("direction_has_selected_archive")
    events, _, finals = proofs._records(
        session.ledger, _instant(session.clock()), *carriers._EVENTS
    )
    event = carrier["event"]
    sync = [
        x
        for x in session.ledger._read(carriers._EVENTS[2] + "_sync_observations")
        if x["event_id"] == event["event_id"]
    ]
    if (
        events.get(event["event_id"]) != event
        or event["event_id"] not in finals
        or len(sync) != 1
        or _instant(sync[0]["observed_at"]) >= _instant(decision)
    ):
        raise ValueError("carrier_binding_observation_unavailable")
    return {
        "carrier_event_sha256": event["event_sha256"],
        "plan_event_sha256": plan["event"]["event_sha256"],
        "prediction": prediction.model_dump(mode="json"),
        "baseline_action": direction,
    }


def validate_identity(identity):
    forecast = Forecast.model_validate(identity["dependencies"]["prediction"])
    scope.match_action(forecast, identity)
    if (
        identity["kind"] != "baseline_fallback_v1"
        or identity["policy_id"] != identity["binding_id"]
        or identity["prediction_id"] != forecast.prediction_id
        or identity["baseline_action"] != identity["dependencies"]["baseline_action"]
        or identity["candidate_action"] != identity["baseline_action"]
        or identity["baseline_action"] not in {"buy", "sell", "hold"}
        or _instant(identity["decision"]["deadline"]) != _instant(forecast.deadline)
    ):
        raise ValueError("fallback_identity_invalid")


def read_action(session, action_id, *, historical=False):
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            events, observations, finals = proofs._records(
                session.ledger, _instant(session.clock()), *_EVENTS
            )
            matches = [x for x in events.values() if x["record_id"] == action_id]
            if not matches:
                return _result("waiting", reason="fallback_action_unavailable")
            if len(matches) != 1:
                raise ValueError("fallback_action_ambiguous")
            event = matches[0]
            identity = event["identity"]
            key = (
                str(session.ledger.root.resolve()),
                identity["binding_id"],
                identity["fund_code"],
                identity["target_date"],
            )
            if (
                key in _UNCERTAIN
                or event["event_id"] not in observations
                or event["event_id"] not in finals
            ):
                raise ValueError("fallback_action_incomplete")
            expired = _instant(session.clock()) >= _instant(identity["decision"]["deadline"])
            if expired and not historical:
                raise ValueError("fallback_action_expired")
            if identity["source_hashes"] != _source() or identity["dependencies"] != _dependencies(
                session,
                identity["binding_id"],
                identity["prediction_id"],
                identity["decision"]["observed_at"],
            ):
                raise ValueError("fallback_action_dependency_changed")
            validate_identity(identity)
            check()
            return _result(
                "locally_recorded", action_id=action_id, event=event, execution_valid=not expired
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
            "unknown", reason="fallback_action_unavailable", detail=f"{type(exc).__name__}: {exc}"
        )


def freeze_action(session, binding_id, prediction_id):
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            rows = [
                x
                for x in session.ledger.records("predictions")
                if x.get("prediction_id") == prediction_id
            ]
            if len(rows) != 1:
                raise ValueError("prediction_unavailable_or_ambiguous")
            prediction = Forecast.model_validate(rows[0])
            events, _, _ = proofs._records(session.ledger, now, *_EVENTS)
            matches = [
                e
                for e in events.values()
                if (
                    e["identity"]["binding_id"],
                    e["identity"]["fund_code"],
                    e["identity"]["target_date"],
                )
                == (binding_id, prediction.fund_code, prediction.target_nav_date.isoformat())
            ]
            if matches:
                if len(matches) != 1 or matches[0]["identity"]["prediction_id"] != prediction_id:
                    raise ValueError("fallback_action_conflict")
                return read_action(session, matches[0]["record_id"])
            deps = _dependencies(session, binding_id, prediction_id, now)
            deadline = _instant(prediction.deadline)
            source = _source()
            identity = {
                "kind": "baseline_fallback_v1",
                "binding_id": binding_id,
                "policy_id": binding_id,
                "fund_code": prediction.fund_code,
                "target_date": prediction.target_nav_date.isoformat(),
                "prediction_id": prediction_id,
                "nav_p_up": str(prediction.p_up),
                "baseline_action": deps["baseline_action"],
                "candidate_action": deps["baseline_action"],
                "decision": {"observed_at": now.isoformat(), "deadline": deadline.isoformat()},
                "dependencies": deps,
                "source_hashes": source,
            }
            validate_identity(identity)

            def validate():
                check()
                if (
                    _instant(session.clock()) >= deadline
                    or _source() != source
                    or _dependencies(session, binding_id, prediction_id, now) != deps
                ):
                    raise ValueError("fallback_dependencies_changed_or_expired")

            key = (
                str(session.ledger.root.resolve()),
                binding_id,
                prediction.fund_code,
                prediction.target_nav_date.isoformat(),
            )
            _UNCERTAIN.add(key)
            saved = proofs._save(session, *_EVENTS, identity, deadline, check, validate)
            if saved["status"] != "observed":
                return _result("unknown", reason="fallback_write_incomplete")
            _UNCERTAIN.discard(key)
            return _result(
                "locally_recorded", action_id=saved["event"]["record_id"], event=saved["event"]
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
            "unknown", reason="fallback_freeze_unavailable", detail=f"{type(exc).__name__}: {exc}"
        )
