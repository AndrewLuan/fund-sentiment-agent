# 功能概述：登记新版主模拟策略的事前研究资格并重读事件链。
# 主要职责：严格绑定新版计划与配对评价结果，资格完成观察必须早于主计划开始。
# 代码库关系：复用新版 adapter、计划及 local_event_proofs；旧资格记录保持原样。
# 输入输出与副作用：在本机账本追加资格事件；当前执行权限始终关闭，不执行订单。

import hashlib
import re
from copy import deepcopy
from pathlib import Path
from zoneinfo import ZoneInfo

from . import local_event_proofs as proofs
from . import main_strategy_lock_state as locks
from . import main_strategy_policy as legacy
from . import main_strategy_policy_v3 as plans
from . import main_strategy_promotion_adapter_v3 as adapter
from . import paired_portfolio_protocol as directories
from .paper import _instant

_EVENTS = "main_strategy_eligibility_v3_events"
_OBSERVATIONS = "main_strategy_eligibility_v3_observations"
_FINALS = "main_strategy_eligibility_v3_final_observations"
_SOURCE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
_ADAPTER = adapter.evaluate_main_strategy
_REVERIFY = adapter._verify_existing_evaluation
_READER = plans.read_main_strategy_plan
_LOCKED_READER = plans.verify_plan_locked


def _boundary(status, **extra):
    return {
        **extra,
        "status": status,
        "scope": "local_paired_simulation",
        "execution_authorized": False,
        "formal_model_authorization": False,
        "independent_time_authentication": "unknown",
        "final_observation_durability_authentication": "unknown",
        "prior_failure_resolution_authentication": "unknown",
    }


def _sources():
    if (
        hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != _SOURCE
        or adapter.evaluate_main_strategy is not _ADAPTER
        or adapter._verify_existing_evaluation is not _REVERIFY
        or plans.read_main_strategy_plan is not _READER
        or plans.verify_plan_locked is not _LOCKED_READER
    ):
        raise ValueError("main strategy v3 eligibility dependencies changed")
    for name, function in _FUNCTIONS.items():
        if globals()[name] is not function:
            raise ValueError("main strategy v3 eligibility loaded function changed")
        legacy._function_identity(function)
    return {
        "eligibility_source_sha256": _SOURCE,
        "adapter_identity": adapter.implementation_identity(),
        "adapter_function_sha256": legacy._function_identity(_ADAPTER),
        "adapter_reverify_function_sha256": legacy._function_identity(_REVERIFY),
        "plan_reader_function_sha256": legacy._function_identity(_READER),
        "locked_plan_reader_function_sha256": legacy._function_identity(_LOCKED_READER),
        "lock_module_sha256": hashlib.sha256(Path(locks.__file__).read_bytes()).hexdigest(),
        "lock_function_sha256": legacy._function_identity(locks.require_session_locks),
    }


def _stable_evaluation(value):
    result = deepcopy(value)
    if isinstance(result.get("terminal"), dict):
        result["terminal"].pop("observed_at", None)
    return result


def _validate_evaluation(result, plan_id, binding_id, adapter_identity):
    if (
        result.get("status") != "eligible"
        or result.get("input_authentication") != "local_controlled_records"
        or result.get("execution_authorized") is not False
        or result.get("plan_id") != plan_id
        or result.get("evaluation_binding_id") != binding_id
        or result.get("adapter_source_sha256") != adapter_identity["module_sha256"]
        or not isinstance(result.get("input_snapshot_sha256"), str)
        or re.fullmatch(r"[0-9a-f]{64}", result["input_snapshot_sha256"]) is None
        or any(
            key not in result
            for key in ("thresholds", "metrics", "terminal", "opportunity_coverage")
        )
        or not isinstance(result["opportunity_coverage"].get("opportunities"), list)
    ):
        raise ValueError("eligible local v3 evaluation unavailable")


def _snapshot(session, path, plan_id, binding_id, *, allow_started=False):
    sources = _sources()
    plan = _READER(session, plan_id)
    if plan.get("status") != "waiting" or any(
        not isinstance(plan.get(key), dict)
        for key in ("event", "observation", "final_observation", "final_sync_observation")
    ):
        raise ValueError("complete main strategy v3 plan unavailable")
    frozen = plan["event"]["identity"]
    main = frozen["plan"]
    if (
        main.get("schema_version") != "main_strategy_plan_v3"
        or frozen.get("adapter_identity") != sources["adapter_identity"]
        or main["evaluation_binding_id"] != binding_id
    ):
        raise ValueError("main strategy v3 plan binding unavailable")
    now = _instant(session.clock())
    if now >= _instant(main["start_at"]) and not allow_started:
        raise ValueError("main strategy v3 window started")
    evaluator = _REVERIFY if allow_started else _ADAPTER
    result = evaluator(session, path, plan_id=plan_id, binding_id=binding_id)
    _validate_evaluation(result, plan_id, binding_id, sources["adapter_identity"])
    end = _instant(session.clock())
    if (
        end < now
        or (end >= _instant(main["start_at"]) and not allow_started)
        or _sources() != sources
    ):
        raise ValueError("v3 evaluation timing or dependencies changed")
    evaluation = _stable_evaluation(result)
    return {
        "plan_proof": plan,
        "evaluation": evaluation,
        "evaluation_sha256": directories._digest(evaluation),
        "sources": sources,
    }


def _records(session, now):
    return proofs._records(session.ledger, now, _EVENTS, _OBSERVATIONS, _FINALS)


def record_main_strategy_eligibility(session, path, *, plan_id, binding_id):
    """计划开始前登记实际评价；每阶段重验全部依赖。"""
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            events, _, _ = _records(session, now)
            matches = [row for row in events.values() if row["identity"].get("plan_id") == plan_id]
            if matches:
                if len(matches) != 1 or matches[0]["identity"].get("binding_id") != binding_id:
                    raise ValueError("main strategy v3 eligibility identity conflict")
                return read_main_strategy_eligibility(session, path, matches[0]["record_id"])
            snapshot = _snapshot(session, path, plan_id, binding_id)
            main = snapshot["plan_proof"]["event"]["identity"]["plan"]
            observed = _instant(session.clock())
            if not now <= observed < _instant(main["start_at"]):
                raise ValueError("main strategy v3 eligibility time unavailable")
            identity = {
                "schema": "main_strategy_eligibility_v3",
                "policy_id": plan_id,
                "fund_code": "all",
                "target_date": _instant(main["start_at"])
                .astimezone(ZoneInfo("Asia/Shanghai"))
                .date()
                .isoformat(),
                "decision": {
                    "observed_at": observed.isoformat(),
                    "deadline": _instant(main["start_at"]).isoformat(),
                },
                "plan_id": plan_id,
                "binding_id": binding_id,
                **snapshot,
            }

            def validate():
                check()
                if _snapshot(session, path, plan_id, binding_id) != snapshot:
                    raise ValueError("main strategy v3 eligibility snapshot changed")

            validate()
            result = proofs._save(
                session,
                _EVENTS,
                _OBSERVATIONS,
                _FINALS,
                identity,
                main["start_at"],
                check,
                validate,
            )
            return _boundary(
                "eligible" if result["status"] == "observed" else "unknown",
                **{key: value for key, value in result.items() if key != "status"},
            )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        ArithmeticError,
        AttributeError,
        RuntimeError,
        ImportError,
    ) as exc:
        return _boundary(
            "unknown",
            reason="eligibility_evidence_unavailable",
            detail=f"{type(exc).__name__}: {exc}",
        )


def inspect_eligibility_locked(session, db, record_id, now, check):
    """验证持锁计划与资格事件；完整比较仍需单独复验。"""
    locks.require_session_locks(session)
    if not db.in_transaction:
        raise ValueError("main strategy v3 held locks unavailable")
    now = _instant(now)
    events, observations, finals = _records(session, now)
    matches = [event for event in events.values() if event["record_id"] == record_id]
    if len(matches) != 1:
        raise ValueError("main strategy v3 eligibility event unavailable")
    event = matches[0]
    identity, event_id = event["identity"], event["event_id"]
    if (
        identity["schema"] != "main_strategy_eligibility_v3"
        or identity["policy_id"] != identity["plan_id"]
        or identity["fund_code"] != "all"
        or event_id not in observations
        or event_id not in finals
    ):
        raise ValueError("main strategy v3 eligibility completion unavailable")
    sync = [
        row
        for row in session.ledger._read(_FINALS + "_sync_observations")
        if row["event_id"] == event_id
    ]
    if len(sync) != 1 or not (
        _instant(event["recorded_at"])
        <= _instant(observations[event_id]["observed_at"])
        <= _instant(finals[event_id]["observed_at"])
        <= _instant(sync[0]["observed_at"])
        < _instant(identity["decision"]["deadline"])
    ):
        raise ValueError("main strategy v3 eligibility timing unavailable")
    plan = _LOCKED_READER(session, db, identity["plan_id"], now, check)
    if plan != identity["plan_proof"]:
        raise ValueError("main strategy v3 plan proof changed")
    main = plan["event"]["identity"]["plan"]
    if (
        identity["binding_id"] != main["evaluation_binding_id"]
        or _instant(identity["decision"]["deadline"]) != _instant(main["start_at"])
        or identity["target_date"]
        != _instant(main["start_at"]).astimezone(ZoneInfo("Asia/Shanghai")).date().isoformat()
        or identity["evaluation_sha256"] != directories._digest(identity["evaluation"])
        or identity["sources"] != _sources()
        or identity["sources"]["adapter_identity"] != plan["event"]["identity"]["adapter_identity"]
    ):
        raise ValueError("main strategy v3 eligibility dependencies changed")
    _validate_evaluation(
        identity["evaluation"],
        identity["plan_id"],
        identity["binding_id"],
        identity["sources"]["adapter_identity"],
    )
    check()
    return _boundary(
        "waiting",
        reason="full_comparison_revalidation_required",
        event=event,
        observation=observations[event_id],
        final_observation=finals[event_id],
        final_sync_observation=sync[0],
    )


def read_main_strategy_eligibility(session, path, record_id):
    """重算完整配对评价并核对资格历史；开始后不补造事件。"""
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            events, observations, finals = _records(session, now)
            matches = [event for event in events.values() if event["record_id"] == record_id]
            if len(matches) != 1:
                raise ValueError("main strategy v3 eligibility event unavailable")
            event, event_id = matches[0], matches[0]["event_id"]
            identity = event["identity"]
            if (
                identity["schema"] != "main_strategy_eligibility_v3"
                or identity["policy_id"] != identity["plan_id"]
                or identity["fund_code"] != "all"
                or event_id not in observations
                or event_id not in finals
            ):
                raise ValueError("main strategy v3 eligibility completion unavailable")
            sync = [
                row
                for row in session.ledger._read(_FINALS + "_sync_observations")
                if row["event_id"] == event_id
            ]
            if len(sync) != 1 or not (
                _instant(event["recorded_at"])
                <= _instant(observations[event_id]["observed_at"])
                <= _instant(finals[event_id]["observed_at"])
                <= _instant(sync[0]["observed_at"])
                < _instant(identity["decision"]["deadline"])
            ):
                raise ValueError("main strategy v3 eligibility timing unavailable")
            snapshot = _snapshot(
                session, path, identity["plan_id"], identity["binding_id"], allow_started=True
            )
            main = snapshot["plan_proof"]["event"]["identity"]["plan"]
            if (
                any(identity[key] != value for key, value in snapshot.items())
                or _instant(identity["decision"]["deadline"]) != _instant(main["start_at"])
                or identity["target_date"]
                != _instant(main["start_at"])
                .astimezone(ZoneInfo("Asia/Shanghai"))
                .date()
                .isoformat()
            ):
                raise ValueError("main strategy v3 eligibility dependencies changed")
            check()
            return _boundary(
                "eligible",
                event=event,
                observation=observations[event_id],
                final_observation=finals[event_id],
                final_sync_observation=sync[0],
            )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        ArithmeticError,
        AttributeError,
        RuntimeError,
        ImportError,
    ) as exc:
        return _boundary(
            "unknown",
            reason="eligibility_evidence_unavailable",
            detail=f"{type(exc).__name__}: {exc}",
        )


_FUNCTIONS = {
    name: globals()[name]
    for name in (
        "_boundary",
        "_sources",
        "_stable_evaluation",
        "_validate_evaluation",
        "_snapshot",
        "_records",
        "record_main_strategy_eligibility",
        "inspect_eligibility_locked",
        "read_main_strategy_eligibility",
    )
}
