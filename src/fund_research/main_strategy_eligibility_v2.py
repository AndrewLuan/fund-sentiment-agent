# 功能概述：在比较结束后记录主模拟策略的本地研究资格。
# 主要职责：固定完整计划凭证和评价结果，在各写入阶段重新核验。
# 代码库关系：复用主策略读取、固定评价适配器及本地事件同步证明。
# 输入输出与副作用：追加本地资格事件；执行授权和独立时间认证保持未知或关闭。

import hashlib
import re
from copy import deepcopy
from pathlib import Path
from zoneinfo import ZoneInfo

from . import local_event_proofs as proofs
from . import main_strategy_policy as legacy
from . import main_strategy_policy_v2 as plans
from . import main_strategy_promotion_adapter as adapter
from . import paired_portfolio_protocol as directories
from .paper import _instant

_EVENTS = "main_strategy_eligibility_v2_events"
_OBSERVATIONS = "main_strategy_eligibility_v2_observations"
_FINALS = "main_strategy_eligibility_v2_final_observations"
_SOURCE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
_ADAPTER = adapter.evaluate_main_strategy
_REVERIFY = adapter._verify_existing_evaluation
_READER = plans.read_main_strategy_plan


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
    ):
        raise ValueError("eligibility dependencies changed")
    for name, function in _FUNCTIONS.items():
        if globals()[name] is not function:
            raise ValueError("eligibility loaded function changed")
        legacy._function_identity(function)
    return {
        "eligibility_source_sha256": _SOURCE,
        "adapter_source_sha256": hashlib.sha256(Path(adapter.__file__).read_bytes()).hexdigest(),
        "adapter_function_sha256": legacy._function_identity(_ADAPTER),
        "adapter_reverify_function_sha256": legacy._function_identity(_REVERIFY),
        "plan_reader_function_sha256": legacy._function_identity(_READER),
    }


def _target_date(start_at):
    return _instant(start_at).astimezone(ZoneInfo("Asia/Shanghai")).date().isoformat()


def _stable_evaluation(value):
    result = deepcopy(value)
    # 终点评价的观察时间随每次查询变化；各机会记录的时间须完整保留。
    if isinstance(result.get("terminal"), dict):
        result["terminal"].pop("observed_at", None)
    return result


def _snapshot(session, path, plan_id, binding_id, *, allow_started=False):
    sources = _sources()
    plan = _READER(session, plan_id)
    if plan.get("status") != "waiting" or any(
        not isinstance(plan.get(key), dict)
        for key in ("event", "observation", "final_observation", "final_sync_observation")
    ):
        raise ValueError("complete main strategy plan unavailable")
    frozen = plan["event"]["identity"]
    if (
        not isinstance(frozen.get("paired_identity"), dict)
        or not isinstance(frozen.get("adapter_identity"), dict)
        or frozen["adapter_identity"].get("module_sha256") != sources["adapter_source_sha256"]
    ):
        raise ValueError("pre-comparison adapter or paired identity unavailable")
    main = frozen["plan"]
    now = _instant(session.clock())
    if main["evaluation_binding_id"] != binding_id or (
        now >= _instant(main["start_at"]) and not allow_started
    ):
        raise ValueError("binding or main strategy window unavailable")
    evaluator = _REVERIFY if allow_started else _ADAPTER
    result = evaluator(session, path, plan_id=plan_id, binding_id=binding_id)
    if (
        result.get("status") != "eligible"
        or result.get("input_authentication") != "local_controlled_records"
        or result.get("execution_authorized") is not False
        or result.get("plan_id") != plan_id
        or result.get("evaluation_binding_id") != binding_id
        or result.get("adapter_source_sha256") != sources["adapter_source_sha256"]
        or not isinstance(result.get("input_snapshot_sha256"), str)
        or re.fullmatch(r"[0-9a-f]{64}", result["input_snapshot_sha256"]) is None
        or any(
            key not in result
            for key in ("thresholds", "metrics", "terminal", "opportunity_coverage")
        )
        or not isinstance(result["opportunity_coverage"].get("opportunities"), list)
    ):
        raise ValueError("eligible locally authenticated evaluation unavailable")
    if (
        _instant(session.clock()) >= _instant(main["start_at"]) and not allow_started
    ) or _sources() != sources:
        raise ValueError("eligibility evaluation exceeded deadline or source changed")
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
    """在主计划开始前完成本地资格观察。"""
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            events, _, _ = _records(session, now)
            matches = [e for e in events.values() if e["identity"].get("plan_id") == plan_id]
            if matches:
                if len(matches) != 1 or matches[0]["identity"].get("binding_id") != binding_id:
                    raise ValueError("eligibility identity conflict")
                return read_main_strategy_eligibility(session, path, matches[0]["record_id"])
            snapshot = _snapshot(session, path, plan_id, binding_id)
            main = snapshot["plan_proof"]["event"]["identity"]["plan"]
            observed = _instant(session.clock())
            if observed < now or observed >= _instant(main["start_at"]):
                raise ValueError("eligibility time unavailable")
            identity = {
                "schema": "main_strategy_eligibility_v2",
                "policy_id": plan_id,
                "fund_code": "all",
                "target_date": _target_date(main["start_at"]),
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
                    raise ValueError("eligibility snapshot changed")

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
    ) as exc:
        return _boundary(
            "unknown",
            reason="eligibility_evidence_unavailable",
            detail=f"{type(exc).__name__}: {exc}",
        )


def read_main_strategy_eligibility(session, path, record_id):
    """复验完整事件与实时依赖，无法重算时返回未知。"""
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            events, observations, finals = _records(session, _instant(session.clock()))
            found = [event for event in events.values() if event["record_id"] == record_id]
            if len(found) != 1:
                raise ValueError("eligibility event unavailable")
            event = found[0]
            ident = event["identity"]
            event_id = event["event_id"]
            if (
                ident["schema"] != "main_strategy_eligibility_v2"
                or ident["policy_id"] != ident["plan_id"]
                or ident["fund_code"] != "all"
                or event_id not in observations
                or event_id not in finals
            ):
                raise ValueError("eligibility completion unavailable")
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
                < _instant(ident["decision"]["deadline"])
            ):
                raise ValueError("eligibility was not completely observed before start")
            snapshot = _snapshot(
                session, path, ident["plan_id"], ident["binding_id"], allow_started=True
            )
            main = snapshot["plan_proof"]["event"]["identity"]["plan"]
            if (
                len(sync) != 1
                or any(ident[key] != value for key, value in snapshot.items())
                or _instant(ident["decision"]["deadline"]) != _instant(main["start_at"])
                or ident["target_date"] != _target_date(main["start_at"])
            ):
                raise ValueError("eligibility dependencies changed")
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
        "_target_date",
        "_stable_evaluation",
        "_snapshot",
        "_records",
        "record_main_strategy_eligibility",
        "read_main_strategy_eligibility",
    )
}
