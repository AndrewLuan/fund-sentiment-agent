# 功能概述：事前登记到账影子研究计划，并冻结计划截止前生成的开发评价与完整投影。
# 主要职责：register_plan 固定目标、来源政策和选择规则；freeze_evaluation 执行并核对研究；
# read_plan/read_evaluation 在当前时刻重读本机账本，不回填历史观察或执行模型推广。
# 代码库关系：复用 paid_shadow_training、原到账案例投影、候选策略校验与 local_event_proofs。
# 输入输出与副作用：在项目及账本锁中追加事件和写后回执；中断和冲突返回未知，原始记录保留。
# 持久化、独立时钟、非协作写入以及跨进程完成认证均保持未知。

import hashlib
from copy import deepcopy
from pathlib import Path

from . import local_event_proofs as proofs
from . import paid_shadow_evaluation_v1 as evaluation_v1
from . import paid_shadow_training as training
from . import paired_portfolio_protocol as directories
from . import shadow_advice_horizon_binding as bindings
from . import shadow_advice_horizon_research as research
from . import shadow_counterfactual_training as counterfactual
from . import shadow_horizon_semantic_compile as semantic_compile
from . import trade_candidate_selection as selection
from .paper import _instant

_PLAN = (
    "paid_shadow_freeze_plans",
    "paid_shadow_freeze_plan_observations",
    "paid_shadow_freeze_plan_finals",
)
_EVAL = (
    "paid_shadow_freeze_evaluations",
    "paid_shadow_freeze_evaluation_observations",
    "paid_shadow_freeze_evaluation_finals",
)
_CANDIDATES = {"numeric_logistic", "char_tfidf_logistic"}
_VERIFICATION_VERSION = "paid_shadow_evaluation_v1"
_V1_SOURCE_SHA256 = "8bde4278fea9e8373bac5e7371b6778fa84e0d16b73e31ef27b029c36e52fdee"
_V1_FUNCTIONS = (
    "environment",
    "validate_plan",
    "_instant",
    "project_prediction_features",
    "_hash",
    "_source_url",
    "_temporal_folds",
    "_metrics",
    "_sample",
    "_projection_consistent",
    "_validate_evaluation",
    "_validate_candidate_metrics",
)
_V1_RUNTIME_BINDINGS = (
    evaluation_v1.np,
    evaluation_v1.pd,
    evaluation_v1.TimeSeriesSplit,
    evaluation_v1.brier_score_loss,
    evaluation_v1.accuracy_score,
    evaluation_v1.version,
)
_V1_INSPECT = semantic_compile.inspect_functions
_V1_INSPECT_CODE = _V1_INSPECT.__code__
_UNCERTAIN = set()


def _uncertainty_key(session, names, identity):
    return (
        str(session.ledger.root.resolve()),
        names[0],
        identity["policy_id"],
        identity["fund_code"],
        identity["target_date"],
    )


def _source():
    paths = {
        "freezer": Path(__file__),
        "paid_training": Path(training.__file__),
        "research": Path(research.__file__),
        "binding": Path(bindings.__file__),
        "selection": Path(selection.__file__),
        "evaluation_verifier_v1": Path(evaluation_v1.__file__),
    }
    return {
        "files": {
            name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()
        },
        "model_runtime": counterfactual._runtime_identity(),
        "loaded_runtime_equivalence": "unknown",
    }


def _historical_verifier(version, source):
    """只加载受审的现有 v1 代码；源码原件仅作为证据，不执行归档。"""
    if version != _VERIFICATION_VERSION:
        raise ValueError("historical_verification_version_unavailable")
    path = Path(__file__).with_name("paid_shadow_evaluation_v1.py")
    raw = path.read_bytes()
    if (
        Path(evaluation_v1.__file__).resolve() != path.resolve()
        or hashlib.sha256(raw).hexdigest() != _V1_SOURCE_SHA256
        or source.get("files", {}).get("evaluation_verifier_v1") != _V1_SOURCE_SHA256
    ):
        raise ValueError("historical_verifier_source_unavailable")
    if (
        semantic_compile.inspect_functions is not _V1_INSPECT
        or _V1_INSPECT.__code__ is not _V1_INSPECT_CODE
        or evaluation_v1._TARGETS
        != {
            "buy": "paid_buy_net_profit",
            "sell": "paid_sell_minus_holding_control_net_profit",
        }
    ):
        raise ValueError("historical_verifier_bindings_changed")
    _V1_INSPECT(raw, path, evaluation_v1, _V1_FUNCTIONS)
    if (
        evaluation_v1.np,
        evaluation_v1.pd,
        evaluation_v1.TimeSeriesSplit,
        evaluation_v1.brier_score_loss,
        evaluation_v1.accuracy_score,
        evaluation_v1.version,
    ) != _V1_RUNTIME_BINDINGS:
        raise ValueError("historical_verifier_bindings_changed")
    if source.get("model_runtime", {}).get("environment") != evaluation_v1.environment():
        raise ValueError("historical_verifier_runtime_unavailable")
    return evaluation_v1


def validate_frozen_evaluation(evaluation, spec, *, version, source):
    """调用显式历史版本复核冻结评价；返回值不授予模型执行权限。"""
    verifier = _historical_verifier(version, source)
    verifier.validate_plan(spec)
    verifier._validate_evaluation(evaluation, spec)
    return {"status": "verified_under_version", "version": version}


def _plan(request):
    if not isinstance(request, dict) or set(request) != {
        "action",
        "training_cutoff",
        "source_overlap_policy",
        "selection_policy",
        "n_splits",
        "min_train_samples",
    }:
        raise ValueError("complete paid shadow plan required")
    action = request["action"]
    if action not in training._TARGETS or request["source_overlap_policy"] not in {
        "require_verified",
        "exploratory_unknown",
    }:
        raise ValueError("invalid target or source policy")
    if (
        type(request["n_splits"]) is not int
        or request["n_splits"] < 2
        or type(request["min_train_samples"]) is not int
        or request["min_train_samples"] < 2
    ):
        raise ValueError("invalid fold policy")
    policy = deepcopy(request["selection_policy"])
    selection.plan_candidate({}, policy, {}, [])
    if not set(policy["candidate_order"]).issubset(_CANDIDATES):
        raise ValueError("unsupported paid shadow candidate")
    return {
        **deepcopy(request),
        "training_cutoff": _instant(request["training_cutoff"]).isoformat(),
        "target": training._TARGETS[action],
    }


def _result(status, **details):
    return {
        "status": status,
        **details,
        "independent_time_authentication": "unknown",
        "cross_process_completion_authentication": "unknown",
        "completion_durability_authentication": "unknown",
        "formal_model_authorization": False,
    }


def _read(session, names, record_id):
    now = _instant(session.clock())
    events, observations, finals = proofs._records(session.ledger, now, *names)
    matches = [event for event in events.values() if event["record_id"] == record_id]
    if not matches:
        return _result("waiting", reason="record_unavailable")
    if len(matches) != 1:
        raise ValueError("record identity ambiguous")
    event = matches[0]
    if _uncertainty_key(session, names, event["identity"]) in _UNCERTAIN:
        return _result("unknown", reason="write_completion_uncertain", event=event)
    event_id = event["event_id"]
    sync = [
        row
        for row in session.ledger._read(names[2] + "_sync_observations")
        if row["event_id"] == event_id
    ]
    if event_id not in observations or event_id not in finals or len(sync) != 1:
        return _result("unknown", reason="record_completion_unavailable", event=event)
    return _result(
        "locally_recorded",
        event=event,
        observation=observations[event_id],
        final=finals[event_id],
        sync_observation=sync[0],
    )


def read_plan(session, plan_id):
    """只读核对本机计划事件、内容哈希与写后时间。"""
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            result = _read(session, _PLAN, plan_id)
            if result["status"] == "locally_recorded":
                result["plan_id"] = plan_id
                identity = result["event"]["identity"]
                spec = identity["plan"]
                verifier = _historical_verifier(
                    identity.get("verification_version"), identity["source"]
                )
                if identity["plan_sha256"] != directories._digest(spec):
                    raise ValueError("plan content changed")
                verifier.validate_plan(spec)
                if (
                    identity["fund_code"] != spec["action"]
                    or identity["target_date"] != spec["training_cutoff"]
                ):
                    raise ValueError("plan scope changed")
            check()
            return result
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
        return _result(
            "unknown", reason="plan_read_unavailable", detail=f"{type(exc).__name__}: {exc}"
        )


def register_plan(session, request):
    """截止前一次性登记研究政策；相同动作及截止的冲突保留未知。"""
    spec = _plan(request)
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            events, _, _ = proofs._records(session.ledger, now, *_PLAN)
            matches = [
                event
                for event in events.values()
                if event["identity"]["fund_code"] == spec["action"]
                and event["identity"]["target_date"] == spec["training_cutoff"]
            ]
            if matches:
                if len(matches) != 1 or matches[0]["identity"].get("plan") != spec:
                    return _result("unknown", reason="plan_policy_conflict")
                return read_plan(session, matches[0]["record_id"])
            cutoff = _instant(spec["training_cutoff"])
            if now >= cutoff:
                return _result("waiting", reason="plan_cutoff_passed")
            source = _source()
            _historical_verifier(_VERIFICATION_VERSION, source)
            identity = {
                "policy_id": "paid-shadow-plan",
                "fund_code": spec["action"],
                "target_date": spec["training_cutoff"],
                "decision": {"observed_at": now.isoformat(), "deadline": cutoff.isoformat()},
                "plan": spec,
                "plan_sha256": directories._digest(spec),
                "source": source,
                "verification_version": _VERIFICATION_VERSION,
            }

            def validate():
                check()
                if _source() != source:
                    raise ValueError("plan_source_changed")

            uncertainty = _uncertainty_key(session, _PLAN, identity)
            _UNCERTAIN.add(uncertainty)
            saved = proofs._save(session, *_PLAN, identity, cutoff, check, validate)
            if saved["status"] != "observed":
                return _result("unknown", reason="plan_write_incomplete", event=saved.get("event"))
            _UNCERTAIN.discard(uncertainty)
            return _result(
                "locally_recorded",
                plan_id=saved["event"]["record_id"],
                event=saved["event"],
                sync_observation=saved["final_sync_observation"],
            )
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
        return _result(
            "unknown", reason="plan_write_unavailable", detail=f"{type(exc).__name__}: {exc}"
        )


def read_evaluation(session, evaluation_id):
    """截止后只读验证冻结内容和关联的事前计划。"""
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            result = _read(session, _EVAL, evaluation_id)
            if result["status"] != "locally_recorded":
                return result
            result["evaluation_id"] = evaluation_id
            identity = result["event"]["identity"]
            plan = read_plan(session, identity["plan_id"])
            if (
                plan["status"] != "locally_recorded"
                or plan["event"]["event_sha256"] != identity["plan_event_sha256"]
            ):
                raise ValueError("frozen_plan_unavailable")
            spec = plan["event"]["identity"]["plan"]
            version = plan["event"]["identity"].get("verification_version")
            if identity.get("verification_version") != version:
                raise ValueError("frozen_verification_version_changed")
            if identity["projection_sha256"] != directories._digest(
                identity["projection"]
            ) or identity["evaluation_sha256"] != directories._digest(identity["evaluation"]):
                raise ValueError("frozen_content_changed")
            evaluation = identity["evaluation"]
            if (
                evaluation["status"] not in {"completed", "partial"}
                or evaluation["action"] != spec["action"]
                or evaluation["target"] != spec["target"]
                or evaluation["training_cutoff"] != spec["training_cutoff"]
                or evaluation["source_overlap_policy"] != spec["source_overlap_policy"]
                or identity["source"] != plan["event"]["identity"]["source"]
            ):
                raise ValueError("frozen_evaluation_scope_changed")
            validate_frozen_evaluation(evaluation, spec, version=version, source=identity["source"])
            verifier = _historical_verifier(version, identity["source"])
            verifier._projection_consistent(
                identity["projection"], evaluation, identity["projection"]["historical_times"], spec
            )
            if (
                not _instant(plan["sync_observation"]["observed_at"])
                < _instant(identity["evaluation_started_at"])
                <= _instant(identity["evaluation"]["completed_at"])
                <= _instant(identity["projection"]["projection_completed_at"])
                <= _instant(identity["decision"]["observed_at"])
                < _instant(spec["training_cutoff"])
            ):
                raise ValueError("frozen_time_sequence_invalid")
            check()
            return result
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
        return _result(
            "unknown", reason="evaluation_read_unavailable", detail=f"{type(exc).__name__}: {exc}"
        )


def freeze_evaluation(session, plan_id):
    """截止前根据已固定计划采集、评价、交叉核对并登记完整投影。"""
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            plan = read_plan(session, plan_id)
            if plan["status"] != "locally_recorded":
                return _result("unknown", reason="plan_unavailable", plan=plan)
            identity = plan["event"]["identity"]
            spec = identity["plan"]
            now = _instant(session.clock())
            events, _, _ = proofs._records(session.ledger, now, *_EVAL)
            matches = [
                event for event in events.values() if event["identity"].get("plan_id") == plan_id
            ]
            if matches:
                return (
                    read_evaluation(session, matches[0]["record_id"])
                    if len(matches) == 1
                    else _result("unknown", reason="evaluation_identity_ambiguous")
                )
            cutoff = _instant(spec["training_cutoff"])
            if now >= cutoff:
                return _result("waiting", reason="evaluation_cutoff_passed")
            if _source() != identity["source"]:
                return _result("unknown", reason="plan_source_changed")
            started = _instant(session.clock())
            if started <= _instant(plan["sync_observation"]["observed_at"]):
                return _result("waiting", reason="plan_observation_not_before_evaluation")
            records, _, _ = bindings._records(session, started)
            binding_ids = sorted(event["record_id"] for event in records.values())
            evaluation = training.evaluate_paid_shadow(
                session,
                binding_ids,
                action=spec["action"],
                training_cutoff=cutoff,
                n_splits=spec["n_splits"],
                min_train_samples=spec["min_train_samples"],
                source_overlap_policy=spec["source_overlap_policy"],
            )
            if evaluation.get("status") not in {"completed", "partial"}:
                return _result(
                    "waiting" if evaluation.get("status") == "waiting" else "unknown",
                    reason="evaluation_not_complete",
                    evaluation=evaluation,
                )
            version = identity.get("verification_version")
            validate_frozen_evaluation(evaluation, spec, version=version, source=identity["source"])
            projection = research.collect_research_cases(
                session, binding_ids, training_cutoff=cutoff
            )
            if projection.get("status") != "observed":
                return _result(
                    "waiting" if projection.get("status") == "waiting" else "unknown",
                    reason="projection_unavailable",
                    projection=projection,
                )
            if not (
                _instant(evaluation["completed_at"])
                <= _instant(projection["projection_completed_at"])
                < cutoff
            ):
                raise ValueError("projection_time_sequence_invalid")
            projection["predictions"] = session.ledger.records("predictions")
            historical = training._local_label_times(session, projection["cases"])
            verifier = _historical_verifier(version, identity["source"])
            verifier._projection_consistent(projection, evaluation, historical, spec)
            projection["historical_times"] = historical
            observed = _instant(session.clock())
            if observed >= cutoff:
                return _result("waiting", reason="evaluation_cutoff_passed")
            saved_identity = {
                "policy_id": plan_id,
                "fund_code": spec["action"],
                "target_date": spec["training_cutoff"],
                "decision": {"observed_at": observed.isoformat(), "deadline": cutoff.isoformat()},
                "plan_id": plan_id,
                "plan_event_sha256": plan["event"]["event_sha256"],
                "evaluation_started_at": started.isoformat(),
                "binding_ids": binding_ids,
                "projection": projection,
                "projection_sha256": directories._digest(projection),
                "evaluation": evaluation,
                "evaluation_sha256": directories._digest(evaluation),
                "source": identity["source"],
                "verification_version": version,
            }

            def validate():
                check()
                if (
                    _source() != identity["source"]
                    or read_plan(session, plan_id).get("event") != plan["event"]
                ):
                    raise ValueError("evaluation_dependency_changed")
                current, _, _ = bindings._records(session, _instant(session.clock()))
                if (
                    sorted(event["record_id"] for event in current.values()) != binding_ids
                    or session.ledger.records("predictions") != projection["predictions"]
                ):
                    raise ValueError("evaluation_inputs_changed")

            uncertainty = _uncertainty_key(session, _EVAL, saved_identity)
            _UNCERTAIN.add(uncertainty)
            saved = proofs._save(session, *_EVAL, saved_identity, cutoff, check, validate)
            if saved["status"] != "observed":
                return _result(
                    "unknown", reason="evaluation_write_incomplete", event=saved.get("event")
                )
            _UNCERTAIN.discard(uncertainty)
            return _result(
                "locally_recorded",
                evaluation_id=saved["event"]["record_id"],
                event=saved["event"],
                sync_observation=saved["final_sync_observation"],
            )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RuntimeError,
        ArithmeticError,
    ) as exc:
        return _result(
            "unknown", reason="evaluation_write_unavailable", detail=f"{type(exc).__name__}: {exc}"
        )
