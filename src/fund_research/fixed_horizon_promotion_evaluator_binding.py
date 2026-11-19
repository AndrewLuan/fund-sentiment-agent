# 功能概述：在通用 v2 晋升窗口前登记评价器与既有事前政策的本机绑定。
# 主要职责：register_binding 检查评价器入口、源码与运行环境并写后观察；
# read_binding 复核原政策、评价器及账户依赖，保留缺失、冲突和逾期状态。
# 代码库关系：复用 fixed_horizon_promotion_v2、账本锁和 local_event_proofs；
# 评价编排使用独立的 fixed_horizon_promotion_v2_evaluation 入口及冻结依赖。
# 输入输出与副作用：接收已登记政策和受控账户路径，只追加本地登记；读取不补造。
# 独立时钟、源码与内存等价性、非协作写入和最后一层持久性认证均保持未知。

import ast
import hashlib
import platform
import sqlite3
import sys
from datetime import timedelta
from importlib import metadata
from pathlib import Path

from filelock import Timeout

from . import fixed_horizon_paired_evidence as evidence
from . import fixed_horizon_paired_guard as guard
from . import fixed_horizon_promotion_v2 as policy
from . import local_event_proofs as proofs
from . import paired_portfolio_protocol as directories
from . import provisional_paired_control as control
from .paper import _instant

_EVENTS = "fixed_horizon_promotion_evaluator_binding_events_v2"
_OBSERVATIONS = "fixed_horizon_promotion_evaluator_binding_observations_v2"
_FINALS = "fixed_horizon_promotion_evaluator_binding_final_observations_v2"
_SCHEMA = "fixed_horizon_promotion_evaluator_binding_v2"
_SOURCE_ROOT = Path(__file__).resolve().parent
_RUNTIME_MODULE = "fixed_horizon_promotion_v2_evaluation.py"
_REQUIRED_ENTRIES = {
    _RUNTIME_MODULE: ("evaluate_promotion",),
    "fixed_horizon_promotion.py": ("assess_local_snapshot",),
    "fixed_horizon_promotion_opportunities.py": ("project_opportunities",),
    "provisional_paired_live_evaluation.py": ("evaluate_saved_paired",),
    "provisional_paired_evaluation.py": ("evaluate_paired_snapshots",),
    "provisional_paired_terminal_evaluation.py": ("evaluate_paired_terminal",),
    "fixed_horizon_paired_cases.py": ("audit_fixed_paired_cases",),
    "fixed_horizon_paired_discovery.py": ("discover_fixed_paired",),
}
_MODULES = tuple(
    sorted(
        set(guard._EXECUTOR_MODULES)
        | set(_REQUIRED_ENTRIES)
        | {
            Path(__file__).name,
            "fixed_horizon_promotion_v2.py",
            "generic_paired_carrier_policy.py",
            "generic_paired_carrier_registry.py",
            "provisional_auto_liquidation_plan.py",
            "provisional_comparison_policy.py",
            "provisional_comparison_registry.py",
            "provisional_future_signal.py",
            "provisional_model_registry.py",
            "provisional_paired_discovery.py",
            "provisional_paired_liquidation.py",
            "provisional_trade_cases.py",
            "paired_portfolio_protocol.py",
            "paired_store.py",
            "models.py",
            "sentiment_timing_score.py",
            "sentiment_input_registry.py",
            "versioned_nav_handoff.py",
            "shadow_counterfactual_archive.py",
            "shadow_counterfactual_audit.py",
            "shadow_counterfactual_exit.py",
            "shadow_counterfactual_future_signal.py",
            "shadow_counterfactual_model_registry.py",
            "shadow_counterfactual_model_load.py",
            "shadow_counterfactual_protocol.py",
            "shadow_counterfactual_scenario.py",
            "shadow_counterfactual_training.py",
            "shadow_counterfactual_evaluation_plan.py",
            "shadow_counterfactual_evaluation_signal.py",
            "sentiment_forecast_intent.py",
        }
    )
)
_DISTRIBUTIONS = (
    "pydantic",
    "exchange-calendars",
    "pandas",
    "numpy",
    "scipy",
    "scikit-learn",
    "joblib",
    "filelock",
)


def _current_identity():
    """哈希必需模块，验证编排入口和显式完成标记，并记录当前运行版本。"""
    modules = {}
    for name in _MODULES:
        path = _SOURCE_ROOT / name
        if path.is_symlink() or not path.is_file() or path.resolve().parent != _SOURCE_ROOT:
            raise ValueError(f"evaluator source unavailable: {name}")
        try:
            content = path.read_bytes()
            tree = ast.parse(content, filename=name)
        except (OSError, SyntaxError, ValueError) as exc:
            raise ValueError(f"evaluator source invalid: {name}") from exc
        required = set(_REQUIRED_ENTRIES.get(name, ()))
        found = {
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        if required - found:
            raise ValueError(f"evaluator entry unavailable: {name}")
        if name == _RUNTIME_MODULE:
            ready = any(
                isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id == "EVALUATOR_IMPLEMENTATION_READY"
                    for target in node.targets
                )
                and isinstance(node.value, ast.Constant)
                and node.value.value is True
                for node in tree.body
            )
            if not ready:
                raise ValueError("evaluator implementation not ready")
        modules[name] = hashlib.sha256(content).hexdigest()
    return {
        "schema": "fixed_horizon_promotion_evaluator_implementation_v2",
        "entrypoint": {"module": _RUNTIME_MODULE, "function": "evaluate_promotion"},
        "modules": modules,
        "runtime": {
            "python_implementation": platform.python_implementation(),
            "python_version": platform.python_version(),
            "python_cache_tag": sys.implementation.cache_tag,
            "platform": sys.platform,
            "machine": platform.machine(),
            "sqlite_version": sqlite3.sqlite_version,
            "distributions": {name: metadata.version(name) for name in _DISTRIBUTIONS},
        },
    }


try:
    _LOADED_IDENTITY = _current_identity()
except (OSError, ValueError, metadata.PackageNotFoundError):
    _LOADED_IDENTITY = None


def evaluator_identity():
    """只有已加载进程与当前可读取源码版本一致时提供本机身份。"""
    try:
        current = _current_identity()
    except (OSError, ValueError, metadata.PackageNotFoundError) as exc:
        raise ValueError("evaluator identity unavailable") from exc
    if _LOADED_IDENTITY is None or current != _LOADED_IDENTITY:
        raise ValueError("evaluator identity unavailable or changed")
    return current


def _valid_implementation(value):
    if not isinstance(value, dict) or set(value) != {"schema", "entrypoint", "modules", "runtime"}:
        return False
    modules, runtime = value["modules"], value["runtime"]
    return (
        value["schema"] == "fixed_horizon_promotion_evaluator_implementation_v2"
        and value["entrypoint"] == {"module": _RUNTIME_MODULE, "function": "evaluate_promotion"}
        and isinstance(modules, dict)
        and set(modules) == set(_MODULES)
        and all(
            isinstance(digest, str)
            and len(digest) == 64
            and all(c in "0123456789abcdef" for c in digest)
            for digest in modules.values()
        )
        and isinstance(runtime, dict)
        and set(runtime)
        == {
            "python_implementation",
            "python_version",
            "python_cache_tag",
            "platform",
            "machine",
            "sqlite_version",
            "distributions",
        }
        and all(
            isinstance(runtime[key], str) and runtime[key]
            for key in (
                "python_implementation",
                "python_version",
                "python_cache_tag",
                "platform",
                "machine",
                "sqlite_version",
            )
        )
        and isinstance(runtime["distributions"], dict)
        and set(runtime["distributions"]) == set(_DISTRIBUTIONS)
        and all(
            isinstance(version, str) and version for version in runtime["distributions"].values()
        )
    )


def _records(session, now):
    events, observations, finals = proofs._records(
        session.ledger,
        now,
        _EVENTS,
        _OBSERVATIONS,
        _FINALS,
        policy_event_name=evidence._POLICIES,
    )
    for event in events.values():
        identity = event["identity"]
        binding = identity["binding"]
        if (
            set(identity) != {"policy_id", "fund_code", "target_date", "decision", "binding"}
            or identity["fund_code"] != "all"
            or not isinstance(binding, dict)
            or set(binding)
            != {
                "schema",
                "promotion_id",
                "promotion_event_id",
                "promotion_event_sha256",
                "promotion_final_sha256",
                "promotion_final_sync_sha256",
                "promotion_final_observed_at",
                "promotion_final_sync_observed_at",
                "promotion_deadline",
                "end_date",
                "implementation",
            }
            or binding["schema"] != _SCHEMA
            or identity["policy_id"] != binding["promotion_id"]
            or identity["target_date"] != binding["end_date"]
            or identity["decision"]
            != {
                "observed_at": binding["promotion_final_sync_observed_at"],
                "deadline": binding["promotion_deadline"],
            }
            or not _instant(binding["promotion_final_observed_at"])
            <= _instant(binding["promotion_final_sync_observed_at"])
            < _instant(event["recorded_at"])
            < _instant(binding["promotion_deadline"])
            or not _valid_implementation(binding["implementation"])
        ):
            raise ValueError("evaluator binding identity invalid")
    return events, observations, finals


def _policy_records(session, policy_proof, now):
    events, observations, finals = policy._records(session, now)
    event = policy_proof["event"]
    final = policy_proof["final"]
    sync = policy_proof["final_sync_observation"]
    syncs = [
        row
        for row in session.ledger._read(policy._FINALS + "_sync_observations")
        if row["event_id"] == event["event_id"]
    ]
    if (
        events.get(event["event_id"]) != event
        or observations.get(event["event_id"]) != policy_proof["observation"]
        or finals.get(event["event_id"]) != final
        or syncs != [sync]
    ):
        raise ValueError("promotion policy proof changed")


def _result(status, **values):
    return {
        "status": status,
        **values,
        "execution_authorized": False,
        "formal_model_authorization": False,
        "independent_time_authentication": "unknown",
        "runtime_source_equivalence": "unknown",
        "transitive_dependency_authentication": "unknown",
        "final_observation_durability_authentication": "unknown",
        "noncooperative_write_authentication": "unknown",
    }


def _automatic_lead(session, promotion, now, implementation):
    plan = promotion.get("automatic_plan")
    if plan is None:
        return timedelta(0)
    from . import fixed_horizon_promotion_defaults as automatic

    actual, frozen = automatic.verified_plan_binding(session, plan["plan_id"], now=now)
    if actual != plan or frozen["evaluator_identity"] != implementation:
        raise ValueError("automatic promotion plan changed")
    return timedelta(minutes=frozen["defaults"]["minimum_lead_minutes"])


def _register_binding(session, paired_path, *, promotion_id):
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        try:
            implementation = evaluator_identity()
            policy_proof = policy.read_promotion(session, paired_path, promotion_id)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            return _result("waiting", reason="evaluator_or_policy_unavailable", detail=str(exc))
        if policy_proof.get("status") != "registered":
            return _result(
                "waiting", reason="promotion_policy_unavailable", detail=policy_proof.get("reason")
            )
        promotion = policy_proof["promotion"]
        deadline = _instant(promotion["registration_deadline"])
        now = _instant(session.clock())
        lead = _automatic_lead(session, promotion, now, implementation)
        if (
            not session.settings.enabled
            or not _instant(policy_proof["final_sync_observation"]["observed_at"]) < now
            or now + lead >= deadline
        ):
            return _result("waiting", reason="evaluator_registration_window_unavailable")
        with policy._reserved_binding(
            session, paired_path, promotion["fixed_policy_id"], check
        ) as snapshot:
            fixed = snapshot()
            if {
                **fixed,
                "thresholds": promotion["thresholds"],
                **(
                    {"automatic_plan": promotion["automatic_plan"]}
                    if "automatic_plan" in promotion
                    else {}
                ),
            } != promotion:
                return _result("unknown", reason="promotion_binding_changed")
            _policy_records(session, policy_proof, _instant(session.clock()))
            bind = {
                "schema": _SCHEMA,
                "promotion_id": promotion_id,
                "promotion_event_id": policy_proof["event"]["event_id"],
                "promotion_event_sha256": policy_proof["event"]["event_sha256"],
                "promotion_final_sha256": policy_proof["final"]["final_sha256"],
                "promotion_final_sync_sha256": policy_proof["final_sync_observation"][
                    "sync_observation_sha256"
                ],
                "promotion_final_observed_at": policy_proof["final"]["observed_at"],
                "promotion_final_sync_observed_at": policy_proof["final_sync_observation"][
                    "observed_at"
                ],
                "promotion_deadline": deadline.isoformat(),
                "end_date": promotion["end_date"],
                "implementation": implementation,
            }
            identity = {
                "policy_id": promotion_id,
                "fund_code": "all",
                "target_date": promotion["end_date"],
                "decision": {
                    "observed_at": bind["promotion_final_sync_observed_at"],
                    "deadline": bind["promotion_deadline"],
                },
                "binding": bind,
            }
            events, _, _ = _records(session, _instant(session.clock()))
            matches = [
                event for event in events.values() if event["identity"]["policy_id"] == promotion_id
            ]
            if matches and matches[0]["identity"] != identity:
                return _result("unknown", reason="evaluator_identity_already_fixed")

            def validate():
                current = _instant(session.clock())
                if (
                    not session.settings.enabled
                    or not now <= current
                    or current + lead >= deadline
                    or evaluator_identity() != implementation
                    or _automatic_lead(session, promotion, current, implementation) != lead
                    or snapshot() != fixed
                ):
                    raise ValueError("evaluator dependencies changed")
                _policy_records(session, policy_proof, current)
                check()

            try:
                saved = proofs._save(
                    session,
                    _EVENTS,
                    _OBSERVATIONS,
                    _FINALS,
                    identity,
                    deadline,
                    check,
                    validate,
                    policy_event_name=evidence._POLICIES,
                    sync=control._sync,
                )
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                return _result(
                    "unknown", reason="evaluator_observation_incomplete", detail=str(exc)
                )
            return _result(saved.pop("status"), **saved)


def _read_binding(session, paired_path, binding_id):
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        try:
            now = _instant(session.clock())
            events, observations, finals = _records(session, now)
            matches = [event for event in events.values() if event["record_id"] == binding_id]
            if len(matches) != 1:
                raise ValueError("evaluator binding unavailable or ambiguous")
            event = matches[0]
            if event["event_id"] not in observations or event["event_id"] not in finals:
                return _result("unknown", reason="evaluator_observation_unavailable")
            syncs = [
                row
                for row in session.ledger._read(_FINALS + "_sync_observations")
                if row["event_id"] == event["event_id"]
            ]
            if len(syncs) != 1:
                raise ValueError("evaluator final sync observation unavailable")
            bound = event["identity"]["binding"]
            if evaluator_identity() != bound["implementation"]:
                raise ValueError("evaluator implementation changed")
            policy_proof = policy.read_promotion(session, paired_path, bound["promotion_id"])
            if policy_proof.get("status") != "registered":
                raise ValueError("promotion policy unavailable")
            lead = _automatic_lead(
                session,
                policy_proof["promotion"],
                _instant(session.clock()),
                bound["implementation"],
            )
            if _instant(syncs[0]["observed_at"]) + lead >= _instant(bound["promotion_deadline"]):
                raise ValueError("evaluator binding violates frozen lead")
            _policy_records(session, policy_proof, _instant(session.clock()))
            if (
                policy_proof["event"]["event_id"] != bound["promotion_event_id"]
                or policy_proof["event"]["event_sha256"] != bound["promotion_event_sha256"]
                or policy_proof["final"]["final_sha256"] != bound["promotion_final_sha256"]
                or policy_proof["final_sync_observation"]["sync_observation_sha256"]
                != bound["promotion_final_sync_sha256"]
                or policy_proof["final"]["observed_at"] != bound["promotion_final_observed_at"]
                or policy_proof["final_sync_observation"]["observed_at"]
                != bound["promotion_final_sync_observed_at"]
            ):
                raise ValueError("promotion policy identity changed")
            after = _instant(session.clock())
            final_events, final_observations, final_finals = _records(session, after)
            if (
                after < now
                or final_events.get(event["event_id"]) != event
                or final_observations.get(event["event_id"]) != observations[event["event_id"]]
                or final_finals.get(event["event_id"]) != finals[event["event_id"]]
                or evaluator_identity() != bound["implementation"]
                or _automatic_lead(
                    session, policy_proof["promotion"], after, bound["implementation"]
                )
                != lead
                or [
                    row
                    for row in session.ledger._read(_FINALS + "_sync_observations")
                    if row["event_id"] == event["event_id"]
                ]
                != syncs
            ):
                raise ValueError("evaluator binding changed during read")
            check()
            return _result(
                "registered",
                event=event,
                observation=observations[event["event_id"]],
                final=finals[event["event_id"]],
                final_sync_observation=syncs[0],
                binding=bound,
            )
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            return _result("unknown", reason="evaluator_binding_unavailable", detail=str(exc))


def register_binding(session, paired_path, *, promotion_id):
    """在政策窗口前绑定当前真实评价器；相同身份仅恢复原登记。"""
    try:
        return _register_binding(session, paired_path, promotion_id=promotion_id)
    except Timeout as exc:
        return _result("waiting", reason="evaluator_binding_locked", detail=str(exc))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ArithmeticError) as exc:
        return _result("unknown", reason="evaluator_binding_unavailable", detail=str(exc))


def read_binding(session, paired_path, binding_id):
    """读取既有评价器绑定；源变化、缺证明或损坏保持 unknown。"""
    try:
        return _read_binding(session, paired_path, binding_id)
    except (
        Timeout,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        ArithmeticError,
    ) as exc:
        return _result("unknown", reason="evaluator_binding_unavailable", detail=str(exc))
