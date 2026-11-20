# 功能概述：归档单条影子建议已到账收益及卖出持有对照的本机观察。
# 代码库关系：复用既有到账审计、持有对照、Ledger 与实际写后观察证明。
# 输入输出与副作用：仅追加已复核结果，版本保留；训练与主账户胜率保持独立。
# 外部来源、公司行为、独立时钟及最终持久化认证保持未知。

import copy
import hashlib
import importlib
import sqlite3
import types
from datetime import timedelta
from pathlib import Path

from . import local_event_proofs as proofs
from . import paired_portfolio_protocol as directories
from . import shadow_advice_horizon_audit as buy_audit
from . import shadow_advice_horizon_binding as bindings
from . import shadow_advice_horizon_compare as sell_compare
from .paper import _instant

_EVENTS = "shadow_advice_horizon_case_events"
_OBSERVATIONS = "shadow_advice_horizon_case_observations"
_FINALS = "shadow_advice_horizon_case_finals"
_UNCERTAIN = set()
# 最后一层同步不可用同一账本自证；仅保留本进程真实见到完整返回的时间。
_COMPLETED = {}
_SOURCE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
_PINNED_ROOT = directories._pinned_root
DEFAULT_WRITE_BUDGET_SECONDS = 900


def _implementation():
    raw = Path(__file__).read_bytes()
    if hashlib.sha256(raw).hexdigest() != _SOURCE:
        raise ValueError("shadow case archive source changed")
    code = compile(raw, __file__, "exec")
    for name in (
        "_implementation",
        "_stable",
        "_records",
        "_completed_matches",
        "_write_budget",
        "_audit",
        "_record",
        "record_buy",
        "record_sell_comparison",
        "fresh_review_buy",
        "fresh_review_sell_comparison",
        "read_latest",
    ):
        found = [
            value
            for value in code.co_consts
            if isinstance(value, types.CodeType) and value.co_name == name
        ]
        function = globals()[name]
        if (
            len(found) != 1
            or function.__code__ != found[0]
            or function.__globals__ is not globals()
        ):
            raise ValueError("shadow case archive loaded implementation changed")
    for module, name, functions in (
        (proofs, "local_event_proofs", ("_save", "_records", "_sync")),
        (buy_audit, "shadow_advice_horizon_audit", ("_implementation", "audit_paid_buy")),
        (sell_compare, "shadow_advice_horizon_compare", ("_implementation", "compare_paid_sell")),
        (bindings, "shadow_advice_horizon_binding", ("read_binding",)),
        (directories, "paired_portfolio_protocol", ("_digest",)),
    ):
        if module is not importlib.import_module(f"fund_research.{name}"):
            raise ValueError("shadow case archive dependency changed")
        source = Path(module.__file__).read_bytes()
        compiled = compile(source, module.__file__, "exec")
        for function_name in functions:
            found = [
                value
                for value in compiled.co_consts
                if isinstance(value, types.CodeType) and value.co_name == function_name
            ]
            actual = getattr(module, function_name)
            if (
                len(found) != 1
                or actual.__code__ != found[0]
                or actual.__globals__ is not vars(module)
            ):
                raise ValueError("shadow case archive dependency implementation changed")
    wrapped = getattr(directories._pinned_root, "__wrapped__", None)
    directory_source = Path(directories.__file__).read_bytes()
    directory_code = compile(directory_source, directories.__file__, "exec")
    expected = [
        value
        for value in directory_code.co_consts
        if isinstance(value, types.CodeType) and value.co_name == "_pinned_root"
    ]
    if (
        directories._pinned_root is not _PINNED_ROOT
        or len(expected) != 1
        or getattr(wrapped, "__code__", None) != expected[0]
        or getattr(wrapped, "__globals__", None) is not vars(directories)
    ):
        raise ValueError("shadow case archive pinned directory changed")
    if _instant is not importlib.import_module("fund_research.paper")._instant:
        raise ValueError("shadow case archive clock parser changed")
    if (
        buy_audit._implementation is not buy_audit._LOADED_IMPLEMENTATION
        or sell_compare._implementation is not sell_compare._LOADED_IMPLEMENTATION
    ):
        raise ValueError("shadow case archive auditor binding changed")
    return {
        "archive_sha256": _SOURCE,
        "proofs_sha256": hashlib.sha256(Path(proofs.__file__).read_bytes()).hexdigest(),
        "buy_audit": buy_audit._implementation(),
        "sell_comparison": sell_compare._implementation(),
    }


def _stable(value):
    value = copy.deepcopy(value)
    value.pop("observation_time", None)
    if isinstance(value.get("original_sale"), dict):
        value["original_sale"].pop("observation_time", None)
    return value


def _records(session, now):
    events, observations, finals = proofs._records(
        session.ledger, now, _EVENTS, _OBSERVATIONS, _FINALS
    )
    latest = {}
    for event in events.values():
        identity = event["identity"]
        case = identity["case"]
        key = (case["binding_id"], case["kind"])
        prior = latest.get(key)
        if (
            case["kind"] not in {"buy", "sell_comparison"}
            or identity["policy_id"] != f"{case['binding_id']}:{case['kind']}:{case['revision']}"
            or case["revision"] != (prior["identity"]["case"]["revision"] + 1 if prior else 1)
            or case["previous_event_sha256"] != (prior["event_sha256"] if prior else None)
            or case["content_sha256"] != directories._digest(case["content"])
            or case["content"]["result"]["status"] != "observed"
            or case["content"]["result"]["training_eligible"] is not False
            or case["content"]["result"]["included_in_main_account_win_rate"] is not False
            or _instant(identity["decision"]["deadline"])
            != _instant(identity["decision"]["observed_at"])
            + timedelta(seconds=_write_budget(identity["decision"]["write_budget_seconds"]))
        ):
            raise ValueError("shadow case archive version chain invalid")
        latest[key] = event
    return events, observations, finals, latest


def _audit(session, binding_id, kind, inputs):
    if kind == "buy":
        return buy_audit.audit_paid_buy(session, binding_id, sale_batch=inputs["sale_batch"])
    if kind == "sell_comparison":
        return sell_compare.compare_paid_sell(session, binding_id, **inputs)
    raise ValueError("unknown shadow case kind")


def _completed_matches(key, event, observation, final, sync):
    """将进程内观察绑定到账本实际事件和全部写后回执。"""
    try:
        value = _COMPLETED[key]
        return (
            value["event_id"] == event["event_id"]
            and value["event_sha256"] == event["event_sha256"]
            and value["observation_sha256"] == observation["observation_sha256"]
            and value["final_sha256"] == final["final_sha256"]
            and value["sync_sha256"] == sync["sync_observation_sha256"]
        )
    except (KeyError, TypeError):
        return False


def _write_budget(seconds):
    if type(seconds) is not int or not 1 <= seconds <= 86400:
        raise ValueError("shadow case write budget must be 1 to 86400 seconds")
    return seconds


def _record(
    session,
    binding_id,
    kind,
    inputs,
    *,
    fresh_review=False,
    write_budget_seconds=DEFAULT_WRITE_BUDGET_SECONDS,
):
    common = {
        "binding_id": binding_id,
        "kind": kind,
        "training_eligible": False,
        "included_in_main_account_win_rate": False,
        "final_observation_durability_authentication": "unknown",
        "independent_time_authentication": "unknown",
        "source_authentication": "unknown",
        "corporate_action_coverage": "unknown",
        "account_snapshot_atomic_through_return": "unknown",
        "cross_process_completion_authentication": "unknown",
    }
    key = (str(session.ledger.root.absolute()), binding_id, kind)
    if key in _UNCERTAIN:
        return {**common, "status": "unknown", "reason": "previous_archive_write_uncertain"}
    try:
        write_budget_seconds = _write_budget(write_budget_seconds)
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            if key in _UNCERTAIN:
                raise ValueError("previous_archive_write_uncertain")
            if _implementation is not _LOADED_IMPLEMENTATION:
                raise ValueError("shadow case archive verifier changed")
            implementation = _implementation()
            frozen_inputs = copy.deepcopy(inputs)
            binding = bindings.read_binding(session, binding_id)
            if binding["status"] != "ready":
                raise ValueError("shadow case binding unavailable")
            item = binding["event"]["identity"]["binding"]
            if item["action"] != ("buy" if kind == "buy" else "sell"):
                raise ValueError("shadow case kind differs from advice")
            observed = _audit(session, binding_id, kind, frozen_inputs)
            if observed["status"] != "observed":
                return {
                    **common,
                    "status": observed["status"],
                    "reason": observed.get("reason"),
                    "detail": observed.get("detail"),
                }
            now = _instant(session.clock())
            if _instant(observed["observation_time"]) > now:
                raise ValueError("shadow case observation clock moved backwards")
            content = {
                "inputs": frozen_inputs,
                "result": _stable(observed),
                "binding_event_sha256": binding["event"]["event_sha256"],
                "implementation": implementation,
            }
            digest = directories._digest(content)
            _, old_observations, completed, latest = _records(session, now)
            previous = latest.get((binding_id, kind))
            if fresh_review and previous is None:
                raise ValueError("shadow case to review unavailable")
            if previous and not fresh_review and previous["event_id"] not in completed:
                raise ValueError("previous shadow case completion unavailable")
            if previous and not fresh_review:
                prior_sync = [
                    row
                    for row in session.ledger._read(_FINALS + "_sync_observations")
                    if row["event_id"] == previous["event_id"]
                ]
                if len(prior_sync) != 1 or not _completed_matches(
                    key,
                    previous,
                    old_observations[previous["event_id"]],
                    completed[previous["event_id"]],
                    prior_sync[0],
                ):
                    raise ValueError("previous shadow case process completion unavailable")
            if (
                previous
                and not fresh_review
                and previous["identity"]["case"]["content_sha256"] == digest
            ):
                identity = previous["identity"]
            else:
                revision = previous["identity"]["case"]["revision"] + 1 if previous else 1
                case = {
                    "binding_id": binding_id,
                    "kind": kind,
                    "revision": revision,
                    "previous_event_sha256": previous["event_sha256"] if previous else None,
                    "previous_completion_authentication": "unknown" if previous else None,
                    "content": content,
                    "content_sha256": digest,
                }
                identity = {
                    "policy_id": f"{binding_id}:{kind}:{revision}",
                    "fund_code": item["fund_code"],
                    "target_date": item["target_date"],
                    "decision": {
                        "observed_at": now.isoformat(),
                        "deadline": (now + timedelta(seconds=write_budget_seconds)).isoformat(),
                        "write_budget_seconds": write_budget_seconds,
                    },
                    "case": case,
                }

            def validate():
                if (
                    _implementation is not _LOADED_IMPLEMENTATION
                    or _implementation() != implementation
                ):
                    raise ValueError("shadow case archive implementation changed")
                current = bindings.read_binding(session, binding_id)
                if current.get("status") != "ready" or current["event"] != binding["event"]:
                    raise ValueError("shadow case binding changed")
                if _stable(_audit(session, binding_id, kind, frozen_inputs)) != content["result"]:
                    raise ValueError("shadow case audit changed")
                check()

            validate()
            try:
                saved = proofs._save(
                    session,
                    _EVENTS,
                    _OBSERVATIONS,
                    _FINALS,
                    identity,
                    _instant(identity["decision"]["deadline"]),
                    check,
                    validate,
                )
                validate()
                events, observations, finals, current = _records(session, _instant(session.clock()))
                event = saved["event"]
                sync = [
                    row
                    for row in session.ledger._read(_FINALS + "_sync_observations")
                    if row["event_id"] == event["event_id"]
                ]
                if (
                    saved["status"] != "observed"
                    or current.get((binding_id, kind)) != event
                    or event["event_id"] not in observations
                    or event["event_id"] not in finals
                    or sync != [saved.get("final_sync_observation")]
                ):
                    raise ValueError("shadow case observation incomplete")
                finished = _instant(session.clock())
                if saved["created"]:
                    if (
                        not _instant(sync[0]["observed_at"])
                        <= finished
                        < _instant(identity["decision"]["deadline"])
                    ):
                        raise ValueError("shadow case completion deadline unavailable")
                    _COMPLETED[key] = {
                        "event_id": event["event_id"],
                        "event_sha256": event["event_sha256"],
                        "observation_sha256": observations[event["event_id"]]["observation_sha256"],
                        "final_sha256": finals[event["event_id"]]["final_sha256"],
                        "sync_sha256": sync[0]["sync_observation_sha256"],
                        "observed_at": finished.isoformat(),
                    }
                elif not _completed_matches(
                    key, event, observations[event["event_id"]], finals[event["event_id"]], sync[0]
                ):
                    raise ValueError("shadow case process completion unavailable")
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                RuntimeError,
                AttributeError,
                sqlite3.Error,
            ):
                _UNCERTAIN.add(key)
                raise
            return {
                **common,
                "status": "observed",
                "event": event,
                "observation": observations[event["event_id"]],
                "final_observation": finals[event["event_id"]],
                "sync_observation": sync[0],
                "same_process_completion_observed_at": _COMPLETED[key]["observed_at"],
                "created": saved["created"],
            }
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        ArithmeticError,
        AttributeError,
        sqlite3.Error,
    ) as exc:
        return {**common, "status": "unknown", "reason": str(exc)}


def record_buy(
    session, binding_id, *, sale_batch, write_budget_seconds=DEFAULT_WRITE_BUDGET_SECONDS
):
    return _record(
        session,
        binding_id,
        "buy",
        {"sale_batch": sale_batch},
        write_budget_seconds=write_budget_seconds,
    )


def record_sell_comparison(
    session,
    binding_id,
    *,
    sale_batch,
    control_sale_batch,
    write_budget_seconds=DEFAULT_WRITE_BUDGET_SECONDS,
):
    return _record(
        session,
        binding_id,
        "sell_comparison",
        {"sale_batch": sale_batch, "control_sale_batch": control_sale_batch},
        write_budget_seconds=write_budget_seconds,
    )


def fresh_review_buy(
    session, binding_id, *, sale_batch, write_budget_seconds=DEFAULT_WRITE_BUDGET_SECONDS
):
    """重新审计现有案例；新观察实际时间属于新版本。"""
    return _record(
        session,
        binding_id,
        "buy",
        {"sale_batch": sale_batch},
        fresh_review=True,
        write_budget_seconds=write_budget_seconds,
    )


def fresh_review_sell_comparison(
    session,
    binding_id,
    *,
    sale_batch,
    control_sale_batch,
    write_budget_seconds=DEFAULT_WRITE_BUDGET_SECONDS,
):
    """重新审计已到账卖出对照，保留旧证明及其未知状态。"""
    return _record(
        session,
        binding_id,
        "sell_comparison",
        {"sale_batch": sale_batch, "control_sale_batch": control_sale_batch},
        fresh_review=True,
        write_budget_seconds=write_budget_seconds,
    )


def read_latest(session, binding_id, *, kind, before):
    """读取本进程内已观察到完成的案例，外部持久性与独立时间仍未知。"""
    common = {
        "binding_id": binding_id,
        "kind": kind,
        "training_eligible": False,
        "included_in_main_account_win_rate": False,
        "final_observation_durability_authentication": "unknown",
        "independent_time_authentication": "unknown",
        "source_authentication": "unknown",
        "corporate_action_coverage": "unknown",
        "account_snapshot_atomic_through_return": "unknown",
        "cross_process_completion_authentication": "unknown",
    }
    key = (str(session.ledger.root.absolute()), binding_id, kind)
    try:
        if key in _UNCERTAIN:
            raise ValueError("previous_archive_write_uncertain")
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            if key in _UNCERTAIN:
                raise ValueError("previous_archive_write_uncertain")
            if _implementation is not _LOADED_IMPLEMENTATION:
                raise ValueError("shadow case archive verifier changed")
            implementation = _implementation()
            now = _instant(session.clock())
            _, observations, finals, latest = _records(session, now)
            event = latest.get((binding_id, kind))
            if event is None:
                return {**common, "status": "waiting", "reason": "case_unavailable"}
            if event["event_id"] not in observations or event["event_id"] not in finals:
                raise ValueError("shadow case completion unavailable")
            completion = _COMPLETED.get(key)
            if not completion or completion.get("event_id") != event["event_id"]:
                raise ValueError("shadow case process completion unavailable")
            completion = dict(completion)
            if not _instant(completion["observed_at"]) <= now:
                raise ValueError("shadow case completion clock moved backwards")
            sync = [
                row
                for row in session.ledger._read(_FINALS + "_sync_observations")
                if row["event_id"] == event["event_id"]
            ]
            if (
                len(sync) != 1
                or not _completed_matches(
                    key, event, observations[event["event_id"]], finals[event["event_id"]], sync[0]
                )
                or _instant(sync[0]["observed_at"]) > _instant(completion["observed_at"])
                or _instant(completion["observed_at"]) >= _instant(before)
            ):
                raise ValueError("shadow case confirmed after consumption cutoff")
            content = event["identity"]["case"]["content"]
            bound = bindings.read_binding(session, binding_id)
            if (
                bound.get("status") != "ready"
                or bound["event"]["event_sha256"] != content["binding_event_sha256"]
                or content["implementation"] != implementation
                or _stable(_audit(session, binding_id, kind, content["inputs"]))
                != content["result"]
            ):
                raise ValueError("shadow case source or current audit changed")
            after = _instant(session.clock())
            _, current_observations, current_finals, current = _records(session, after)
            if (
                after < now
                or current.get((binding_id, kind)) != event
                or current_observations.get(event["event_id"]) != observations[event["event_id"]]
                or current_finals.get(event["event_id"]) != finals[event["event_id"]]
                or _implementation() != implementation
                or key in _UNCERTAIN
                or _COMPLETED.get(key) != completion
                or not _completed_matches(
                    key, event, observations[event["event_id"]], finals[event["event_id"]], sync[0]
                )
                or bindings.read_binding(session, binding_id).get("event") != bound["event"]
                or [
                    row
                    for row in session.ledger._read(_FINALS + "_sync_observations")
                    if row["event_id"] == event["event_id"]
                ]
                != sync
            ):
                raise ValueError("shadow case evidence changed during read")
            check()
            return {
                **common,
                "status": "observed",
                "event": event,
                "observation": observations[event["event_id"]],
                "final_observation": finals[event["event_id"]],
                "sync_observation": sync[0],
                "same_process_completion_observed_at": completion["observed_at"],
            }
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        ArithmeticError,
        AttributeError,
        sqlite3.Error,
    ) as exc:
        return {**common, "status": "unknown", "reason": str(exc)}


_LOADED_IMPLEMENTATION = _implementation
