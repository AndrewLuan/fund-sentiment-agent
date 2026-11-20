"""固定期限自动载体的前置占用与两阶段策略冻结。

reserve_plan 在比较协议登记前固定载体政策及未含 frozen_at 的策略模板；
finalize_plan 在受控载体和 v2 清算条款观察之后固定实际策略时间。所有未完成
事件仍占用载体，恢复使用实际本机时钟。该模块只写项目账本。
"""

import hashlib
import uuid
from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo

from . import fixed_horizon_paired_evidence as evidence
from . import fixed_horizon_paired_guard as guard
from . import fixed_horizon_paired_policy as mapping
from . import paired_portfolio_protocol as directories
from . import provisional_comparison_registry as registry
from . import provisional_paired_daily as daily
from .paper import _instant

_EVENTS = "fixed_horizon_paired_auto_plans"
_OBSERVATIONS = "fixed_horizon_paired_auto_plan_observations"
_COMPLETIONS = "fixed_horizon_paired_auto_plan_completions"
_SYNCS = "fixed_horizon_paired_auto_plan_sync_observations"
_FINAL_EVENTS = "fixed_horizon_paired_auto_finalizations"
_FINAL_OBSERVATIONS = "fixed_horizon_paired_auto_finalization_observations"
_FINAL_COMPLETIONS = "fixed_horizon_paired_auto_finalization_completions"
_FINAL_SYNCS = "fixed_horizon_paired_auto_finalization_sync_observations"
_SCHEMA = "fixed_horizon_paired_auto_plan_v1"
_SCHEMA_V2 = "fixed_horizon_paired_auto_plan_v2"


def _source():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


_LOADED_SOURCE = _source()


def _carrier_policy(value):
    """按原始 schema 规范化载体，保持旧版本身份不变。"""
    version = (
        value.get("schema_version")
        if isinstance(value, dict)
        else getattr(value, "schema_version", None)
    )
    if version in {"generic_paired_carrier_v2", "generic_paired_carrier_v3"}:
        from .generic_paired_carrier_policy import parse_generic_policy

        return parse_generic_policy(value).model_dump(mode="json")
    return registry._policy(value)


def _carrier_events(session, now, policy):
    """分开读取两版事件，不将不同 schema 归入同一摘要命名空间。"""
    if policy.get("schema_version") in {"generic_paired_carrier_v2", "generic_paired_carrier_v3"}:
        from . import generic_paired_carrier_registry as generic

        events, _, _ = generic._records(session.ledger, now)
        return {event["protocol_id"]: event for event in events.values()}
    events, _ = registry._records(session.ledger, now)
    return events


def _read(ledger, now, names):
    events, observations, completions, syncs = {}, {}, {}, {}
    for event in ledger._read(names[0]):
        uuid.UUID(event["event_id"])
        if (
            set(event) != {"schema", "event_id", "record_id", "identity", "recorded_at", "sha256"}
            or event["schema"] not in {_SCHEMA, _SCHEMA_V2}
            or event["event_id"] in events
            or event["record_id"] != directories._digest(event["identity"])
            or event["sha256"]
            != directories._digest({k: v for k, v in event.items() if k != "sha256"})
            or _instant(event["recorded_at"]) > now
        ):
            raise ValueError("automatic fixed plan event invalid")
        events[event["event_id"]] = event
    for row in ledger._read(names[1]):
        event = events[row["event_id"]]
        uuid.UUID(row["attempt_id"])
        old_fields = {"event_id", "attempt_id", "event_sha256", "observed_at", "sha256"}
        if (
            set(row) not in (old_fields, old_fields | {"completion_observation_required"})
            or (
                "completion_observation_required" in row
                and row["completion_observation_required"] is not True
            )
            or row["attempt_id"] in observations
            or row["event_sha256"] != event["sha256"]
            or row["sha256"] != directories._digest({k: v for k, v in row.items() if k != "sha256"})
            or not _instant(event["recorded_at"]) <= _instant(row["observed_at"]) <= now
        ):
            raise ValueError("automatic fixed plan observation invalid")
        observations[row["attempt_id"]] = row
    for row in ledger._read(names[2]):
        obs = observations[row["attempt_id"]]
        if (
            set(row) != {"event_id", "attempt_id", "observation_sha256", "observed_at", "sha256"}
            or row["attempt_id"] in completions
            or row["event_id"] != obs["event_id"]
            or row["observation_sha256"] != obs["sha256"]
            or row["sha256"] != directories._digest({k: v for k, v in row.items() if k != "sha256"})
            or not _instant(obs["observed_at"]) <= _instant(row["observed_at"]) <= now
        ):
            raise ValueError("automatic fixed plan completion invalid")
        completions[row["attempt_id"]] = row
    for row in ledger._read(names[3]):
        completion = completions[row["attempt_id"]]
        if (
            set(row) != {"event_id", "attempt_id", "completion_sha256", "observed_at", "sha256"}
            or row["attempt_id"] in syncs
            or row["event_id"] != completion["event_id"]
            or row["completion_sha256"] != completion["sha256"]
            or row["sha256"] != directories._digest({k: v for k, v in row.items() if k != "sha256"})
            or not _instant(completion["observed_at"]) <= _instant(row["observed_at"]) <= now
        ):
            raise ValueError("automatic fixed plan synchronization invalid")
        syncs[row["attempt_id"]] = row
    raw_syncs = dict(syncs)
    invalid = set()
    for row in ledger._read(names[3] + "_uncertainties"):
        if (
            set(row) != {"event_id", "attempt_id", "recorded_at", "reason", "sha256"}
            or row["attempt_id"] in invalid
            or row["attempt_id"] not in observations
            or observations[row["attempt_id"]]["event_id"] != row["event_id"]
            or row["reason"] not in {"sync_failed", "validation_failed", "deadline_crossed"}
            or row["sha256"] != directories._digest({k: v for k, v in row.items() if k != "sha256"})
            or _instant(row["recorded_at"]) > now
        ):
            raise ValueError("automatic fixed uncertainty invalid")
        invalid.add(row["attempt_id"])
        syncs.pop(row["attempt_id"], None)
    confirmations = {}
    for row in ledger._read(names[3] + "_confirmations"):
        attempt = row["attempt_id"]
        if (
            set(row) != {"event_id", "attempt_id", "sync_sha256", "observed_at", "sha256"}
            or attempt in confirmations
            or attempt not in raw_syncs
            or row["event_id"] != raw_syncs[attempt]["event_id"]
            or row["sync_sha256"] != raw_syncs[attempt]["sha256"]
            or row["sha256"] != directories._digest({k: v for k, v in row.items() if k != "sha256"})
            or not _instant(raw_syncs[attempt]["observed_at"])
            <= _instant(row["observed_at"])
            <= now
        ):
            raise ValueError("automatic fixed confirmation invalid")
        confirmations[attempt] = row
    post_sync = {}
    for row in ledger._read(names[3] + "_confirmation_sync_observations"):
        attempt = row["attempt_id"]
        if (
            set(row) != {"event_id", "attempt_id", "confirmation_sha256", "observed_at", "sha256"}
            or attempt in post_sync
            or attempt not in confirmations
            or row["event_id"] != confirmations[attempt]["event_id"]
            or row["confirmation_sha256"] != confirmations[attempt]["sha256"]
            or row["sha256"] != directories._digest({k: v for k, v in row.items() if k != "sha256"})
            or not _instant(confirmations[attempt]["observed_at"])
            <= _instant(row["observed_at"])
            <= now
        ):
            raise ValueError("automatic fixed confirmation sync observation invalid")
        post_sync[attempt] = row
    syncs = {
        key: {
            **value,
            "confirmation": confirmations[key],
            **({"post_sync_observation": post_sync[key]} if key in post_sync else {}),
        }
        for key, value in syncs.items()
        if key in confirmations
        and (
            (
                events[value["event_id"]]["schema"] != _SCHEMA_V2
                and observations[key].get("completion_observation_required") is not True
            )
            or key in post_sync
        )
    }
    return events, observations, completions, syncs


def _all(session, now):
    plans = _read(session.ledger, now, (_EVENTS, _OBSERVATIONS, _COMPLETIONS, _SYNCS))
    finals = _read(
        session.ledger, now, (_FINAL_EVENTS, _FINAL_OBSERVATIONS, _FINAL_COMPLETIONS, _FINAL_SYNCS)
    )
    hashes, ids = set(), set()
    for event in plans[0].values():
        ident = event["identity"]
        if (
            set(ident)
            != {
                "carrier_policy",
                "carrier_policy_sha256",
                "fixed_policy_template",
                "fixed_policy_template_sha256",
                "executor_identity",
                "evaluation",
                "liquidation_version",
                "source_sha256",
            }
            or _carrier_policy(ident["carrier_policy"]) != ident["carrier_policy"]
            or directories._digest(ident["carrier_policy"]) != ident["carrier_policy_sha256"]
            or directories._digest(ident["fixed_policy_template"])
            != ident["fixed_policy_template_sha256"]
            or ident["liquidation_version"] != "v2"
            or ident["carrier_policy_sha256"] in hashes
            or event["record_id"] in ids
        ):
            raise ValueError("automatic fixed plan identity invalid")
        template = ident["fixed_policy_template"]
        expected_schema = (
            _SCHEMA_V2
            if ident["carrier_policy"].get("schema_version")
            in {"generic_paired_carrier_v2", "generic_paired_carrier_v3"}
            else _SCHEMA
        )
        if event["schema"] != expected_schema:
            raise ValueError("automatic fixed plan version mismatch")
        policy = mapping.FixedHorizonPairedPolicy.model_validate(
            {**template, "frozen_at": ident["carrier_policy"]["frozen_at"]}
        )
        if policy.model_dump(mode="json", exclude={"frozen_at"}) != template:
            raise ValueError("automatic fixed strategy template invalid")
        guard._scope(policy, ident["carrier_policy"])
        if (
            ident["carrier_policy"].get("schema_version")
            in {"generic_paired_carrier_v2", "generic_paired_carrier_v3"}
            and ident["carrier_policy"]["fixed_template_sha256"]
            != ident["fixed_policy_template_sha256"]
        ):
            raise ValueError("generic carrier template identity invalid")
        if _instant(event["recorded_at"]) >= _instant(policy.start_at):
            raise ValueError("automatic fixed plan recorded late")
        hashes.add(ident["carrier_policy_sha256"])
        ids.add(event["record_id"])
    by_plan = {event["record_id"]: event for event in plans[0].values()}
    seen = set()
    for event in finals[0].values():
        ident = event["identity"]
        if (
            set(ident)
            != {
                "plan_id",
                "carrier_protocol_id",
                "fixed_policy",
                "fixed_policy_sha256",
                "liquidation",
            }
            or ident["plan_id"] not in by_plan
            or ident["plan_id"] in seen
            or directories._digest(ident["fixed_policy"]) != ident["fixed_policy_sha256"]
        ):
            raise ValueError("automatic fixed finalization identity invalid")
        plan = by_plan[ident["plan_id"]]
        if event["schema"] != plan["schema"]:
            raise ValueError("automatic fixed finalization version mismatch")
        carrier_events = _carrier_events(session, now, plan["identity"]["carrier_policy"])
        carrier = carrier_events.get(ident["carrier_protocol_id"])
        if carrier is None or carrier["policy_sha256"] != plan["identity"]["carrier_policy_sha256"]:
            raise ValueError("automatic fixed finalization carrier mismatch")
        liquidation_fields = {
            "event_sha256",
            "receipt_sha256",
            "terms",
        }
        if plan["schema"] == _SCHEMA_V2:
            liquidation_fields.add("completion_observation_sha256")
        if (
            not isinstance(ident["liquidation"], dict)
            or set(ident["liquidation"]) != liquidation_fields
        ):
            raise ValueError("automatic fixed liquidation proof invalid")
        policy = mapping.FixedHorizonPairedPolicy.model_validate(ident["fixed_policy"])
        if plan["schema"] == _SCHEMA_V2:
            from . import generic_paired_carrier_registry as generic
            from . import provisional_paired_lot_liquidation as lots

            _, carrier_receipts, carrier_completions = generic._records(session.ledger, now)
            matching_completion = [
                carrier_completions[attempt]
                for attempt, row in carrier_receipts.items()
                if row["event_id"] == carrier["event_id"] and attempt in carrier_completions
            ]
            lot_events = [
                row
                for row in session.ledger._read(lots._EVENTS)
                if row.get("sha256") == ident["liquidation"]["event_sha256"]
            ]
            lot_receipts = [
                row
                for row in session.ledger._read(lots._RECEIPTS)
                if row.get("sha256") == ident["liquidation"]["receipt_sha256"]
            ]
            if len(matching_completion) != 1 or len(lot_events) != 1 or len(lot_receipts) != 1:
                raise ValueError("automatic fixed liquidation completion unavailable")
            carrier_event = {
                **carrier,
                "_generic_post_sync": matching_completion[0]["completion_observation"][
                    "post_sync_observation"
                ],
            }
            lot_event, lot_receipt = lot_events[0], lot_receipts[0]
            if (
                lot_event.get("sha256")
                != directories._digest({k: v for k, v in lot_event.items() if k != "sha256"})
                or lot_receipt.get("sha256")
                != directories._digest({k: v for k, v in lot_receipt.items() if k != "sha256"})
                or lot_event.get("identity", {}).get("protocol_id") != ident["carrier_protocol_id"]
                or lot_event.get("identity", {}).get("terms") != ident["liquidation"]["terms"]
                or lot_receipt.get("event_id") != lot_event.get("event_id")
                or lot_receipt.get("event_sha256") != lot_event.get("sha256")
                or not lots._generic_complete(session, carrier_event, lot_event, lot_receipt, now)
            ):
                raise ValueError("automatic fixed liquidation completion unavailable")
            observation = next(
                row
                for row in session.ledger._read(lots._V2_OBS)
                if row.get("terms_id") == lot_event["terms_id"]
            )
            if observation["sha256"] != ident["liquidation"][
                "completion_observation_sha256"
            ] or _instant(observation["observed_at"]) >= _instant(policy.frozen_at):
                raise ValueError("automatic fixed liquidation completion changed or late")
        plan_proof = _complete_for(plan, plans, policy.start_at)
        if plan_proof is None or _instant(
            _sync_observed(plan_proof["sync_observation"])
        ) >= _instant(policy.frozen_at):
            raise ValueError("automatic fixed plan timing unavailable")
        if (
            policy.model_dump(mode="json", exclude={"frozen_at"})
            != plan["identity"]["fixed_policy_template"]
            or _instant(policy.frozen_at) > _instant(event["recorded_at"])
            or _instant(event["recorded_at"]) >= _instant(policy.start_at)
        ):
            raise ValueError("automatic fixed finalization time invalid")
        seen.add(ident["plan_id"])
    return plans, finals


def _sync_observed(sync):
    """使用实际记录的最后观察；旧计划保留原确认时间。"""
    return sync.get("post_sync_observation", sync["confirmation"])["observed_at"]


def _complete_for(event, records, deadline):
    _, observations, completions, syncs = records
    matches = [
        (obs, completions.get(key), syncs.get(key))
        for key, obs in observations.items()
        if obs["event_id"] == event["event_id"] and key in syncs
    ]
    if len(matches) > 1:
        raise ValueError("automatic fixed plan completion ambiguous")
    if not matches:
        return None
    obs, final, sync = matches[0]
    if final is None or _instant(_sync_observed(sync)) >= _instant(deadline):
        raise ValueError("automatic fixed plan completion late")
    return {"observation": obs, "completion": final, "sync_observation": sync}


def read_plans(session, *, now=None):
    """返回所有计划及真实观察；无完成观察的记录保持 unknown。"""
    now = _instant(session.clock() if now is None else now)
    plans, finals = _all(session, now)
    result = []
    for event in plans[0].values():
        deadline = event["identity"]["fixed_policy_template"]["start_at"]
        complete = _complete_for(event, plans, deadline)
        related = [x for x in finals[0].values() if x["identity"]["plan_id"] == event["record_id"]]
        final = related[0] if related else None
        final_complete = _complete_for(final, finals, deadline) if final else None
        result.append(
            {
                "plan_id": event["record_id"],
                "event": event,
                "observation": complete,
                "finalization": final,
                "finalization_observation": final_complete,
                **evidence.lot_liquidation.local_lot_terms_boundary(),
                "status": "finalized"
                if complete and final_complete
                else "planned"
                if complete and final is None
                else "unknown",
            }
        )
    return sorted(result, key=lambda item: item["plan_id"])


def blocks_legacy(session, protocol_id, now):
    """以已登记载体策略 SHA 关联任意写入过的计划；账本异常直接报错。"""
    events, _ = registry._records(session.ledger, _instant(now))
    event = events.get(protocol_id)
    if event is None:
        raise ValueError("carrier protocol unavailable")
    plans = read_plans(session, now=now)
    return any(
        item["event"]["identity"]["carrier_policy_sha256"] == event["policy_sha256"]
        for item in plans
    )


def _observe(session, event, names, deadline, check, validate):
    """对同一事件创建新尝试，成功前不借用旧观察作为完成证明。"""
    evidence.control._sync(session.ledger, names[0], check)
    validate()
    t = _instant(session.clock())
    if t >= _instant(deadline):
        return None
    obs = {
        "event_id": event["event_id"],
        "attempt_id": str(uuid.uuid4()),
        "event_sha256": event["sha256"],
        "observed_at": t.isoformat(),
        "completion_observation_required": True,
    }
    obs["sha256"] = directories._digest(obs)
    session.ledger._append(names[1], obs)
    evidence.control._sync(session.ledger, names[1], check)
    validate()
    t2 = _instant(session.clock())
    if not t <= t2 < _instant(deadline):
        return None
    final = {
        "event_id": event["event_id"],
        "attempt_id": obs["attempt_id"],
        "observation_sha256": obs["sha256"],
        "observed_at": t2.isoformat(),
    }
    final["sha256"] = directories._digest(final)
    session.ledger._append(names[2], final)
    evidence.control._sync(session.ledger, names[2], check)
    validate()
    t3 = _instant(session.clock())
    if not t2 <= t3 < _instant(deadline):
        return None
    sync = {
        "event_id": event["event_id"],
        "attempt_id": obs["attempt_id"],
        "completion_sha256": final["sha256"],
        "observed_at": t3.isoformat(),
    }
    sync["sha256"] = directories._digest(sync)

    def mark_unknown(reason):
        marker = {
            "event_id": event["event_id"],
            "attempt_id": obs["attempt_id"],
            "recorded_at": _instant(session.clock()).isoformat(),
            "reason": reason,
        }
        marker["sha256"] = directories._digest(marker)
        session.ledger._append(names[3] + "_uncertainties", marker)
        evidence.control._sync(session.ledger, names[3] + "_uncertainties", check)

    session.ledger._append(names[3], sync)
    try:
        evidence.control._sync(session.ledger, names[3], check)
    except (OSError, ValueError, RuntimeError):
        mark_unknown("sync_failed")
        raise
    try:
        validate()
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        mark_unknown("validation_failed")
        raise
    t4 = _instant(session.clock())
    if not t3 <= t4 < _instant(deadline):
        mark_unknown("deadline_crossed")
        return None
    confirmation = {
        "event_id": event["event_id"],
        "attempt_id": obs["attempt_id"],
        "sync_sha256": sync["sha256"],
        "observed_at": t4.isoformat(),
    }
    confirmation["sha256"] = directories._digest(confirmation)
    try:
        session.ledger._append(names[3] + "_confirmations", confirmation)
        evidence.control._sync(session.ledger, names[3] + "_confirmations", check)
    except (OSError, ValueError, RuntimeError):
        mark_unknown("sync_failed")
        raise
    try:
        validate()
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        mark_unknown("validation_failed")
        raise
    t5 = _instant(session.clock())
    if not t4 <= t5 < _instant(deadline):
        mark_unknown("deadline_crossed")
        return None
    post_sync = {
        "event_id": event["event_id"],
        "attempt_id": obs["attempt_id"],
        "confirmation_sha256": confirmation["sha256"],
        "observed_at": t5.isoformat(),
    }
    post_sync["sha256"] = directories._digest(post_sync)
    try:
        session.ledger._append(names[3] + "_confirmation_sync_observations", post_sync)
        evidence.control._sync(session.ledger, names[3] + "_confirmation_sync_observations", check)
        validate()
        if post_sync not in session.ledger._read(names[3] + "_confirmation_sync_observations"):
            raise ValueError("automatic fixed confirmation observation unavailable")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        mark_unknown("validation_failed")
        raise
    completed = _instant(session.clock())
    if not t5 <= completed < _instant(deadline):
        mark_unknown("deadline_crossed")
        return None
    return {
        "observation": obs,
        "completion": final,
        "sync_observation": {
            **sync,
            "confirmation": confirmation,
            "post_sync_observation": post_sync,
        },
    }


def reserve_plan(session, *, carrier_policy, fixed_policy_template, executor_identity):
    """在创建载体前冻结规范化策略模板并留下真实写后观察。"""
    carrier = _carrier_policy(carrier_policy)
    if not isinstance(fixed_policy_template, dict) or "frozen_at" in fixed_policy_template:
        raise ValueError("fixed policy template must omit frozen_at")
    policy = mapping.FixedHorizonPairedPolicy.model_validate(
        {**fixed_policy_template, "frozen_at": carrier["frozen_at"]}
    )
    template = policy.model_dump(mode="json", exclude={"frozen_at"})
    guard._scope(policy, carrier)
    if carrier.get("schema_version") in {
        "generic_paired_carrier_v2",
        "generic_paired_carrier_v3",
    } and carrier["fixed_template_sha256"] != directories._digest(template):
        raise ValueError("generic carrier template identity invalid")
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        if session.settings.enabled is not True:
            return {"status": "waiting", "reason": "forward_configuration_disabled"}
        if _source() != _LOADED_SOURCE or guard.executor_identity() != executor_identity:
            return {"status": "waiting", "reason": "automatic_source_or_executor_changed"}
        if now < _instant(carrier["frozen_at"]) or now >= _instant(policy.start_at):
            return {"status": "waiting", "reason": "automatic_plan_window_unavailable"}
        evaluation = evidence._fixed_binding(session, policy, now, check)
        model = evidence._model_event(session, evaluation, now)
        inspected = evidence.model_load.inspect_counterfactual_model(session, policy.model_id)
        if inspected.get("status") != "available":
            return {"status": "waiting", "reason": "fixed_model_unavailable"}
        evidence.trusted_model_bytes.read_bytes(
            session.root / "shadow-counterfactual-models", policy.model_sha256
        )
        identity = {
            "carrier_policy": carrier,
            "carrier_policy_sha256": directories._digest(carrier),
            "fixed_policy_template": template,
            "fixed_policy_template_sha256": directories._digest(template),
            "executor_identity": executor_identity,
            "evaluation": evaluation,
            "liquidation_version": "v2",
            "source_sha256": _LOADED_SOURCE,
        }
        existing = read_plans(session, now=now)
        same = [item for item in existing if item["event"]["identity"] == identity]
        for item in existing:
            other = item["event"]["identity"]["fixed_policy_template"]
            if item not in same and set(other["funds"]) & set(template["funds"]):
                left = _instant(other["start_at"]).astimezone(ZoneInfo("Asia/Shanghai")).date()
                right = _instant(template["start_at"]).astimezone(ZoneInfo("Asia/Shanghai")).date()
                if left <= date.fromisoformat(template["end_date"]) and right <= date.fromisoformat(
                    other["end_date"]
                ):
                    return {
                        "status": "waiting",
                        "reason": "overlapping_fixed_plan",
                        "plan_id": item["plan_id"],
                    }
        if len(same) > 1:
            raise ValueError("automatic fixed plan identity ambiguous")
        if not same:
            # 两种载体共用基金和时间范围；跨 schema 也不能建立重叠实验。
            from . import generic_paired_carrier_registry as generic

            old_events, _ = registry._records(session.ledger, now)
            generic_events, _, _ = generic._records(session.ledger, now)
            registered = [*old_events.values(), *generic_events.values()]
            candidate_start = (
                _instant(template["start_at"]).astimezone(ZoneInfo("Asia/Shanghai")).date()
            )
            for prior in registered:
                prior_policy = prior["identity"]["policy"]
                prior_start = (
                    _instant(prior_policy["start_at"]).astimezone(ZoneInfo("Asia/Shanghai")).date()
                )
                if (
                    set(prior_policy["funds"]) & set(template["funds"])
                    and prior_start <= date.fromisoformat(template["end_date"])
                    and candidate_start <= date.fromisoformat(prior_policy["end_date"])
                ):
                    return {
                        "status": "waiting",
                        "reason": "overlapping_carrier",
                        "protocol_id": prior["protocol_id"],
                    }
        if same:
            event = same[0]["event"]
            if same[0]["observation"] is not None:
                if (
                    same[0]["finalization"] is not None
                    and same[0]["finalization_observation"] is None
                ):
                    return {
                        **same[0],
                        "status": "unknown",
                        "reason": "automatic_finalization_incomplete",
                        "created": False,
                    }
                return {
                    **same[0],
                    "status": "ready",
                    "phase": "finalized" if same[0]["finalization"] else "preplan",
                    "created": False,
                }
        else:
            event = {
                "schema": _SCHEMA_V2
                if carrier.get("schema_version")
                in {"generic_paired_carrier_v2", "generic_paired_carrier_v3"}
                else _SCHEMA,
                "event_id": str(uuid.uuid4()),
                "record_id": directories._digest(identity),
                "identity": identity,
                "recorded_at": now.isoformat(),
            }
            event["sha256"] = directories._digest(event)
            session.ledger._append(_EVENTS, event)

        def validate():
            current = _instant(session.clock())
            if (
                current < now
                or current >= _instant(policy.start_at)
                or session.settings.enabled is not True
                or _source() != _LOADED_SOURCE
                or guard.executor_identity() != executor_identity
                or evidence._fixed_binding(session, policy, current, check) != evaluation
                or evidence._model_event(session, evaluation, current) != model
            ):
                raise ValueError("automatic fixed plan dependencies changed")
            evidence.trusted_model_bytes.read_bytes(
                session.root / "shadow-counterfactual-models", policy.model_sha256
            )
            check()

        proof = _observe(
            session,
            event,
            (_EVENTS, _OBSERVATIONS, _COMPLETIONS, _SYNCS),
            policy.start_at,
            check,
            validate,
        )
        return {
            "status": "ready" if proof else "waiting",
            "phase": "preplan",
            "reason": None if proof else "automatic_plan_observation_unavailable",
            "plan_id": event["record_id"],
            "event": event,
            "observation": proof,
            "created": not bool(same),
            "independent_time_authentication": "unknown",
            "observation_durability_authentication": "unknown",
        }


def finalize_plan(session, *, plan_id, paired_path):
    """在 v2 清算条款实际观察后固定策略首次真实 frozen_at。"""
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        matches = [item for item in read_plans(session, now=now) if item["plan_id"] == plan_id]
        if len(matches) != 1 or matches[0]["observation"] is None:
            return {"status": "waiting", "reason": "automatic_plan_observation_unavailable"}
        plan = matches[0]
        ident = plan["event"]["identity"]
        deadline = _instant(ident["fixed_policy_template"]["start_at"])
        if session.settings.enabled is not True:
            return {"status": "waiting", "reason": "forward_configuration_disabled"}
        if now >= deadline:
            return {"status": "waiting", "reason": "automatic_finalization_window_unavailable"}
        if _source() != _LOADED_SOURCE or guard.executor_identity() != ident["executor_identity"]:
            return {"status": "waiting", "reason": "automatic_source_or_executor_changed"}
        carrier_events = _carrier_events(session, now, ident["carrier_policy"])
        carriers = [
            event
            for event in carrier_events.values()
            if event["policy_sha256"] == ident["carrier_policy_sha256"]
        ]
        if len(carriers) != 1:
            raise ValueError("automatic fixed carrier unavailable or ambiguous")
        if _instant(
            plan["observation"]["sync_observation"]["confirmation"]["observed_at"]
        ) >= _instant(carriers[0]["recorded_at"]):
            raise ValueError("automatic fixed plan was not observed before carrier registration")
        carrier_id = carriers[0]["protocol_id"]
        prior = plan["finalization"]
        frozen = prior["identity"]["fixed_policy"]["frozen_at"] if prior else now.isoformat()
        policy = mapping.FixedHorizonPairedPolicy.model_validate(
            {**ident["fixed_policy_template"], "frozen_at": frozen}
        )
        evaluation = evidence._fixed_binding(session, policy, now, check)
        if evaluation != ident["evaluation"]:
            raise ValueError("automatic fixed evaluation changed")
        model = evidence._model_event(session, evaluation, now)
        with (
            evidence._reserve(session, model) as (reserved, check_training),
            daily._paired_database(paired_path, session.clock) as (db, view, check_pair),
        ):

            def validate():
                current = _instant(session.clock())
                if (
                    session.settings.enabled is not True
                    or not now <= current < deadline
                    or _source() != _LOADED_SOURCE
                    or guard.executor_identity() != ident["executor_identity"]
                ):
                    raise ValueError("automatic fixed finalization dependencies changed")
                bound = evidence._check(
                    session,
                    paired_path,
                    carrier_id,
                    policy,
                    evaluation,
                    evidence._LOADED_SOURCE,
                    reserved,
                    check_training,
                    db,
                    view,
                    check_pair,
                    check,
                    require_model=True,
                    executor_identity=ident["executor_identity"],
                )
                return bound

            bound = validate()
            final_identity = {
                "plan_id": plan_id,
                "carrier_protocol_id": carrier_id,
                "fixed_policy": policy.model_dump(mode="json"),
                "fixed_policy_sha256": directories._digest(policy.model_dump(mode="json")),
                "liquidation": bound["fixed_liquidation"],
            }
            if prior:
                if prior["identity"] != final_identity:
                    raise ValueError("automatic fixed finalization changed")
                if plan["finalization_observation"] is not None:
                    return {**plan, "status": "ready", "created": False}
                event = prior
            else:
                # frozen_at is captured before verification; it must strictly follow v2 receipt.
                event = {
                    "schema": plan["event"]["schema"],
                    "event_id": str(uuid.uuid4()),
                    "record_id": directories._digest(final_identity),
                    "identity": final_identity,
                    "recorded_at": _instant(session.clock()).isoformat(),
                }
                event["sha256"] = directories._digest(event)
                session.ledger._append(_FINAL_EVENTS, event)

            def revalidate():
                current = validate()
                if current["fixed_liquidation"] != final_identity["liquidation"]:
                    raise ValueError("automatic liquidation proof changed")

            proof = _observe(
                session,
                event,
                (_FINAL_EVENTS, _FINAL_OBSERVATIONS, _FINAL_COMPLETIONS, _FINAL_SYNCS),
                deadline,
                check,
                revalidate,
            )
            return {
                "status": "ready" if proof else "waiting",
                "reason": None if proof else "automatic_finalization_observation_unavailable",
                "plan_id": plan_id,
                "event": event,
                "observation": proof,
                "created": prior is None,
                "independent_time_authentication": "unknown",
                "observation_durability_authentication": "unknown",
                **evidence.lot_liquidation.local_lot_terms_boundary(),
            }
