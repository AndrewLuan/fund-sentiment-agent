"""按配置事前准备通用 v2 载体的晋升政策及评价器身份。

先固定完整阈值、最小提前量、载体证明和评价器身份，再复用现有登记入口。
读取与恢复只使用已登记身份；不生成订单、预测或主账户策略切换。
"""

import hashlib
import json
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

from filelock import Timeout
from pydantic import BaseModel, ConfigDict, Field

from . import fixed_horizon_paired_evidence as evidence
from . import fixed_horizon_promotion_evaluator_binding as bindings
from . import fixed_horizon_promotion_v2 as policies
from . import local_event_proofs as proofs
from . import paired_portfolio_protocol as directories
from . import provisional_paired_control as control
from .paper import _instant

_EVENTS = "fixed_horizon_promotion_auto_plan_events"
_OBSERVATIONS = "fixed_horizon_promotion_auto_plan_observations"
_FINALS = "fixed_horizon_promotion_auto_plan_finals"
_SCHEMA = "fixed_horizon_promotion_auto_plan_v1"


class PromotionDefaults(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    min_opportunities: int = Field(ge=1, strict=True)
    min_opportunity_dates: int = Field(ge=1, strict=True)
    max_single_loss: Decimal = Field(ge=0, le=1, allow_inf_nan=False)
    minimum_lead_minutes: int = Field(ge=1, le=1440, strict=True)


def _source():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


_LOADED_SOURCE = _source()


def load_defaults(project_root):
    """读取配置原值；旧计划沿用冻结值，新计划再校验配置。"""
    return json.loads(
        (Path(project_root) / "config/fixed-horizon-promotion-defaults.json").read_bytes()
    )


def _records(session, now):
    records = proofs._records(
        session.ledger,
        now,
        _EVENTS,
        _OBSERVATIONS,
        _FINALS,
        policy_event_name=evidence._POLICIES,
    )
    for event in records[0].values():
        identity = event["identity"]
        plan = identity["plan"]
        configured = PromotionDefaults.model_validate(plan["defaults"])
        expected_thresholds = policies.PromotionThresholds.model_validate(
            {
                **plan["carrier_binding"]["carrier_policy"]["evaluation"],
                "min_opportunities": configured.min_opportunities,
                "min_opportunity_dates": configured.min_opportunity_dates,
                "max_single_loss": configured.max_single_loss,
            }
        ).model_dump(mode="json")
        if (
            set(identity) != {"policy_id", "fund_code", "target_date", "decision", "plan"}
            or identity["fund_code"] != "all"
            or set(plan)
            != {
                "schema",
                "fixed_policy_id",
                "carrier_binding",
                "thresholds",
                "defaults",
                "evaluator_identity",
                "source_sha256",
            }
            or plan["schema"] != _SCHEMA
            or plan["fixed_policy_id"] != identity["policy_id"]
            or plan["carrier_binding"]["fixed_policy_id"] != identity["policy_id"]
            or identity["target_date"] != plan["carrier_binding"]["end_date"]
            or identity["decision"]
            != {
                "observed_at": plan["carrier_binding"]["activation_observed_at"],
                "deadline": plan["carrier_binding"]["registration_deadline"],
            }
            or PromotionDefaults.model_validate(plan["defaults"]).model_dump(mode="json")
            != plan["defaults"]
            or policies.PromotionThresholds.model_validate(plan["thresholds"]).model_dump(
                mode="json"
            )
            != plan["thresholds"]
            or plan["thresholds"] != expected_thresholds
            or not bindings._valid_implementation(plan["evaluator_identity"])
            or not isinstance(plan["source_sha256"], str)
            or len(plan["source_sha256"]) != 64
            or any(char not in "0123456789abcdef" for char in plan["source_sha256"])
            or _instant(event["recorded_at"]) + timedelta(minutes=configured.minimum_lead_minutes)
            >= _instant(identity["decision"]["deadline"])
        ):
            raise ValueError("automatic promotion plan invalid")
        if event["event_id"] in records[2]:
            syncs = [
                row
                for row in session.ledger._read(_FINALS + "_sync_observations")
                if row.get("event_id") == event["event_id"]
            ]
            if len(syncs) != 1 or _instant(syncs[0]["observed_at"]) + timedelta(
                minutes=configured.minimum_lead_minutes
            ) >= _instant(identity["decision"]["deadline"]):
                raise ValueError("automatic promotion plan lead invalid")
    return records


def _result(status, **values):
    return {
        "status": status,
        **values,
        "execution_authorized": False,
        "formal_model_authorization": False,
        "independent_time_authentication": "unknown",
        "final_observation_durability_authentication": "unknown",
        "transitive_dependency_authentication": "unknown",
        **policies.lots.local_lot_terms_boundary(),
    }


def verified_plan_binding(session, plan_id, *, now):
    """读取完整自动计划的实际最终观察，供政策事前绑定。"""
    events, observations, finals = _records(session, _instant(now))
    matches = [event for event in events.values() if event["record_id"] == plan_id]
    if len(matches) != 1:
        raise ValueError("automatic promotion plan unavailable")
    event = matches[0]
    final = finals.get(event["event_id"])
    if final is None or event["event_id"] not in observations:
        raise ValueError("automatic promotion plan not observed")
    syncs = [
        row
        for row in session.ledger._read(_FINALS + "_sync_observations")
        if row.get("event_id") == event["event_id"]
    ]
    if len(syncs) != 1:
        raise ValueError("automatic promotion plan final sync unavailable")
    return {
        "plan_id": plan_id,
        "plan_event_sha256": event["event_sha256"],
        "plan_final_sha256": final["final_sha256"],
        "plan_final_sync_sha256": syncs[0]["sync_observation_sha256"],
        "plan_final_sync_observed_at": syncs[0]["observed_at"],
    }, event["identity"]["plan"]


def _prepare_default_promotion(session, paired_path, *, fixed_policy_id, defaults):
    """按实际时钟建立或恢复同一未来政策与评价器绑定。"""
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        if _source() != _LOADED_SOURCE:
            return _result("waiting", reason="automatic_promotion_source_changed")
        events, observations, finals = _records(session, now)
        matches = [
            event for event in events.values() if event["identity"]["policy_id"] == fixed_policy_id
        ]
        if len(matches) > 1:
            raise ValueError("automatic promotion plan ambiguous")
        existing_policy, _, _ = policies._records(session, now)
        existing_policy = [
            row
            for row in existing_policy.values()
            if row["identity"]["policy_id"] == fixed_policy_id
        ]
        if not matches and existing_policy:
            return _result("waiting", reason="existing_promotion_without_automatic_plan")
        if matches:
            event = matches[0]
            if event["event_id"] not in observations or event["event_id"] not in finals:
                return _result(
                    "unknown",
                    reason="automatic_plan_observation_unavailable",
                    plan_id=event["record_id"],
                )
            plan = event["identity"]["plan"]
            if plan["source_sha256"] != _LOADED_SOURCE:
                return _result(
                    "waiting",
                    reason="automatic_promotion_source_changed",
                    plan_id=event["record_id"],
                )
        else:
            if session.settings.enabled is not True:
                return _result("waiting", reason="forward_configuration_disabled")
            try:
                defaults = PromotionDefaults.model_validate(
                    defaults() if callable(defaults) else defaults
                )
                implementation = bindings.evaluator_identity()
                with policies._reserved_binding(
                    session, paired_path, fixed_policy_id, check
                ) as snapshot:
                    bound = snapshot()
                    thresholds = policies.PromotionThresholds.model_validate(
                        {
                            **bound["carrier_policy"]["evaluation"],
                            "min_opportunities": defaults.min_opportunities,
                            "min_opportunity_dates": defaults.min_opportunity_dates,
                            "max_single_loss": defaults.max_single_loss,
                        }
                    ).model_dump(mode="json")
                    deadline = _instant(bound["registration_deadline"])
                    lead = timedelta(minutes=defaults.minimum_lead_minutes)
                    if _instant(session.clock()) + lead >= deadline:
                        return _result("waiting", reason="automatic_promotion_lead_unavailable")
                    plan = {
                        "schema": _SCHEMA,
                        "fixed_policy_id": fixed_policy_id,
                        "carrier_binding": bound,
                        "thresholds": thresholds,
                        "defaults": defaults.model_dump(mode="json"),
                        "evaluator_identity": implementation,
                        "source_sha256": _LOADED_SOURCE,
                    }
                    identity = {
                        "policy_id": fixed_policy_id,
                        "fund_code": "all",
                        "target_date": bound["end_date"],
                        "decision": {
                            "observed_at": bound["activation_observed_at"],
                            "deadline": bound["registration_deadline"],
                        },
                        "plan": plan,
                    }

                    def validate():
                        if (
                            session.settings.enabled is not True
                            or _source() != _LOADED_SOURCE
                            or bindings.evaluator_identity() != implementation
                            or snapshot() != bound
                            or _instant(session.clock()) + lead >= deadline
                        ):
                            raise ValueError("automatic promotion plan dependencies changed")
                        check()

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
                    event = saved["event"]
                    if saved["status"] != "observed":
                        return _result(
                            "unknown",
                            reason="automatic_plan_observation_unavailable",
                            plan_id=event["record_id"],
                        )
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                try:
                    recorded, _, _ = _records(session, _instant(session.clock()))
                    incomplete = [
                        row
                        for row in recorded.values()
                        if row["identity"]["policy_id"] == fixed_policy_id
                    ]
                except (OSError, ValueError, KeyError, TypeError, RuntimeError):
                    return _result(
                        "unknown", reason="automatic_plan_observation_unavailable", detail=str(exc)
                    )
                if incomplete:
                    return _result(
                        "unknown",
                        reason="automatic_plan_observation_unavailable",
                        plan_id=incomplete[0]["record_id"],
                        detail=str(exc),
                    )
                return _result(
                    "waiting",
                    reason="automatic_promotion_dependencies_unavailable",
                    detail=str(exc),
                )

        plan_id = event["record_id"]
        syncs = [
            row
            for row in session.ledger._read(_FINALS + "_sync_observations")
            if row.get("event_id") == event["event_id"]
        ]
        if len(syncs) != 1:
            return _result(
                "unknown", reason="automatic_plan_observation_unavailable", plan_id=plan_id
            )
        plan_observed_at = _instant(syncs[0]["observed_at"])
        plan_binding, actual_plan = verified_plan_binding(
            session, plan_id, now=_instant(session.clock())
        )
        if actual_plan != plan:
            return _result("unknown", reason="automatic_plan_changed", plan_id=plan_id)
        deadline = _instant(plan["carrier_binding"]["registration_deadline"])
        lead = timedelta(minutes=plan["defaults"]["minimum_lead_minutes"])
        try:
            if bindings.evaluator_identity() != plan["evaluator_identity"]:
                raise ValueError("evaluator identity changed")
            with policies._reserved_binding(
                session, paired_path, fixed_policy_id, check
            ) as snapshot:
                if snapshot() != plan["carrier_binding"]:
                    raise ValueError("automatic carrier binding changed")
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            return _result(
                "unknown",
                reason="automatic_promotion_binding_unavailable",
                plan_id=plan_id,
                detail=str(exc),
            )

        now = _instant(session.clock())
        policy_events, _, _ = policies._records(session, now)
        policy_matches = [
            row for row in policy_events.values() if row["identity"]["policy_id"] == fixed_policy_id
        ]
        if len(policy_matches) > 1:
            raise ValueError("automatic promotion identity ambiguous")
        if not policy_matches:
            if session.settings.enabled is not True or now + lead >= deadline:
                return _result(
                    "waiting", reason="automatic_promotion_lead_unavailable", plan_id=plan_id
                )
            created = policies.register_promotion(
                session,
                paired_path,
                fixed_policy_id=fixed_policy_id,
                thresholds=plan["thresholds"],
                automatic_plan=plan_binding,
            )
            if created.get("status") != "observed":
                return _result(
                    "unknown", reason="promotion_observation_unavailable", plan_id=plan_id
                )
            policy_id = created["event"]["record_id"]
        else:
            policy_event = policy_matches[0]
            recorded_plan = policy_event["identity"]["promotion"].get("automatic_plan")
            if recorded_plan is None:
                return _result(
                    "waiting",
                    reason="promotion_not_bound_to_automatic_plan",
                    plan_id=plan_id,
                    promotion_id=policy_event["record_id"],
                )
            if recorded_plan != plan_binding:
                return _result(
                    "unknown",
                    reason="automatic_policy_plan_binding_changed",
                    plan_id=plan_id,
                    promotion_id=policy_event["record_id"],
                )
            if policy_event["identity"]["promotion"]["thresholds"] != plan["thresholds"]:
                raise ValueError("automatic promotion thresholds changed")
            policy_id = policy_event["record_id"]
        policy_proof = policies.read_promotion(session, paired_path, policy_id)
        if policy_proof.get("status") != "registered":
            return _result(
                "unknown",
                reason="promotion_observation_unavailable",
                plan_id=plan_id,
                promotion_id=policy_id,
            )
        if _instant(policy_proof["event"]["recorded_at"]) <= plan_observed_at:
            return _result(
                "unknown",
                reason="promotion_predates_automatic_plan",
                plan_id=plan_id,
                promotion_id=policy_id,
            )
        if _instant(policy_proof["final_sync_observation"]["observed_at"]) + lead >= deadline:
            return _result(
                "unknown",
                reason="promotion_observed_inside_minimum_lead",
                plan_id=plan_id,
                promotion_id=policy_id,
            )

        bind_events, _, _ = bindings._records(session, _instant(session.clock()))
        binding_matches = [
            row for row in bind_events.values() if row["identity"]["policy_id"] == policy_id
        ]
        if len(binding_matches) > 1:
            raise ValueError("automatic evaluator binding ambiguous")
        if not binding_matches:
            if session.settings.enabled is not True or _instant(session.clock()) + lead >= deadline:
                return _result(
                    "waiting",
                    reason="automatic_evaluator_lead_unavailable",
                    plan_id=plan_id,
                    promotion_id=policy_id,
                )
            created = bindings.register_binding(session, paired_path, promotion_id=policy_id)
            if created.get("status") != "observed":
                return _result(
                    "unknown",
                    reason="evaluator_observation_unavailable",
                    plan_id=plan_id,
                    promotion_id=policy_id,
                )
            binding_id = created["event"]["record_id"]
        else:
            item = binding_matches[0]
            if item["identity"]["binding"]["implementation"] != plan["evaluator_identity"]:
                raise ValueError("automatic evaluator identity changed")
            binding_id = item["record_id"]
        binding_proof = bindings.read_binding(session, paired_path, binding_id)
        if binding_proof.get("status") != "registered":
            return _result(
                "unknown",
                reason="evaluator_observation_unavailable",
                plan_id=plan_id,
                promotion_id=policy_id,
                binding_id=binding_id,
            )
        if _instant(binding_proof["final_sync_observation"]["observed_at"]) + lead >= deadline:
            return _result(
                "unknown",
                reason="evaluator_observed_inside_minimum_lead",
                plan_id=plan_id,
                promotion_id=policy_id,
                binding_id=binding_id,
            )
        try:
            after = _instant(session.clock())
            final_events, final_observations, final_finals = _records(session, after)
            final_syncs = [
                row
                for row in session.ledger._read(_FINALS + "_sync_observations")
                if row.get("event_id") == event["event_id"]
            ]
            unchanged = (
                after >= now
                and final_events.get(event["event_id"]) == event
                and event["event_id"] in final_observations
                and event["event_id"] in final_finals
                and final_syncs == syncs
                and _source() == _LOADED_SOURCE
                and bindings.evaluator_identity() == plan["evaluator_identity"]
                and policies.read_promotion(session, paired_path, policy_id) == policy_proof
                and bindings.read_binding(session, paired_path, binding_id) == binding_proof
            )
            check()
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            return _result(
                "unknown",
                reason="automatic_promotion_readback_unavailable",
                plan_id=plan_id,
                detail=str(exc),
            )
        if not unchanged:
            return _result(
                "unknown", reason="automatic_promotion_changed_during_read", plan_id=plan_id
            )
        return _result(
            "ready",
            plan_id=plan_id,
            promotion_id=policy_id,
            binding_id=binding_id,
            thresholds=plan["thresholds"],
            reused=bool(matches),
        )


def prepare_default_promotion(session, paired_path, *, fixed_policy_id, defaults):
    """自动准备政策和评价绑定；并发占锁时保留等待状态。"""
    try:
        return _prepare_default_promotion(
            session, paired_path, fixed_policy_id=fixed_policy_id, defaults=defaults
        )
    except Timeout as exc:
        return _result("waiting", reason="automatic_promotion_locked", detail=str(exc))
