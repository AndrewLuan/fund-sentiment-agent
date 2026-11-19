# 功能概述：为通用 v2 配对载体事前固定独立的策略评价门槛。
# 主要职责：PromotionThresholds 验证完整门槛；register_promotion 写入真实观察；
# read_promotion 复核策略、载体、模型、清算条款与账户的绑定并读取已登记政策。
# 代码库关系：复用 fixed_horizon_paired_evidence、guard、control 与 local_event_proofs；
# 后续机会网格和收益评价须另行认证其实现与输入，本模块不修改已有 v1 晋升记录。
# 输入输出与副作用：登记持有账本、训练和配对账户锁，只追加本地证明；读取不会补造。
# 最后一层持久性、独立时钟、外部来源与运行内存保持未知，本记录不授权执行或晋升。

import hashlib
from contextlib import contextmanager
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

from pydantic import ConfigDict, Field, model_validator

from . import fixed_horizon_paired_evidence as evidence
from . import fixed_horizon_paired_guard as guard
from . import fixed_horizon_paired_policy as mapping
from . import fixed_horizon_promotion as legacy_promotion
from . import generic_paired_carrier_policy as carrier_mapping
from . import local_event_proofs as proofs
from . import paired_portfolio_protocol as directories
from . import provisional_liquidation_terms as terms
from . import provisional_paired_control as control
from . import provisional_paired_daily as daily
from . import provisional_paired_lot_liquidation as lots
from . import trusted_model_bytes
from .paired_portfolio_protocol import EvaluationThresholds
from .paper import _instant

_EVENTS = "fixed_horizon_promotion_v2_events"
_OBSERVATIONS = "fixed_horizon_promotion_v2_observations"
_FINALS = "fixed_horizon_promotion_v2_final_observations"
_SCHEMA = "fixed_horizon_promotion_policy_v2"
_PROMOTION_FIELDS = {
    "schema_version",
    "fixed_policy_id",
    "fixed_policy",
    "fixed_policy_event_sha256",
    "fixed_policy_final_sha256",
    "fixed_policy_sync_sha256",
    "guard_sha256",
    "guard_activation_sha256",
    "activation_observed_at",
    "carrier_protocol_id",
    "carrier_policy",
    "carrier_event_sha256",
    "carrier_binding_sha256",
    "carrier_store_sha256",
    "evaluation",
    "liquidation",
    "executor_identity",
    "fixed_evidence_source",
    "registration_source_sha256",
    "registration_deadline",
    "end_date",
    "probability_target",
    "opportunity_definition",
    "opportunity_independence_unit",
    "completed_case_unit",
    "single_loss_scope",
    "excess_return_rule",
    "drawdown_rule",
    "unknown_fraction_scope",
    "promotion_effect",
    "evaluation_implementation",
    "thresholds",
}


class PromotionThresholds(EvaluationThresholds):
    """完整固定覆盖、收益和单笔风险门槛；比例均为十进制。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    min_opportunities: int = Field(ge=1, strict=True)
    min_opportunity_dates: int = Field(ge=1, strict=True)
    max_single_loss: Decimal = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def consistent_minima(self):
        if (
            self.min_opportunities < self.min_completed
            or self.min_opportunity_dates < self.min_dates
        ):
            raise ValueError("promotion opportunity minima below carrier minima")
        return self


def _source():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


_LOADED_SOURCE = _source()


def _fixed_event(session, policy_id, now):
    events, observations, finals = evidence._records(
        session.ledger,
        now,
        evidence._POLICIES,
        evidence._POLICY_OBSERVATIONS,
        evidence._POLICY_FINALS,
    )
    matches = [event for event in events.values() if event["record_id"] == policy_id]
    if len(matches) != 1:
        raise ValueError("fixed policy unavailable or ambiguous")
    event = matches[0]
    observation, final = observations.get(event["event_id"]), finals.get(event["event_id"])
    syncs = [
        row
        for row in session.ledger._read(evidence._POLICY_FINALS + "_sync_observations")
        if row["event_id"] == event["event_id"]
    ]
    if observation is None or final is None or len(syncs) != 1:
        raise ValueError("fixed policy completion unavailable")
    return event, observation, final, syncs[0]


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
        ident = event["identity"]
        promotion = ident["promotion"]
        if (
            set(ident) != {"policy_id", "fund_code", "target_date", "decision", "promotion"}
            or ident["fund_code"] != "all"
            or not isinstance(promotion, dict)
            or set(promotion) not in (_PROMOTION_FIELDS, _PROMOTION_FIELDS | {"automatic_plan"})
            or (
                "automatic_plan" in promotion
                and (
                    not isinstance(promotion["automatic_plan"], dict)
                    or set(promotion["automatic_plan"])
                    != {
                        "plan_id",
                        "plan_event_sha256",
                        "plan_final_sha256",
                        "plan_final_sync_sha256",
                        "plan_final_sync_observed_at",
                    }
                    or _instant(promotion["automatic_plan"]["plan_final_sync_observed_at"])
                    >= _instant(event["recorded_at"])
                )
            )
            or promotion.get("schema_version") != _SCHEMA
            or promotion.get("fixed_policy_id") != ident["policy_id"]
            or promotion.get("end_date") != ident["target_date"]
            or ident["decision"]
            != {
                "observed_at": promotion.get("activation_observed_at"),
                "deadline": promotion.get("registration_deadline"),
            }
            or PromotionThresholds.model_validate(promotion["thresholds"]).model_dump(mode="json")
            != promotion["thresholds"]
            or _instant(event["recorded_at"]) >= _instant(ident["decision"]["deadline"])
        ):
            raise ValueError("v2 promotion identity invalid")
    return events, observations, finals


def _carrier_binding(session, paired_path, fixed, reserved, db, view, now, check):
    event, observation, final, final_sync = fixed
    identity = event["identity"]
    policy = mapping.FixedHorizonPairedPolicy.model_validate(identity["policy"])
    carrier_id = identity["carrier_protocol_id"]
    if _fixed_event(session, event["record_id"], now) != fixed:
        raise ValueError("fixed policy changed")
    state = guard._read(db, now)
    if (
        state is None
        or state["state"] != "active"
        or state["policy_record_id"] != event["record_id"]
        or state["policy_event_sha256"] != event["event_sha256"]
        or state["policy_final_sha256"] != final["final_sha256"]
        or state["identity"]["policy"] != identity["policy"]
        or state["identity"]["store_sha256"] != view["identity_sha256"]
        or state["identity"]["executor_identity"] != identity["executor_identity"]
        or guard.executor_identity() != identity["executor_identity"]
        or evidence._source_identity() != identity["source_identity"]
    ):
        raise ValueError("fixed carrier guard unavailable")
    guard._claim_matches(state, guard._claims(session.ledger, now).get(carrier_id))
    activation = guard._activation(session.ledger, state, now)
    if activation is None:
        raise ValueError("fixed carrier activation unavailable")
    bound = control.verify_controlled_binding(
        session, paired_path, carrier_id, reserved_account=reserved, db=db
    )
    protocol = bound["protocol"]
    if (
        bound["timing_status"] != "before_start"
        or bound["binding"]["sha256"] != identity["carrier_binding_sha256"]
        or view["identity_sha256"] != identity["carrier_store_sha256"]
        or protocol.get("status") != "ready"
        or protocol.get("preplan_status") != "verified"
        or protocol.get("current_source_status") != "matching"
        or protocol.get("current_method_status") != "matching"
        or (session.settings.enabled and protocol.get("current_configuration_status") != "matching")
    ):
        raise ValueError("v2 carrier binding unavailable")
    carrier = carrier_mapping.GenericPairedCarrierPolicy.model_validate(protocol["protocol"])
    if carrier.model_dump(mode="json") != protocol["protocol"]:
        raise ValueError("v2 carrier identity invalid")
    guard._scope(policy, protocol["protocol"])
    _, protocols, receipts = terms._protocol(session, carrier_id, now)
    old, _ = terms._records(session.ledger, protocols, receipts, now)
    events, lot_receipts = lots._records(session, protocols, receipts, now)
    lot_event, lot_receipt = events.get(carrier_id), lot_receipts.get(carrier_id)
    if (
        carrier_id in old
        or lot_event is None
        or lot_receipt is None
        or not lots._generic_complete(session, protocols[carrier_id], lot_event, lot_receipt, now)
    ):
        raise ValueError("v2 liquidation terms unavailable")
    rows = [
        row
        for row in session.ledger._read(lots._V2_OBS)
        if row.get("terms_id") == lot_event["terms_id"]
    ]
    liquidation = {
        "event_sha256": lot_event["sha256"],
        "receipt_sha256": lot_receipt["sha256"],
        "terms": lot_event["identity"]["terms"],
        "completion_observation_sha256": rows[0]["sha256"] if len(rows) == 1 else None,
    }
    if liquidation != identity["liquidation"] or _instant(rows[0]["observed_at"]) >= _instant(
        policy.frozen_at
    ):
        raise ValueError("v2 liquidation binding changed")
    with directories._pinned_root(session.ledger) as pinned:
        terms._require_auto_plan(session, carrier_id, "v2", liquidation["terms"], now, pinned)
    current_evaluation = evidence._fixed_binding(session, policy, now, check)
    if current_evaluation != identity["evaluation"]:
        raise ValueError("fixed evaluation binding changed")
    evidence._model_event(session, current_evaluation, now)
    trusted_model_bytes.read_bytes(
        session.root / "shadow-counterfactual-models", policy.model_sha256
    )
    deadline = min(_instant(policy.start_at), _instant(carrier.start_at))
    if _instant(activation["observed_at"]) >= deadline:
        raise ValueError("fixed activation is not before carrier start")
    return {
        "schema_version": _SCHEMA,
        "fixed_policy_id": event["record_id"],
        "fixed_policy": policy.model_dump(mode="json"),
        "fixed_policy_event_sha256": event["event_sha256"],
        "fixed_policy_final_sha256": final["final_sha256"],
        "fixed_policy_sync_sha256": final_sync["sync_observation_sha256"],
        "guard_sha256": state["guard_sha256"],
        "guard_activation_sha256": activation["observation_sha256"],
        "activation_observed_at": activation["observed_at"],
        "carrier_protocol_id": carrier_id,
        "carrier_policy": carrier.model_dump(mode="json"),
        "carrier_event_sha256": protocol["event_sha256"],
        "carrier_binding_sha256": bound["binding"]["sha256"],
        "carrier_store_sha256": view["identity_sha256"],
        "evaluation": current_evaluation,
        "liquidation": liquidation,
        "executor_identity": identity["executor_identity"],
        "fixed_evidence_source": identity["source_identity"],
        "registration_source_sha256": _LOADED_SOURCE,
        "registration_deadline": deadline.isoformat(),
        "end_date": policy.end_date.isoformat(),
        "probability_target": policy.probability_target,
        "opportunity_definition": "fund_and_target_nav_date",
        "opportunity_independence_unit": "target_nav_date",
        "completed_case_unit": "completed_buy_batch_each_arm",
        "single_loss_scope": "candidate_batch_net_profit_over_buy_amount",
        "excess_return_rule": "strictly_positive_and_at_least_frozen_minimum",
        "drawdown_rule": "complete_common_nav_valuation_window",
        "unknown_fraction_scope": "valuation_days_and_fund_target_opportunities",
        "promotion_effect": "research_only",
        "evaluation_implementation": "not_yet_frozen",
    }


@contextmanager
def _reserved_binding(session, paired_path, policy_id, check):
    now = _instant(session.clock())
    fixed = _fixed_event(session, policy_id, now)
    policy = mapping.FixedHorizonPairedPolicy.model_validate(fixed[0]["identity"]["policy"])
    model_binding = evidence._fixed_binding(session, policy, now, check)
    if model_binding != fixed[0]["identity"]["evaluation"]:
        raise ValueError("fixed evaluation binding changed")
    model = evidence._model_event(session, model_binding, now)
    with (
        evidence._reserve(session, model) as (reserved, check_training),
        daily._paired_database(paired_path, session.clock) as (db, view, check_pair),
    ):

        def snapshot():
            current = _instant(session.clock())
            bound = _carrier_binding(
                session, paired_path, fixed, reserved, db, view, current, check
            )
            check_training()
            check_pair()
            check()
            return bound

        yield snapshot


def _result(status, **values):
    return {
        "status": status,
        **values,
        "execution_authorized": False,
        "formal_model_authorization": False,
        "independent_time_authentication": "unknown",
        "final_observation_durability_authentication": "unknown",
        "evaluation_implementation_authentication": "unknown",
        **lots.local_lot_terms_boundary(),
    }


def register_promotion(session, paired_path, *, fixed_policy_id, thresholds, automatic_plan=None):
    """事前登记唯一 v2 晋升政策；已有相同事件只读恢复。"""
    requested = PromotionThresholds.model_validate(thresholds).model_dump(mode="json")
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        if _source() != _LOADED_SOURCE:
            return _result("waiting", reason="promotion_source_changed")
        with _reserved_binding(session, paired_path, fixed_policy_id, check) as snapshot:
            bound = snapshot()
            carrier_thresholds = bound["carrier_policy"]["evaluation"]
            if any(
                Decimal(str(requested[key])) != Decimal(str(value))
                for key, value in carrier_thresholds.items()
            ):
                raise ValueError("promotion thresholds differ from frozen carrier")
            if automatic_plan is not None:
                from . import fixed_horizon_promotion_defaults as automatic

                actual_plan, frozen = automatic.verified_plan_binding(
                    session, automatic_plan["plan_id"], now=_instant(session.clock())
                )
                if (
                    actual_plan != automatic_plan
                    or frozen["fixed_policy_id"] != fixed_policy_id
                    or frozen["carrier_binding"] != bound
                    or frozen["thresholds"] != requested
                    or automatic._source() != frozen["source_sha256"]
                    or automatic.bindings.evaluator_identity() != frozen["evaluator_identity"]
                ):
                    raise ValueError("automatic promotion plan binding changed")
            promotion = {
                **bound,
                "thresholds": requested,
                **({"automatic_plan": automatic_plan} if automatic_plan is not None else {}),
            }
            identity = {
                "policy_id": fixed_policy_id,
                "fund_code": "all",
                "target_date": promotion["end_date"],
                "decision": {
                    "observed_at": promotion["activation_observed_at"],
                    "deadline": promotion["registration_deadline"],
                },
                "promotion": promotion,
            }
            now = _instant(session.clock())
            if automatic_plan is not None and now + timedelta(
                minutes=frozen["defaults"]["minimum_lead_minutes"]
            ) >= _instant(promotion["registration_deadline"]):
                return _result("waiting", reason="automatic_promotion_lead_unavailable")
            events, _, _ = _records(session, now)
            legacy_events, _, _ = evidence._records(
                session.ledger,
                now,
                legacy_promotion._EVENTS,
                legacy_promotion._OBSERVATIONS,
                legacy_promotion._FINALS,
            )
            if any(
                event["identity"]["policy_id"] == fixed_policy_id
                for event in legacy_events.values()
            ):
                raise ValueError("fixed policy already has a legacy promotion")
            existing = [
                event
                for event in events.values()
                if event["identity"]["policy_id"] == fixed_policy_id
            ]
            if existing and existing[0]["identity"] != identity:
                raise ValueError("v2 promotion thresholds or identity already fixed")
            if not existing and (
                not session.settings.enabled or now >= _instant(promotion["registration_deadline"])
            ):
                return _result("waiting", reason="promotion_window_unavailable")
            if existing and now >= _instant(promotion["registration_deadline"]):
                return _result(
                    "waiting",
                    reason="use_read_for_existing_promotion",
                    promotion_id=existing[0]["record_id"],
                )

            def validate():
                if (
                    not session.settings.enabled
                    or _source() != _LOADED_SOURCE
                    or snapshot() != bound
                ):
                    raise ValueError("promotion dependencies changed")
                current = _instant(session.clock())
                if not now <= current < _instant(promotion["registration_deadline"]):
                    raise ValueError("promotion observation deadline passed")
                if automatic_plan is not None:
                    actual_plan, frozen = automatic.verified_plan_binding(
                        session, automatic_plan["plan_id"], now=current
                    )
                    if (
                        actual_plan != automatic_plan
                        or frozen["carrier_binding"] != bound
                        or automatic._source() != frozen["source_sha256"]
                        or automatic.bindings.evaluator_identity() != frozen["evaluator_identity"]
                        or current + timedelta(minutes=frozen["defaults"]["minimum_lead_minutes"])
                        >= _instant(promotion["registration_deadline"])
                    ):
                        raise ValueError("automatic promotion plan changed")

            saved = proofs._save(
                session,
                _EVENTS,
                _OBSERVATIONS,
                _FINALS,
                identity,
                promotion["registration_deadline"],
                check,
                validate,
                policy_event_name=evidence._POLICIES,
                sync=control._sync,
            )
            return _result(saved.pop("status"), **saved)


def read_promotion(session, paired_path, promotion_id):
    """读取已登记政策；无法核验时保持 unknown，不写入恢复观察。"""
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        events, observations, finals = _records(session, now)
        matches = [event for event in events.values() if event["record_id"] == promotion_id]
        if len(matches) != 1:
            raise ValueError("v2 promotion unavailable or ambiguous")
        event = matches[0]
        if event["event_id"] not in observations or event["event_id"] not in finals:
            return _result("unknown", reason="promotion_observation_unavailable")
        try:
            if _source() != _LOADED_SOURCE:
                raise ValueError("promotion source changed")
            expected = event["identity"]["promotion"]
            sync = next(
                row
                for row in session.ledger._read(_FINALS + "_sync_observations")
                if row["event_id"] == event["event_id"]
            )
            automatic_plan = expected.get("automatic_plan")
            if automatic_plan is not None:
                from . import fixed_horizon_promotion_defaults as automatic

                actual_plan, frozen = automatic.verified_plan_binding(
                    session, automatic_plan["plan_id"], now=now
                )
                if (
                    actual_plan != automatic_plan
                    or frozen["fixed_policy_id"] != expected["fixed_policy_id"]
                    or frozen["thresholds"] != expected["thresholds"]
                    or automatic._source() != frozen["source_sha256"]
                    or _instant(sync["observed_at"])
                    + timedelta(minutes=frozen["defaults"]["minimum_lead_minutes"])
                    >= _instant(expected["registration_deadline"])
                ):
                    raise ValueError("automatic promotion plan binding changed")
            with _reserved_binding(
                session, paired_path, expected["fixed_policy_id"], check
            ) as snapshot:
                actual = snapshot()
                if automatic_plan is not None and frozen["carrier_binding"] != actual:
                    raise ValueError("automatic promotion carrier changed")
                if {
                    **actual,
                    "thresholds": expected["thresholds"],
                    **({"automatic_plan": automatic_plan} if automatic_plan is not None else {}),
                } != expected:
                    raise ValueError("promotion binding changed")
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, StopIteration) as exc:
            return _result("unknown", reason="promotion_binding_unavailable", detail=str(exc))
        return _result(
            "registered",
            event=event,
            observation=observations[event["event_id"]],
            final=finals[event["event_id"]],
            final_sync_observation=sync,
            promotion=expected,
        )
