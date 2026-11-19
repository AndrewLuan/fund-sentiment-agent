"""事前登记固定期限配对门控，并冻结逐基金动作证据。

register_policy 绑定已完成的固定期限评价计划、模型、NAV 方法和已受控的空双账户；
freeze_action 从认证预测及 v2 信号计算两臂动作，并写入事件与实际观察。使用现有
周期、Ledger、主账户与配对库锁，复验基金预算、费用规则、文件身份和依赖。
旧比较协议作为账户载体保留原目标；本模块登记独立策略身份，拒绝混入旧配对动作。

入口只登记和冻结证明，不创建账户、不申请订单、不修改主账户或旧协议。返回的
execution_authorized 始终为 false；专用执行器仍须在同一双账户事务复核该证明并
隔离旧执行器。独立时钟、最后一层持久化、外部来源和绕锁写入保持未知。
"""

import hashlib
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path

from . import fixed_horizon_paired_guard as guard
from . import fixed_horizon_paired_policy as mapping
from . import local_event_proofs as proofs
from . import paired_portfolio_protocol as directories
from . import provisional_auto_liquidation_plan as automatic_liquidation
from . import provisional_liquidation_terms as liquidation_terms
from . import provisional_paired_control as control
from . import provisional_paired_daily as daily
from . import provisional_paired_lot_liquidation as lot_liquidation
from . import provisional_trade_cases as cases
from . import sentiment_forecast_intent as forecasts
from . import shadow_counterfactual_evaluation_plan as evaluation
from . import shadow_counterfactual_evaluation_signal as signal
from . import shadow_counterfactual_model_load as model_load
from . import shadow_counterfactual_model_registry as models
from . import trusted_model_bytes
from .paper import _instant

_POLICIES = "fixed_horizon_paired_policies"
_POLICY_OBSERVATIONS = "fixed_horizon_paired_policy_observations"
_POLICY_FINALS = "fixed_horizon_paired_policy_final_observations"
_ACTIONS = "fixed_horizon_paired_action_events"
_ACTION_OBSERVATIONS = "fixed_horizon_paired_action_observations"
_ACTION_FINALS = "fixed_horizon_paired_action_final_observations"


def _source_identity():
    modules = (
        mapping,
        guard,
        proofs,
        control,
        daily,
        forecasts,
        evaluation,
        signal,
        model_load,
        models,
        automatic_liquidation,
        liquidation_terms,
        lot_liquidation,
    )
    return {
        "module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "modules": {
            Path(m.__file__).name: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
            for m in modules
        },
        "model_runtime": models._source_identity(),
    }


_LOADED_SOURCE = _source_identity()


def _records(ledger, now, events_name, observations_name, finals_name):
    return proofs._records(
        ledger, now, events_name, observations_name, finals_name, policy_event_name=_POLICIES
    )


def _save(session, name, observation_name, final_name, identity, deadline, check, validate):
    return proofs._save(
        session,
        name,
        observation_name,
        final_name,
        identity,
        deadline,
        check,
        validate,
        policy_event_name=_POLICIES,
        sync=control._sync,
    )


def _carrier(session, path, carrier_id, reserved, db, view, policy, *, history_policy_id=None):
    controlled = control.verify_controlled_binding(
        session, path, carrier_id, reserved_account=reserved, db=db
    )
    carrier = controlled["protocol"]["protocol"]
    content = policy.model_dump(mode="json")
    if (
        controlled["status"] != "ready"
        or carrier["nav_method_id"] != policy.nav_method_id
        or carrier["buy_threshold"] != policy.buy_threshold
        or carrier["sell_threshold"] != policy.sell_threshold
        or carrier["funds"] != content["funds"]
        or _instant(carrier["start_at"]) > _instant(policy.start_at)
        or carrier["end_date"] != policy.end_date.isoformat()
    ):
        raise ValueError("paired carrier and fixed policy differ")
    now = _instant(session.clock())
    _, protocols, protocol_receipts = liquidation_terms._protocol(session, carrier_id, now)
    legacy_events, _ = liquidation_terms._records(session.ledger, protocols, protocol_receipts, now)
    lot_events, lot_receipts = lot_liquidation._records(session, protocols, protocol_receipts, now)
    lot_event, lot_receipt = lot_events.get(carrier_id), lot_receipts.get(carrier_id)
    if (
        carrier_id in legacy_events
        or lot_event is None
        or lot_receipt is None
        or lot_event["identity"]["binding_sha256"] != controlled["binding"]["sha256"]
        or _instant(lot_event["recorded_at"]) < _instant(controlled["binding"]["recorded_at"])
        or lot_event["identity"]["terms"]
        != lot_liquidation.LotLiquidationTerms.model_validate({}).model_dump(mode="json")
        or _instant(lot_receipt["observed_at"]) >= _instant(policy.frozen_at)
    ):
        raise ValueError("precommitted v2 liquidation terms unavailable")
    carrier_event = protocols[carrier_id]
    if not lot_liquidation._generic_complete(session, carrier_event, lot_event, lot_receipt, now):
        raise ValueError("precommitted v2 liquidation terms completion unavailable")
    completion_observation = None
    if "_generic_post_sync" in carrier_event:
        completion_observation = next(
            row
            for row in session.ledger._read(lot_liquidation._V2_OBS)
            if row.get("terms_id") == lot_event["terms_id"]
        )
        if _instant(completion_observation["observed_at"]) >= _instant(policy.frozen_at):
            raise ValueError("precommitted v2 liquidation terms completion is late")
    with directories._pinned_root(session.ledger) as check:
        liquidation_terms._require_auto_plan(
            session, carrier_id, "v2", lot_event["identity"]["terms"], now, check
        )
        control._sync(session.ledger, lot_liquidation._EVENTS, check)
        control._sync(session.ledger, lot_liquidation._RECEIPTS, check)
    old_events, _ = daily._read_events(session.ledger, _instant(session.clock()))
    if any(row["identity"]["protocol_id"] == carrier_id for row in old_events.values()):
        raise ValueError("legacy paired decisions already exist")
    if history_policy_id is None:
        if db.execute("SELECT COUNT(*) FROM requests").fetchone()[0]:
            raise ValueError("paired carrier requests already exist")
        for state in view["accounts"].values():
            if (
                state["orders"]
                or state["lots"]
                or state.get("advices")
                or state.get("cash_dividends")
                or Decimal(str(state["cash"])) != Decimal(str(state["initial_cash"]))
                or Decimal(str(state["fees_paid"])) != 0
            ):
                raise ValueError("paired carrier is not an empty comparison account")
    else:
        # 运行期接受已有状态前，复验所有固定动作、请求、订单、现金和成交净值。
        # 执行器以实际记录标明来源、历史 Decimal 上下文和独立时钟的未知边界。
        from . import fixed_horizon_paired_executor as executor

        now = _instant(session.clock())
        actions, _, action_finals = _records(
            session.ledger, now, _ACTIONS, _ACTION_OBSERVATIONS, _ACTION_FINALS
        )
        executor.validate_fixed_carrier_history(
            session,
            db,
            view,
            actions,
            controlled["protocol"],
            policy_id=history_policy_id,
            action_finals=action_finals,
            now=now,
        )
    return {
        **controlled,
        "fixed_liquidation": {
            "event_sha256": lot_event["sha256"],
            "receipt_sha256": lot_receipt["sha256"],
            "terms": lot_event["identity"]["terms"],
            **(
                {"completion_observation_sha256": completion_observation["sha256"]}
                if completion_observation is not None
                else {}
            ),
        },
    }


def _fixed_binding(session, policy, now, check):
    binding = signal._binding(session, policy.evaluation_plan_id, now, check)
    protocol = binding["protocol"]
    shadow_events, _, _ = signal.legacy.plans._records(session.ledger, now)
    shadow = signal.legacy.plans.parse_protocol(
        shadow_events[policy.shadow_plan_id]["identity"]["policy"]
    )
    if (
        protocol["plan_id"] != policy.shadow_plan_id
        or protocol["model_id"] != policy.model_id
        or binding["model_sha256"] != policy.model_sha256
        or shadow.nav_method_id != policy.nav_method_id
        or shadow.holding_sessions != policy.holding_sessions
        or shadow.buy_threshold != policy.buy_threshold
        or shadow.observation_cutoff != policy.observation_cutoff
        or set(shadow.funds) != set(policy.funds)
        or any(shadow.funds[k].rules != policy.funds[k].rules for k in policy.funds)
        or _instant(binding["completed_at"]) >= _instant(policy.frozen_at)
        or _instant(binding["model_completed_at"]) >= _instant(policy.frozen_at)
        or _instant(protocol["start_at"]) > _instant(policy.start_at)
        or protocol["end_target_date"] < policy.end_date.isoformat()
    ):
        raise ValueError("fixed evaluation and strategy policy differ")
    return binding


@contextmanager
def _reserve(session, model):
    if model is None:
        with cases._reserve_account(session) as path:
            yield path, lambda: None
    else:
        with models._reserve_training(session, model["evaluation"]) as check_training:
            yield Path(session.paper.path).resolve(strict=True), check_training


def _model_event(session, binding, now):
    events, receipts, confirmations, completions, uncertain = models._records(session.ledger, now)
    event_id = binding["model_event_id"]
    event = events.get(event_id)
    if (
        event is None
        or event_id not in receipts
        or event_id not in confirmations
        or event_id not in completions
        or event_id in uncertain
        or event["event_sha256"] != binding["model_event_sha256"]
        or event["model_sha256"] != binding["model_sha256"]
        or completions[event_id]["completion_sha256"] != binding["model_completion_sha256"]
    ):
        raise ValueError("fixed model evidence unavailable")
    return event


def _signal_records(session):
    try:
        now = _instant(session.clock())
        return (
            "available",
            signal._records(session.ledger, now),
            signal.legacy._records(session.ledger, now),
        )
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return ("unavailable", None, None)


def _check(
    session,
    path,
    carrier_id,
    policy,
    binding,
    source,
    reserved,
    check_training,
    db,
    view,
    check_pair,
    check_root,
    *,
    require_model,
    executor_identity=None,
    history_policy_id=None,
):
    if _source_identity() != source or source != _LOADED_SOURCE:
        raise ValueError("fixed-horizon paired source changed")
    if executor_identity is not None and guard.executor_identity() != executor_identity:
        raise ValueError("fixed executor identity changed")
    now = _instant(session.clock())
    current = _fixed_binding(session, policy, now, check_root)
    if current != binding:
        raise ValueError("fixed evaluation binding changed")
    controlled = _carrier(
        session,
        path,
        carrier_id,
        reserved,
        db,
        view,
        policy,
        history_policy_id=history_policy_id,
    )
    check_training()
    if require_model:
        _model_event(session, binding, now)
        trusted_model_bytes.read_bytes(
            session.root / "shadow-counterfactual-models", policy.model_sha256
        )
    check_pair()
    check_root()
    return controlled


def register_policy(session, paired_path, *, carrier_protocol_id, policy):
    """登记尚未开始的固定期限策略；旧双账户只提供受控隔离载体。"""
    policy = mapping.FixedHorizonPairedPolicy.model_validate(policy)
    try:
        executor_identity = guard.executor_identity()
    except ValueError:
        return {
            "status": "waiting",
            "reason": "fixed_executor_identity_unavailable",
            "execution_authorized": False,
        }
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        if session.settings.enabled is not True:
            raise ValueError("forward configuration disabled")
        now = _instant(session.clock())
        if _source_identity() != _LOADED_SOURCE or now < _instant(policy.frozen_at):
            raise ValueError("strategy source or clock unavailable")
        checked = evaluation.read_future_evaluation(session, policy.evaluation_plan_id)
        if checked.get("status") != "registered":
            raise ValueError("evaluation plan unavailable")
        binding = _fixed_binding(session, policy, _instant(session.clock()), check)
        model = _model_event(session, binding, _instant(session.clock()))
        # 先核验载体和清算条款，再持久占用；静态配置错误不应留下孤儿 claim。
        with (
            _reserve(session, model) as (reserved, check_training),
            daily._paired_database(paired_path, session.clock) as (db, view, check_pair),
        ):
            preflight = _check(
                session,
                paired_path,
                carrier_protocol_id,
                policy,
                binding,
                _LOADED_SOURCE,
                reserved,
                check_training,
                db,
                view,
                check_pair,
                check,
                require_model=True,
                executor_identity=executor_identity,
            )
        claim = guard.claim_fixed_carrier(
            session,
            paired_path,
            carrier_protocol_id=carrier_protocol_id,
            policy=policy,
            executor_identity=executor_identity,
        )
        with (
            _reserve(session, model) as (reserved, check_training),
            daily._paired_database(paired_path, session.clock) as (db, view, check_pair),
        ):
            controlled = _check(
                session,
                paired_path,
                carrier_protocol_id,
                policy,
                binding,
                _LOADED_SOURCE,
                reserved,
                check_training,
                db,
                view,
                check_pair,
                check,
                require_model=True,
                executor_identity=executor_identity,
            )
            if controlled["fixed_liquidation"] != preflight["fixed_liquidation"]:
                raise ValueError("fixed liquidation terms changed after carrier claim")
            identity = {
                "policy": policy.model_dump(mode="json"),
                "carrier_protocol_id": carrier_protocol_id,
                "carrier_binding_sha256": controlled["binding"]["sha256"],
                "carrier_store_sha256": view["identity_sha256"],
                "liquidation": controlled["fixed_liquidation"],
                "executor_identity": executor_identity,
                "evaluation": binding,
                "source_identity": _LOADED_SOURCE,
                "carrier_model_role": "legacy_storage_identity_only",
            }
            events, _, _ = _records(
                session.ledger,
                _instant(session.clock()),
                _POLICIES,
                _POLICY_OBSERVATIONS,
                _POLICY_FINALS,
            )
            if any(
                item["identity"]["carrier_protocol_id"] == carrier_protocol_id
                and item["identity"] != identity
                for item in events.values()
            ):
                raise ValueError("paired carrier already has another fixed policy")
            _check(
                session,
                paired_path,
                carrier_protocol_id,
                policy,
                binding,
                _LOADED_SOURCE,
                reserved,
                check_training,
                db,
                view,
                check_pair,
                check,
                require_model=True,
                executor_identity=executor_identity,
            )

            def validate():
                if session.settings.enabled is not True:
                    raise ValueError("forward configuration disabled")
                checked = _check(
                    session,
                    paired_path,
                    carrier_protocol_id,
                    policy,
                    binding,
                    _LOADED_SOURCE,
                    reserved,
                    check_training,
                    db,
                    view,
                    check_pair,
                    check,
                    require_model=True,
                    executor_identity=executor_identity,
                )
                if checked["fixed_liquidation"] != identity["liquidation"]:
                    raise ValueError("fixed liquidation terms changed")

            result = _save(
                session,
                _POLICIES,
                _POLICY_OBSERVATIONS,
                _POLICY_FINALS,
                identity,
                policy.start_at,
                check,
                validate,
            )
        result.update(
            execution_authorized=False,
            independent_time_authentication="unknown",
            final_observation_durability_authentication="unknown",
            **lot_liquidation.local_lot_terms_boundary(),
            executor_identity=executor_identity,
            carrier_claim=claim,
        )
        if result["status"] != "observed":
            return result
        try:
            activation = guard.activate_fixed_carrier(
                session,
                paired_path,
                carrier_protocol_id=carrier_protocol_id,
                policy=policy,
                executor_identity=executor_identity,
            )
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            result.update(
                status="unknown", reason="carrier_activation_unavailable", detail=str(exc)
            )
            return result
        result["carrier_activation"] = activation
        if activation.get("status") != "active":
            result.update(status="unknown", reason="carrier_activation_unavailable")
        return result


def freeze_action(session, paired_path, *, policy_id, intent_id, prediction_id):
    """冻结一只基金的两臂动作；该证明不授权订单执行。"""
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        if session.settings.enabled is not True:
            raise ValueError("forward configuration disabled")
        now = _instant(session.clock())
        policies, observations, finals = _records(
            session.ledger, now, _POLICIES, _POLICY_OBSERVATIONS, _POLICY_FINALS
        )
        matches = [item for item in policies.values() if item["record_id"] == policy_id]
        if len(matches) != 1:
            raise ValueError("fixed-horizon paired policy unavailable")
        event = matches[0]
        final = finals.get(event["event_id"])
        if final is None or event["event_id"] not in observations:
            raise ValueError("fixed-horizon paired policy observation unavailable")
        identity = event["identity"]
        policy = mapping.FixedHorizonPairedPolicy.model_validate(identity["policy"])
        if identity["source_identity"] != _LOADED_SOURCE or _source_identity() != _LOADED_SOURCE:
            raise ValueError("fixed-horizon paired source changed")
        executor_identity = identity.get("executor_identity")
        if executor_identity is None or guard.executor_identity() != executor_identity:
            raise ValueError("fixed executor identity unavailable or changed")
        carrier_id = identity["carrier_protocol_id"]
        binding = _fixed_binding(session, policy, now, check)
        if binding != identity["evaluation"]:
            raise ValueError("fixed evaluation binding changed")
        verified = forecasts.verify_forecast_prediction(
            session.ledger, session.paper, intent_id=intent_id, prediction_id=prediction_id
        )
        prediction = verified["prediction"]
        proof = verified["persistence_observation"]
        if (
            verified["prediction_persistence_status"] != "within_deadline"
            or verified["authenticated_timing_score_eligibility"] != "eligible_if_other_checks_pass"
            or proof is None
            or _instant(proof["observed_at"]) >= _instant(session.clock())
            or _instant(final["observed_at"]) >= _instant(prediction.information_cutoff)
        ):
            raise ValueError("forecast or policy observation unavailable before cutoff")
        signal_key = directories._digest([policy.shadow_plan_id, intent_id, prediction_id])
        try:
            reports = signal.read_evaluation_signals(session)
            reports = [row for row in reports if row["opportunity"]["opportunity_id"] == signal_key]
            report = reports[0] if len(reports) == 1 else None
            signal_lookup_status = "available" if len(reports) <= 1 else "unavailable"
        except (OSError, ValueError, KeyError, TypeError, RuntimeError):
            report = None
            signal_lookup_status = "unavailable"
        try:
            model_status = model_load.inspect_counterfactual_model(session, policy.model_id)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError):
            model_status = {"status": "unavailable"}
        use_model = model_status.get("status") == "available"
        model = _model_event(session, binding, _instant(session.clock())) if use_model else None
        signal_snapshot = _signal_records(session)
        if signal_snapshot[0] != "available":
            report = None
            signal_lookup_status = "unavailable"
        if report is not None and signal_snapshot[1][0].get(signal_key) != report["opportunity"]:
            report = None
            signal_lookup_status = "unavailable"
        with (
            _reserve(session, model) as (reserved, check_training),
            daily._paired_database(paired_path, session.clock) as (db, view, check_pair),
        ):

            def validate():
                # 同一基金和目标日一旦固定为 skip，保留原记录并拒绝生成动作。
                from . import fixed_horizon_paired_skip as skips

                skips.require_no_skip(
                    session.ledger,
                    _instant(session.clock()),
                    policy_id=policy_id,
                    fund_code=prediction.fund_code,
                    target_date=prediction.target_nav_date,
                )
                controlled = _check(
                    session,
                    paired_path,
                    carrier_id,
                    policy,
                    binding,
                    _LOADED_SOURCE,
                    reserved,
                    check_training,
                    db,
                    view,
                    check_pair,
                    check,
                    require_model=use_model,
                    executor_identity=executor_identity,
                    history_policy_id=policy_id,
                )
                if (
                    controlled["binding"]["sha256"] != identity["carrier_binding_sha256"]
                    or view["identity_sha256"] != identity["carrier_store_sha256"]
                    or controlled["fixed_liquidation"] != identity["liquidation"]
                ):
                    raise ValueError("fixed paired carrier binding changed")
                guard_state = guard._read(db, _instant(session.clock()))
                guard._claim_matches(
                    guard_state,
                    guard._claims(session.ledger, _instant(session.clock())).get(carrier_id),
                )
                if (
                    guard_state["state"] != "active"
                    or guard_state["identity"]["executor_identity"] != executor_identity
                    or guard_state["policy_record_id"] != policy_id
                    or guard_state["policy_event_sha256"] != event["event_sha256"]
                    or guard_state["policy_final_sha256"] != final["final_sha256"]
                    or guard._activation(session.ledger, guard_state, _instant(session.clock()))
                    is None
                ):
                    raise ValueError("fixed carrier activation unavailable")
                current = forecasts.verify_forecast_prediction(
                    session.ledger, session.paper, intent_id=intent_id, prediction_id=prediction_id
                )
                if any(
                    current[key] != verified[key]
                    for key in (
                        "prediction",
                        "persistence_observation",
                        "prediction_persistence_status",
                        "authenticated_timing_score_eligibility",
                    )
                ):
                    raise ValueError("fixed paired forecast changed")
                if _signal_records(session) != signal_snapshot:
                    raise ValueError("evaluation signal records changed")
                if session.settings.enabled is not True:
                    raise ValueError("forward configuration disabled")
                if _instant(session.clock()) > _instant(prediction.deadline):
                    raise ValueError("fixed paired forecast deadline passed")

            validate()
            decision = mapping.compare_fixed_horizon_actions(
                policy,
                prediction,
                intent_id=intent_id,
                signal=report,
                model_status=model_status,
                observed_at=_instant(session.clock()),
            )
            action_identity = {
                "policy_id": policy_id,
                "carrier_protocol_id": carrier_id,
                "fund_code": prediction.fund_code,
                "target_date": prediction.target_nav_date.isoformat(),
                "intent_id": intent_id,
                "prediction_id": prediction_id,
                "prediction_observation_sha256": proof["proof_sha256"],
                "policy_event_sha256": event["event_sha256"],
                "policy_final_sha256": final["final_sha256"],
                "signal_opportunity_sha256": report["opportunity"]["event_sha256"]
                if report
                else None,
                "signal_completion_sha256": report["completion"]["completion_sha256"]
                if report and report.get("completion")
                else None,
                "signal_lookup_status": signal_lookup_status,
                "decision": decision,
            }
            prior_events, _, _ = _records(
                session.ledger,
                _instant(session.clock()),
                _ACTIONS,
                _ACTION_OBSERVATIONS,
                _ACTION_FINALS,
            )
            prior = [
                item
                for item in prior_events.values()
                if (
                    item["identity"]["policy_id"],
                    item["identity"]["fund_code"],
                    item["identity"]["target_date"],
                )
                == (policy_id, prediction.fund_code, prediction.target_nav_date.isoformat())
            ]
            if prior:
                action_identity["decision"]["observed_at"] = prior[0]["identity"]["decision"][
                    "observed_at"
                ]
            result = _save(
                session,
                _ACTIONS,
                _ACTION_OBSERVATIONS,
                _ACTION_FINALS,
                action_identity,
                prediction.deadline,
                check,
                validate,
            )
            result.update(
                execution_authorized=False,
                independent_time_authentication="unknown",
                final_observation_durability_authentication="unknown",
                **lot_liquidation.local_lot_terms_boundary(),
            )
            return result
