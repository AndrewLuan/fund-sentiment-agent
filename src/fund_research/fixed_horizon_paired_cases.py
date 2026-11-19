"""核验固定期限配对模拟案例及其订单、净值与账本关系。

capture_fixed_paired 在预约主账户前读取模型与信号；持锁校验入口复用已有
SQLite 事务、训练锁、固定执行证明和 v2 清算证明。各观察均为本机证据。
"""

import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

from . import fixed_horizon_paired_evidence as evidence
from . import fixed_horizon_paired_executor as executor
from . import fixed_horizon_paired_guard as guard
from . import fixed_horizon_paired_policy as mapping
from . import ledger_net_audit
from . import paired_cash_conservation as cash_audit
from . import paired_portfolio_protocol as directories
from . import provisional_paired_cases as cases
from . import provisional_paired_daily as daily
from . import provisional_paired_refresh as refresh
from . import sentiment_forecast_intent as forecasts
from . import versioned_nav_store as versions
from .paper import _instant


def _records(session, now):
    policies = evidence._records(
        session.ledger,
        now,
        evidence._POLICIES,
        evidence._POLICY_OBSERVATIONS,
        evidence._POLICY_FINALS,
    )
    actions = evidence._records(
        session.ledger,
        now,
        evidence._ACTIONS,
        evidence._ACTION_OBSERVATIONS,
        evidence._ACTION_FINALS,
    )
    return policies, actions


def capture_fixed_paired(session, path):
    """在预约主账户前捕获并验证外部依赖；调用方持 session 与 ledger 锁。"""
    now = _instant(session.clock())
    policies, actions = _records(session, now)
    carrier_id = Path(path).stem
    matches = [
        row for row in policies[0].values() if row["identity"]["carrier_protocol_id"] == carrier_id
    ]
    if len(matches) != 1:
        raise ValueError("fixed policy unavailable or ambiguous")
    policy_event = matches[0]
    policy_id = policy_event["record_id"]
    policy = mapping.FixedHorizonPairedPolicy.model_validate(policy_event["identity"]["policy"])
    bound_actions = [
        row for row in actions[0].values() if row["identity"]["policy_id"] == policy_id
    ]
    needs_model = any(
        row["identity"]["decision"]["signal_status"] == "signal_available" for row in bound_actions
    )
    reports = evidence.signal.read_evaluation_signals(session) if needs_model else []
    model_status = (
        evidence.model_load.inspect_counterfactual_model(session, policy.model_id)
        if needs_model
        else None
    )
    model_event = (
        evidence._model_event(session, policy_event["identity"]["evaluation"], now)
        if needs_model
        else None
    )
    signals = evidence._signal_records(session) if needs_model else None
    if needs_model and (signals[0] != "available" or model_status.get("status") != "available"):
        raise ValueError("fixed signal or model unavailable")
    verified = {}
    for event in bound_actions:
        ident = event["identity"]
        verified[event["event_id"]] = forecasts.verify_forecast_prediction(
            session.ledger,
            session.paper,
            intent_id=ident["intent_id"],
            prediction_id=ident["prediction_id"],
        )
    return {
        "carrier_id": carrier_id,
        "policy_id": policy_id,
        "policy_event": policy_event,
        "policies": policies,
        "actions": actions,
        "reports": reports,
        "signals": signals,
        "model_event": model_event,
        "model_status": model_status,
        "forecasts": verified,
        "action_sync_observations": session.ledger._read(
            evidence._ACTION_FINALS + "_sync_observations"
        ),
    }


def verify_fixed_paired_locked(session, db, view, binding, capture, now, check):
    """同一配对事务内核验订单证据；训练和账户锁由调用方持有。"""
    if not db.in_transaction:
        raise ValueError("fixed case verification requires active transaction")
    now = _instant(now)
    policies, actions = capture["policies"], capture["actions"]
    policy_event = capture["policy_event"]
    policy_id, carrier_id = capture["policy_id"], capture["carrier_id"]
    identity = policy_event["identity"]
    policy = mapping.FixedHorizonPairedPolicy.model_validate(identity["policy"])
    g = guard._read(db, now)
    guard._claim_matches(g, guard._claims(session.ledger, now).get(carrier_id))
    if (
        g is None
        or g["state"] != "active"
        or g["policy_record_id"] != policy_id
        or g["policy_event_sha256"] != policy_event["event_sha256"]
        or g["policy_final_sha256"]
        != policies[2].get(policy_event["event_id"], {}).get("final_sha256")
        or g["identity"]["carrier_protocol_id"] != carrier_id
        or g["identity"]["store_sha256"] != view["identity_sha256"]
        or g["identity"]["carrier_binding_sha256"] != binding["binding"]["sha256"]
        or g["identity"]["executor_identity"] != guard.executor_identity()
        or guard._activation(session.ledger, g, now) is None
        or binding["status"] != "ready"
        or binding["protocol"]["protocol_id"] != carrier_id
    ):
        raise ValueError("fixed carrier policy proof unavailable")
    if (
        evidence._source_identity() != evidence._LOADED_SOURCE
        or identity["source_identity"] != evidence._LOADED_SOURCE
    ):
        raise ValueError("fixed policy source changed")
    if evidence._fixed_binding(session, policy, now, check) != identity["evaluation"]:
        raise ValueError("fixed evaluation binding changed")
    if capture["signals"] is not None:
        if evidence._signal_records(session) != capture["signals"]:
            raise ValueError("fixed signal ledger changed")
        if evidence._model_event(session, identity["evaluation"], now) != capture["model_event"]:
            raise ValueError("fixed model event changed")
        evidence.trusted_model_bytes.read_bytes(
            session.root / "shadow-counterfactual-models", policy.model_sha256
        )
    liquidation = {}
    if any(
        order.get("prediction_id") is None
        for state in view["accounts"].values()
        for order in state["orders"]
    ):
        liquidation = cases._liquidation_proofs(
            session, db, view, binding["protocol"], binding, now, check
        )
        if any(item.get("kind") != "liquidation_v2" for item in liquidation.values()):
            raise ValueError("fixed carrier requires v2 liquidation proof")
    executor._validate_results(
        db, view, actions[0], allow_settled=True, verified_liquidation_requests=liquidation
    )
    orders = {}
    for (raw,) in db.execute(f"SELECT payload FROM {executor._TABLE}"):
        payload = json.loads(raw)
        matches = [row for row in actions[0].values() if row["record_id"] == payload["action_id"]]
        if len(matches) != 1:
            raise ValueError("fixed action event unavailable")
        event = matches[0]
        ident, decision = event["identity"], event["identity"]["decision"]
        final = actions[2].get(event["event_id"])
        observation, completion = executor._completion(
            db, payload, now, deadline=decision["deadline"]
        )
        if (
            ident["policy_id"] != policy_id
            or ident["carrier_protocol_id"] != carrier_id
            or ident["fund_code"] != decision["fund_code"]
            or ident["target_date"] != decision["target_nav_date"]
            or ident["policy_event_sha256"] != policy_event["event_sha256"]
            or ident["policy_final_sha256"] != g["policy_final_sha256"]
            or final is None
            or event["event_id"] not in actions[1]
            or completion is None
        ):
            raise ValueError("fixed action proof unavailable")
        synced = [
            row
            for row in capture["action_sync_observations"]
            if row["event_id"] == event["event_id"]
        ]
        if (
            len(synced) != 1
            or set(synced[0])
            != {"event_id", "final_sha256", "observed_at", "sync_observation_sha256"}
            or synced[0]["final_sha256"] != final["final_sha256"]
            or synced[0]["sync_observation_sha256"]
            != directories._digest(
                {k: v for k, v in synced[0].items() if k != "sync_observation_sha256"}
            )
            or not _instant(final["observed_at"])
            <= _instant(synced[0]["observed_at"])
            < _instant(decision["deadline"])
        ):
            raise ValueError("fixed action final sync proof unavailable")
        synced = synced[0]
        verified = capture["forecasts"].get(event["event_id"])
        current = forecasts.verify_forecast_prediction(
            session.ledger,
            session.paper,
            intent_id=ident["intent_id"],
            prediction_id=ident["prediction_id"],
        )
        if (
            verified != current
            or verified["prediction_persistence_status"] != "within_deadline"
            or verified["persistence_observation"] is None
            or verified["persistence_observation"]["proof_sha256"]
            != ident["prediction_observation_sha256"]
            or _instant(verified["persistence_observation"]["observed_at"])
            >= _instant(decision["observed_at"])
        ):
            raise ValueError("fixed forecast proof unavailable")
        pred = verified["prediction"]
        if decision["signal_status"] == "signal_available":
            reports = [
                r
                for r in capture["reports"]
                if r["opportunity"]["event_sha256"] == ident["signal_opportunity_sha256"]
                and (r.get("completion") or {}).get("completion_sha256")
                == ident["signal_completion_sha256"]
            ]
            if (
                len(reports) != 1
                or capture["signals"][1][0].get(reports[0]["opportunity"]["opportunity_id"])
                != reports[0]["opportunity"]
            ):
                raise ValueError("fixed signal proof unavailable")
            computed = mapping.compare_fixed_horizon_actions(
                policy,
                pred,
                intent_id=ident["intent_id"],
                signal=reports[0],
                model_status=capture["model_status"],
                observed_at=decision["observed_at"],
            )
        else:
            computed = mapping.compare_fixed_horizon_actions(
                policy,
                pred,
                intent_id=ident["intent_id"],
                signal=None,
                model_status={"status": "unavailable"},
                observed_at=decision["observed_at"],
            )
            for key in ("signal_status", "candidate_reason"):
                computed[key] = decision[key]
        if computed != decision:
            raise ValueError("fixed action decision changed")
        for arm, item in payload["arms"].items():
            advice = item["advice"]
            if not _instant(synced["observed_at"]) < _instant(advice["recorded_at"]):
                raise ValueError("fixed advice predates action sync observation")
            if advice["status"] != "submitted":
                continue
            order_id = advice["result"]["order_id"]
            state = view["accounts"][item["account_id"]]
            order = next(row for row in state["orders"] if row["order_id"] == order_id)
            if order.get("rules") != policy.funds[decision["fund_code"]].rules.model_dump(
                mode="json"
            ):
                raise ValueError("fixed order rules changed")
            if (
                not _instant(synced["observed_at"])
                < _instant(order["submitted_at"])
                <= _instant(observation["observed_at"])
                <= _instant(decision["deadline"])
            ):
                raise ValueError("fixed order time invalid")
            orders[(item["account_id"], order_id)] = {
                "kind": "fixed_daily",
                "order_id": order_id,
                "request_id": item["intent"]["request_id"],
                "prediction_id": ident["prediction_id"],
                "signal_opportunity_sha256": ident.get("signal_opportunity_sha256"),
                "signal_completion_sha256": ident.get("signal_completion_sha256"),
                "action_final_sync_sha256": synced["sync_observation_sha256"],
                "action_id": event["record_id"],
                "action_event_sha256": event["event_sha256"],
                "action_final_sha256": final["final_sha256"],
                "execution_observation_sha256": observation["observation_sha256"],
                "execution_completion_sha256": completion["completion_sha256"],
                "prediction_observation_sha256": ident["prediction_observation_sha256"],
            }
    orders.update(liquidation)
    batches = refresh._batch_rows(db, view["identity_sha256"])
    nav_snapshot = {
        name: session.ledger._read(name)
        for name in (versions._EVENTS, versions._RECEIPTS, versions._ABORTS)
    }
    arms = {}
    nav_checks = []
    for account, state in view["accounts"].items():
        if state.get("cash_dividends"):
            raise ValueError("fixed dividend source proof unavailable")
        cash = cash_audit.audit_cash_conservation(account, state, now)
        audit = ledger_net_audit._audit_paired_ledger(account, state, now)
        proofs = {}
        for order in state["orders"]:
            proof = dict(orders[(account, order["order_id"])])
            if order["status"] != "pending":
                proof["nav_proof"] = cases._nav_proof(
                    session, batches, binding["protocol"], state, order, now
                )
                nav_checks.append((state, order, proof["nav_proof"]))
            proofs[order["order_id"]] = proof
        for batch in audit["batches"]:
            batch["buy_proof"] = proofs.get(batch["buy_order_id"])
            batch["order_proofs"] = [
                proofs[o["order_id"]]
                for o in state["orders"]
                if o["fund_code"] == batch["fund_code"]
            ]
        counts = Counter(b["status"] for b in audit["batches"])
        audit["summary"] = {
            "completed": counts["completed"],
            "profitable": sum(
                Decimal(b["ledger_profit_exact"]) > 0
                for b in audit["batches"]
                if b["status"] == "completed"
            ),
            "holding": counts["holding"],
            "pending_payment": counts["pending_payment"],
            "unresolved": counts["unresolved"],
        }
        audit["cash_conservation"] = cash
        arms[state["policy"]["arm"]] = audit
    if (
        guard._read(db, _instant(session.clock())) != g
        or guard._activation(session.ledger, g, _instant(session.clock())) is None
    ):
        raise ValueError("fixed guard changed during audit")
    if guard.executor_identity() != g["identity"]["executor_identity"]:
        raise ValueError("fixed executor changed during audit")
    if (
        evidence._fixed_binding(session, policy, _instant(session.clock()), check)
        != identity["evaluation"]
    ):
        raise ValueError("fixed evaluation changed during audit")
    if _records(session, _instant(session.clock())) != (policies, actions):
        raise ValueError("fixed policy or action ledger changed")
    if (
        session.ledger._read(evidence._ACTION_FINALS + "_sync_observations")
        != capture["action_sync_observations"]
    ):
        raise ValueError("fixed action sync observations changed")
    if capture["signals"] is not None and evidence._signal_records(session) != capture["signals"]:
        raise ValueError("fixed signal ledger changed during audit")
    if any(session.ledger._read(name) != rows for name, rows in nav_snapshot.items()):
        raise ValueError("fixed NAV ledger changed")
    for state, order, proof in nav_checks:
        if (
            cases._nav_proof(
                session, batches, binding["protocol"], state, order, _instant(session.clock())
            )
            != proof
        ):
            raise ValueError("fixed NAV proof changed during audit")
    check()
    return {
        "schema": "fixed_horizon_paired_cases_v1",
        "protocol_id": carrier_id,
        "policy_id": policy_id,
        "observed_at": now.isoformat(),
        "scope": "fixed_horizon_paired_simulation",
        "identity_authentication": "local_controlled_records",
        "independent_time_authentication": "unknown",
        "corporate_action_coverage": "unknown",
        "price_source_authentication": "unknown",
        "included_in_account_win_rate": False,
        "formal_model_authorization": False,
        **evidence.lot_liquidation.local_lot_terms_boundary(),
        "arms": arms,
    }


def audit_fixed_paired_cases(session, path):
    """按项目锁序捕获并审计固定期限配对案例。"""
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        capture = capture_fixed_paired(session, path)
        with (
            evidence._reserve(session, capture["model_event"]) as (reserved, check_training),
            daily._paired_database(path, session.clock) as (db, view, check_pair),
        ):
            binding = guard.control.verify_controlled_binding(
                session, path, capture["carrier_id"], reserved_account=reserved, db=db
            )
            check_training()
            result = verify_fixed_paired_locked(
                session, db, view, binding, capture, _instant(session.clock()), check
            )
            check_training()
            latest = guard.control.verify_controlled_binding(
                session, path, capture["carrier_id"], reserved_account=reserved, db=db
            )
            if any(
                latest[key] != binding[key]
                for key in ("binding", "plan", "plan_observation", "status")
            ):
                raise ValueError("fixed carrier binding changed during audit")
            check_pair()
            check()
            return result
