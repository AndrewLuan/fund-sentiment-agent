"""固定期限配对动作的原子执行与既有结果核验。

在受控配对库的写事务内保存双臂建议、订单及动作结果。既有结果可读取；
提交后的独立持久化观察保持 unknown。所有依赖以冻结事件与受控载体为准。
"""

import json
import sqlite3
from decimal import Decimal
from pathlib import Path

from . import fixed_horizon_paired_evidence as evidence
from . import fixed_horizon_paired_guard as guard
from . import fixed_horizon_paired_policy as mapping
from . import paired_portfolio_protocol as directories
from . import provisional_paired_daily as daily
from . import provisional_paired_store as paired
from . import sentiment_forecast_intent as forecasts
from .paper import PaperStore, _instant

_TABLE = "fixed_horizon_paired_results"
_OBSERVATIONS = "fixed_horizon_paired_execution_observations"
_COMPLETIONS = "fixed_horizon_paired_execution_completions"
_COMPLETION_OBSERVATIONS = "fixed_horizon_paired_completion_observations"
_COMPLETION_UNCERTAINTIES = "fixed_horizon_paired_completion_uncertainties"


def _table(db):
    db.execute(
        f"CREATE TABLE IF NOT EXISTS {_TABLE} (action_id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
    )
    db.execute(
        f"CREATE TABLE IF NOT EXISTS {_OBSERVATIONS} (action_id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
    )
    db.execute(
        f"CREATE TABLE IF NOT EXISTS {_COMPLETIONS} (action_id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
    )
    for name in (_COMPLETION_OBSERVATIONS, _COMPLETION_UNCERTAINTIES):
        db.execute(
            f"CREATE TABLE IF NOT EXISTS {name} (action_id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
        )
    cols = db.execute(f"PRAGMA table_info({_TABLE})").fetchall()
    if [(x[1], x[2], x[5]) for x in cols] != [("action_id", "TEXT", 1), ("payload", "TEXT", 0)]:
        raise ValueError("fixed result schema invalid")
    obs_cols = db.execute(f"PRAGMA table_info({_OBSERVATIONS})").fetchall()
    if [(x[1], x[2], x[5]) for x in obs_cols] != [("action_id", "TEXT", 1), ("payload", "TEXT", 0)]:
        raise ValueError("fixed observation schema invalid")
    completion_cols = db.execute(f"PRAGMA table_info({_COMPLETIONS})").fetchall()
    if [(x[1], x[2], x[5]) for x in completion_cols] != [
        ("action_id", "TEXT", 1),
        ("payload", "TEXT", 0),
    ]:
        raise ValueError("fixed completion schema invalid")
    for name in (_COMPLETION_OBSERVATIONS, _COMPLETION_UNCERTAINTIES):
        cols = db.execute(f"PRAGMA table_info({name})").fetchall()
        if [(x[1], x[2], x[5]) for x in cols] != [("action_id", "TEXT", 1), ("payload", "TEXT", 0)]:
            raise ValueError("fixed completion observation schema invalid")
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='trigger' AND tbl_name IN (?, ?, ?, ?, ?)",
        (_TABLE, _OBSERVATIONS, _COMPLETIONS, _COMPLETION_OBSERVATIONS, _COMPLETION_UNCERTAINTIES),
    ).fetchone():
        raise ValueError("fixed result triggers invalid")


def _validate_results(db, view, events, *, allow_settled=False, verified_liquidation_requests=None):
    """核对所有固定动作及其建议、请求与订单，允许订单后续结算。"""
    seen = set()
    seen_advices = set()
    for action_id, raw in db.execute(f"SELECT action_id, payload FROM {_TABLE}"):
        payload = json.loads(raw)
        matches = [x for x in events.values() if x["record_id"] == action_id]
        if len(matches) != 1 or payload.get("event_sha256") != matches[0]["event_sha256"]:
            raise ValueError("fixed result event unavailable")
        if (
            set(payload) != {"action_id", "event_sha256", "arms", "payload_sha256"}
            or payload["action_id"] != action_id
            or payload["payload_sha256"]
            != directories._digest({k: v for k, v in payload.items() if k != "payload_sha256"})
        ):
            raise ValueError("fixed result invalid")
        if set(payload["arms"]) != {"baseline", "candidate"}:
            raise ValueError("fixed result arms invalid")
        decision = matches[0]["identity"]["decision"]
        for arm, item in payload["arms"].items():
            if set(item) != {"account_id", "intent", "advice"}:
                raise ValueError("fixed result arm invalid")
            state = view["accounts"].get(item["account_id"])
            if state is None or state["policy"]["arm"] != arm:
                raise ValueError("fixed result account mismatch")
            intent, advice = item["intent"], item["advice"]
            request = f"{item['account_id']}:{decision['fund_code']}:{decision['target_nav_date']}"
            if (
                intent["request_id"],
                intent["fund_code"],
                intent["prediction_id"],
                intent["execution_date"],
                _instant(intent["deadline"]),
                intent["probability"],
                intent["action"],
            ) != (
                request,
                decision["fund_code"],
                decision["prediction_id"],
                decision["target_nav_date"],
                _instant(decision["deadline"]),
                decision["nav_p_up"],
                decision[f"{arm}_action"],
            ):
                raise ValueError("fixed result intent mismatch")
            seen_advices.add((item["account_id"], request))
            found = [a for a in state.get("advices", []) if a["intent"]["request_id"] == request]
            if found != [advice] or advice["intent"] != intent:
                raise ValueError("fixed result advice mismatch")
            row = db.execute(
                "SELECT payload, order_id FROM requests WHERE account=? AND request=?",
                (item["account_id"], request),
            ).fetchone()
            if advice["status"] == "submitted":
                orders = [
                    o for o in state["orders"] if o["order_id"] == advice["result"]["order_id"]
                ]
                if (
                    row is None
                    or len(orders) != 1
                    or row[1] != advice["result"]["order_id"]
                    or any(
                        orders[0].get(k) != v
                        for k, v in json.loads(row[0]).items()
                        if not (k == "units" and json.loads(row[0])["side"] == "buy")
                    )
                ):
                    raise ValueError("fixed result order mismatch")
                seen.add((item["account_id"], request))
            elif row is not None or advice["result"]["order_id"] is not None:
                raise ValueError("fixed result request mismatch")
    liquidation = verified_liquidation_requests or {}
    if not isinstance(liquidation, dict) or (liquidation and not allow_settled):
        raise ValueError("invalid verified liquidation proofs")
    liquidation_requests = set()
    for (account, order_id), proof in liquidation.items():
        if (
            not isinstance(proof, dict)
            or proof.get("kind") != "liquidation_v2"
            or proof.get("order_id") != order_id
            or account not in view["accounts"]
            or not isinstance(proof.get("request_id"), str)
            or not proof["request_id"]
        ):
            raise ValueError("invalid verified liquidation proof")
        state = view["accounts"][account]
        orders = [order for order in state["orders"] if order["order_id"] == order_id]
        rows = db.execute(
            "SELECT payload, order_id FROM requests WHERE account=? AND request=?",
            (account, proof["request_id"]),
        ).fetchall()
        if len(orders) != 1 or len(rows) != 1 or rows[0][1] != order_id:
            raise ValueError("liquidation order or request mismatch")
        order = orders[0]
        fund_rules = view["identity"]["protocol"]["funds"].get(order.get("fund_code"))
        request = json.loads(rows[0][0])
        if (
            fund_rules is None
            or order.get("rules") != fund_rules["rules"]
            or order.get("side") != "sell"
            or order.get("prediction_id") is not None
            or any(
                request.get(key) != order.get(key)
                for key in (
                    "fund_code",
                    "side",
                    "execution_date",
                    "prediction_id",
                    "rules",
                    "amount",
                    "units",
                )
            )
        ):
            raise ValueError("liquidation order scope mismatch")
        key = (account, proof["request_id"])
        if key in seen or key in liquidation_requests:
            raise ValueError("liquidation request identity conflict")
        liquidation_requests.add(key)
    requests = set(db.execute("SELECT account, request FROM requests").fetchall())
    if requests != seen | liquidation_requests:
        raise ValueError("unproved paired request")
    for account, state in view["accounts"].items():
        if not allow_settled:
            # Until valuation replay is authenticated, only the pending-order state is usable.
            if (
                state.get("lots")
                or state.get("cash_dividends")
                or Decimal(str(state["fees_paid"])) != 0
                or any(order["status"] != "pending" for order in state["orders"])
            ):
                raise ValueError("settled paired state proof unavailable")
            expected_cash = Decimal(str(state["initial_cash"])) - sum(
                (
                    Decimal(str(order["amount"]))
                    for order in state["orders"]
                    if order["side"] == "buy"
                ),
                Decimal(0),
            )
            if Decimal(str(state["cash"])) != expected_cash:
                raise ValueError("paired cash proof unavailable")
        proven = {item[1] for item in seen if item[0] == account}
        expected = {
            a["intent"]["request_id"]
            for a in state.get("advices", [])
            if (account, a["intent"]["request_id"]) in seen
        }
        if proven != expected or {
            (account, a["intent"]["request_id"]) for a in state.get("advices", [])
        } != {x for x in seen_advices if x[0] == account}:
            raise ValueError("unproved paired advice")
        order_ids = {
            row[0]
            for row in db.execute("SELECT order_id FROM requests WHERE account=?", (account,))
        }
        if {o["order_id"] for o in state["orders"]} != order_ids:
            raise ValueError("unproved paired order")


def validate_fixed_carrier_history(
    session, db, view, actions, protocol, *, policy_id, action_finals, now
):
    """核验固定日常动作、模拟现金与已成交净值；调用者持有账本和数据库锁。"""
    from . import paired_cash_conservation as cash_audit
    from . import provisional_paired_cases as paired_cases
    from . import provisional_paired_refresh as refresh

    if not db.in_transaction:
        raise ValueError("fixed history requires an active transaction")
    _table(db)
    guard_state = guard._read(db, _instant(now))
    if (
        guard_state is None
        or guard_state["state"] != "active"
        or guard_state["policy_record_id"] != policy_id
        or guard_state["identity"]["store_sha256"] != view["identity_sha256"]
        or guard_state["identity"]["carrier_protocol_id"] != protocol["protocol_id"]
    ):
        raise ValueError("fixed history carrier or policy mismatch")
    for (raw,) in db.execute(f"SELECT payload FROM {_TABLE}"):
        payload = json.loads(raw)
        matching = [
            event for event in actions.values() if event["record_id"] == payload["action_id"]
        ]
        if len(matching) != 1:
            raise ValueError("fixed history action unavailable")
        event = matching[0]
        ident = event["identity"]
        decision = ident["decision"]
        if (
            ident["policy_id"] != policy_id
            or ident["policy_event_sha256"] != guard_state["policy_event_sha256"]
            or ident["policy_final_sha256"] != guard_state["policy_final_sha256"]
            or ident["carrier_protocol_id"] != protocol["protocol_id"]
            or ident["fund_code"] != decision["fund_code"]
            or ident["target_date"] != decision["target_nav_date"]
            or event["event_id"] not in action_finals
            or _completion(db, payload, _instant(now), deadline=decision["deadline"])[1] is None
        ):
            raise ValueError("fixed history action proof unavailable")
    _validate_results(db, view, actions, allow_settled=True)
    batches = refresh._batch_rows(db, view["identity_sha256"])
    result = {}
    for account_id, state in view["accounts"].items():
        if state.get("cash_dividends"):
            raise ValueError("dividend source proof unavailable")
        cash = cash_audit.audit_cash_conservation(account_id, state, now)
        nav = {}
        for order in state["orders"]:
            if order["prediction_id"] is None:
                raise ValueError("liquidation order proof unavailable")
            if order["status"] != "pending":
                nav[order["order_id"]] = paired_cases._nav_proof(
                    session, batches, protocol, state, order, _instant(now)
                )
        result[account_id] = {"cash": cash, "nav_proofs": nav}
    return {
        "accounts": result,
        "price_source_authentication": "unknown",
        "independent_time_authentication": "unknown",
        "corporate_action_coverage": "unknown",
    }


def _observation(db, payload, now):
    row = db.execute(
        f"SELECT payload FROM {_OBSERVATIONS} WHERE action_id=?", (payload["action_id"],)
    ).fetchone()
    if row is None:
        return None
    obs = json.loads(row[0])
    if (
        set(obs) != {"action_id", "payload_sha256", "observed_at", "observation_sha256"}
        or obs["action_id"] != payload["action_id"]
        or obs["payload_sha256"] != payload["payload_sha256"]
        or obs["observation_sha256"]
        != directories._digest({k: v for k, v in obs.items() if k != "observation_sha256"})
        or _instant(obs["observed_at"]) > now
    ):
        raise ValueError("fixed execution observation invalid")
    return obs


def _completion(db, payload, now, *, deadline):
    observation = _observation(db, payload, now)
    row = db.execute(
        f"SELECT payload FROM {_COMPLETIONS} WHERE action_id=?", (payload["action_id"],)
    ).fetchone()
    if row is None:
        return observation, None
    final = json.loads(row[0])
    if (
        observation is None
        or set(final) != {"action_id", "observation_sha256", "completed_at", "completion_sha256"}
        or final["action_id"] != payload["action_id"]
        or final["observation_sha256"] != observation["observation_sha256"]
        or final["completion_sha256"]
        != directories._digest({k: v for k, v in final.items() if k != "completion_sha256"})
        or not _instant(observation["observed_at"])
        <= _instant(final["completed_at"])
        <= min(now, _instant(deadline))
    ):
        raise ValueError("fixed execution completion invalid")
    names = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not {_COMPLETION_OBSERVATIONS, _COMPLETION_UNCERTAINTIES} <= names:
        return observation, None
    for name in (_COMPLETION_OBSERVATIONS, _COMPLETION_UNCERTAINTIES):
        cols = db.execute(f"PRAGMA table_info({name})").fetchall()
        if [(x[1], x[2], x[5]) for x in cols] != [("action_id", "TEXT", 1), ("payload", "TEXT", 0)]:
            raise ValueError("fixed completion observation schema invalid")
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='trigger' AND tbl_name IN (?, ?)",
        (_COMPLETION_OBSERVATIONS, _COMPLETION_UNCERTAINTIES),
    ).fetchone():
        raise ValueError("fixed completion observation trigger invalid")
    uncertainty = db.execute(
        f"SELECT payload FROM {_COMPLETION_UNCERTAINTIES} WHERE action_id=?",
        (payload["action_id"],),
    ).fetchone()
    if uncertainty is not None:
        return observation, None
    row = db.execute(
        f"SELECT payload FROM {_COMPLETION_OBSERVATIONS} WHERE action_id=?", (payload["action_id"],)
    ).fetchone()
    if row is None:
        return observation, None
    completed = json.loads(row[0])
    if (
        set(completed) != {"action_id", "completion_sha256", "observed_at", "observation_sha256"}
        or completed["action_id"] != payload["action_id"]
        or completed["completion_sha256"] != final["completion_sha256"]
        or completed["observation_sha256"]
        != directories._digest({k: v for k, v in completed.items() if k != "observation_sha256"})
        or not _instant(final["completed_at"])
        <= _instant(completed["observed_at"])
        <= min(now, _instant(deadline))
    ):
        raise ValueError("fixed completion post-commit observation invalid")
    return observation, final


def apply_fixed_action(session, paired_path, *, policy_id, action_id):
    """应用已最终观察的固定动作，重复调用读取原事务结果。"""
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        policies, policy_obs, policy_finals = evidence._records(
            session.ledger,
            now,
            evidence._POLICIES,
            evidence._POLICY_OBSERVATIONS,
            evidence._POLICY_FINALS,
        )
        actions, action_obs, action_finals = evidence._records(
            session.ledger,
            now,
            evidence._ACTIONS,
            evidence._ACTION_OBSERVATIONS,
            evidence._ACTION_FINALS,
        )
        p = [x for x in policies.values() if x["record_id"] == policy_id]
        a = [x for x in actions.values() if x["record_id"] == action_id]
        if len(p) != 1 or len(a) != 1 or a[0]["identity"]["policy_id"] != policy_id:
            raise ValueError("fixed policy or action unavailable")
        policy_event, action = p[0], a[0]
        ident, decision = action["identity"], action["identity"]["decision"]
        policy = mapping.FixedHorizonPairedPolicy.model_validate(policy_event["identity"]["policy"])
        if decision["signal_status"] == "signal_available":
            all_reports = evidence.signal.read_evaluation_signals(session)
            reports = [
                r
                for r in all_reports
                if r["opportunity"]["event_sha256"] == ident["signal_opportunity_sha256"]
                and (r.get("completion") or {}).get("completion_sha256")
                == ident["signal_completion_sha256"]
            ]
            if len(reports) != 1:
                raise ValueError("fixed signal dependency unavailable")
            model_status = evidence.model_load.inspect_counterfactual_model(
                session, policy.model_id
            )
            signal_snapshot = evidence._signal_records(session)
            if (
                signal_snapshot[0] != "available"
                or signal_snapshot[1][0].get(reports[0]["opportunity"]["opportunity_id"])
                != reports[0]["opportunity"]
            ):
                raise ValueError("fixed signal snapshot unavailable")
        model = (
            evidence._model_event(session, policy_event["identity"]["evaluation"], now)
            if decision["signal_status"] == "signal_available"
            else None
        )
        with (
            evidence._reserve(session, model) as (reserved, check_training),
            daily._paired_database(paired_path, session.clock) as (db, view, check_pair),
        ):
            _table(db)
            _validate_results(db, view, actions, allow_settled=True)
            row = db.execute(
                f"SELECT payload FROM {_TABLE} WHERE action_id=?", (action_id,)
            ).fetchone()
            if row:
                payload = json.loads(row[0])
                observation, completion = _completion(
                    db, payload, now, deadline=decision["deadline"]
                )
                db.rollback()
                return {
                    **payload,
                    "created": False,
                    "observation": observation,
                    "completion": completion,
                    "observation_status": "observed" if completion else "unknown",
                    "observation_durability_authentication": "unknown",
                    "independent_time_authentication": "unknown",
                    "completion_durability_authentication": "unknown",
                }
            for (raw,) in db.execute(f"SELECT payload FROM {_TABLE}"):
                previous = json.loads(raw)
                prior_events = [
                    event
                    for event in actions.values()
                    if event["record_id"] == previous["action_id"]
                ]
                if (
                    len(prior_events) != 1
                    or prior_events[0]["identity"]["policy_id"] != policy_id
                    or prior_events[0]["identity"]["carrier_protocol_id"]
                    != ident["carrier_protocol_id"]
                    or prior_events[0]["event_id"] not in action_finals
                    or prior_events[0]["event_id"] not in action_obs
                    or _completion(
                        db,
                        previous,
                        now,
                        deadline=prior_events[0]["identity"]["decision"]["deadline"],
                    )[1]
                    is None
                ):
                    raise ValueError("prior execution observation unavailable")
            if session.settings.enabled is not True:
                raise ValueError("forward configuration disabled")
            g = guard._read(db, now)
            if (
                g is None
                or g["state"] != "active"
                or g["policy_record_id"] != policy_id
                or g["policy_event_sha256"] != policy_event["event_sha256"]
                or g["policy_final_sha256"]
                != policy_finals.get(policy_event["event_id"], {}).get("final_sha256")
            ):
                raise ValueError("active fixed guard unavailable")
            guard._claim_matches(
                g, guard._claims(session.ledger, now).get(ident["carrier_protocol_id"])
            )
            activation = guard._activation(session.ledger, g, now)
            final = action_finals.get(action["event_id"])
            if (
                activation is None
                or final is None
                or action["event_id"] not in action_obs
                or policy_event["event_id"] not in policy_obs
                or not _instant(final["observed_at"]) < now <= _instant(decision["deadline"])
            ):
                raise ValueError("fixed action observation unavailable or outside window")
            if (
                ident["policy_event_sha256"] != policy_event["event_sha256"]
                or ident["policy_final_sha256"] != g["policy_final_sha256"]
                or g["identity"]["store_sha256"] != view["identity_sha256"]
            ):
                raise ValueError("fixed action binding changed")
            bound = guard._binding(
                session, paired_path, ident["carrier_protocol_id"], reserved, db, view, policy
            )
            if bound["binding"]["sha256"] != g["identity"]["carrier_binding_sha256"]:
                raise ValueError("fixed carrier binding changed")
            from . import fixed_horizon_paired_skip as skips

            skip_events, skip_obs, skip_finals = skips.records(session.ledger, now)
            skips.require_no_skip(
                session.ledger,
                now,
                policy_id=policy_id,
                fund_code=decision["fund_code"],
                target_date=ident["target_date"],
            )
            fund_order = bound["protocol"]["allocation"]["fund_order"]
            if fund_order != sorted(policy.funds) or decision["fund_code"] not in fund_order:
                raise ValueError("fixed allocation order invalid")
            for preceding in fund_order[: fund_order.index(decision["fund_code"])]:
                candidates = [
                    event
                    for event in actions.values()
                    if event["identity"]["policy_id"] == policy_id
                    and event["identity"]["fund_code"] == preceding
                    and event["identity"]["target_date"] == ident["target_date"]
                ]
                if (
                    len(candidates) == 1
                    and db.execute(
                        f"SELECT 1 FROM {_TABLE} WHERE action_id=?", (candidates[0]["record_id"],)
                    ).fetchone()
                    is not None
                ):
                    continue
                matching_skips = [
                    event
                    for event in skip_events.values()
                    if event["identity"]["policy_id"] == policy_id
                    and event["identity"]["carrier_protocol_id"] == ident["carrier_protocol_id"]
                    and event["identity"]["fund_code"] == preceding
                    and event["identity"]["target_date"] == ident["target_date"]
                    and event["identity"]["policy_event_sha256"] == policy_event["event_sha256"]
                    and event["identity"]["policy_final_sha256"] == g["policy_final_sha256"]
                ]
                if (
                    len(candidates) != 0
                    or len(matching_skips) != 1
                    or matching_skips[0]["event_id"] not in skip_finals
                    or _instant(skip_finals[matching_skips[0]["event_id"]]["observed_at"]) >= now
                ):
                    raise ValueError("earlier fixed fund action or observed skip unavailable")

            if db.execute(f"SELECT 1 FROM {_TABLE} LIMIT 1").fetchone():
                validate_fixed_carrier_history(
                    session,
                    db,
                    view,
                    actions,
                    bound["protocol"],
                    policy_id=policy_id,
                    action_finals=action_finals,
                    now=now,
                )
            if g["identity"]["executor_identity"] != guard.executor_identity():
                raise ValueError("fixed executor identity changed")
            if (
                evidence._source_identity() != evidence._LOADED_SOURCE
                or policy_event["identity"]["source_identity"] != evidence._LOADED_SOURCE
            ):
                raise ValueError("fixed source changed")
            if (
                evidence._fixed_binding(session, policy, now, check)
                != policy_event["identity"]["evaluation"]
            ):
                raise ValueError("fixed evaluation changed")
            verified = forecasts.verify_forecast_prediction(
                session.ledger,
                session.paper,
                intent_id=ident["intent_id"],
                prediction_id=ident["prediction_id"],
            )
            pred, proof = verified["prediction"], verified["persistence_observation"]
            if (
                verified["prediction_persistence_status"] != "within_deadline"
                or proof is None
                or proof["proof_sha256"] != ident["prediction_observation_sha256"]
                or pred.prediction_id != decision["prediction_id"]
                or pred.fund_code != decision["fund_code"]
                or pred.target_nav_date.isoformat() != decision["target_nav_date"]
                or pred.p_up != decision["nav_p_up"]
            ):
                raise ValueError("fixed forecast changed")
            if decision["signal_status"] == "signal_available":
                if evidence._signal_records(session) != signal_snapshot:
                    raise ValueError("fixed signal changed during execution")
                evidence._model_event(session, policy_event["identity"]["evaluation"], now)
                evidence.trusted_model_bytes.read_bytes(
                    session.root / "shadow-counterfactual-models", policy.model_sha256
                )
                recomputed = mapping.compare_fixed_horizon_actions(
                    policy,
                    pred,
                    intent_id=ident["intent_id"],
                    signal=reports[0],
                    model_status=model_status,
                    observed_at=decision["observed_at"],
                )
                if recomputed != decision:
                    raise ValueError("fixed signal decision changed")
            else:
                # A fallback remains fixed even if a signal appears later.
                fallback = mapping.compare_fixed_horizon_actions(
                    policy,
                    pred,
                    intent_id=ident["intent_id"],
                    signal=None,
                    model_status={"status": "unavailable"},
                    observed_at=decision["observed_at"],
                )
                for key in ("signal_status", "candidate_reason"):
                    fallback[key] = decision[key]
                if fallback != decision:
                    raise ValueError("fixed fallback decision changed")
            check_training()
            adapted = {"decision": {"comparison": decision}}
            store = object.__new__(PaperStore)
            store.path, store.clock = str(Path(paired_path).resolve()), session.clock
            arms = {}
            for account_id, state in view["accounts"].items():
                arm = state["policy"]["arm"]
                arms[arm] = daily._execute_arm(
                    store, db, account_id, arm, adapted, state, policy.model_dump(mode="json")
                )
            payload = {"action_id": action_id, "event_sha256": action["event_sha256"], "arms": arms}
            payload["payload_sha256"] = directories._digest(payload)
            db.execute(
                f"INSERT INTO {_TABLE} VALUES (?, ?)",
                (action_id, json.dumps(payload, sort_keys=True)),
            )
            if (
                _instant(session.clock()) > _instant(decision["deadline"])
                or session.settings.enabled is not True
            ):
                raise ValueError("fixed action transaction crossed deadline")
            if (
                guard.executor_identity() != g["identity"]["executor_identity"]
                or guard._read(db, _instant(session.clock())) != g
                or guard._activation(session.ledger, g, _instant(session.clock())) != activation
            ):
                raise ValueError("fixed guard changed during execution")
            if skips.records(session.ledger, _instant(session.clock())) != (
                skip_events,
                skip_obs,
                skip_finals,
            ):
                raise ValueError("fixed skip proof changed during execution")
            if evidence._records(
                session.ledger,
                _instant(session.clock()),
                evidence._ACTIONS,
                evidence._ACTION_OBSERVATIONS,
                evidence._ACTION_FINALS,
            ) != (actions, action_obs, action_finals):
                raise ValueError("fixed action proof changed during execution")
            if (
                guard._binding(
                    session, paired_path, ident["carrier_protocol_id"], reserved, db, view, policy
                )["binding"]["sha256"]
                != g["identity"]["carrier_binding_sha256"]
            ):
                raise ValueError("fixed carrier changed during execution")
            check_training()
            if (
                evidence._source_identity() != evidence._LOADED_SOURCE
                or evidence._fixed_binding(session, policy, _instant(session.clock()), check)
                != policy_event["identity"]["evaluation"]
            ):
                raise ValueError("fixed dependencies changed during execution")
            if evidence._records(
                session.ledger,
                _instant(session.clock()),
                evidence._POLICIES,
                evidence._POLICY_OBSERVATIONS,
                evidence._POLICY_FINALS,
            ) != (policies, policy_obs, policy_finals):
                raise ValueError("fixed policy proof changed during execution")
            if (
                forecasts.verify_forecast_prediction(
                    session.ledger,
                    session.paper,
                    intent_id=ident["intent_id"],
                    prediction_id=ident["prediction_id"],
                )
                != verified
            ):
                raise ValueError("fixed forecast changed during execution")
            if decision["signal_status"] == "signal_available":
                if evidence._signal_records(session) != signal_snapshot:
                    raise ValueError("fixed signal changed during execution")
                if (
                    evidence._model_event(
                        session, policy_event["identity"]["evaluation"], _instant(session.clock())
                    )
                    != model
                ):
                    raise ValueError("fixed model changed during execution")
                evidence.trusted_model_bytes.read_bytes(
                    session.root / "shadow-counterfactual-models", policy.model_sha256
                )
            check_pair()
            check()
            db.commit()
            check_pair()
            paired._sync_file_and_directory(Path(paired_path))
            check_pair()
            db.execute("BEGIN IMMEDIATE")
            observed_at = _instant(session.clock())
            post_view = paired._inspect_db(db, now=observed_at)
            _validate_results(db, post_view, actions, allow_settled=True)
            stored = db.execute(
                f"SELECT payload FROM {_TABLE} WHERE action_id=?", (action_id,)
            ).fetchone()
            if stored is None or json.loads(stored[0]) != payload:
                raise ValueError("fixed result changed after commit")
            if observed_at > _instant(decision["deadline"]):
                db.rollback()
                return {
                    **payload,
                    "created": True,
                    "observation": None,
                    "observation_status": "unknown",
                    "observation_durability_authentication": "unknown",
                    "independent_time_authentication": "unknown",
                    "completion_durability_authentication": "unknown",
                }
            observation = {
                "action_id": action_id,
                "payload_sha256": payload["payload_sha256"],
                "observed_at": observed_at.isoformat(),
            }
            observation["observation_sha256"] = directories._digest(observation)
            db.execute(
                f"INSERT INTO {_OBSERVATIONS} VALUES (?, ?)",
                (action_id, json.dumps(observation, sort_keys=True)),
            )
            check_pair()
            check()
            db.commit()
            paired._sync_file_and_directory(Path(paired_path))
            checked_at = _instant(session.clock())
            if not observed_at <= checked_at <= _instant(decision["deadline"]):
                return {
                    **payload,
                    "created": True,
                    "observation": observation,
                    "completion": None,
                    "observation_status": "unknown",
                    "observation_durability_authentication": "unknown",
                    "independent_time_authentication": "unknown",
                    "completion_durability_authentication": "unknown",
                }
            db.execute("BEGIN IMMEDIATE")
            check_pair()
            if _observation(db, payload, checked_at) != observation:
                raise ValueError("fixed execution observation changed")
            if (
                guard._read(db, checked_at) != g
                or guard._activation(session.ledger, g, checked_at) != activation
                or guard.executor_identity() != g["identity"]["executor_identity"]
                or session.settings.enabled is not True
                or evidence._source_identity() != evidence._LOADED_SOURCE
                or evidence._fixed_binding(session, policy, checked_at, check)
                != policy_event["identity"]["evaluation"]
                or skips.records(session.ledger, checked_at) != (skip_events, skip_obs, skip_finals)
                or evidence._records(
                    session.ledger,
                    checked_at,
                    evidence._ACTIONS,
                    evidence._ACTION_OBSERVATIONS,
                    evidence._ACTION_FINALS,
                )
                != (actions, action_obs, action_finals)
                or evidence._records(
                    session.ledger,
                    checked_at,
                    evidence._POLICIES,
                    evidence._POLICY_OBSERVATIONS,
                    evidence._POLICY_FINALS,
                )
                != (policies, policy_obs, policy_finals)
                or forecasts.verify_forecast_prediction(
                    session.ledger,
                    session.paper,
                    intent_id=ident["intent_id"],
                    prediction_id=ident["prediction_id"],
                )
                != verified
                or guard._binding(
                    session,
                    paired_path,
                    ident["carrier_protocol_id"],
                    reserved,
                    db,
                    post_view,
                    policy,
                )["binding"]["sha256"]
                != g["identity"]["carrier_binding_sha256"]
            ):
                raise ValueError("fixed dependencies changed after commit")
            check_training()
            if decision["signal_status"] == "signal_available":
                if (
                    evidence._signal_records(session) != signal_snapshot
                    or evidence._model_event(
                        session, policy_event["identity"]["evaluation"], checked_at
                    )
                    != model
                ):
                    raise ValueError("fixed signal changed after commit")
                evidence.trusted_model_bytes.read_bytes(
                    session.root / "shadow-counterfactual-models", policy.model_sha256
                )
            completed_at = _instant(session.clock())
            if not checked_at <= completed_at <= _instant(decision["deadline"]):
                db.rollback()
                return {
                    **payload,
                    "created": True,
                    "observation": observation,
                    "completion": None,
                    "observation_status": "unknown",
                    "observation_durability_authentication": "unknown",
                    "independent_time_authentication": "unknown",
                    "completion_durability_authentication": "unknown",
                }
            completion = {
                "action_id": action_id,
                "observation_sha256": observation["observation_sha256"],
                "completed_at": completed_at.isoformat(),
            }
            completion["completion_sha256"] = directories._digest(completion)
            db.execute(
                f"INSERT INTO {_COMPLETIONS} VALUES (?, ?)",
                (action_id, json.dumps(completion, sort_keys=True)),
            )
            check_pair()
            check()
            db.commit()
            # 仅在原完成事务实际提交、同步并在截止前读回后，记录独立的本机观察。
            check_pair()
            paired._sync_file_and_directory(Path(paired_path))
            post_commit_at = _instant(session.clock())
            if not completed_at <= post_commit_at <= _instant(decision["deadline"]):
                return {
                    **payload,
                    "created": True,
                    "observation": observation,
                    "completion": None,
                    "observation_status": "unknown",
                    "observation_durability_authentication": "unknown",
                    "independent_time_authentication": "unknown",
                    "completion_durability_authentication": "unknown",
                }
            db.execute("BEGIN IMMEDIATE")
            check_pair()
            actual = db.execute(
                f"SELECT payload FROM {_COMPLETIONS} WHERE action_id=?", (action_id,)
            ).fetchone()
            if actual is None or json.loads(actual[0]) != completion:
                raise ValueError("fixed completion changed after commit")
            if _observation(db, payload, post_commit_at) != observation:
                raise ValueError("fixed execution observation changed after completion")
            post_view = paired._inspect_db(db, now=post_commit_at)
            _validate_results(db, post_view, actions, allow_settled=True)
            if (
                guard._read(db, post_commit_at) != g
                or guard._activation(session.ledger, g, post_commit_at) != activation
                or guard.executor_identity() != g["identity"]["executor_identity"]
                or session.settings.enabled is not True
                or evidence._source_identity() != evidence._LOADED_SOURCE
                or evidence._fixed_binding(session, policy, post_commit_at, check)
                != policy_event["identity"]["evaluation"]
                or skips.records(session.ledger, post_commit_at)
                != (skip_events, skip_obs, skip_finals)
                or evidence._records(
                    session.ledger,
                    post_commit_at,
                    evidence._ACTIONS,
                    evidence._ACTION_OBSERVATIONS,
                    evidence._ACTION_FINALS,
                )
                != (actions, action_obs, action_finals)
                or evidence._records(
                    session.ledger,
                    post_commit_at,
                    evidence._POLICIES,
                    evidence._POLICY_OBSERVATIONS,
                    evidence._POLICY_FINALS,
                )
                != (policies, policy_obs, policy_finals)
                or forecasts.verify_forecast_prediction(
                    session.ledger,
                    session.paper,
                    intent_id=ident["intent_id"],
                    prediction_id=ident["prediction_id"],
                )
                != verified
                or guard._binding(
                    session,
                    paired_path,
                    ident["carrier_protocol_id"],
                    reserved,
                    db,
                    post_view,
                    policy,
                )["binding"]["sha256"]
                != g["identity"]["carrier_binding_sha256"]
            ):
                raise ValueError("fixed dependencies changed after completion commit")
            check_training()
            if decision["signal_status"] == "signal_available":
                if (
                    evidence._signal_records(session) != signal_snapshot
                    or evidence._model_event(
                        session, policy_event["identity"]["evaluation"], post_commit_at
                    )
                    != model
                ):
                    raise ValueError("fixed signal changed after completion commit")
                evidence.trusted_model_bytes.read_bytes(
                    session.root / "shadow-counterfactual-models", policy.model_sha256
                )
            final_checked = _instant(session.clock())
            if not post_commit_at <= final_checked <= _instant(decision["deadline"]):
                db.rollback()
                return {
                    **payload,
                    "created": True,
                    "observation": observation,
                    "completion": None,
                    "observation_status": "unknown",
                    "observation_durability_authentication": "unknown",
                    "independent_time_authentication": "unknown",
                    "completion_durability_authentication": "unknown",
                }
            post_observation = {
                "action_id": action_id,
                "completion_sha256": completion["completion_sha256"],
                "observed_at": final_checked.isoformat(),
            }
            post_observation["observation_sha256"] = directories._digest(post_observation)

            def mark_uncertain(reason):
                try:
                    if db.in_transaction:
                        db.rollback()
                    db.execute("BEGIN IMMEDIATE")
                    marker = {
                        "action_id": action_id,
                        "reason": reason,
                        "recorded_at": _instant(session.clock()).isoformat(),
                    }
                    marker["sha256"] = directories._digest(marker)
                    db.execute(
                        f"INSERT OR IGNORE INTO {_COMPLETION_UNCERTAINTIES} VALUES (?, ?)",
                        (action_id, json.dumps(marker, sort_keys=True)),
                    )
                    check_pair()
                    check()
                    db.commit()
                    paired._sync_file_and_directory(Path(paired_path))
                except (OSError, ValueError, sqlite3.Error):
                    if db.in_transaction:
                        db.rollback()

            try:
                db.execute(
                    f"INSERT INTO {_COMPLETION_OBSERVATIONS} VALUES (?, ?)",
                    (action_id, json.dumps(post_observation, sort_keys=True)),
                )
                check_pair()
                check()
                db.commit()
                paired._sync_file_and_directory(Path(paired_path))
                after = _instant(session.clock())
                if not final_checked <= after <= _instant(decision["deadline"]):
                    mark_uncertain("deadline_crossed")
                    return {
                        **payload,
                        "created": True,
                        "observation": observation,
                        "completion": None,
                        "observation_status": "unknown",
                        "observation_durability_authentication": "unknown",
                        "independent_time_authentication": "unknown",
                        "completion_durability_authentication": "unknown",
                    }
                db.execute("BEGIN IMMEDIATE")
                check_pair()
                if _completion(db, payload, after, deadline=decision["deadline"]) != (
                    observation,
                    completion,
                ):
                    raise ValueError("fixed completion post-commit observation changed")
                check()
                readback_at = _instant(session.clock())
                if not after <= readback_at <= _instant(decision["deadline"]):
                    db.rollback()
                    mark_uncertain("deadline_crossed")
                    return {
                        **payload,
                        "created": True,
                        "observation": observation,
                        "completion": None,
                        "observation_status": "unknown",
                        "observation_durability_authentication": "unknown",
                        "independent_time_authentication": "unknown",
                        "completion_durability_authentication": "unknown",
                    }
                db.rollback()
            except (OSError, ValueError, sqlite3.Error):
                mark_uncertain("post_commit_failure")
                raise
            return {
                **payload,
                "created": True,
                "observation": observation,
                "completion": completion,
                "completion_observation": post_observation,
                "observation_status": "observed",
                "observation_durability_authentication": "unknown",
                "independent_time_authentication": "unknown",
                "completion_durability_authentication": "unknown",
            }
