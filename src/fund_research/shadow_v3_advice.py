# 功能概述：为 V3 主策略的实际买卖建议准备独立模拟场景。
# 主要职责：prepare_v3 从已冻结动作、账户回执、预测及周期读取身份，固定影子假设，
# 然后复用 ShadowStore 创建订单；中断重试按相同请求键恢复原订单。
# 代码库关系：沿用 shadow_advice 的表结构和订单关联校验，供 horizon V3 来源接入。
# 输入输出与副作用：仅操作配置的本地影子模拟库；使用实际时钟和已有周期快照，
# 不创建预测或主账户订单；外部来源和独立时钟的真实性由其他流程核验。

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import timedelta
from decimal import Decimal, localcontext
from pathlib import Path

from . import forward_cycle_registry as cycles
from . import ledger as ledger_module
from . import main_strategy_atomic_executor as executor
from . import main_strategy_rolling_action as rolling
from . import sentiment_forecast_intent as forecasts
from . import shadow_advice, terra_handoff
from . import shadow_advice_horizon_protocol as horizons
from . import shadow_v3_writer_identity as writer_identity
from .models import Forecast
from .paper import ALLOCATION_CONTEXT, AdviceIntent, FundRules, _close, _instant, _offset
from .shadow import ShadowStore, scenario_identity

_EXPIRED = "shadow_v3_expired_observations"


def _cycle_for_action(session, cycle_id):
    """读取当前清单或已事前保存的唯一 v2 交接原件。"""
    path = session.root / "cycle-latest.json"
    raw = path.read_bytes()
    current = json.loads(raw)
    if current.get("registry", {}).get("cycle_id") == cycle_id:
        return current, None
    candidates = [
        row
        for row in session.ledger._read(terra_handoff._PLANS)
        if row.get("schema") == terra_handoff._HISTORY_SCHEMA
        and row.get("cycle_archive", {}).get("cycle_id") == cycle_id
    ]
    if len(candidates) != 1:
        raise ValueError("V3 historical cycle archive missing or ambiguous")
    handoff = terra_handoff._read_plan(session.ledger, candidates[0]["plan_id"])
    if not terra_handoff.historical_sources_match(
        session.ledger, handoff, expected_cycle_id=cycle_id
    ):
        raise ValueError("V3 historical cycle archive unavailable")
    cycle = terra_handoff._stored_cycle(handoff)
    if path.read_bytes() != raw:
        raise ValueError("V3 latest cycle changed during recovery")
    return cycle, handoff["plan_id"]


def _expired_observation(session, action_id):
    """以实际观察时刻保存已过截止的 V3 建议；不创建影子订单。"""
    actual = executor.inspect_existing_execution(session, action_id=action_id)
    if actual.get("status") != "observed":
        return None
    intent = AdviceIntent.model_validate(actual["receipt"]["intent"])
    now = _instant(session.clock())
    if now < _instant(intent.deadline):
        return None
    events, observations, finals = rolling._records(session, now)
    matches = [event for event in events.values() if event["record_id"] == action_id]
    if len(matches) != 1:
        raise ValueError("V3 expired action unavailable")
    event = matches[0]
    action = event["identity"]["action"]
    if (
        event["event_id"] not in observations
        or event["event_id"] not in finals
        or actual["receipt"]["action_id"] != action_id
        or actual["advice"]["intent"] != actual["receipt"]["intent"]
        or action["prediction_id"] != intent.prediction_id
        or action["fund_code"] != intent.fund_code
        or action["action"] != intent.action
        or _instant(action["deadline"]) != _instant(intent.deadline)
    ):
        raise ValueError("V3 expired action or receipt differs")
    if intent.action == "hold":
        return {"skipped_hold": True}
    rows = [row for row in session.ledger._read(_EXPIRED) if row.get("action_id") == action_id]
    identity = {
        "schema": "shadow_v3_expired_observation_v1",
        "action_id": action_id,
        "action_event_sha256": event["event_sha256"],
        "receipt_sha256": actual["receipt"]["receipt_sha256"],
        "deadline": _instant(intent.deadline).isoformat(),
    }
    if rows:
        if len(rows) != 1 or any(rows[0].get(key) != value for key, value in identity.items()):
            raise ValueError("V3 expired observation identity conflict")
        return rows[0]
    record = {**identity, "observed_at": now.isoformat(), "reason": "deadline_passed"}
    session.ledger._append(_EXPIRED, record)
    return record


def _source(session, action_id):
    """在周期锁及账本锁下核对 V3 动作、模拟账户和预测关联。"""
    action_proof = rolling.read_frozen_rolling_action(session, action_id)
    actual = executor.inspect_existing_execution(session, action_id=action_id)
    if action_proof.get("status") != "recorded" or actual.get("status") != "observed":
        raise ValueError("V3 action or account receipt unavailable")
    event = action_proof["event"]
    action = event["identity"]["action"]
    receipt, advice = actual["receipt"], actual["advice"]
    intent = AdviceIntent.model_validate(advice["intent"])
    if (
        event["record_id"] != action_id
        or receipt["action_id"] != action_id
        or receipt["account_id"] != "sentiment"
        or receipt["intent"] != intent.model_dump(mode="json")
        or receipt["outcome"] != advice["result"]
        or advice["status"] not in {"submitted", "blocked", "hold"}
        or intent.fund_code != action["fund_code"]
        or intent.execution_date.isoformat() != action["target_nav_date"]
        or intent.prediction_id != action["prediction_id"]
        or intent.action != action["action"]
        or intent.probability != action["nav_probability"]
        or _instant(intent.deadline) != _instant(action["deadline"])
    ):
        raise ValueError("V3 account advice differs from frozen action")
    linked = forecasts.verify_forecast_prediction(
        session.ledger,
        session.paper,
        intent_id=action["intent_id"],
        prediction_id=intent.prediction_id,
    )
    prediction = Forecast.model_validate(linked["prediction"])
    if (
        linked.get("authenticated_timing_score_eligibility") != "eligible_if_other_checks_pass"
        or prediction.prediction_id != intent.prediction_id
        or prediction.fund_code != intent.fund_code
        or prediction.target_nav_date != intent.execution_date
        or prediction.p_up != intent.probability
        or prediction.deadline != intent.deadline
        or prediction.mode != "forward"
        or prediction.late
    ):
        raise ValueError("V3 prediction differs from advice")
    cycle, handoff_id = _cycle_for_action(session, action["cycle_id"])
    registered = cycles.read_cycle(session.ledger, action["cycle_id"])
    context = registered["context"]
    if (
        cycle["registry"]["cycle_id"] != action["cycle_id"]
        or cycle["registry"]["context"] != context
        or cycle["snapshot_sha256"] != prediction.data_snapshot_sha256
        or context["snapshot_sha256"] != prediction.data_snapshot_sha256
        or cycle["target_nav_date"] != intent.execution_date.isoformat()
        or _instant(cycle["deadline"]) != _instant(intent.deadline)
    ):
        raise ValueError("V3 cycle association unavailable")
    snapshot = Path(cycle["snapshot"]).resolve(strict=True)
    if hashlib.sha256(snapshot.read_bytes()).hexdigest() != prediction.data_snapshot_sha256:
        raise ValueError("V3 cycle snapshot changed")
    session.ledger.validate_forecast_dependencies([prediction])
    config = cycle["shadow_config"]
    rules = FundRules.model_validate(cycle["fund_rules"][intent.fund_code])
    if not config["enabled"] or rules != session.funds[intent.fund_code].rules:
        raise ValueError("V3 shadow configuration unavailable")
    if handoff_id is not None:
        cycle = {**cycle, "_v3_handoff_id": handoff_id}
    return action_proof, actual, prediction, cycle, snapshot, rules, config


def _horizon(session, prediction, intent, rules, config):
    """申请前核对唯一事前协议及基金预算、假设和可见时刻。"""
    now = _instant(session.clock())
    if now >= _instant(intent.deadline):
        return None
    events, _, _ = horizons._records(session, now)
    candidates = []
    for event in events.values():
        policy = horizons._policy(event["identity"]["policy"])
        if (
            intent.fund_code in policy.funds
            and _instant(policy.start_at) <= _instant(prediction.information_cutoff)
            and _instant(prediction.information_cutoff).astimezone(horizons._ZONE).date()
            <= policy.end_date
        ):
            candidates.append((event, policy))
    if len(candidates) != 1:
        return None
    event, policy = candidates[0]
    proof = horizons.read_protocol(session, event["record_id"])
    if (
        proof.get("status") != "ready"
        or proof["event"] != event
        or _instant(proof["final_sync_observation"]["observed_at"])
        >= _instant(prediction.information_cutoff)
        or event["identity"]["configuration"]["shadow_version"] != config["version"]
    ):
        return None
    fund = policy.funds[intent.fund_code]
    if fund.rules != rules:
        return None
    if intent.action == "buy":
        if Decimal(str(config["buy_amounts"].get(intent.fund_code))) != fund.buy_amount:
            return None
    else:
        assumption = config["sell_assumptions"].get(intent.fund_code)
        if not isinstance(assumption, dict):
            return None
        nav = assumption["nav_observation"]
        history = ledger_module._forecast_snapshot_history(session.ledger, prediction, now)
        rows = history[
            (history.fund_code == intent.fund_code) & (history.nav_date == prediction.base_nav_date)
        ]
        if len(rows) != 1:
            return None
        observed = rows.iloc[0]
        holding = fund.sell_holding
        confirmed = _offset(intent.execution_date, rules.confirmation_sessions, rules) - timedelta(
            days=holding.holding_days
        )
        with localcontext(ALLOCATION_CONTEXT):
            cost = Decimal(str(holding.units)) * Decimal(str(nav["nav"]))
        if (
            Decimal(str(assumption["units"])) != holding.units
            or Decimal(str(assumption["cost"])) != cost
            or assumption["confirm_date"] != confirmed.isoformat()
            or assumption["available_date"] != confirmed.isoformat()
            or assumption["nav_source"] != holding.nav_source
            or nav["fund_code"] != intent.fund_code
            or nav["nav_date"] != prediction.base_nav_date.isoformat()
            or Decimal(str(nav["nav"])) != Decimal(str(observed.unit_nav))
            or _instant(nav["observed_at"]) != _instant(observed.observed_at.to_pydatetime())
            or observed.source != holding.nav_source
            or not _close(prediction.base_nav_date)
            <= _instant(nav["observed_at"])
            <= _instant(prediction.information_cutoff)
        ):
            return None
    return proof


def _recover_existing(session, action_id):
    """按当前账户和影子回执核对既有订单；不恢复历史完成时间。"""
    path = session.root / "shadow.sqlite3"
    if path.is_symlink() or not path.is_file():
        return None
    actual = executor.inspect_existing_execution(session, action_id=action_id)
    if actual.get("status") != "observed":
        return None
    events, _, _ = rolling._records(session, _instant(session.clock()))
    matches = [event for event in events.values() if event["record_id"] == action_id]
    if len(matches) != 1:
        raise ValueError("V3 historical action unavailable")
    event = matches[0]
    intent = AdviceIntent.model_validate(actual["advice"]["intent"])
    with closing(
        sqlite3.connect(
            path.resolve().as_uri() + "?mode=rw", uri=True, timeout=30, isolation_level=None
        )
    ) as db:
        db.execute("BEGIN IMMEDIATE")
        try:
            if not db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='shadow_advice'"
            ).fetchone():
                db.rollback()
                return None
            rows = db.execute("SELECT id,payload,status,detail FROM shadow_advice").fetchall()
            for scenario, raw, status, detail in rows:
                payload = json.loads(raw)
                if payload.get("intent", {}).get("request_id") != intent.request_id:
                    continue
                proof_row = db.execute(
                    "SELECT payload_sha256,proof FROM shadow_advice_verified WHERE id=?",
                    (scenario,),
                ).fetchone()
                if not proof_row:
                    continue
                proof = json.loads(proof_row[1])
                if (
                    proof.get("origin") != "main_strategy_v3"
                    or proof.get("v3_action_id") != action_id
                ):
                    continue
                if (
                    proof["v3_action_event"] != event
                    or proof["v3_receipt"] != actual["receipt"]
                    or proof["original_advice"] != actual["advice"]
                    or payload["intent"] != intent.model_dump(mode="json")
                    or proof_row[0] != hashlib.sha256(raw.encode()).hexdigest()
                ):
                    raise ValueError("V3 historical shadow identity changed")
                store = type("StoreView", (), {"paper": session.paper})()
                found = shadow_advice.find_verified_order(
                    db,
                    store=store,
                    scenario_id=scenario,
                    payload=raw,
                    strategy_account="sentiment",
                    intent=intent,
                    scenario_version=payload["scenario_version"],
                    snapshot_sha256=payload["snapshot_sha256"],
                    method_id=payload["method_id"],
                    rules=FundRules.model_validate(payload["rules"]),
                    buy_amount=payload["buy_amount"],
                    sell_assumption=payload["sell_assumption"],
                )
                if not found:
                    db.rollback()
                    return None
                if status == "submitted" and detail != found:
                    raise ValueError("V3 shadow order identity conflict")
                if status != "submitted":
                    now = _instant(session.clock()).isoformat()
                    db.execute(
                        "UPDATE shadow_advice SET status='submitted',detail=?,updated_at=? WHERE id=?",
                        (found, now, scenario),
                    )
                    db.execute(
                        "INSERT INTO shadow_advice_events VALUES (?,'submitted',?,?)",
                        (scenario, found, now),
                    )
                db.commit()
                return {
                    "status": "submitted",
                    "scenario_id": scenario,
                    "detail": found,
                    "created": False,
                    "observed_at": _instant(session.clock()).isoformat(),
                    "historical_completion_authentication": "unknown",
                }
            db.rollback()
            return None
        except BaseException:
            db.rollback()
            raise


def prepare_v3(session, *, action_id):
    """从已登记 V3 建议创建影子场景，成功重试复用已有订单。"""
    with session.lock, session.ledger.lock:
        try:
            existing = _recover_existing(session, action_id)
            if existing is not None:
                return existing
            expired = _expired_observation(session, action_id)
            if expired is not None:
                if expired.get("skipped_hold") is True:
                    return {"status": "skipped_hold", "reason": "no_trade_advice"}
                return {"status": "expired", "reason": "deadline_passed", "observation": expired}
            action_proof, actual, prediction, cycle, snapshot, rules, config = _source(
                session, action_id
            )
        except (OSError, ValueError, KeyError, TypeError, AttributeError, sqlite3.Error) as exc:
            return {"status": "unknown", "reason": "v3_source_unavailable", "detail": str(exc)}
        intent = AdviceIntent.model_validate(actual["advice"]["intent"])
        if intent.action not in {"buy", "sell"}:
            return {"status": "skipped_hold", "reason": "no_trade_advice"}
        if _instant(session.clock()) >= _instant(intent.deadline):
            return {"status": "expired", "reason": "deadline_passed"}
        horizon = _horizon(session, prediction, intent, rules, config)
        if horizon is None:
            return {"status": "waiting", "reason": "matching_horizon_protocol_unavailable"}
        version = config["version"]
        scenario = scenario_identity("sentiment", intent.request_id, version)
        buy_amount = config["buy_amounts"].get(intent.fund_code)
        sell_assumption = config["sell_assumptions"].get(intent.fund_code)
        if intent.action == "buy" and buy_amount is None:
            raise ValueError("V3 shadow buy amount unavailable")
        if intent.action == "sell" and not isinstance(sell_assumption, dict):
            raise ValueError("V3 shadow sell assumption unavailable")
        payload = json.dumps(
            {
                "intent": intent.model_dump(mode="json"),
                "strategy_account": "sentiment",
                "method_id": prediction.method_id,
                "snapshot_path": str(snapshot),
                "snapshot_sha256": prediction.data_snapshot_sha256,
                "scenario_version": version,
                "rules": rules.model_dump(mode="json"),
                "buy_amount": str(buy_amount) if buy_amount is not None else None,
                "sell_assumption": sell_assumption,
            },
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        payload_sha = hashlib.sha256(payload.encode()).hexdigest()
        cycle = dict(cycle)
        handoff_id = cycle.pop("_v3_handoff_id", None)
        proof = {
            "origin": "main_strategy_v3",
            "v3_action_id": action_id,
            "v3_action_event": action_proof["event"],
            "v3_receipt": actual["receipt"],
            "horizon_protocol_id": horizon["event"]["record_id"],
            "cycle": cycle,
            "prediction": prediction.model_dump(mode="json"),
            "original_advice": actual["advice"],
            "evidence": shadow_advice._select_unique(
                session.ledger.records("evidence"), "evidence_id", set(prediction.evidence_ids)
            ),
        }
        if handoff_id is not None:
            proof["cycle_handoff_plan_id"] = handoff_id
        store = ShadowStore(session.root / "shadow.sqlite3", clock=session.clock)
        with closing(sqlite3.connect(store.path, timeout=30, isolation_level=None)) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS shadow_advice (id TEXT PRIMARY KEY, payload TEXT NOT NULL, status TEXT NOT NULL, detail TEXT, updated_at TEXT NOT NULL)"
                )
                db.execute(
                    "CREATE TABLE IF NOT EXISTS shadow_advice_events (id TEXT NOT NULL, status TEXT NOT NULL, detail TEXT, recorded_at TEXT NOT NULL)"
                )
                db.execute(
                    "CREATE TABLE IF NOT EXISTS shadow_advice_verified (id TEXT PRIMARY KEY, payload_sha256 TEXT NOT NULL, proof TEXT NOT NULL, verified_at TEXT NOT NULL)"
                )
                row = db.execute(
                    "SELECT payload,status,detail FROM shadow_advice WHERE id=?", (scenario,)
                ).fetchone()
                if row and row[0] != payload:
                    raise ValueError("V3 shadow scenario identity conflict")
                found = shadow_advice.find_verified_order(
                    db,
                    store=store,
                    scenario_id=scenario,
                    payload=payload,
                    strategy_account="sentiment",
                    intent=intent,
                    scenario_version=version,
                    snapshot_sha256=prediction.data_snapshot_sha256,
                    method_id=prediction.method_id,
                    rules=rules,
                    buy_amount=buy_amount,
                    sell_assumption=sell_assumption,
                )
                if found:
                    if row[1] != "submitted":
                        db.execute(
                            "UPDATE shadow_advice SET status='submitted',detail=?,updated_at=? WHERE id=?",
                            (found, _instant(session.clock()).isoformat(), scenario),
                        )
                    db.commit()
                    return {
                        "status": "submitted",
                        "scenario_id": scenario,
                        "detail": found,
                        "created": False,
                    }
                prior = db.execute(
                    "SELECT payload_sha256,proof FROM shadow_advice_verified WHERE id=?",
                    (scenario,),
                ).fetchone()
                try:
                    if prior:
                        previous = json.loads(prior[1])
                        proof["writer_source"] = previous.get("writer_source")
                        writer_identity.verify_writer(
                            session, proof["writer_source"], require_current_writer=True
                        )
                    else:
                        proof["writer_source"] = writer_identity.capture_writer(session)
                except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                    db.rollback()
                    return {
                        "status": "unknown",
                        "reason": "v3_writer_source_unavailable",
                        "detail": str(exc),
                    }
                now = _instant(session.clock())
                if now >= _instant(intent.deadline):
                    db.rollback()
                    return {"status": "expired", "scenario_id": scenario}
                encoded = json.dumps(proof, sort_keys=True, ensure_ascii=False, allow_nan=False)
                if prior and (prior[0] != payload_sha or json.loads(prior[1]) != proof):
                    raise ValueError("V3 shadow proof identity conflict")
                if not row:
                    db.execute(
                        "INSERT INTO shadow_advice VALUES (?,?,'prepared',NULL,?)",
                        (scenario, payload, now.isoformat()),
                    )
                    db.execute(
                        "INSERT INTO shadow_advice_events VALUES (?,'prepared',NULL,?)",
                        (scenario, now.isoformat()),
                    )
                if not prior:
                    db.execute(
                        "INSERT INTO shadow_advice_verified VALUES (?,?,?,?)",
                        (scenario, payload_sha, encoded, now.isoformat()),
                    )
                db.commit()
            except BaseException:
                db.rollback()
                raise
        common = dict(
            advice_id=intent.prediction_id,
            strategy_account="sentiment",
            advice_request_id=intent.request_id,
            scenario_version=version,
            snapshot_sha256=prediction.data_snapshot_sha256,
            method_id=prediction.method_id,
            fund_code=intent.fund_code,
            execution_date=intent.execution_date,
            cutoff=intent.deadline,
            rules=rules,
            probability=intent.probability,
        )
        order = (
            store.create_buy(scenario, amount=buy_amount, **common)
            if intent.action == "buy"
            else store.create_sell(scenario, **common, **sell_assumption)
        )
        with closing(sqlite3.connect(store.path, timeout=30, isolation_level=None)) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                actual_order = shadow_advice.find_verified_order(
                    db,
                    store=store,
                    scenario_id=scenario,
                    payload=payload,
                    strategy_account="sentiment",
                    intent=intent,
                    scenario_version=version,
                    snapshot_sha256=prediction.data_snapshot_sha256,
                    method_id=prediction.method_id,
                    rules=rules,
                    buy_amount=buy_amount,
                    sell_assumption=sell_assumption,
                )
                if actual_order != order["order_id"]:
                    raise ValueError("V3 shadow order association changed")
                now = _instant(session.clock()).isoformat()
                db.execute(
                    "UPDATE shadow_advice SET status='submitted',detail=?,updated_at=? WHERE id=?",
                    (actual_order, now, scenario),
                )
                db.execute(
                    "INSERT INTO shadow_advice_events VALUES (?,'submitted',?,?)",
                    (scenario, actual_order, now),
                )
                db.commit()
            except BaseException:
                db.rollback()
                raise
        return {
            "status": "submitted",
            "scenario_id": scenario,
            "detail": actual_order,
            "created": True,
        }
