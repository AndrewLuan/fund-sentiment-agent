# 功能概述：将已冻结缺证回退映射到既有 sentiment 模拟账户。
# 主要职责：apply_missing_decision 复核政策、基线、采集、账户与截止后记录建议，
# 并通过 LiveSession 既有订单流程提交或恢复同一请求；_transaction 保护写事务。
# 代码库关系：复用 sentiment_missing_decision、forward_cycle_registry、PaperStore
# 和 live._orders；不创建新的预测或舆情证据，默认只服务本地模拟账户。
# 输入输出与副作用：写既有模拟账户和报告；同基金目标日共享请求身份，失败与截止后
# 未确定状态保持未知。文件与时钟真实性按项目本地锁及既有证明边界解释。

from contextlib import closing

from . import forward_cycle_registry as cycles
from . import paired_portfolio_protocol as directories
from . import sentiment_input_registry as inputs
from . import sentiment_missing_decision as missing
from . import sentiment_missing_policy as policies
from .models import Forecast
from .paper import AdviceIntent, _instant


def _advice(identity):
    baseline = Forecast.model_validate(identity["baseline_prediction"])
    return AdviceIntent.model_validate(
        {
            "request_id": f"sentiment:{identity['fund_code']}:{identity['target_date']}",
            "fund_code": identity["fund_code"],
            "prediction_id": baseline.prediction_id,
            "execution_date": identity["target_date"],
            "deadline": identity["decision"]["deadline"],
            "probability": float(baseline.p_up),
            "action": identity["action"],
        }
    ).model_dump(mode="json")


def _verify_locked(session, db, decision, cycle, advice, dependencies):
    identity = decision["event"]["identity"]
    context, fund, target = cycle["context"], identity["fund_code"], identity["target_date"]
    now = _instant(session.clock())
    if session.settings.enabled is not True or now > _instant(advice["deadline"]):
        raise ValueError("missing-evidence application unavailable or expired")
    if now <= _instant(decision["final_sync_observation"]["observed_at"]):
        raise ValueError("missing-evidence decision observation order unavailable")
    if _advice(identity) != advice:
        raise ValueError("missing-evidence advice differs from frozen decision")
    policy_events, policy_observations, policy_finals = policies._all(session.ledger, now)
    matches = [
        item for item in policy_events.values() if item["record_id"] == identity["policy_id"]
    ]
    if len(matches) != 1:
        raise ValueError("missing-evidence policy unavailable")
    policy_event = matches[0]
    policy_final = policy_finals.get(policy_event["event_id"])
    if (
        policy_event["event_id"] not in policy_observations
        or policy_final is None
        or policy_event["event_sha256"] != identity["policy_event_sha256"]
        or policy_final["final_sha256"] != identity["policy_final_sha256"]
        or policy_event["identity"]["dependencies"] != dependencies
        or policy_event["identity"]["spec"]["action"] != identity["mode"]
    ):
        raise ValueError("missing-evidence policy proof changed")
    policy_sync = [
        item
        for item in session.ledger._read(policies._FINALS + "_sync_observations")
        if item["event_id"] == policy_event["event_id"]
    ]
    if (
        len(policy_sync) != 1
        or policy_sync[0]["sync_observation_sha256"] != identity["policy_final_sync_sha256"]
    ):
        raise ValueError("missing-evidence policy observation changed")
    if policies._current(session, db) != dependencies:
        raise ValueError("missing-evidence policy dependencies changed")
    if missing._decision_source() != identity["decision_source_sha256"]:
        raise ValueError("missing-evidence decision source changed")
    if cycles._paper_guard(session.paper, db) != cycle["event"]["guard"]:
        raise ValueError("cycle paper identity changed")
    checked_cycle, _, baseline = missing._cycle_baseline(session, identity["cycle_id"], fund)
    if (
        checked_cycle != cycle
        or baseline.model_dump(mode="json") != identity["baseline_prediction"]
    ):
        raise ValueError("missing-evidence baseline or cycle changed")
    cycles._verify_v2_accounts(
        session.ledger, session.paper, db, cycles._cycle_context(context), cycle["event"]["guard"]
    )
    cycles._validate_requests_orders(db, session.paper, cycle["event"]["guard"]["account_ids"])
    missing.assert_no_competing_decision(
        session.ledger, fund, target, allowed_id=decision["event"]["record_id"]
    )
    records, observations, finals = missing.proofs._records(
        session.ledger, now, missing._EVENTS, missing._OBSERVATIONS, missing._FINALS
    )
    event_id = decision["event"]["event_id"]
    if (
        records.get(event_id) != decision["event"]
        or observations.get(event_id) != decision["observation"]
        or finals.get(event_id) != decision["final"]
    ):
        raise ValueError("missing-evidence decision proof changed")
    decision_sync = [
        item
        for item in session.ledger._read(missing._FINALS + "_sync_observations")
        if item["event_id"] == event_id
    ]
    if decision_sync != [decision["final_sync_observation"]]:
        raise ValueError("missing-evidence decision observation changed")
    expected_action = (
        missing.actions.nav_intent(baseline.p_up, **context["thresholds"])
        if policy_event["identity"]["spec"]["action"] == "baseline"
        else "hold"
    )
    if identity["action"] != expected_action or identity["sentiment_success_eligible"] is not False:
        raise ValueError("missing-evidence action or label changed")
    if any(
        event["cycle_id"] == identity["cycle_id"] and event["fund_code"] == fund
        for event in inputs._registry(session.ledger, now)[0].values()
    ):
        raise ValueError("sentiment input already exists")
    for row in session.ledger._read("predictions"):
        prediction = Forecast.model_validate(row)
        if (
            prediction.mode == "forward"
            and prediction.fund_code == fund
            and prediction.target_nav_date.isoformat() == target
            and prediction.method_id != context["method_id"]
        ):
            raise ValueError("sentiment forecast already exists")
    state = session.paper._load(db, "sentiment")
    matching = [
        item
        for item in state.get("advices", [])
        if item["intent"]["fund_code"] == fund and item["intent"]["execution_date"] == target
    ]
    if len(matching) > 1 or (matching and matching[0]["intent"] != advice):
        raise ValueError("conflicting sentiment advice")
    orders = [
        item
        for item in state["orders"]
        if item["fund_code"] == fund and item["execution_date"] == target
    ]
    if orders:
        row = db.execute(
            "SELECT order_id FROM requests WHERE account=? AND request=?",
            ("sentiment", advice["request_id"]),
        ).fetchone()
        if (
            len(orders) != 1
            or row is None
            or row[0] != orders[0]["order_id"]
            or orders[0]["prediction_id"] != advice["prediction_id"]
            or orders[0]["side"] != advice["action"]
        ):
            raise ValueError("conflicting sentiment order")
    missing._verify_collection(session, cycle, identity)
    return state


def _transaction(session, decision, cycle, advice, dependencies, operation):
    with closing(session.paper._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        try:
            _verify_locked(session, db, decision, cycle, advice, dependencies)
            result = operation(db)
            _verify_locked(session, db, decision, cycle, advice, dependencies)
            db.commit()
            return result
        except BaseException:
            db.rollback()
            raise


def _reconcile_expired_order(session, decision, advice):
    """在真实当前时刻恢复既有订单关联；身份不足时保留原状态。"""
    with closing(session.paper._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        try:
            state = session.paper._load(db, "sentiment")
            matches = [
                row
                for row in state.get("advices", [])
                if row.get("intent", {}).get("request_id") == advice["request_id"]
            ]
            request = db.execute(
                "SELECT order_id FROM requests WHERE account=? AND request=?",
                ("sentiment", advice["request_id"]),
            ).fetchone()
            if request is None:
                db.rollback()
                return None
            orders = [row for row in state.get("orders", []) if row["order_id"] == request[0]]
            if len(matches) != 1 or matches[0]["intent"] != advice or len(orders) != 1:
                raise ValueError("existing fallback order or advice unavailable")
            order, row = orders[0], matches[0]
            if not (
                _instant(decision["final_sync_observation"]["observed_at"])
                < _instant(row["recorded_at"])
                <= _instant(order["submitted_at"])
                <= _instant(advice["deadline"])
            ):
                raise ValueError("existing fallback order timing unavailable")
            session.paper._resolve_advice_tx(
                db,
                "sentiment",
                advice["request_id"],
                status="submitted",
                reason="order_submitted",
                order_id=order["order_id"],
            )
            db.commit()
            return order
        except BaseException:
            db.rollback()
            raise


def apply_missing_decision(session, decision_id):
    """执行或恢复一条已冻结缺证决策，返回实际建议与模拟订单状态。"""
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        decision = missing.read_missing_decision(session, decision_id)
        if decision.get("status") != "recorded":
            return {"status": "unknown", "reason": "missing_decision_unavailable"}
        identity = decision["event"]["identity"]
        advice = _advice(identity)
        now = _instant(session.clock())
        if now > _instant(advice["deadline"]):
            return {
                "status": "expired",
                "reason": "deadline_passed_reconcile_existing_only",
                "request_id": advice["request_id"],
                "order": _reconcile_expired_order(session, decision, advice),
            }
        cycle, manifest, baseline = missing._cycle_baseline(
            session, identity["cycle_id"], identity["fund_code"]
        )
        policy_proof = policies.read_missing_policy(session, identity["policy_id"])
        if policy_proof.get("status") != "registered":
            return {"status": "unknown", "reason": "missing_policy_unavailable"}
        # 每个事务内使用冻结政策，避免持有账户写锁时重复打开写事务。
        dependencies = policy_proof["event"]["identity"]["dependencies"]
        recorded = _transaction(
            session,
            decision,
            cycle,
            advice,
            dependencies,
            lambda db: session.paper._record_advice_batch_tx(db, "sentiment", [advice]),
        )
        proven = {key: {**value, "freeze": decision} for key, value in recorded.items()}
        _, history = session._cycle_history(manifest)
        session._orders(
            "sentiment",
            [baseline],
            history,
            baseline.target_nav_date,
            baseline.deadline,
            only_selected=True,
            thresholds=cycle["context"]["thresholds"],
            proven_advice=proven,
            missing_context=dict(
                decision=decision, cycle=cycle, advice=advice, dependencies=dependencies
            ),
        )
        session._run_shadow(
            manifest,
            "sentiment",
            baseline.method_id,
            fund_code=identity["fund_code"],
            missing_decision_id=decision_id,
        )
        check()
        report = session.write_report(history)
        with closing(session.paper._connect()) as db:
            state = session.paper._load(db, "sentiment")
            row = next(
                item
                for item in state["advices"]
                if item["intent"]["request_id"] == advice["request_id"]
            )
        return {
            "status": row["status"],
            "decision_id": decision_id,
            "advice": row,
            "report": report,
            "scope": "local_simulation",
            "evidence_status": "missing_for_current_round",
            "sentiment_success_eligible": False,
        }
