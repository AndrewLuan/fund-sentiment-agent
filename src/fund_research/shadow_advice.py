"""将冻结的建议适配为独立影子库中的场景准备和结果。

find_verified_order 只读核验场景、持仓、请求与订单关联；prepare 接收 AdviceIntent、可信策略账户和方法、周期快照路径及其 SHA256、规则和
显式资金或持仓假设。它先核验文件字节，再在影子 SQLite 记录冻结输入及结果，
复用 ShadowStore 的稳定身份；提供 LiveSession 时核对冻结周期、已登记预测及依赖。
基线预测沿用周期截止时间；舆情预测复用输入包、预测意图和建议完成回执，
核验其独立截止时间、账户、基金及建议身份后创建场景。冻结链写后顺序采用受控
本机时钟，独立时间与来源认证保持未知。证据不足保持待核验状态；重复调用核对冻结输入，
hold、关停、过期和缺少卖出假设均有明确状态。本模块不访问主账户或接入调度；
调用者负责认证建议、周期内容和策略身份的对应关系。
"""

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from .context_adjustment import validate_adjustment
from .models import Forecast, Method
from .paper import AdviceIntent, FundRules, _instant
from .shadow import scenario_identity


def _snapshot_method_closure(method_ids, sentiment_snapshots, methods):
    """将舆情快照的标注、特征方法加入方法闭包；缺少定义时拒绝。"""
    result = set(method_ids)
    for snapshot in sentiment_snapshots:
        manifest = snapshot["result"]["manifest"]
        for name in ("annotation_method_id", "feature_method_id"):
            reference = manifest.get(name)
            if not reference or reference not in methods:
                raise ValueError(f"missing snapshot method: {name}")
            result.add(reference)
    return result


def _select_unique(records, key, requested):
    """按身份严格提取引用；缺失或重复的引用均拒绝。"""
    selected = [row for row in records if row[key] in requested]
    identities = [row[key] for row in selected]
    if len(identities) != len(set(identities)) or set(identities) != set(requested):
        raise ValueError(f"missing or duplicate referenced {key}")
    return selected


def find_verified_order(
    db,
    *,
    store,
    scenario_id,
    payload,
    strategy_account,
    intent,
    scenario_version,
    snapshot_sha256,
    method_id,
    rules,
    buy_amount,
    sell_assumption,
):
    verified = db.execute(
        "SELECT payload_sha256, verified_at FROM shadow_advice_verified WHERE id=?",
        (scenario_id,),
    ).fetchone()
    request = db.execute(
        "SELECT order_id FROM requests WHERE account=? AND request=?",
        (scenario_id, scenario_id),
    ).fetchone()
    if not request:
        return None
    if not verified or verified[0] != hashlib.sha256(payload.encode()).hexdigest():
        raise ValueError("order lacks verified preparation")
    scenario = db.execute("SELECT payload FROM scenarios WHERE id=?", (scenario_id,)).fetchone()
    if not scenario:
        raise ValueError("order lacks scenario")
    saved = json.loads(scenario[0])
    identity = saved.get("identity", {})
    if identity != dict(
        strategy_account=strategy_account,
        advice_request_id=intent.request_id,
        scenario_version=scenario_version,
        snapshot_sha256=snapshot_sha256,
        method_id=method_id,
    ):
        raise ValueError("order scenario identity mismatch")
    if (
        saved.get("advice_id") != intent.prediction_id
        or saved.get("fund_code") != intent.fund_code
        or saved.get("execution_date") != intent.execution_date.isoformat()
        or _instant(saved.get("cutoff")) != _instant(intent.deadline)
        or saved.get("probability") != intent.probability
        or saved.get("rules") != rules.model_dump(mode="json")
    ):
        raise ValueError("order scenario assumptions mismatch")
    if intent.action == "buy" and saved.get("amount") != str(buy_amount):
        raise ValueError("buy scenario amount mismatch")
    if intent.action == "sell":
        if (
            saved.get("action") != "sell"
            or saved.get("initial", {}).get("initial_holding_id") != scenario_id
        ):
            raise ValueError("sell scenario initial identity mismatch")
        if saved.get("distribution_mode") != sell_assumption.get("distribution_mode"):
            raise ValueError("distribution mode mismatch")
        initial = saved.get("initial", {})
        for key in ("units", "cost", "confirm_date", "available_date", "nav_source"):
            if str(initial.get(key)) != str(sell_assumption[key]):
                raise ValueError("initial holding assumptions mismatch")
        nav = sell_assumption["nav_observation"]
        if (
            nav.get("fund_code") != intent.fund_code
            or initial.get("fund_code") != intent.fund_code
            or initial.get("nav") != str(nav["nav"])
            or initial.get("nav_date") != str(nav["nav_date"])
            or _instant(initial.get("observed_at")) != _instant(nav["observed_at"])
        ):
            raise ValueError("initial holding NAV mismatch")
    state = store.paper._load(db, scenario_id)
    matches = [o for o in state["orders"] if o["order_id"] == request[0]]
    if len(matches) != 1:
        raise ValueError("order identity mismatch")
    order = matches[0]
    if (
        _instant(order["submitted_at"]) < _instant(verified[1])
        or _instant(order["submitted_at"]) > _instant(intent.deadline)
        or order["fund_code"] != intent.fund_code
        or order["side"] != intent.action
        or order["prediction_id"] != intent.prediction_id
        or order["execution_date"] != intent.execution_date.isoformat()
        or order["rules"] != rules.model_dump(mode="json")
        or (intent.action == "buy" and order["amount"] != str(buy_amount))
        or (intent.action == "sell" and order["units"] != str(sell_assumption["units"]))
    ):
        raise ValueError("order does not match verified preparation")
    return order["order_id"]


def _prepare_locked(
    store,
    *,
    intent,
    strategy_account,
    method_id,
    snapshot_path,
    snapshot_sha256,
    rules,
    scenario_version="1",
    buy_amount=None,
    sell_assumption=None,
    missing_decision_id=None,
    live_session=None,
):
    """记录冻结意图并返回影子提交状态；中断后的同参数调用可恢复。"""
    intent = AdviceIntent.model_validate(intent)
    rules = FundRules.model_validate(rules)
    if not isinstance(method_id, str) or not method_id.strip():
        raise ValueError("trusted method identity required")
    if not isinstance(snapshot_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", snapshot_sha256):
        raise ValueError("invalid snapshot sha256")
    if missing_decision_id is not None and (
        not isinstance(missing_decision_id, str)
        or not re.fullmatch(r"[0-9a-f]{64}", missing_decision_id)
    ):
        raise ValueError("invalid missing-evidence decision identity")
    path = Path(snapshot_path).resolve(strict=False)
    scenario_id = scenario_identity(strategy_account, intent.request_id, scenario_version)
    payload = json.dumps(
        dict(
            intent=intent.model_dump(mode="json"),
            strategy_account=strategy_account,
            method_id=method_id,
            snapshot_path=str(path),
            snapshot_sha256=snapshot_sha256,
            scenario_version=scenario_version,
            rules=rules.model_dump(mode="json"),
            buy_amount=str(buy_amount) if buy_amount is not None else None,
            sell_assumption=sell_assumption,
            **(
                {"missing_decision_id": missing_decision_id}
                if missing_decision_id is not None
                else {}
            ),
        ),
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    )
    with closing(sqlite3.connect(store.path, timeout=30, isolation_level=None)) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS shadow_advice (id TEXT PRIMARY KEY, payload TEXT NOT NULL, status TEXT NOT NULL, detail TEXT, updated_at TEXT NOT NULL)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS shadow_advice_events (id TEXT NOT NULL, status TEXT NOT NULL, detail TEXT, recorded_at TEXT NOT NULL)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS shadow_advice_verified (id TEXT PRIMARY KEY, payload_sha256 TEXT NOT NULL, proof TEXT NOT NULL, verified_at TEXT NOT NULL)"
        )
        now = _instant(store.clock())
        row = db.execute(
            "SELECT payload, status, detail FROM shadow_advice WHERE id=?", (scenario_id,)
        ).fetchone()
        if row and row[0] != payload:
            raise ValueError("shadow advice identity reused with different inputs")
        if row is None:
            db.execute(
                "INSERT INTO shadow_advice VALUES (?, ?, 'prepared', NULL, ?)",
                (scenario_id, payload, now.isoformat()),
            )
            db.execute(
                "INSERT INTO shadow_advice_events VALUES (?, 'prepared', NULL, ?)",
                (scenario_id, now.isoformat()),
            )
        db.commit()

    def finish(status, detail=None):
        with closing(sqlite3.connect(store.path, timeout=30, isolation_level=None)) as db:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute(
                "SELECT status, detail FROM shadow_advice WHERE id=?", (scenario_id,)
            ).fetchone()
            order_id = find_verified_order(
                db,
                store=store,
                scenario_id=scenario_id,
                payload=payload,
                strategy_account=strategy_account,
                intent=intent,
                scenario_version=scenario_version,
                snapshot_sha256=snapshot_sha256,
                method_id=method_id,
                rules=rules,
                buy_amount=buy_amount,
                sell_assumption=sell_assumption,
            )
            if order_id is not None:
                status, detail = "submitted", order_id
            elif (
                intent.action in ("buy", "sell")
                and status in ("dependency_verification_pending", "failed", "expired")
                and _instant(store.clock()) > _instant(intent.deadline)
            ):
                status = "expired"
            if prior[0] == "submitted":
                if status != "submitted" or detail != prior[1]:
                    raise ValueError("submitted outcome conflicts with order")
                db.commit()
                return dict(scenario_id=scenario_id, status=prior[0], detail=prior[1])
            if prior == (status, detail):
                db.commit()
                return dict(scenario_id=scenario_id, status=status, detail=detail)
            timestamp = _instant(store.clock()).isoformat()
            db.execute(
                "UPDATE shadow_advice SET status=?, detail=?, updated_at=? WHERE id=?",
                (status, detail, timestamp, scenario_id),
            )
            db.execute(
                "INSERT INTO shadow_advice_events VALUES (?, ?, ?, ?)",
                (scenario_id, status, detail, timestamp),
            )
            db.commit()
        return dict(scenario_id=scenario_id, status=status, detail=detail)

    with closing(sqlite3.connect(store.path, timeout=30, isolation_level=None)) as db:
        db.execute("BEGIN IMMEDIATE")
        existing = find_verified_order(
            db,
            store=store,
            scenario_id=scenario_id,
            payload=payload,
            strategy_account=strategy_account,
            intent=intent,
            scenario_version=scenario_version,
            snapshot_sha256=snapshot_sha256,
            method_id=method_id,
            rules=rules,
            buy_amount=buy_amount,
            sell_assumption=sell_assumption,
        )
        db.commit()
    if existing is not None:
        return finish("submitted", existing)
    try:
        snapshot_bytes = path.read_bytes()
    except OSError as exc:
        return finish(
            "dependency_verification_pending", f"snapshot unavailable: {type(exc).__name__}: {exc}"
        )
    if hashlib.sha256(snapshot_bytes).hexdigest() != snapshot_sha256:
        return finish("dependency_verification_pending", "snapshot sha256 mismatch")
    if intent.action == "hold":
        return finish("skipped_hold")
    if intent.action == "sell" and sell_assumption is None:
        return finish("missing_sell_assumption")
    if intent.action == "buy" and buy_amount is None:
        return finish("missing_buy_amount")
    if _instant(store.clock()) > _instant(intent.deadline):
        return finish("expired")
    if not (rules.subscription_allowed if intent.action == "buy" else rules.redemption_allowed):
        return finish("fund_closed")
    if live_session is None:
        return finish("dependency_verification_pending")
    try:
        with live_session.ledger.lock:
            if rules != FundRules.model_validate(live_session.funds[intent.fund_code].rules):
                raise ValueError("fund rules do not match configured cycle")
            cycle = json.loads((live_session.root / "cycle-latest.json").read_bytes())
            if (
                Path(cycle["snapshot"]).resolve() != path
                or cycle["snapshot_sha256"] != snapshot_sha256
            ):
                raise ValueError("cycle snapshot identity mismatch")
            if cycle.get("baseline_status", "ready") != "ready":
                raise ValueError("cycle baseline incomplete")
            live_session._check_partial_baseline(cycle, snapshot_sha256)
            baselines = live_session._baseline_predictions(cycle, snapshot_sha256)
            live_session.ledger.validate_forecast_dependencies(baselines)
            raw = [
                p
                for p in live_session.ledger.records("predictions")
                if p["prediction_id"] == intent.prediction_id
            ]
            if len(raw) != 1:
                raise ValueError("prediction identity unavailable")
            prediction = Forecast.model_validate(raw[0])
            method_rows = live_session.ledger.records("methods")
            if len({m["method_id"] for m in method_rows}) != len(method_rows):
                raise ValueError("duplicate method identity")
            methods = {m["method_id"]: Method.model_validate(m) for m in method_rows}
            if (
                prediction.method_id != method_id
                or prediction.fund_code != intent.fund_code
                or prediction.target_nav_date != intent.execution_date
                or prediction.deadline != intent.deadline
                or prediction.p_up != intent.probability
                or str(prediction.base_nav_date) != cycle["base_nav_date"]
                or str(prediction.target_nav_date) != cycle["target_nav_date"]
                or prediction.deadline != _instant(cycle["deadline"])
                or prediction.data_snapshot_sha256 != snapshot_sha256
                or prediction.mode != "forward"
                or prediction.late
                or prediction.issued_at > prediction.deadline
                or prediction.issued_at > _instant(store.clock())
            ):
                raise ValueError("prediction does not match frozen cycle and advice")
            live_session.ledger.validate_forecast_dependencies([prediction])
            baseline = method_id == cycle["frequency_method_id"]
            advice_freeze = None
            missing_proof = None
            if baseline:
                if prediction.information_cutoff != _instant(cycle["information_cutoff"]):
                    raise ValueError("baseline prediction cutoff or account mismatch")
                if strategy_account == "sentiment" and missing_decision_id is not None:
                    from . import sentiment_missing_apply as missing_apply
                    from . import sentiment_missing_decision as missing

                    decision = missing.read_missing_decision(live_session, missing_decision_id)
                    if decision.get("status") != "recorded":
                        raise ValueError("missing-evidence decision unavailable")
                    identity = decision["event"]["identity"]
                    if (
                        identity["cycle_id"] != cycle.get("registry", {}).get("cycle_id")
                        or identity["mode"] != "baseline"
                        or identity["baseline_prediction"] != prediction.model_dump(mode="json")
                        or missing_apply._advice(identity) != intent.model_dump(mode="json")
                        or identity["sentiment_success_eligible"] is not False
                        or _instant(decision["final_sync_observation"]["observed_at"])
                        >= _instant(store.clock())
                    ):
                        raise ValueError("missing-evidence decision identity or timing unavailable")
                    missing_proof = {
                        "event": decision["event"],
                        "observation": decision["observation"],
                        "final": decision["final"],
                        "final_sync_observation": decision["final_sync_observation"],
                        "evidence_status": "missing_for_current_round",
                        "sentiment_success_eligible": False,
                    }
                elif strategy_account != "frequency" or missing_decision_id is not None:
                    raise ValueError("baseline prediction cutoff or account mismatch")
            else:
                if missing_decision_id is not None:
                    raise ValueError("missing-evidence decision requires baseline")
                if not prediction.evidence_ids:
                    raise ValueError("sentiment forecast requires evidence")
                if strategy_account != "sentiment":
                    raise ValueError("sentiment account mismatch")
                validate_adjustment(prediction, methods=methods, baselines=baselines)
                from . import sentiment_advice_freeze as freezes

                events, _, _ = freezes._records(live_session.ledger, _instant(store.clock()))
                candidates = [
                    event
                    for event in events.values()
                    if event["prediction_id"] == prediction.prediction_id
                    and event["cycle_id"] == cycle.get("registry", {}).get("cycle_id")
                ]
                if len(candidates) != 1:
                    raise ValueError("sentiment advice freeze unavailable or ambiguous")
                advice_freeze = freezes.read_advice_freeze(
                    live_session.ledger, live_session.paper, candidates[0]["freeze_id"]
                )
                if (
                    advice_freeze.get("provisional_execution_eligibility")
                    != "provisional_under_controlled_clock"
                    or advice_freeze.get("advice") != intent
                    or _instant(advice_freeze["completion_receipt"]["observed_at"])
                    >= _instant(store.clock())
                ):
                    raise ValueError("sentiment advice freeze identity or timing unavailable")
            with closing(live_session.paper._connect()) as db:
                state = live_session.paper._load(db, strategy_account)
            found = [
                a
                for a in state.get("advices", [])
                if a["intent"]["request_id"] == intent.request_id
            ]
            if len(found) != 1 or AdviceIntent.model_validate(found[0]["intent"]) != intent:
                raise ValueError("frozen strategy advice unavailable")
            thresholds = (
                live_session._cycle_strategy_thresholds(cycle)
                if missing_proof is not None
                else {
                    "buy_threshold": live_session.settings.buy_threshold,
                    "sell_threshold": live_session.settings.sell_threshold,
                }
            )
            expected = (
                "buy"
                if prediction.p_up >= thresholds["buy_threshold"]
                else "sell"
                if prediction.p_up <= thresholds["sell_threshold"]
                else "hold"
            )
            if intent.action != expected:
                raise ValueError("advice action does not match strategy thresholds")
            if hashlib.sha256(path.read_bytes()).hexdigest() != snapshot_sha256:
                raise ValueError("snapshot changed during validation")
            used_predictions = [prediction, *baselines]
            for p in used_predictions:
                if len(p.evidence_ids) != len(set(p.evidence_ids)) or len(
                    p.sentiment_snapshot_ids
                ) != len(set(p.sentiment_snapshot_ids)):
                    raise ValueError("duplicate prediction dependency reference")
            evidence_ids = {eid for p in used_predictions for eid in p.evidence_ids}
            method_ids = {p.method_id for p in used_predictions}
            snapshot_ids = {sid for p in used_predictions for sid in p.sentiment_snapshot_ids}
            _select_unique(
                live_session.ledger.records("sentiment_snapshots"), "snapshot_id", snapshot_ids
            )
            sentiment_snapshots = [
                live_session.ledger.sentiment_snapshot(sid) for sid in sorted(snapshot_ids)
            ]
            _select_unique(
                live_session.ledger.records("predictions"),
                "prediction_id",
                {p.prediction_id for p in used_predictions},
            )
            method_ids = _snapshot_method_closure(method_ids, sentiment_snapshots, methods)
            for snap in sentiment_snapshots:
                ids = snap["result"]["manifest"].get("annotation_ids", [])
                if len(ids) != len(set(ids)):
                    raise ValueError("duplicate snapshot annotation reference")
            annotation_ids = {
                aid
                for snap in sentiment_snapshots
                for aid in snap["result"]["manifest"].get("annotation_ids", [])
            }
            annotations = _select_unique(
                live_session.ledger.records("annotations"), "annotation_id", annotation_ids
            )
            evidence = _select_unique(
                live_session.ledger.records("evidence"), "evidence_id", evidence_ids
            )
            _select_unique(method_rows, "method_id", method_ids)
            proof = json.dumps(
                dict(
                    cycle=cycle,
                    prediction=prediction.model_dump(mode="json"),
                    baselines=[p.model_dump(mode="json") for p in baselines],
                    methods={k: methods[k].model_dump(mode="json") for k in sorted(method_ids)},
                    evidence=evidence,
                    sentiment_snapshots=sentiment_snapshots,
                    annotations=annotations,
                    original_advice=found[0],
                    sentiment_advice_freeze=(
                        {
                            "event": advice_freeze["event"],
                            "completion": advice_freeze["completion"],
                            "completion_receipt": advice_freeze["completion_receipt"],
                        }
                        if advice_freeze is not None
                        else None
                    ),
                    settings=dict(
                        buy_threshold=thresholds["buy_threshold"],
                        sell_threshold=thresholds["sell_threshold"],
                    ),
                    **({"missing_decision": missing_proof} if missing_proof is not None else {}),
                ),
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
    except Exception as exc:
        return finish("dependency_verification_pending", f"{type(exc).__name__}: {exc}")
    with closing(sqlite3.connect(store.path, timeout=30, isolation_level=None)) as db:
        db.execute("BEGIN IMMEDIATE")
        already = db.execute(
            "SELECT payload_sha256 FROM shadow_advice_verified WHERE id=?", (scenario_id,)
        ).fetchone()
        request = db.execute(
            "SELECT order_id FROM requests WHERE account=? AND request=?",
            (scenario_id, scenario_id),
        ).fetchone()
        if request and not already:
            raise ValueError("order predates verified preparation")
        if not already:
            now = _instant(store.clock())
            if now > _instant(intent.deadline):
                db.commit()
                return finish("expired")
            db.execute(
                "INSERT INTO shadow_advice_verified VALUES (?, ?, ?, ?)",
                (scenario_id, hashlib.sha256(payload.encode()).hexdigest(), proof, now.isoformat()),
            )
        db.commit()
    common = dict(
        advice_id=intent.prediction_id,
        strategy_account=strategy_account,
        advice_request_id=intent.request_id,
        scenario_version=scenario_version,
        snapshot_sha256=snapshot_sha256,
        method_id=method_id,
        fund_code=intent.fund_code,
        execution_date=intent.execution_date,
        cutoff=intent.deadline,
        rules=rules,
        probability=intent.probability,
    )
    try:
        order = (
            store.create_buy(scenario_id, amount=buy_amount, **common)
            if intent.action == "buy"
            else store.create_sell(scenario_id, **common, **sell_assumption)
        )
    except Exception as exc:
        if isinstance(exc, ValueError) and _instant(store.clock()) > _instant(intent.deadline):
            return finish("expired", str(exc))
        outcome = finish("failed", f"{type(exc).__name__}: {exc}")
        if outcome["status"] == "submitted":
            return outcome
        raise
    return finish("submitted", order["order_id"])


def prepare(store, *, live_session=None, **kwargs):
    """持有周期锁完成准入及影子事务；未提供会话时仅准备待核验记录。"""
    if live_session is None:
        return _prepare_locked(store, live_session=None, **kwargs)
    with live_session.lock:
        decision_id = kwargs.get("missing_decision_id")
        if decision_id is not None and _instant(store.clock()) <= _instant(
            AdviceIntent.model_validate(kwargs["intent"]).deadline
        ):
            from . import sentiment_missing_apply as missing_apply
            from . import sentiment_missing_decision as missing
            from . import sentiment_missing_policy as missing_policy

            with live_session.ledger.lock:
                decision = missing.read_missing_decision(live_session, decision_id)
                if decision.get("status") != "recorded":
                    raise ValueError("missing-evidence decision unavailable")
                identity = decision["event"]["identity"]
                advice = missing_apply._advice(identity)
                if AdviceIntent.model_validate(kwargs["intent"]).model_dump(mode="json") != advice:
                    raise ValueError("missing-evidence advice mismatch")
                cycle, _, _ = missing._cycle_baseline(
                    live_session, identity["cycle_id"], identity["fund_code"]
                )
                policy = missing_policy.read_missing_policy(live_session, identity["policy_id"])
                if policy.get("status") != "registered":
                    raise ValueError("missing-evidence policy unavailable")
                return missing_apply._transaction(
                    live_session,
                    decision,
                    cycle,
                    advice,
                    policy["event"]["identity"]["dependencies"],
                    lambda db: _prepare_locked(store, live_session=live_session, **kwargs),
                )
        return _prepare_locked(store, live_session=live_session, **kwargs)
