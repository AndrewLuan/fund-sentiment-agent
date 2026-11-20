# 功能概述：使用实际冻结证明复核前向模拟交易的 workflow 关联。
# 主要职责：在项目锁、账本锁和 SQLite 只读快照内逐笔验证周期、预测及建议证明。
# 代码库关系：复用 workflow_trade_audit 的交易分配核验和现有冻结模块的读取校验；
# 建议读取直接使用无写入的内部核验入口，避免历史查询触发过期观察登记。
# 输入输出与副作用：仅读取既有账本和账户；申请清单与订单的写后时序仍属当前内容声明，
# 来源真实性、公司行为覆盖、现金总额及历史本金认证保持未知，正式提醒保持关闭。

import json
import math
import sqlite3
from contextlib import closing

from . import forward_cycle_registry as cycles
from . import paired_portfolio_protocol as directories
from . import sentiment_advice_freeze as advice_freeze
from . import sentiment_forecast_intent as forecasts
from . import sentiment_input_registry as inputs
from .bosera_discovery import _invalid_constant, _unique_object
from .ledger import _forecast_snapshot_history
from .paper import AdviceIntent, _instant
from .sentiment_timing_score import _account_view, _check_account_cycle, _paper_identity
from .settlement_input_registry import _source_material
from .workflow_trade_audit import audit_workflow


def _strict_json(raw):
    def finite_float(value):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError("nonfinite JSON number")
        return result

    return json.loads(
        raw,
        object_pairs_hook=_unique_object,
        parse_constant=_invalid_constant,
        parse_float=finite_float,
    )


def audit_proven_workflow(session, account_id="sentiment"):
    """关联真实冻结证据；结果仅用于本地研究，完整订单持久化证明仍待建设。"""
    if account_id != "sentiment":
        raise ValueError("only sentiment has the required advice freeze proof")
    ledger, paper = session.ledger, session.paper
    with session.lock, ledger.lock, directories._pinned_root(ledger) as check_root:
        started = _instant(session.clock())
        path, identity = _paper_identity(paper)
        applications = {}
        verified_orders = []
        verified_fallbacks = set()
        with closing(
            sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, isolation_level=None)
        ) as db:
            version = db.execute("PRAGMA data_version").fetchone()[0]
            db.execute("BEGIN")
            try:
                view = _account_view(db)
                cycles._validate_request_schema(db)
                for _, _, payload, _ in view[1]:
                    _strict_json(payload)
                account_error = None
            except (ValueError, TypeError, sqlite3.Error) as exc:
                account_error = str(exc) or type(exc).__name__
                # 将仍可读取的账户保留在审计中，重复身份保持未知，不将其折叠后认证。
                view = (
                    db.execute("SELECT id, state FROM accounts ORDER BY id").fetchall(),
                    db.execute(
                        "SELECT account, request, payload, order_id "
                        "FROM requests ORDER BY account, request"
                    ).fetchall(),
                )
            states = dict(view[0])
            try:
                state = _strict_json(states[account_id])
            except (ValueError, TypeError):
                state = {}

            def verify(account, prediction, intent, order):
                from . import main_strategy_rolling_action as v3_actions
                from . import main_strategy_v3_history as v3_history
                from . import sentiment_missing_apply as missing_apply
                from . import sentiment_missing_decision as missing
                from . import sentiment_missing_history as missing_history

                if account != account_id:
                    raise ValueError("account identity mismatch")
                if account_error:
                    raise ValueError(account_error)
                advice_freeze._sync(ledger, check_root)
                events, completions, receipts = advice_freeze._records(ledger, started)
                advice_freeze._expiry_records(ledger)
                matching = [
                    event
                    for event in events.values()
                    if event["prediction_id"] == prediction.prediction_id
                    and event["account_id"] == account
                ]
                missing_events, _, _ = missing.proofs._records(
                    ledger, started, missing._EVENTS, missing._OBSERVATIONS, missing._FINALS
                )
                fallback = [
                    item
                    for item in missing_events.values()
                    if item["identity"]["fund_code"] == intent.fund_code
                    and item["identity"]["target_date"] == intent.execution_date.isoformat()
                    and item["identity"]["baseline_prediction"]["prediction_id"]
                    == prediction.prediction_id
                ]
                v3_events, _, _ = v3_actions._records(session, started)
                v3_scoped = [
                    item
                    for item in v3_events.values()
                    if item["identity"]["fund_code"] == intent.fund_code
                    and item["identity"]["target_date"] == intent.execution_date.isoformat()
                ]
                if v3_scoped:
                    if (
                        len(v3_scoped) != 1
                        or matching
                        or fallback
                        or v3_scoped[0]["identity"]["action"]["prediction_id"]
                        != prediction.prediction_id
                    ):
                        raise ValueError("V3 and legacy advice sources are ambiguous")
                    verified = v3_history.verify_v3_trade_locked(
                        session, db, prediction=prediction, intent=intent, order=order
                    )
                    cycle = cycles.read_cycle(ledger, verified["cycle_id"])
                    _check_account_cycle(view, cycle)
                    _forecast_snapshot_history(ledger, prediction, session.clock())
                    result = {
                        "cycle": cycle,
                        "application_verified": True,
                        "v3_decision_source": verified["decision_source"],
                    }
                    verified_orders.append((account, prediction, intent, order, result))
                    return result
                if fallback:
                    if len(fallback) != 1 or matching:
                        raise ValueError("fallback and sentiment advice are ambiguous")
                    entry = missing_history.read_historical_missing_decision(
                        session, fallback[0]["record_id"], db=db
                    )
                    if entry.get("status") != "recorded":
                        raise ValueError("missing-evidence decision proof unavailable")
                    identity = entry["event"]["identity"]
                    cycle, _, baseline = missing._cycle_baseline(
                        session,
                        identity["cycle_id"],
                        identity["fund_code"],
                        historical_dispatch_id=identity["dispatch_id"],
                    )
                    _check_account_cycle(view, cycle)
                    if (
                        baseline != prediction
                        or AdviceIntent.model_validate(missing_apply._advice(identity)) != intent
                    ):
                        raise ValueError("fallback prediction or advice mismatch")
                    matches = [
                        a
                        for a in state.get("advices", [])
                        if a.get("intent") == intent.model_dump(mode="json")
                    ]
                    if len(matches) != 1 or sum(x == order for x in state.get("orders", [])) != 1:
                        raise ValueError("fallback advice or order unavailable")
                    if not (
                        cycles.cycle_order_authentication(cycle, prediction.issued_at)
                        == "recorded_before"
                        and _instant(prediction.issued_at)
                        <= _instant(entry["event"]["recorded_at"])
                        <= _instant(entry["observation"]["observed_at"])
                        <= _instant(entry["final"]["observed_at"])
                        <= _instant(entry["final_sync_observation"]["observed_at"])
                        < _instant(matches[0]["recorded_at"])
                        <= _instant(order["submitted_at"])
                        <= _instant(intent.deadline)
                    ):
                        raise ValueError("fallback decision and order timing unavailable")
                    _forecast_snapshot_history(ledger, prediction, session.clock())
                    verified_fallbacks.add(entry["event"]["record_id"])
                    result = {"cycle": cycle, "missing_fallback_verified": True}
                    verified_orders.append((account, prediction, intent, order, result))
                    return result
                if len(matching) != 1:
                    raise ValueError("advice freeze unavailable or ambiguous")
                event = matching[0]
                freeze_id = event["freeze_id"]
                completion, receipt = completions.get(freeze_id), receipts.get(freeze_id)
                if completion is None or receipt is None:
                    raise ValueError("advice freeze completion unavailable")
                linked = forecasts.verify_forecast_prediction(
                    ledger,
                    paper,
                    intent_id=event["forecast_intent_id"],
                    prediction_id=prediction.prediction_id,
                )
                verified = advice_freeze._verified(ledger, paper, event, completion, db=db)
                if linked != verified["forecast"]:
                    raise ValueError("forecast proof changed")
                cycle = cycles.read_cycle(ledger, event["cycle_id"])
                if inputs._guard(paper, cycle) != event["guard"]:
                    raise ValueError("cycle account guard mismatch")
                _check_account_cycle(view, cycle)
                if AdviceIntent.model_validate(event["advice"]) != intent:
                    raise ValueError("frozen advice identity mismatch")
                if sum(x == order for x in state.get("orders", [])) != 1:
                    raise ValueError("order not in account snapshot")
                matches = [
                    a for a in state.get("advices", []) if a.get("intent") == event["advice"]
                ]
                if len(matches) != 1:
                    raise ValueError("advice not in account snapshot")
                issued = _instant(prediction.issued_at)
                persisted = _instant(linked["persistence_observation"]["observed_at"])
                input_event = linked["intent"]["input_bundle"]["event"]
                recorded = _instant(matches[0]["recorded_at"])
                submitted = _instant(order["submitted_at"])
                if not (
                    cycles.cycle_order_authentication(cycle, input_event["recorded_at"])
                    == "recorded_before"
                    and issued
                    < persisted
                    < _instant(event["recorded_at"])
                    < _instant(completion["observed_at"])
                    <= _instant(receipt["observed_at"])
                    < recorded
                    < submitted
                    <= _instant(intent.deadline)
                ):
                    raise ValueError("strict prediction, advice or order timing unavailable")
                _forecast_snapshot_history(ledger, prediction, session.clock())
                application_path = (
                    session.root / "applications" / f"{prediction.target_nav_date}.json"
                )
                raw = application_path.read_bytes()
                application = _strict_json(raw)
                entry = application["funds"][intent.fund_code]
                context = cycle["context"]
                if (
                    application.get("schema_version") != 2
                    or application.get("method_id") != prediction.method_id
                    or application.get("target_nav_date") != str(prediction.target_nav_date)
                    or application.get("base_nav_date") != context["base_nav_date"]
                    or application.get("snapshot_sha256") != context["snapshot_sha256"]
                    or _instant(application["deadline"]) != _instant(context["deadline"])
                    or application.get("thresholds") != context["thresholds"]
                    or entry.get("prediction_id") != prediction.prediction_id
                    or entry.get("intent") != event["advice"]
                    or entry.get("status") != "applied"
                ):
                    raise ValueError("current application content mismatch")
                if application_path in applications and applications[application_path] != raw:
                    raise ValueError("application content changed during audit")
                applications[application_path] = raw
                result = {"cycle": cycle, "application_verified": True}
                verified_orders.append((account, prediction, intent, order, result))
                return result

            result = audit_workflow(session, account_id, cycle_verifier=verify)
            for account, prediction, intent, order, prior in list(verified_orders):
                if verify(account, prediction, intent, order) != prior:
                    raise ValueError("workflow proof changed during audit")
            v3_sources = {
                order["order_id"]: proof["v3_decision_source"]
                for _, _, _, order, proof in verified_orders
                if "v3_decision_source" in proof
            }
            for batch in result["batches"]:
                if batch["workflow_status"] == "associated":
                    if batch["buy_order_id"] in v3_sources:
                        batch["identity"]["buy"]["decision_source"] = v3_sources[
                            batch["buy_order_id"]
                        ]
                    for sale in batch["identity"]["sales"]:
                        if sale["order_id"] in v3_sources:
                            sale["decision_source"] = v3_sources[sale["order_id"]]
            try:
                final_environment = _source_material()[1]
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                final_environment = None
            if any(
                final_environment != prediction.snapshot_parser.model_dump(mode="json")
                for _, prediction, _, _, _ in verified_orders
            ):
                for batch in result["batches"]:
                    if batch["workflow_status"] == "associated":
                        batch.update(
                            workflow_status="unknown",
                            workflow_reason="forecast parser environment changed during audit",
                            identity=None,
                        )
                result["summary"].update(
                    associated_completed=0,
                    profitable=0,
                    identity_unknown=sum(
                        item["workflow_status"] == "unknown" for item in result["batches"]
                    ),
                )
            if account_error:
                after_view = (
                    db.execute("SELECT id, state FROM accounts ORDER BY id").fetchall(),
                    db.execute(
                        "SELECT account, request, payload, order_id "
                        "FROM requests ORDER BY account, request"
                    ).fetchall(),
                )
            else:
                after_view = _account_view(db)
            if after_view != view or _paper_identity(paper) != (path, identity):
                raise ValueError("paper account snapshot changed")
            if any(p.read_bytes() != raw for p, raw in applications.items()):
                raise ValueError("application content changed during audit")
            observed = _instant(session.clock())
            if observed < started:
                raise ValueError("audit clock moved backwards")
            db.rollback()
            if _paper_identity(paper) != (path, identity):
                raise ValueError("paper database identity changed")
            if db.execute("PRAGMA data_version").fetchone()[0] != version:
                raise ValueError("paper account changed during audit")
        result.update(
            observed_at=observed.isoformat(),
            association_authentication="local_frozen_evidence_current_account",
            cycle_authentication="local_frozen_evidence",
            account_view_scope="sqlite_snapshot_at_observed_at",
            application_authentication=(
                "local_v3_and_legacy_sources"
                if v3_sources
                else "mixed_frozen_fallback_and_current_content"
                if verified_fallbacks
                else "current_content_only"
            ),
            order_persistence_timing="unknown",
            historical_initial_cash_authentication="unknown",
            source_authentication="unknown",
            inference_authentication="caller_declared",
            alert_authorized=False,
        )
        return result
