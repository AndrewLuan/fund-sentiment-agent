# 功能概述：将已到账逐建议影子案例投影为本机研究样本。
# 代码库关系：复用归档复核、冻结建议、PaperStore、预测依赖及现有特征投影。
# 输入输出与副作用：只读形成当前进程样本；调用方必须使用投影完成后的训练截止。
# 来源独立性、公司行为覆盖和独立时钟保持未知；主账户胜率单独统计。

import hashlib
import json
import sqlite3
from contextlib import closing
from decimal import Decimal

from . import forward_cycle_registry as cycles
from . import main_strategy_policy as account_identity
from . import paired_portfolio_protocol as directories
from . import shadow_advice_horizon_archive as archive
from . import shadow_advice_horizon_binding as bindings
from . import trade_learning
from .models import Forecast
from .paper import PaperStore, _instant


def _case(session, binding_id, *, training_cutoff):
    """在两个模拟库的写保留锁内重验案例、预测和原始证据。"""
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        started = _instant(session.clock())
        bound = bindings.read_binding(session, binding_id)
        if bound.get("status") != "ready":
            return {"status": "unknown", "reason": "binding_unavailable", "binding_id": binding_id}
        item = bound["event"]["identity"]["binding"]
        kind = "buy" if item["action"] == "buy" else "sell_comparison"
        saved = archive.read_latest(session, binding_id, kind=kind, before=training_cutoff)
        if saved.get("reason") in {
            "shadow case process completion unavailable",
            "shadow case completion unavailable",
        }:
            _, _, _, latest = archive._records(session, _instant(session.clock()))
            previous = latest.get((binding_id, kind))
            if previous is None or _instant(session.clock()) >= training_cutoff:
                return {
                    "status": "unknown",
                    "reason": "fresh_review_unavailable",
                    "binding_id": binding_id,
                }
            inputs = previous["identity"]["case"]["content"]["inputs"]
            review = (
                archive.fresh_review_buy(session, binding_id, **inputs)
                if kind == "buy"
                else archive.fresh_review_sell_comparison(session, binding_id, **inputs)
            )
            if review.get("status") != "observed":
                return {
                    "status": review.get("status", "unknown"),
                    "reason": review.get("reason", "fresh_review_unavailable"),
                    "binding_id": binding_id,
                }
            saved = archive.read_latest(session, binding_id, kind=kind, before=training_cutoff)
        if saved.get("status") != "observed":
            return {
                "status": saved.get("status", "unknown"),
                "reason": saved.get("reason", "archive_unavailable"),
                "binding_id": binding_id,
            }
        main_path, main_stat = cycles._paper_path(session.paper)
        path = session.root / "shadow.sqlite3"
        info = path.stat()
        if path.is_symlink() or (info.st_dev, info.st_ino) != (
            item["shadow_device"],
            item["shadow_inode"],
        ):
            raise ValueError("shadow account identity changed")
        with (
            closing(session.paper._connect()) as main,
            closing(
                sqlite3.connect(
                    path.resolve().as_uri() + "?mode=rw", uri=True, isolation_level=None
                )
            ) as db,
        ):
            main.execute("BEGIN IMMEDIATE")
            db.execute("BEGIN IMMEDIATE")
            try:
                account_identity._connection_identity(main, main_path, main_stat)
                account_identity._connection_identity(db, path, info)
                saved = archive.read_latest(session, binding_id, kind=kind, before=training_cutoff)
                if saved.get("status") != "observed":
                    return {
                        "status": "unknown",
                        "reason": "archive_changed_during_projection",
                        "binding_id": binding_id,
                    }
                content = saved["event"]["identity"]["case"]["content"]
                result = content["result"]
                if kind == "buy":
                    value = Decimal(result["label"]["net_profit_exact"])
                    target = "paid_buy_net_profit"
                    account = item["scenario_id"]
                    request_id = f"horizon-exit:{binding_id}"
                else:
                    value = Decimal(result["comparison"]["sell_minus_hold_exact"])
                    target = "paid_sell_minus_holding_control_net_profit"
                    account = bindings.shadow_module.holding_control_identity(
                        item["scenario_id"], binding_id
                    )
                    request_id = f"control-exit:{binding_id}"
                if not value.is_finite():
                    raise ValueError("nonfinite shadow outcome")
                request = db.execute(
                    "SELECT order_id FROM requests WHERE account=? AND request=?",
                    (account, request_id),
                ).fetchone()
                state = PaperStore._load(db, account)
                orders = [
                    order
                    for order in state["orders"]
                    if request and order["order_id"] == request[0]
                ]
                if len(orders) != 1 or orders[0]["status"] != "paid":
                    raise ValueError("paid shadow exit unavailable")
                end = orders[0]["execution_date"]
                proof_row = db.execute(
                    "SELECT a.payload,v.payload_sha256,v.proof FROM shadow_advice a JOIN shadow_advice_verified v ON a.id=v.id WHERE a.id=?",
                    (item["scenario_id"],),
                ).fetchone()
                if (
                    proof_row is None
                    or hashlib.sha256(proof_row[0].encode()).hexdigest() != proof_row[1]
                ):
                    raise ValueError("shadow advice proof unavailable")
                proof = json.loads(proof_row[2])
                all_predictions = session.ledger.records("predictions")
                prediction_rows = [
                    row for row in all_predictions if row["prediction_id"] == item["prediction_id"]
                ]
                if len(prediction_rows) != 1 or prediction_rows[0] != proof["prediction"]:
                    raise ValueError("shadow prediction identity unavailable")
                prediction = Forecast.model_validate(prediction_rows[0])
                if (
                    prediction.fund_code != item["fund_code"]
                    or prediction.prediction_id != item["prediction_id"]
                ):
                    raise ValueError("shadow prediction scope changed")
                session.ledger.validate_forecast_dependencies([prediction])
                evidence_rows = session.ledger.records("evidence")
                referenced = set(prediction.evidence_ids)
                selected = [row for row in evidence_rows if row["evidence_id"] in referenced]
                if (
                    len(selected) != len(referenced)
                    or {row["evidence_id"] for row in selected} != referenced
                ):
                    raise ValueError("shadow prediction evidence unavailable")
                frozen_evidence = [
                    row for row in proof["evidence"] if row["evidence_id"] in referenced
                ]
                if len(frozen_evidence) != len(referenced) or {
                    row["evidence_id"]: row for row in frozen_evidence
                } != {row["evidence_id"]: row for row in selected}:
                    raise ValueError("shadow frozen evidence changed")
                features = trade_learning.project_prediction_features(
                    prediction.model_dump(mode="json"), selected
                )
                urls = []
                source_status = "complete"
                for row in selected:
                    try:
                        urls.append(trade_learning._source_url(row.get("url")))
                    except (ValueError, TypeError):
                        source_status = "unknown"
                        urls.append(None)
                after = _instant(session.clock())
                if (
                    after < started
                    or _instant(saved["same_process_completion_observed_at"]) > after
                ):
                    raise ValueError("research case clock moved backwards")
                if bindings.read_binding(session, binding_id).get("event") != bound["event"]:
                    raise ValueError("shadow case binding changed")
                if (
                    session.ledger.records("predictions") != all_predictions
                    or session.ledger.records("evidence") != evidence_rows
                ):
                    raise ValueError("prediction ledger changed during projection")
                account_identity._connection_identity(main, main_path, main_stat)
                account_identity._connection_identity(db, path, info)
                check()
                sample = {
                    "case_id": directories._digest(
                        {
                            "archive_event_sha256": saved["event"]["event_sha256"],
                            "target": target,
                            "prediction_id": item["prediction_id"],
                        }
                    ),
                    "binding_id": binding_id,
                    "archive_event_sha256": saved["event"]["event_sha256"],
                    "fund_code": item["fund_code"],
                    "action": item["action"],
                    "origin": item["origin"],
                    "sentiment_success_eligible": item["sentiment_success_eligible"],
                    "prediction_id": item["prediction_id"],
                    "target": target,
                    "label": 1 if value > 0 else 0 if value < 0 else None,
                    "net_value_exact": str(value),
                    "holding_start_date": item["target_date"],
                    "holding_end_date": end,
                    "label_observed_at": saved["same_process_completion_observed_at"],
                    "feature_projection_observed_at": after.isoformat(),
                    "features": features,
                    "paid_exit_order": orders[0],
                    "accounting": result.get("accounting")
                    if kind == "buy"
                    else {
                        "sell_now": result["original_sale"],
                        "control_sale_fee_exact": result["control_sale_fee_exact"],
                        "comparison": result["comparison"],
                    },
                    "nav_evidence": {
                        "entry": result.get("entry_nav"),
                        "sale": result.get("sale_nav"),
                        "control_sale": result.get("control_sale_nav"),
                    },
                    "evidence_ids": list(prediction.evidence_ids),
                    "source_urls": urls,
                    "source_coverage": source_status,
                    "local_research_eligible": True,
                    "binary_classification_eligible": value != 0,
                    "zero_outcome": value == 0,
                    "main_account_win_rate": "excluded",
                    "independent_time_authentication": "unknown",
                    "source_independence": "unknown",
                    "corporate_action_coverage": "unknown",
                    "account_snapshot_atomic_through_return": "unknown",
                    "time_split_and_overlap_exclusion_required": True,
                }
                return {"status": "observed", "case": sample}
            finally:
                db.rollback()
                main.rollback()


def collect_research_cases(session, binding_ids, *, training_cutoff):
    """仅输出在事前训练截止前实际可见的本机研究样本。"""
    if (
        not isinstance(binding_ids, list)
        or any(not isinstance(value, str) or not value for value in binding_ids)
        or len(set(binding_ids)) != len(binding_ids)
    ):
        raise ValueError("unique binding IDs required")
    cutoff = _instant(training_cutoff)
    started = _instant(session.clock())
    if started >= cutoff:
        return {
            "status": "waiting",
            "reason": "training_cutoff_passed",
            "cases": [],
            "training_cutoff": cutoff.isoformat(),
            "main_account_win_rate": "excluded",
        }
    results = []
    for identity in binding_ids:
        try:
            results.append(_case(session, identity, training_cutoff=cutoff))
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            sqlite3.Error,
            ArithmeticError,
        ) as exc:
            results.append(
                {
                    "status": "unknown",
                    "reason": "research_case_unavailable",
                    "detail": str(exc),
                    "binding_id": identity,
                }
            )
    completed = _instant(session.clock())
    if (
        completed < started
        or completed >= cutoff
        or any(
            row.get("status") == "observed"
            and not (
                _instant(row["case"]["label_observed_at"])
                <= _instant(row["case"]["feature_projection_observed_at"])
                <= completed
                < cutoff
            )
            for row in results
        )
    ):
        return {
            "status": "unknown",
            "reason": "projection_time_or_cutoff_unavailable",
            "cases": [],
            "main_account_win_rate": "excluded",
        }
    return {
        "status": "observed",
        "scope": "local_shadow_research",
        "cases": results,
        "projection_completed_at": completed.isoformat(),
        "training_cutoff": cutoff.isoformat(),
        "training_cutoff_requirement": "strictly_after_projection_completed_at",
        "main_account_win_rate": "excluded",
        "independent_time_authentication": "unknown",
        "source_independence": "unknown",
    }
