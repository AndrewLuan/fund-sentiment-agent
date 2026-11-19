"""只读评价暂定未来收益信号及其同案例训练频率基线。

evaluate_provisional_future_signals 在周期锁、Ledger 锁和模拟账户 SQLite 写保留锁内，
复用已冻结信号、模型登记、实际模拟交易 workflow 审计与独立案例版本。逐信号关联
相同预测的买单，核对写后时序、完整平仓到账、案例回执及训练案例的身份和持仓时间；
持有、未成交、待到账、零收益与证据未知分别保留。训练标签和未来信号使用实际写后
观察时间；多模型信号争用同一买单时保留歧义，不重复计数。

对每个模型的同一组已结清非零买单，复用 trade_forward_evaluation 的训练日期等权
先验和 experiment._metrics 的目标日期等权指标。不同模型分别报告；来源重叠由
trade_future_inference 按归档训练案例和当前预测证据重新计算，并与原信号声明对照。
重叠及未知样本保留在本机研究范围并单独统计。输入、事件及账户在返回前重读核验；本模块同步已有
记录但不追加事件、不取行情、不下单、不发送提醒。结果为本机模拟账本暂定评价，
公司行为覆盖、来源真实性、独立时间及订单持久化时间仍保持未知，样本不构成用户
20 笔账户胜率提醒，也不把最终净盈利解释为次日净值涨跌。
"""

import math
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd

from . import paired_portfolio_protocol as directories
from . import provisional_future_signal as signals
from . import provisional_model_registry as models
from . import provisional_trade_cases as cases
from . import sentiment_forecast_intent as forecasts
from . import trade_future_inference
from .daily_supervision import read_account_snapshots
from .experiment import _metrics
from .paper import _instant
from .trade_case_archive import _content_hash
from .trade_forward_evaluation import _baseline

_TARGET = "positive_final_net_profit_among_completed_nonzero_cases"
_QUALITY = "provisional_simulated_ledger"


def _index(rows, key, label):
    result = {}
    for row in rows:
        identity = key(row)
        if identity in result:
            raise ValueError(f"duplicate {label} identity")
        result[identity] = row
    return result


def _model_baseline(event, model, receipt, archived, case_receipts, now):
    """逐笔核对训练清单、归档及写后时间，再重算先验和未来隔离。"""
    result, identity = event["result"], event["identity"]
    cutoff = _instant(result["information_cutoff"])
    target = date.fromisoformat(result["target_nav_date"])
    if (
        model["model_id"] != identity["model_id"]
        or model["event_id"] != result["model_event_id"]
        or model["model_sha256"] != result["model_sha256"]
        or receipt is None
        or receipt["receipt_sha256"] != result["model_receipt_sha256"]
        or not _instant(model["recorded_at"]) <= _instant(receipt["observed_at"]) < cutoff
        or not _instant(model["identity"]["training_cutoff"]) < cutoff <= now
    ):
        raise ValueError("model identity or timing unavailable")
    manifest = _index(
        model["manifest"]["cases"], lambda row: (row["account_id"], row["buy_order_id"]), "training"
    )
    training = set()
    for ref in model["identity"]["training_case_refs"]:
        key = (ref["account_id"], ref["buy_order_id"])
        historical = archived.get(ref["event_id"])
        observation = case_receipts.get(ref["event_id"])
        manifest_case = manifest.get(key)
        if (
            key in training
            or historical is None
            or observation is None
            or manifest_case is None
            or historical["content_sha256"] != ref["content_sha256"]
            or historical["case"]["workflow_identity"] != ref["workflow_identity"]
            or historical["case"]["status"] != "completed"
            or historical["case"]["label"] not in {"positive", "negative"}
            or manifest_case["label"] != int(historical["case"]["label"] == "positive")
            or manifest_case["target_nav_date"] != historical["case"]["grouping"]["target_nav_date"]
            or manifest_case["target_nav_date"]
            != historical["case"]["prediction"]["target_nav_date"]
            or _instant(manifest_case["label_available_at"]) != _instant(observation["observed_at"])
            or (historical["case"]["account_id"], historical["case"]["buy_order_id"]) != key
            or observation["observed_at"] != ref["receipt_observed_at"]
            or _instant(observation["observed_at"]) >= cutoff
            or date.fromisoformat(historical["case"]["grouping"]["holding_end"]) >= target
            or historical["case"]["prediction"]["prediction_id"] == identity["prediction_id"]
        ):
            raise ValueError("training case identity or timing unavailable")
        training.add(key)
    if set(manifest) != training:
        raise ValueError("training manifest identity mismatch")
    normalized = {
        "recorded_at": event["recorded_at"],
        "result": {"model_id": model["model_id"], "model_event_id": model["event_id"]},
    }
    baseline = _baseline(model, normalized)
    if baseline is None or not math.isclose(
        baseline, result["training_prior_probability"], rel_tol=1e-12, abs_tol=1e-12
    ):
        raise ValueError("training baseline mismatch")
    return baseline, training


def _evaluate(
    events,
    signal_receipts,
    model_rows,
    model_receipts,
    built,
    latest,
    archived,
    case_receipts,
    orders,
    predictions,
    evidence,
    now,
    verify_forecast,
):
    """消费同一账户快照及已核对的归档记录，保留逐信号排除原因。"""
    model_index = _index(model_rows, lambda row: row["model_id"], "model")
    case_index = _index(built["cases"], lambda row: row["buy_order_id"], "buy case")
    buy_orders = [row for row in orders if row.get("side") == "buy"]
    _index(buy_orders, lambda row: row["order_id"], "buy order")
    predictions = _index(predictions, lambda row: row["prediction_id"], "prediction")
    signals_by_prediction = Counter(event["identity"]["prediction_id"] for event in events)
    buys_by_prediction = Counter(row.get("prediction_id") for row in buy_orders)
    buy_by_prediction = {row.get("prediction_id"): row for row in buy_orders}
    rows, included = [], []
    for event in events:
        identity, result = event["identity"], event["result"]
        prediction_id, model_id = identity["prediction_id"], identity["model_id"]
        row = {
            "signal_id": event["signal_id"],
            "model_id": model_id,
            "prediction_id": prediction_id,
            "fund_code": result["fund_code"],
            "target_nav_date": result["target_nav_date"],
            "buy_order_id": None,
            "status": "unknown",
            "reason": None,
            "label_quality": _QUALITY,
        }
        rows.append(row)
        try:
            receipt = signal_receipts.get(event["event_id"])
            if receipt is None:
                row.update(status="signal_timing_unknown", reason="signal_receipt_missing")
                continue
            observed = _instant(receipt["observed_at"])
            if observed > _instant(event["deadline"]):
                row.update(status="late_signal", reason="signal_observed_after_deadline")
                continue
            prediction = predictions[prediction_id]
            if (
                prediction["fund_code"] != result["fund_code"]
                or prediction["target_nav_date"] != result["target_nav_date"]
                or _instant(prediction["deadline"]) != _instant(event["deadline"])
                or _instant(prediction["information_cutoff"])
                != _instant(result["information_cutoff"])
                or prediction["p_up"] != result["nav_p_up"]
                or prediction["evidence_ids"] != result["evidence_ids"]
                or prediction["mode"] != "forward"
                or prediction["late"]
            ):
                raise ValueError("signal prediction mismatch")
            proven = verify_forecast(identity["intent_id"], prediction_id)
            persistence = proven["persistence_observation"]
            if (
                proven["prediction_persistence_status"] != "within_deadline"
                or persistence is None
                or persistence["proof_sha256"] != result["prediction_observation_sha256"]
                or proven["intent"]["event"]["bundle_id"] != result["input_bundle_id"]
                or _instant(persistence["observed_at"]) > _instant(event["started_at"])
            ):
                raise ValueError("signal forecast proof unavailable")
            count = buys_by_prediction[prediction_id]
            if count == 0:
                row.update(status="untraded", reason="no_matching_buy_order")
                continue
            if count != 1 or signals_by_prediction[prediction_id] != 1:
                row.update(status="ambiguous", reason="multiple_buy_orders_or_signals")
                continue
            order = buy_by_prediction[prediction_id]
            row["buy_order_id"] = order["order_id"]
            if (
                order["fund_code"] != prediction["fund_code"]
                or order["execution_date"] != prediction["target_nav_date"]
                or not observed < _instant(order["submitted_at"]) <= _instant(event["deadline"])
            ):
                raise ValueError("signal order identity or timing unavailable")
            case = case_index.get(order["order_id"])
            if case is None:
                status = (
                    "pending_confirmation"
                    if order.get("status") in {"pending", "executed"}
                    else "unknown"
                )
                row.update(status=status, reason="buy_case_unavailable")
                continue
            if case["status"] != "completed":
                row.update(status=case["status"], reason="buy_case_not_completed")
                continue
            key = ("sentiment", order["order_id"])
            archived_case = latest.get(key)
            case_receipt = case_receipts.get(archived_case["event_id"]) if archived_case else None
            if archived_case is None or case_receipt is None:
                row.update(status="awaiting_case_archive", reason="completed_case_receipt_missing")
                continue
            workflow = case["workflow_identity"]
            if (
                case["account_id"] != "sentiment"
                or order.get("status") != "confirmed"
                or case["label_quality"] != _QUALITY
                or case["workflow_status"] != "associated"
                or workflow["buy"]["prediction_id"] != prediction_id
                or not workflow["sales"]
                or any(
                    part["cycle_order_authentication"] != "recorded_before"
                    for part in [workflow["buy"], *workflow["sales"]]
                )
                or case["prediction"]["prediction_id"] != prediction_id
                or case["prediction"]["fund_code"] != prediction["fund_code"]
                or case["prediction"]["target_nav_date"] != prediction["target_nav_date"]
                or case["prediction"]["p_up"] != prediction["p_up"]
                or case["prediction"]["evidence_ids"] != prediction["evidence_ids"]
                or case["grouping"]["fund_code"] != prediction["fund_code"]
                or case["grouping"]["target_nav_date"] != result["target_nav_date"]
                or archived_case["content_sha256"] != _content_hash(case)
                or _instant(case_receipt["observed_at"]) <= observed
                or _instant(case_receipt["observed_at"]) > now
            ):
                raise ValueError("completed workflow case identity or timing unavailable")
            profit = Decimal(case["final_profit_exact"])
            if not profit.is_finite():
                raise ValueError("invalid net profit")
            label = "positive" if profit > 0 else "negative" if profit < 0 else "zero"
            if case["label"] != label:
                raise ValueError("net profit label mismatch")
            if label == "zero":
                row.update(status="zero", reason="zero_net_profit")
                continue
            model = model_index[model_id]
            baseline, training = _model_baseline(
                event, model, model_receipts.get(model["event_id"]), archived, case_receipts, now
            )
            if key in training:
                raise ValueError("validation buy overlaps training")
            declared = result.get("source_independence") or {}
            computed = trade_future_inference._source_independence(
                [
                    archived[ref["event_id"]]["case"]
                    for ref in model["identity"]["training_case_refs"]
                ],
                list(predictions.values()),
                evidence,
                prediction_id,
            )
            source_status = computed.get("source_independence", "unknown")
            if source_status not in {"candidate_independent", "overlap", "unknown"}:
                source_status = "unknown"
            source_recheck = "matching" if computed == declared else "mismatch"
            if source_status == "unknown":
                source_recheck = "unknown"
            elif source_recheck != "matching":
                source_status = "unknown"
            row.update(
                status="eligible",
                label=int(profit > 0),
                ledger_profit_exact=str(profit),
                probability=float(result["net_profit_probability"]),
                baseline_probability=baseline,
                label_available_at=case_receipt["observed_at"],
                case_event_id=archived_case["event_id"],
                source_independence=source_status,
                source_independence_recheck=source_recheck,
            )
            included.append(row)
        except (
            KeyError,
            TypeError,
            ValueError,
            AttributeError,
            ArithmeticError,
            InvalidOperation,
        ) as exc:
            row.update(status="unknown", reason=str(exc) or type(exc).__name__)

    groups = defaultdict(list)
    for row in included:
        groups[row["model_id"]].append(row)
    by_model = []
    for model_id, group in sorted(groups.items()):
        labels = pd.Series([row["label"] for row in group])
        dates = pd.Series([row["target_nav_date"] for row in group])
        score = _metrics(labels, np.asarray([row["probability"] for row in group]), dates)
        base = _metrics(labels, np.asarray([row["baseline_probability"] for row in group]), dates)
        by_model.append(
            {
                "model_id": model_id,
                "completed_nonzero": len(group),
                "target_dates": len(set(dates)),
                "source_independence": dict(Counter(row["source_independence"] for row in group)),
                "metrics": score,
                "baseline_metrics": base,
            }
        )
    return {
        "schema": "provisional_future_profit_evaluation_v1",
        "evaluation_mode": "provisional_future_observation",
        "probability_target": _TARGET,
        "label_quality": _QUALITY,
        "unit": "completed_buy_order",
        "date_weighting": "equal_target_dates",
        "included_in_account_win_rate": False,
        "formal_model_authorization": False,
        "source_authentication": "unknown",
        "corporate_action_coverage": "unknown",
        "independent_time_authentication": "unknown",
        "order_persistence_timing": "unknown",
        "signals": rows,
        "status_counts": dict(Counter(row["status"] for row in rows)),
        "models": by_model,
    }


def evaluate_provisional_future_signals(session):
    """复用既有账本的前向信号和已结清模拟批次生成只读配对评价。"""
    with (
        session.lock,
        session.ledger.lock,
        directories._pinned_root(session.ledger) as check_root,
        cases._reserve_account(session) as account_path,
    ):
        now = _instant(session.clock())
        events, receipts = signals._records(session.ledger, now)
        model_rows, model_receipts = models._records(session.ledger, now)
        latest, case_receipts = cases._validated_archive(session.ledger, now)
        if events:
            signals._sync(session.ledger, signals._NAME, check_root)
        if receipts:
            signals._sync(session.ledger, signals._RECEIPTS, check_root)
        if model_rows:
            models._sync_ledger(session.ledger, models._NAME)
        if model_receipts:
            models._sync_ledger(session.ledger, models._RECEIPTS)
        if latest:
            signals._sync(session.ledger, cases._EVENTS, check_root)
        if case_receipts:
            cases._sync_receipts(session.ledger, check_root)
        archived = _index(
            session.ledger._read(cases._EVENTS), lambda row: row["event_id"], "case event"
        )
        built = cases._build_reserved(session, account_path)
        view = read_account_snapshots(account_path, "sentiment", include_requests=True)
        predictions = session.ledger.records("predictions")
        evidence = session.ledger.records("evidence")
        result = _evaluate(
            events,
            receipts,
            model_rows,
            model_receipts,
            built,
            latest,
            archived,
            case_receipts,
            view["state"]["orders"],
            predictions,
            evidence,
            now,
            lambda intent_id, prediction_id: forecasts.verify_forecast_prediction(
                session.ledger,
                session.paper,
                intent_id=intent_id,
                prediction_id=prediction_id,
            ),
        )
        after = _instant(session.clock())
        if after < now or _instant(built["generated_at"]) > after:
            raise ValueError("evaluation clock moved backwards")
        if (
            signals._records(session.ledger, after) != (events, receipts)
            or models._records(session.ledger, after) != (model_rows, model_receipts)
            or cases._validated_archive(session.ledger, after) != (latest, case_receipts)
            or session.ledger.records("predictions") != predictions
            or session.ledger.records("evidence") != evidence
            or read_account_snapshots(account_path, "sentiment", include_requests=True) != view
            or cases._build_reserved(session, account_path)["cases"] != built["cases"]
        ):
            raise ValueError("evaluation inputs changed during read")
        check_root()
        result["observed_at"] = after.isoformat()
        return result
