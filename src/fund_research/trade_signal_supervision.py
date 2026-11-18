"""只读关联冻结前向研究信号与真实模拟买入批次。"""

from . import trade_cases, trade_forward_signals, trade_research
from .daily_supervision import read_account_snapshots
from .paper import AdviceIntent, _instant


def supervise_live_signals(live_session, account_ids):
    """在周期锁及账本锁下审计信号、账户批次和模拟订单身份。"""
    if (
        not isinstance(account_ids, (list, tuple))
        or not account_ids
        or len(set(account_ids)) != len(account_ids)
        or any(a not in ("frequency", "sentiment") for a in account_ids)
    ):
        raise ValueError("explicit unique strategy accounts required")
    with live_session.lock:
        with live_session.ledger.lock:
            started_at = _instant(live_session.clock())
            signals = trade_forward_signals._records(live_session.ledger, started_at)
            predictions = {
                p["prediction_id"]: p for p in live_session.ledger.records("predictions")
            }
            before = {
                a: read_account_snapshots(live_session.paper.path, a, include_requests=True)
                for a in account_ids
            }
            case_output = trade_cases.build_live_trade_cases(live_session, account_ids)
            cases = case_output["cases"]
            after = {
                a: read_account_snapshots(live_session.paper.path, a, include_requests=True)
                for a in account_ids
            }
            if trade_research._digest(before) != trade_research._digest(after):
                raise ValueError("account state changed during supervision")
            now = _instant(live_session.clock())
            if now < started_at or _instant(case_output["generated_at"]) > now:
                raise ValueError("supervision clock moved backwards")
            case_index = {(c["account_id"], c["buy_order_id"]): c for c in cases}
            if len(case_index) != len(cases):
                raise ValueError("ambiguous batch identity")
            result = []
            for signal in signals:
                prediction = predictions[signal["identity"]["prediction_id"]]
                row = dict(
                    signal_id=signal["signal_id"],
                    signal_event_id=signal["event_id"],
                    prediction_id=prediction["prediction_id"],
                    fund_code=prediction["fund_code"],
                    target_nav_date=prediction["target_nav_date"],
                    source_independence=signal["result"]["source_independence"],
                    source_overlap=signal["result"]["source_overlap"],
                    model_output=signal["result"]["net_profit_probability"],
                    strategy_usage="unknown",
                    batches=[],
                )
                for account_id, view in before.items():
                    state = view["state"]
                    for order in state["orders"]:
                        if (
                            order.get("side") != "buy"
                            or order.get("prediction_id") != prediction["prediction_id"]
                        ):
                            continue
                        batch = dict(
                            account_id=account_id,
                            buy_order_id=order.get("order_id"),
                            status="unknown",
                            label="unknown",
                            final_profit_exact=None,
                            label_available_at=None,
                            reason=None,
                        )
                        try:
                            order_id = order["order_id"]
                            if (
                                order["fund_code"] != prediction["fund_code"]
                                or order["execution_date"] != prediction["target_nav_date"]
                                or not _instant(signal["recorded_at"])
                                <= _instant(order["submitted_at"])
                                <= _instant(signal["deadline"])
                            ):
                                raise ValueError("order identity or timing mismatch")
                            if signal.get("timing_verification") == "verified" and not (
                                _instant(signal["signal_completed_at"])
                                < _instant(order["submitted_at"])
                            ):
                                raise ValueError("signal persistence must precede order")
                            advice = [
                                a
                                for a in state.get("advices", [])
                                if a.get("result") and a["result"].get("order_id") == order_id
                            ]
                            if (
                                len(advice) != 1
                                or advice[0].get("status") != "submitted"
                                or advice[0]["result"].get("status") != "submitted"
                            ):
                                raise ValueError("submitted advice unavailable or ambiguous")
                            intent = AdviceIntent.model_validate(advice[0]["intent"])
                            if (
                                intent.action != "buy"
                                or intent.prediction_id != prediction["prediction_id"]
                                or intent.fund_code != order["fund_code"]
                                or intent.execution_date.isoformat() != order["execution_date"]
                                or intent.deadline != _instant(signal["deadline"])
                                or intent.probability != prediction["p_up"]
                                or not _instant(advice[0]["recorded_at"])
                                <= _instant(order["submitted_at"])
                                or not _instant(order["submitted_at"])
                                <= _instant(advice[0]["result"]["recorded_at"])
                                <= now
                            ):
                                raise ValueError("advice identity or timing mismatch")
                            requests = [
                                r
                                for r in view["requests"]
                                if r["request"] == intent.request_id or r["order_id"] == order_id
                            ]
                            if (
                                len(requests) != 1
                                or requests[0]["request"] != intent.request_id
                                or requests[0]["order_id"] != order_id
                            ):
                                raise ValueError("request identity unavailable or ambiguous")
                            payload = requests[0]["payload"]
                            if (
                                any(
                                    payload.get(k) != order.get(k)
                                    for k in (
                                        "fund_code",
                                        "side",
                                        "prediction_id",
                                        "execution_date",
                                        "rules",
                                        "amount",
                                    )
                                )
                                or payload.get("units") is not None
                            ):
                                raise ValueError("request payload mismatch")
                            lots = [
                                lot for lot in state["lots"] if lot.get("buy_order_id") == order_id
                            ]
                            if len(lots) != 1 or lots[0].get("fund_code") != order["fund_code"]:
                                raise ValueError("buy lot unavailable or ambiguous")
                            case = case_index.get((account_id, order_id))
                            if case is None:
                                raise ValueError("batch audit unavailable")
                            batch["status"] = case["status"]
                            if signal.get("timing_verification") != "verified":
                                batch["status"] = "unknown"
                                batch["reason"] = "signal_timing_unverified"
                            elif signal["result"]["source_independence"] == "unknown":
                                batch["reason"] = "source_independence_unknown"
                            elif case["status"] == "completed" and case["label"] in (
                                "positive",
                                "negative",
                                "zero",
                            ):
                                available = _instant(case["label_available_at"])
                                if available > now:
                                    raise ValueError("label available after supervision time")
                                batch.update(
                                    label=case["label"],
                                    final_profit_exact=case["final_profit_exact"],
                                    label_available_at=available.isoformat(),
                                )
                            else:
                                batch["reason"] = "; ".join(case["reasons"]) or case["status"]
                        except (KeyError, TypeError, ValueError) as exc:
                            batch["reason"] = str(exc)
                        row["batches"].append(batch)
                row["association_status"] = (
                    "associated"
                    if any(b["status"] != "unknown" for b in row["batches"])
                    else "unknown"
                )
                row["reason"] = None if row["batches"] else "no_buy_batch"
                result.append(row)
            return dict(
                evaluation_mode="development_only", generated_at=now.isoformat(), signals=result
            )


def observe_daily_predictions(live_session, target_date):
    """只读展示配置基金的冻结预测及研究信号验证状态。"""
    import hashlib
    from datetime import date

    from .models import Forecast

    target = date.fromisoformat(target_date).isoformat()
    with live_session.lock, live_session.ledger.lock:
        now = _instant(live_session.clock())
        predictions = live_session.ledger.records("predictions")
        try:
            signals = trade_forward_signals._records(live_session.ledger, now)
            signal_error = None
        except (ValueError, OSError, KeyError, TypeError) as exc:
            signals = []
            signal_error = f"{type(exc).__name__}: {exc}"
        rows = []
        for code in live_session.funds:
            matches = [
                p
                for p in predictions
                if p.get("fund_code") == code
                and p.get("target_nav_date") == target
                and p.get("mode") == "forward"
            ]
            row = dict(
                fund_code=code,
                prediction_status="missing" if not matches else "recorded",
                predictions=[],
                paired_store_proof="not_connected",
            )
            identities = [(p.get("method_id"), p.get("prediction_id")) for p in matches]
            method_counts = {
                p.get("method_id"): sum(q.get("method_id") == p.get("method_id") for q in matches)
                for p in matches
            }
            for raw in matches:
                item = dict(
                    prediction_status="recorded",
                    signal_status="unknown",
                    signal=None,
                    training_label_coverage="unknown",
                )
                try:
                    forecast = Forecast.model_validate(raw)
                    if (
                        method_counts[forecast.method_id] > 1
                        or identities.count((forecast.method_id, forecast.prediction_id)) > 1
                    ):
                        item["prediction_status"] = "conflict"
                    snapshot = (
                        live_session.ledger.root
                        / "snapshots"
                        / (forecast.data_snapshot_sha256 + ".csv")
                    )
                    try:
                        source_status = (
                            "hash_matches"
                            if hashlib.sha256(snapshot.read_bytes()).hexdigest()
                            == forecast.data_snapshot_sha256
                            else "hash_mismatch"
                        )
                    except OSError:
                        source_status = "unknown"
                    item.update(
                        prediction_id=forecast.prediction_id,
                        method_id=forecast.method_id,
                        evidence_ids=forecast.evidence_ids,
                        sentiment_snapshot_ids=forecast.sentiment_snapshot_ids,
                        p_up=forecast.p_up,
                        information_cutoff=forecast.information_cutoff.isoformat(),
                        deadline=forecast.deadline.isoformat(),
                        issued_at=forecast.issued_at.isoformat(),
                        late=forecast.late,
                        derived_late=forecast.issued_at > forecast.deadline,
                        late_consistency=(
                            "consistent"
                            if forecast.late == (forecast.issued_at > forecast.deadline)
                            else "conflict"
                        ),
                        data_snapshot_sha256=forecast.data_snapshot_sha256,
                        source_status=source_status,
                    )
                    found = [
                        s
                        for s in signals
                        if s["identity"]["prediction_id"] == forecast.prediction_id
                    ]
                    if len(found) > 1:
                        item["signal_status"] = "conflict"
                    elif found:
                        signal = found[0]
                        item["signal_status"] = "recorded"
                        item["signal"] = dict(
                            signal_id=signal["signal_id"],
                            net_profit_probability=signal["result"]["net_profit_probability"],
                            timing_verification=signal["timing_verification"],
                            baseline_verification=signal["baseline_verification"],
                        )
                except (ValueError, KeyError, TypeError) as exc:
                    item["prediction_status"] = "invalid"
                    item["reason"] = str(exc)
                if signal_error:
                    item["signal_reason"] = signal_error
                row["predictions"].append(item)
            if any(p["prediction_status"] == "conflict" for p in row["predictions"]):
                row["prediction_status"] = "conflict"
            rows.append(row)
        finished = _instant(live_session.clock())
        if finished < now:
            raise ValueError("observation clock moved backwards")
        return dict(
            target_nav_date=target,
            observed_at=finished.isoformat(),
            execution_authorized=False,
            funds=rows,
        )
