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
