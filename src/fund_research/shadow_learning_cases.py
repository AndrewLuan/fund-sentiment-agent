"""将调用方提供的逐建议视图投影为影子假设的日度研究观察。

build_shadow_daily_cases 复用 advice_daily_view.build_advice_view 产生的账户与影子
关联，以及 daily_supervision 对影子买入和 shadow_sell_supervision 对卖出的复算结果。
买入标签使用扣除已发生模拟费用后的持仓价格差；卖出标签使用卖出与继续持有的
价格差。两者各有独立 metric，均保留分红、折算和未来费用的限制；它们不进入实际
策略账户的完成交易胜率。每个场景和估值日保留独立身份，重复传播证据不在此处去重。

本函数只验证调用方提供的视图、预测身份和时序，不读取或认证账本、来源、独立时间，
也不写入文件或拟合模型。observed_at 是本次调用方观察时钟，作为本次结果的保守标签
时间；不能解释为原始快照首次写入的时间。需要可跨运行复用的研究样本时，调用方应
冻结输入及写后观察并保留版本；缺失、冲突和无法核验的建议作为 unknown 返回。
估值日按北京时间与捕获时间比较，净值记录须在估值日收盘后取得；涉及卖出的标签
须保留成交记录并核验其状态时间顺序与捕获时间。完全卖出无需当天净值，但仍需
验证已执行的卖出依据和估值日。
"""

from collections import Counter
from copy import deepcopy
from datetime import date
from decimal import Decimal, InvalidOperation
from zoneinfo import ZoneInfo

from .models import Forecast
from .paper import AdviceIntent, _close, _instant
from .shadow import scenario_identity

_BUY_METRIC = "provisional_price_profit_before_distributions_conversions_future_exit_fees_exact"
_SELL_METRIC = "continue_holding_price_difference_before_distributions_conversions_exit_fees_exact"


def _text(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def _executed_sales(result, captured):
    """核验反馈列出的已执行卖单时间，返回其订单身份。"""
    sales = result.get("sales", [])
    if not isinstance(sales, list):
        raise ValueError("shadow_sale_records_invalid")
    seen, executed = set(), set()
    for sale in sales:
        if not isinstance(sale, dict) or not _text(sale.get("order_id")):
            raise ValueError("shadow_sale_records_invalid")
        identity, status = sale["order_id"], sale.get("status")
        if identity in seen:
            raise ValueError("duplicate_shadow_sale")
        seen.add(identity)
        if status == "pending":
            continue
        if status not in ("executed", "awaiting_payment", "paid"):
            raise ValueError("shadow_sale_status_unknown")
        required = ["executed_recorded_at"]
        if status in ("awaiting_payment", "paid"):
            required.append("confirmed_recorded_at")
        if status == "paid":
            required.append("paid_recorded_at")
        moments = [_instant(sale[key]) for key in required]
        if moments != sorted(moments) or any(moment > captured for moment in moments):
            raise ValueError("shadow_sale_time_unknown")
        executed.add(identity)
    return executed


def _unavailable(scenario, strategy, reasons, *, valuation_date=None):
    return {
        "scenario_id": scenario.get("scenario_id"),
        "strategy_account": scenario.get("account_id"),
        "request_id": scenario.get("request_id"),
        "fund_code": scenario.get("fund_code"),
        "prediction_id": strategy.get("prediction_id") if strategy else None,
        "action": scenario.get("action"),
        "valuation_date": valuation_date,
        "status": "unknown",
        "label": "unknown",
        "label_available_at": None,
        "reasons": reasons,
        "sample_type": "shadow_hypothesis",
        "included_in_account_win_rate": False,
    }


def build_shadow_daily_cases(advice_view, predictions, *, observed_at):
    """投影影子买卖的日度价格标签，保留身份、时序、未知原因和假设范围。"""
    now = _instant(observed_at)
    if not isinstance(advice_view, dict) or not isinstance(predictions, (list, tuple)):
        raise ValueError("advice view and prediction list required")
    if not isinstance(advice_view.get("strategy"), list) or not isinstance(
        advice_view.get("shadow"), list
    ):
        raise ValueError("strategy and shadow views required")
    strategy_index = {}
    for item in advice_view["strategy"]:
        if not isinstance(item, dict):
            raise ValueError("invalid strategy advice")
        key = (item.get("account_id"), item.get("request_id"))
        if key[0] not in ("frequency", "sentiment") or not _text(key[1]) or key in strategy_index:
            raise ValueError("invalid or duplicate strategy advice")
        strategy_index[key] = item
    prediction_index = {}
    for raw in predictions:
        prediction = Forecast.model_validate(raw)
        if not _text(prediction.prediction_id) or prediction.prediction_id in prediction_index:
            raise ValueError("invalid or duplicate prediction identity")
        prediction_index[prediction.prediction_id] = prediction
    cases, seen = [], set()
    for shadow in advice_view["shadow"]:
        if not isinstance(shadow, dict):
            raise ValueError("invalid shadow view")
        scenario_id, account, request = (
            shadow.get("scenario_id"),
            shadow.get("account_id"),
            shadow.get("request_id"),
        )
        if not _text(scenario_id) or scenario_id in seen:
            raise ValueError("invalid or duplicate shadow scenario")
        seen.add(scenario_id)
        strategy = strategy_index.get((account, request))
        observations = shadow.get("observations")
        if not isinstance(observations, list):
            raise ValueError("invalid shadow observations")
        reason = None
        try:
            if strategy is None or account not in ("frequency", "sentiment"):
                raise ValueError("strategy_advice_unknown")
            intent = AdviceIntent.model_validate(shadow["assumptions"]["intent"])
            prediction = prediction_index[intent.prediction_id]
            version = shadow["assumptions"]["scenario_version"]
            if (
                scenario_id != scenario_identity(account, request, version)
                or shadow["assumptions"].get("strategy_account") != account
                or shadow["assumptions"].get("method_id") != prediction.method_id
                or shadow["assumptions"].get("snapshot_sha256") != prediction.data_snapshot_sha256
                or intent.request_id != request
                or intent.action not in ("buy", "sell")
                or shadow.get("action") != intent.action
                or shadow.get("fund_code") != intent.fund_code
                or strategy.get("action") != intent.action
                or strategy.get("fund_code") != intent.fund_code
                or strategy.get("prediction_id") != intent.prediction_id
                or prediction.fund_code != intent.fund_code
                or prediction.target_nav_date != intent.execution_date
                or prediction.deadline != intent.deadline
                or prediction.p_up != intent.probability
                or prediction.mode != "forward"
                or prediction.late
                or not prediction.information_cutoff <= prediction.issued_at <= prediction.deadline
            ):
                raise ValueError("scenario_prediction_identity_or_time_mismatch")
            if shadow.get("status") != "submitted":
                raise ValueError("shadow_submission_unavailable")
            allowed = {"buy": {"confirmed"}, "sell": {"executed", "awaiting_payment", "paid"}}
            if shadow.get("order_status") not in allowed[intent.action]:
                raise ValueError("shadow_order_not_ready")
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            reason = str(exc) or "scenario_identity_unknown"
        if reason or not observations:
            cases.append(_unavailable(shadow, strategy, [reason or "daily_feedback_unavailable"]))
            continue
        date_counts = Counter(
            (entry.get("result") or {}).get("valuation_date")
            for entry in observations
            if isinstance(entry, dict) and isinstance(entry.get("result"), dict)
        )
        duplicated_dates = set()
        for entry in observations:
            valuation = (
                (entry.get("result") or {}).get("valuation_date")
                if isinstance(entry, dict)
                else None
            )
            if date_counts[valuation] > 1:
                if valuation not in duplicated_dates:
                    cases.append(
                        _unavailable(
                            shadow, strategy, ["duplicate_valuation_date"], valuation_date=valuation
                        )
                    )
                    duplicated_dates.add(valuation)
                continue
            try:
                if not isinstance(entry, dict) or not isinstance(entry.get("result"), dict):
                    raise ValueError("daily_feedback_invalid")
                result = entry["result"]
                if (
                    entry.get("account_id") != scenario_id
                    or result.get("account_id") != scenario_id
                    or entry.get("verified") is not True
                    or entry.get("source_status") != "verified"
                    or type(entry.get("version")) is not int
                    or entry["version"] < 1
                ):
                    raise ValueError("daily_feedback_unverified")
                day = date.fromisoformat(valuation)
                if day.isoformat() != valuation:
                    raise ValueError("invalid_valuation_date")
                captured = _instant(entry["captured_at"])
                if (
                    captured > now
                    or captured <= intent.deadline
                    or day < intent.execution_date
                    or day > captured.astimezone(ZoneInfo("Asia/Shanghai")).date()
                    or _instant(result["snapshot_at"]) != captured
                ):
                    raise ValueError("daily_feedback_time_unknown")
                executed_sales = _executed_sales(result, captured)
                if "sale_after_valuation_date" in result.get("reasons", []):
                    raise ValueError("shadow_sale_after_valuation")
                if intent.action == "buy":
                    metric = _BUY_METRIC
                    if (
                        result.get("buy_order_id") != shadow.get("detail")
                        or not _text(result.get("buy_order_id"))
                        or result.get("buy_status") != "confirmed"
                    ):
                        raise ValueError("shadow_buy_lot_unknown")
                else:
                    metric = _SELL_METRIC
                    if result.get("initial_holding_id") != scenario_id or result.get(
                        "price_reasons"
                    ):
                        raise ValueError("shadow_sell_price_unknown")
                    if shadow.get("detail") not in executed_sales:
                        raise ValueError("shadow_sell_order_not_executed")
                nav = result.get("nav")
                remaining = (
                    Decimal(str(result.get("remaining_units_exact")))
                    if intent.action == "buy"
                    else None
                )
                if remaining is not None and (not remaining.is_finite() or remaining < 0):
                    raise ValueError("shadow_remaining_units_unknown")
                fully_sold = remaining == 0 if remaining is not None else False
                if fully_sold and not executed_sales:
                    raise ValueError("shadow_sale_records_unavailable")
                if not fully_sold and (
                    not isinstance(nav, dict)
                    or nav.get("fund_code") != intent.fund_code
                    or nav.get("nav_date") != valuation
                    or _instant(nav["observed_at"]) > captured
                    or _instant(nav["observed_at"]) < _close(day)
                ):
                    raise ValueError("daily_nav_identity_or_time_mismatch")
                raw = result[metric]
                if not isinstance(raw, str) or raw != raw.strip():
                    raise ValueError("shadow_price_amount_unknown")
                amount = Decimal(raw)
                if not amount.is_finite():
                    raise ValueError("shadow_price_amount_invalid")
                label = "positive" if amount > 0 else "negative" if amount < 0 else "zero"
                if intent.action == "buy" and result.get("provisional_price_direction") != label:
                    raise ValueError("shadow_buy_direction_mismatch")
                cases.append(
                    {
                        "scenario_id": scenario_id,
                        "strategy_account": account,
                        "request_id": request,
                        "fund_code": intent.fund_code,
                        "prediction_id": prediction.prediction_id,
                        "action": intent.action,
                        "strategy_advice_status": strategy.get("advice_status"),
                        "valuation_date": valuation,
                        "metric": metric,
                        "metric_exact": str(amount),
                        "status": "observed",
                        "label": label,
                        "label_available_at": now.isoformat(),
                        "snapshot_captured_at": captured.isoformat(),
                        "observation_version": entry["version"],
                        "information_cutoff": prediction.information_cutoff.isoformat(),
                        "target_nav_date": prediction.target_nav_date.isoformat(),
                        "prediction": prediction.model_dump(mode="json"),
                        "assumptions": deepcopy(shadow["assumptions"]),
                        "source": deepcopy(entry.get("source")),
                        "sample_type": "shadow_hypothesis",
                        "label_quality": "provisional_shadow_price",
                        "included_in_account_win_rate": False,
                        "reasons": deepcopy(result.get("reasons", [])),
                    }
                )
            except (KeyError, TypeError, ValueError, AttributeError, InvalidOperation) as exc:
                cases.append(
                    _unavailable(
                        shadow,
                        strategy,
                        [str(exc) or "daily_feedback_unknown"],
                        valuation_date=valuation,
                    )
                )
    return {
        "generated_at": now.isoformat(),
        "input_authentication": "caller_supplied",
        "source_authentication": "unknown",
        "independent_time_authentication": "unknown",
        "label_available_time_basis": "caller_observation",
        "account_win_rate_scope": False,
        "cases": cases,
        "errors": deepcopy(advice_view.get("errors", [])),
    }
