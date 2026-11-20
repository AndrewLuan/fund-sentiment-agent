# 功能概述：在调用方持有的模拟账户写事务内处理一条已核验的基金建议。
# 主要职责：复用 PaperStore 建议、订单及结果事务，按精确现金和可用份额决定处理结果。
# 代码库关系：复用 AdviceIntent、FundRules 及 main_strategy_sizing_v2，不接入日常入口。
# 输入输出与副作用：仅写调用方提供的模拟账户事务；提交、回滚、连接身份、冻结动作、
# 周期互斥和执行权限由调用方负责，本模块不认证这些声明或授权真实交易；基金数、
# 最低申购额、基金规则和账户初始本金均须由上层在同事务内核对事前冻结计划。

import json
from copy import deepcopy
from decimal import Decimal, InvalidOperation, localcontext
from zoneinfo import ZoneInfo

from . import main_strategy_sizing_v2 as sizing
from .paper import ALLOCATION_CONTEXT, AdviceIntent, FundRules, _day, _instant


def _number(value, *, positive=False):
    try:
        number = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError("invalid account quantity") from exc
    if not number.is_finite() or number < 0 or (positive and number == 0):
        raise ValueError("invalid account quantity")
    return number


def _result(advice, order, *, created, existing_advice_reconciled=False):
    return {
        "status": advice["status"],
        "advice": deepcopy(advice),
        "order": deepcopy(order),
        "created": created,
        "existing_advice_reconciled": existing_advice_reconciled,
        "commit_status": "caller_managed_uncommitted",
        "input_authentication": "caller_declared",
        "frozen_parameters_authentication": "caller_declared",
        "connection_identity_authentication": "caller_declared",
        "transaction_lock_authentication": "caller_declared",
        "execution_authorized": False,
        "formal_model_authorization": False,
        "independent_time_authentication": "unknown",
    }


def _existing(store, db, account_id, intent, rules, state, hold_reason):
    advices = [
        row for row in state.get("advices", []) if row["intent"]["request_id"] == intent.request_id
    ]
    if len(advices) > 1:
        raise ValueError("duplicate advice identity")
    row = db.execute(
        "SELECT payload, order_id FROM requests WHERE account=? AND request=?",
        (account_id, intent.request_id),
    ).fetchone()
    if not advices:
        if row is not None:
            raise ValueError("order request has no matching advice")
        return None
    advice = advices[0]
    if advice["intent"] != intent.model_dump(mode="json"):
        raise ValueError("advice identity reused with different intent")
    if row is None:
        if advice["status"] == "pending" and advice["result"] is None:
            return None
        if advice["status"] not in {"hold", "blocked"} or not isinstance(advice["result"], dict):
            raise ValueError("advice outcome lacks matching order")
        if (
            advice["result"].get("status") != advice["status"]
            or advice["result"].get("order_id") is not None
            or (advice["status"] == "hold" and advice["result"].get("reason") != hold_reason)
        ):
            raise ValueError("advice outcome is inconsistent")
        return _result(advice, None, created=False)
    payload = json.loads(row[0])
    orders = [order for order in state["orders"] if order.get("order_id") == row[1]]
    if len(orders) != 1:
        raise ValueError("order request identity unavailable")
    order = orders[0]
    keys = ("fund_code", "side", "execution_date", "rules", "amount", "units", "prediction_id")
    if (
        payload != {key: order[key] for key in keys}
        or payload["fund_code"] != intent.fund_code
        or payload["side"] != intent.action
        or payload["execution_date"] != intent.execution_date.isoformat()
        or payload["prediction_id"] != intent.prediction_id
        or payload["rules"] != rules.model_dump(mode="json")
    ):
        raise ValueError("existing order differs from frozen intent")
    reconciled = False
    if advice["status"] == "pending" and advice["result"] is None:
        advice = store._resolve_advice_tx(
            db,
            account_id,
            intent.request_id,
            status="submitted",
            reason="order_submitted",
            order_id=row[1],
        )
        reconciled = True
    elif (
        advice["status"] != "submitted"
        or not isinstance(advice["result"], dict)
        or advice["result"].get("status") != "submitted"
        or advice["result"].get("order_id") != row[1]
    ):
        raise ValueError("existing order and advice outcome differ")
    return _result(advice, order, created=False, existing_advice_reconciled=reconciled)


def apply_frozen_intent_tx(
    store, db, *, account_id, intent, rules, fund_count, min_buy_amount, hold_reason
):
    """消费调用者已核验的动作及计划字段；事务和最终写后观察均由调用者负责。"""
    if not db.in_transaction:
        raise ValueError("active transaction required")
    if account_id != "sentiment":
        raise ValueError("sentiment account required")
    intent = AdviceIntent.model_validate(intent)
    rules = FundRules.model_validate(rules)
    minimum = _number(min_buy_amount, positive=True)
    if not isinstance(hold_reason, str) or not hold_reason.strip():
        raise ValueError("frozen hold reason required")
    if type(fund_count) is not int or fund_count <= 0:
        raise ValueError("invalid frozen fund count")
    with localcontext(ALLOCATION_CONTEXT):
        state = store._load(db, account_id)
        initial = _number(state["initial_cash"], positive=True)
        _number(state["cash"])
        prior = _existing(store, db, account_id, intent, rules, state, hold_reason)
        if prior is not None:
            return prior
        if _instant(store.clock()) > _instant(intent.deadline):
            raise ValueError("advice deadline has passed")
        old_other = [
            deepcopy(row)
            for row in state.get("advices", [])
            if row["intent"]["request_id"] != intent.request_id
        ]
        recorded = store._record_advice_batch_tx(db, account_id, [intent])[intent.request_id]
        after = store._load(db, account_id)
        new_other = [
            row
            for row in after.get("advices", [])
            if row["intent"]["request_id"] != intent.request_id
        ]
        if old_other != new_other:
            raise ValueError("unrelated advice was changed")
        if recorded["status"] != "pending" or recorded["result"] is not None:
            raise ValueError("new advice is not pending")
        orders = [order for order in after["orders"] if order["fund_code"] == intent.fund_code]
        lots = [lot for lot in after["lots"] if lot["fund_code"] == intent.fund_code]
        total = sum((_number(lot["units"]) for lot in lots), Decimal(0))
        today = _instant(store.clock()).astimezone(ZoneInfo("Asia/Shanghai")).date()
        available = sum(
            (
                _number(lot["units"])
                for lot in lots
                if _day(lot.get("available_date", lot["confirm_date"])) <= today
            ),
            Decimal(0),
        )
        status, reason, order = None, None, None
        if any(order["status"] not in {"confirmed", "paid"} for order in orders):
            status, reason = "blocked", "pending_order"
        elif any(order["execution_date"] == intent.execution_date.isoformat() for order in orders):
            status, reason = "blocked", "already_ordered"
        elif intent.action == "hold":
            status, reason = "hold", hold_reason
        elif intent.action == "buy" and total > 0:
            status, reason = "blocked", "already_holding"
        elif intent.action == "sell" and available == 0:
            status, reason = "blocked", "no_available_units"
        elif (intent.action == "buy" and not rules.subscription_allowed) or (
            intent.action == "sell" and not rules.redemption_allowed
        ):
            status, reason = "blocked", "transaction_closed"
        else:
            kwargs = {}
            if intent.action == "buy":
                amount = sizing.exact_order_amount(
                    sizing.equal_sleeve_cap(initial, fund_count), after["cash"]
                )
                if amount < minimum:
                    status, reason = "blocked", "insufficient_cash"
                else:
                    kwargs["amount"] = str(amount)
            else:
                kwargs["units"] = str(available)
            if status is None:
                order = store._submit_order_tx(
                    db,
                    account_id,
                    intent.request_id,
                    intent.fund_code,
                    intent.action,
                    intent.execution_date,
                    rules,
                    prediction_id=intent.prediction_id,
                    **kwargs,
                )
                status, reason = "submitted", "order_submitted"
        advice = store._resolve_advice_tx(
            db,
            account_id,
            intent.request_id,
            status=status,
            reason=reason,
            order_id=order["order_id"] if order is not None else None,
        )
        if _instant(store.clock()) > _instant(intent.deadline):
            raise ValueError("advice deadline passed during transaction")
        return _result(advice, order, created=True)
