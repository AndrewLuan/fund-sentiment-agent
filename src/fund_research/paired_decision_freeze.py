"""纯构造配对建议草案；输入是调用方声明，保持未认证与不可执行。

同一时间戳下确认顺序缺少细粒度记录时，FIFO 复核可能保守地返回未知。
"""

import json
from datetime import date, datetime, time
from decimal import Decimal, InvalidOperation, localcontext
from zoneinfo import ZoneInfo

from . import paired_action_registry
from .paired_action_rules import nav_intent, paired_candidate_intent
from .paired_portfolio_protocol import PairedProtocol, _digest
from .paper import ALLOCATION_CONTEXT, FundRules, _instant, _offset


def _validate_lot_balances(fund, orders, lots):
    """按 PaperStore 的 Decimal 上下文核对批次原始份额和卖出分配。"""
    with localcontext(ALLOCATION_CONTEXT):
        fund_lots = [lot for lot in lots if lot.get("fund_code") == fund]
        buy_ids = [lot.get("buy_order_id") for lot in fund_lots]
        if any(not isinstance(key, str) or not key for key in buy_ids) or len(set(buy_ids)) != len(
            buy_ids
        ):
            raise ValueError("duplicate or unknown lot source")
        all_buy_ids = [lot["buy_order_id"] for lot in lots if lot.get("buy_order_id")]
        if any(all_buy_ids.count(key) != 1 for key in buy_ids):
            raise ValueError("duplicate lot source")
        lot_ids = [lot["lot_id"] for lot in lots if lot.get("lot_id") is not None]
        if any(not isinstance(key, str) or not key for key in lot_ids) or len(set(lot_ids)) != len(
            lot_ids
        ):
            raise ValueError("duplicate or invalid lot identity")
        buys = [
            o
            for o in orders
            if o.get("fund_code") == fund
            and o.get("side") == "buy"
            and o.get("status") == "confirmed"
        ]
        sources = {o.get("order_id"): o for o in buys}
        if len(sources) != len(buys) or set(sources) != set(buy_ids):
            raise ValueError("lot and buy identities mismatch")
        order_index = {id(order): index for index, order in enumerate(orders)}
        creation_keys = [
            (
                _instant(sources[lot["buy_order_id"]]["confirmed_recorded_at"]),
                order_index[id(sources[lot["buy_order_id"]])],
            )
            for lot in fund_lots
        ]
        if creation_keys != sorted(creation_keys):
            raise ValueError("lot creation order unavailable")
        remaining = {}
        for lot in fund_lots:
            key = lot["buy_order_id"]
            original = Decimal(str(sources[key]["units"]))
            declared = Decimal(str(lot["initial_units_exact"]))
            current = Decimal(str(lot["units"]))
            if (
                any(not value.is_finite() for value in (original, declared, current))
                or original <= 0
                or declared != original
                or not 0 <= current <= original
            ):
                raise ValueError("invalid lot units")
            if date.fromisoformat(lot["available_date"]) < date.fromisoformat(lot["confirm_date"]):
                raise ValueError("lot availability before confirmation")
            remaining[key] = original
        sales = sorted(
            [o for o in orders if o.get("fund_code") == fund and o.get("side") == "sell"],
            key=lambda order: (_instant(order["executed_recorded_at"]), order_index[id(order)]),
        )
        for order in sales:
            if (
                order.get("status") != "paid"
                or order.get("allocation_policy") != "fifo_decimal28_half_even_v1"
            ):
                raise ValueError("sell allocation unavailable")
            allocations = order["allocations"]
            total = Decimal(str(order["units"]))
            if (
                not isinstance(allocations, list)
                or not allocations
                or not total.is_finite()
                or total <= 0
            ):
                raise ValueError("invalid sell allocation")
            left = total
            seen = set()
            expected = []
            sell_key = (_instant(order["executed_recorded_at"]), order_index[id(order)])
            submitted_day = (
                _instant(order["submitted_at"]).astimezone(ZoneInfo("Asia/Shanghai")).date()
            )
            for lot, created in zip(fund_lots, creation_keys, strict=True):
                key = lot["buy_order_id"]
                if created > sell_key or date.fromisoformat(lot["available_date"]) > submitted_day:
                    continue
                take = min(remaining[key], left)
                if take > 0:
                    expected.append((key, take))
                    left -= take
                if left == 0:
                    break
            if left != 0:
                raise ValueError("sell exceeds available FIFO units")
            left = total
            actual = []
            for allocation in allocations:
                key = allocation.get("buy_order_id")
                qty = Decimal(str(allocation["units_exact"]))
                if (
                    key not in remaining
                    or key in seen
                    or allocation.get("initial_holding_id")
                    or not qty.is_finite()
                    or qty <= 0
                ):
                    raise ValueError("invalid sell allocation source")
                seen.add(key)
                actual.append((key, qty))
                left -= qty
                remaining[key] -= qty
                if left < 0 or remaining[key] < 0:
                    raise ValueError("sell allocation exceeds units")
            if left != 0:
                raise ValueError("sell allocation units mismatch")
            if actual != expected:
                raise ValueError("sell allocation violates FIFO")
        if any(remaining[lot["buy_order_id"]] != Decimal(str(lot["units"])) for lot in fund_lots):
            raise ValueError("lot units do not conserve")


def build_cohort_draft(protocol, observations, arm_states, rule_parameters, *, as_of):
    """绑定相同预测、显式截止与两臂状态；异常数据保留未知。"""
    config = PairedProtocol.model_validate(protocol).model_dump(mode="json")
    try:
        observations = json.loads(json.dumps(observations, allow_nan=False))
        arm_states = json.loads(json.dumps(arm_states, allow_nan=False))
        rule_parameters = json.loads(json.dumps(rule_parameters, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError("JSON input required") from exc
    now = _instant(as_of)
    if not isinstance(observations, dict) or set(observations) - set(config["funds"]):
        raise ValueError("invalid observation fund scope")
    if not isinstance(arm_states, dict) or set(arm_states) != {"baseline", "candidate"}:
        raise ValueError("both arm states required")
    if not isinstance(rule_parameters, dict) or set(rule_parameters) != {"baseline", "candidate"}:
        raise ValueError("both action rules required")
    for arm, rule in rule_parameters.items():
        if not isinstance(rule, dict):
            raise ValueError("invalid action rule projection")
        if "created" in rule and type(rule["created"]) is not bool:
            raise ValueError("invalid action rule created flag")
        if (
            "durability_receipt" in rule
            and rule["durability_receipt"] is not None
            and not isinstance(rule["durability_receipt"], dict)
        ):
            raise ValueError("invalid action rule receipt")
        rule_parameters[arm] = {
            key: value
            for key, value in rule.items()
            if key not in ("created", "durability_receipt")
        }
    input_identity = dict(
        protocol=config,
        observations=observations,
        arm_states=arm_states,
        rule_parameters=rule_parameters,
        as_of=now.isoformat(),
    )
    result = dict(
        draft_id=_digest(input_identity),
        protocol_sha256=_digest(config),
        as_of=now.isoformat(),
        identity_status="caller_declared_unverified",
        execution_authorized=False,
        arms={},
        funds=[],
    )
    state_ids = []
    for arm in ("baseline", "candidate"):
        state = arm_states[arm]
        result["arms"][arm] = dict(
            account_id=state.get("account_id") if isinstance(state, dict) else None,
            state_sha256=_digest(state),
            rule=config[f"{arm}_action_rule"],
        )
        state_ids.append(result["arms"][arm]["account_id"])
    if any(not isinstance(x, str) or not x for x in state_ids) or len(set(state_ids)) != 2:
        raise ValueError("distinct arm accounts required")
    reserved = {"baseline": Decimal(0), "candidate": Decimal(0)}
    for fund in sorted(config["funds"]):
        item = dict(
            fund_code=fund,
            prediction_id=None,
            deadline=None,
            observation=observations.get(fund),
            arms={},
        )
        observation = observations.get(fund)
        for arm in ("baseline", "candidate"):
            decision = dict(status="unknown", action="unknown", nav_action="unknown", reason=None)
            try:
                state, rules = arm_states[arm], rule_parameters[arm]
                if not isinstance(observation, dict) or observation["fund_code"] != fund:
                    raise ValueError("prediction unavailable")
                prediction_id = observation["prediction_id"]
                if not isinstance(prediction_id, str) or not prediction_id:
                    raise ValueError("prediction identity unavailable")
                deadline = _instant(observation["deadline"])
                issued = _instant(observation["issued_at"])
                cutoff = _instant(observation["information_cutoff"])
                target = date.fromisoformat(observation["target_nav_date"])
                local_day = now.astimezone(ZoneInfo("Asia/Shanghai")).date()
                configured_cutoff = datetime.combine(
                    local_day,
                    time.fromisoformat(config["observation_cutoff"]),
                    tzinfo=ZoneInfo(config["timezone"]),
                )
                if (
                    target.isoformat() != observation["target_nav_date"]
                    or target <= local_day
                    or not _instant(config["start_at"]) <= cutoff <= issued <= now <= deadline
                    or target > date.fromisoformat(config["end_date"])
                    or deadline != configured_cutoff
                ):
                    raise ValueError("prediction time invalid or expired")
                if observation.get("mode") != "forward" or observation.get("late") is not False:
                    raise ValueError("prediction mode unknown")
                item["prediction_id"], item["deadline"] = prediction_id, deadline.isoformat()
                if (
                    not isinstance(state, dict)
                    or _instant(state["captured_at"]) > now
                    or _instant(state["captured_at"]) < cutoff
                ):
                    raise ValueError("arm state time invalid")
                params = rules["identity"]["parameters"]
                expected_params = paired_action_registry._parameters(
                    arm,
                    params["buy_threshold"],
                    params["sell_threshold"],
                    params.get("min_net_profit_probability"),
                )
                if (
                    rules["rule_id"] != config[f"{arm}_action_rule"]["identity"]
                    or rules["event_sha256"] != config[f"{arm}_action_rule"]["sha256"]
                    or rules["rule_id"] != _digest(rules["identity"])
                    or rules["event_sha256"]
                    != _digest({k: v for k, v in rules.items() if k != "event_sha256"})
                    or rules["status"] != "committed"
                    or rules["identity"]["source_sha256"] != paired_action_registry._LOADED_SOURCE
                    or paired_action_registry._source_hash()
                    != paired_action_registry._LOADED_SOURCE
                    or params != expected_params
                    or _instant(rules["recorded_at"]) >= _instant(config["start_at"])
                ):
                    raise ValueError("action rule identity mismatch")
                fund_rules = FundRules.model_validate(config["funds"][fund]["rules"])
                if target != _offset(local_day, 1, fund_rules):
                    raise ValueError("target is not next open session")
                p = observation["p_up"]
                nav = nav_intent(
                    p,
                    buy_threshold=params["buy_threshold"],
                    sell_threshold=params["sell_threshold"],
                )
                if arm == "candidate" and nav == "buy":
                    q = observation.get("net_profit_probability")
                    if (
                        observation.get("net_profit_prediction_id") != prediction_id
                        or observation.get("net_profit_model_id")
                        != config["candidate_model"]["identity"]
                        or not issued <= _instant(observation["net_profit_observed_at"]) <= now
                    ):
                        q = None
                    action = paired_candidate_intent(
                        p,
                        q,
                        buy_threshold=params["buy_threshold"],
                        sell_threshold=params["sell_threshold"],
                        min_net_profit_probability=params["min_net_profit_probability"],
                    )
                else:
                    action = dict(nav_action=nav, action=nav, reason="nav_threshold")
                orders, lots = state["orders"], state["lots"]
                if not isinstance(orders, list) or not isinstance(lots, list):
                    raise ValueError("arm ledger unavailable")
                for order in orders:
                    submitted = _instant(order["submitted_at"])
                    if submitted > _instant(state["captured_at"]):
                        raise ValueError("future order")
                    for key in (
                        "nav_observed_at",
                        "executed_recorded_at",
                        "confirmed_recorded_at",
                        "paid_recorded_at",
                    ):
                        if order.get(key) is not None and _instant(order[key]) > _instant(
                            state["captured_at"]
                        ):
                            raise ValueError("future order state")
                    if order.get("status") in ("confirmed", "paid"):
                        keys = ["nav_observed_at", "executed_recorded_at", "confirmed_recorded_at"]
                        if order["status"] == "paid":
                            keys.append("paid_recorded_at")
                        times = [_instant(order[key]) for key in keys]
                        if times != sorted(times) or times[0] < submitted:
                            raise ValueError("invalid order time sequence")
                if any(
                    o.get("fund_code") == fund
                    and (
                        o.get("status") not in ("confirmed", "paid")
                        or _instant(o["submitted_at"]).astimezone(ZoneInfo("Asia/Shanghai")).date()
                        == local_day
                        or date.fromisoformat(o["execution_date"]) == target
                    )
                    for o in orders
                ):
                    raise ValueError("pending fund order")
                cash = Decimal(str(state["cash"]))
                if not cash.is_finite() or cash < 0:
                    raise ValueError("invalid cash")
                _validate_lot_balances(fund, orders, lots)
                units = Decimal(0)
                available = Decimal(0)
                for lot in lots:
                    if lot.get("fund_code") != fund:
                        continue
                    for key in ("created_at", "confirmed_recorded_at"):
                        if lot.get(key) is not None and _instant(lot[key]) > _instant(
                            state["captured_at"]
                        ):
                            raise ValueError("future lot state")
                    qty = Decimal(str(lot["units"]))
                    if not qty.is_finite() or qty < 0:
                        raise ValueError("invalid lot units")
                    day = date.fromisoformat(lot["available_date"])
                    confirmed = date.fromisoformat(lot["confirm_date"])
                    if (
                        confirmed
                        > _instant(state["captured_at"])
                        .astimezone(ZoneInfo("Asia/Shanghai"))
                        .date()
                    ):
                        raise ValueError("future lot confirmation")
                    sources = [
                        o
                        for o in orders
                        if o.get("order_id") == lot.get("buy_order_id")
                        and o.get("side") == "buy"
                        and o.get("status") == "confirmed"
                        and o.get("fund_code") == fund
                    ]
                    if (
                        not lot.get("buy_order_id")
                        or len(sources) != 1
                        or sources[0].get("confirm_date") != lot["confirm_date"]
                    ):
                        raise ValueError("lot confirmation source unavailable")
                    units += qty
                    if day <= local_day:
                        available += qty
                proposed = action["action"]
                if proposed == "unknown":
                    raise ValueError(action["reason"])
                decision.update(
                    status="draft",
                    action=proposed,
                    nav_action=nav,
                    reason=action["reason"],
                    cash_exact=str(cash),
                    units_exact=str(units),
                    available_units_exact=str(available),
                )
                if (proposed == "buy" and not fund_rules.subscription_allowed) or (
                    proposed == "sell" and not fund_rules.redemption_allowed
                ):
                    decision.update(status="blocked", reason="transaction_closed")
                    item["arms"][arm] = decision
                    continue
                if proposed == "buy" and (
                    units > 0
                    or cash - reserved[arm] < Decimal(config["funds"][fund]["initial_budget"])
                ):
                    decision.update(
                        status="blocked",
                        reason="already_holding" if units > 0 else "insufficient_cash",
                    )
                if proposed == "buy" and decision["status"] == "draft":
                    reserved[arm] += Decimal(config["funds"][fund]["initial_budget"])
                if proposed == "sell" and available <= 0:
                    decision.update(status="blocked", reason="no_available_units")
            except (KeyError, TypeError, ValueError, InvalidOperation, ArithmeticError) as exc:
                decision["reason"] = str(exc)
            item["arms"][arm] = decision
        result["funds"].append(item)
    return result
