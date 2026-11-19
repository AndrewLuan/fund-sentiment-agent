"""比较调用方提供的双臂模拟账户与共同净值快照。

evaluate_paired_snapshots 验证暂定比较协议、两臂静态身份和逐基金行情日期，
复用 paired_store 的账户布局及 PaperStore._report_state 的现金、待结算、份额、
模拟费用与已登记分红估值，并核对买入批次身份、订单预留资金、待到账款项及分红金额；
待成交赎回按提交与观察时的份额可用时间核对预留数量。
每个观察日使用同一份逐基金净值；按冻结日历核对最近已收盘开放日，
缺价、净值延迟、超额预留或账户状态未知时该日不可比。
由可比权益计算累计收益、超额收益和含初始本金的观察回撤；存在
缺失日期时最大回撤标为未知，另给已观察点的回撤下界。

调用方提供协议事件身份、期望观察日期、每日日终账户状态、统一行情和观察时间。
本模块为纯投影，不读取或写入账本、行情、订单或用户提醒；输入、来源和期望日期
均为调用方声明，公司行为覆盖和账户资金守恒保持未知。PaperStore 的权益输出
为浮点，本模块用 Decimal 计算其投影结果，保留模拟估值精度边界。逐批已完成交易
和账户胜率由独立适配器核验，不在这里根据订单状态推断最终净利。
"""

import math
import re
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation, localcontext
from zoneinfo import ZoneInfo

from . import paired_store, provisional_paired_store
from .generic_paired_carrier_policy import GenericPairedCarrierPolicy
from .paired_portfolio_protocol import FundProtocol, _digest
from .paper import PaperStore, _close, _instant, _session
from .provisional_comparison_policy import ProvisionalComparisonPolicy

_ZONE = ZoneInfo("Asia/Shanghai")
_HEX = re.compile(r"^[a-f0-9]{64}$")
_ARMS = ("baseline", "candidate")


def _day(value):
    if not isinstance(value, str):
        raise ValueError("observation date must be an ISO date")
    result = date.fromisoformat(value)
    if result.isoformat() != value:
        raise ValueError("observation date must be canonical")
    return result


def _timestamp(value):
    if not isinstance(value, (str, datetime)):
        raise ValueError("observation time must be an aware datetime")
    return _instant(value)


def _amount(value, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        raise ValueError("invalid amount")
    try:
        amount = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("invalid amount") from exc
    if not amount.is_finite() or amount < 0 or (positive and amount == 0):
        raise ValueError("invalid amount")
    return amount


def _parse_policy(policy):
    version = (
        policy.get("schema_version")
        if isinstance(policy, dict)
        else getattr(policy, "schema_version", None)
    )
    model = (
        GenericPairedCarrierPolicy
        if version == "generic_paired_carrier_v2"
        else ProvisionalComparisonPolicy
    )
    return model.model_validate(policy)


def _identity(identity):
    if not isinstance(identity, dict) or set(identity) != {
        "protocol",
        "protocol_event_id",
        "protocol_event_sha256",
    }:
        raise ValueError("paired identity fields invalid")
    content = _parse_policy(identity["protocol"]).model_dump(mode="json")
    if content != identity["protocol"]:
        raise ValueError("paired identity protocol must be canonical")
    if (
        not isinstance(identity["protocol_event_id"], str)
        or not identity["protocol_event_id"].strip()
        or identity["protocol_event_id"] != identity["protocol_event_id"].strip()
        or not isinstance(identity["protocol_event_sha256"], str)
        or not _HEX.fullmatch(identity["protocol_event_sha256"])
    ):
        raise ValueError("paired protocol event identity invalid")
    if (
        provisional_paired_store._identity(
            content, identity["protocol_event_id"], identity["protocol_event_sha256"]
        )
        != identity
    ):
        raise ValueError("paired identity mismatch")
    return _parse_policy(content), paired_store._states(identity)


def _history(coverage, funds, day, observed, *, require_current_nav=True):
    """构建一份供两臂共同使用的行情；未齐全时返回逐基金原因。"""
    if not isinstance(coverage, dict) or set(coverage) - set(funds):
        raise ValueError("coverage fund scope invalid")
    rows, versions, reasons = [], {}, {}
    for fund in sorted(funds):
        entry = coverage.get(fund)
        if not isinstance(entry, dict) or entry.get("status") != "available":
            reasons[fund] = "fund_nav_unavailable"
            continue
        try:
            if set(entry) != {"status", "nav_date", "nav", "observed_at", "source_sha256"}:
                raise ValueError("fund NAV fields invalid")
            nav_date = _day(entry["nav_date"])
            known_at = _timestamp(entry["observed_at"])
            nav = _amount(entry["nav"], positive=True)
            source = entry["source_sha256"]
            if (
                nav_date > day
                or nav_date > known_at.astimezone(_ZONE).date()
                or known_at < _close(nav_date)
                or known_at > observed
                or not isinstance(source, str)
                or not _HEX.fullmatch(source)
            ):
                raise ValueError("fund NAV identity or time invalid")
            if require_current_nav:
                fund_config = funds[fund]
                rules = (
                    fund_config.rules
                    if isinstance(fund_config, FundProtocol)
                    else FundProtocol.model_validate(fund_config).rules
                )
                check_day = day
                while check_day > nav_date:
                    if _close(check_day) <= observed and _session(check_day, rules):
                        reasons[fund] = "fund_nav_pending"
                        break
                    check_day -= timedelta(days=1)
                if fund in reasons:
                    continue
            rows.append(
                {
                    "fund_code": fund,
                    "nav_date": nav_date.isoformat(),
                    "nav": str(nav),
                    "observed_at": known_at.isoformat(),
                }
            )
            versions[fund] = {
                "nav_date": nav_date.isoformat(),
                "observed_at": known_at.isoformat(),
                "source_sha256": source,
                "nav_exact": str(nav),
            }
        except (KeyError, TypeError, ValueError, OverflowError):
            reasons[fund] = "fund_nav_invalid"
    return rows, versions, reasons


def _state_report(state, expected, history, observed):
    """用 PaperStore 的单账户估值，保持身份及非负资金的基本约束。"""
    if not isinstance(state, dict) or any(
        state.get(key) != expected[key] for key in ("account_id", "name", "initial_cash", "policy")
    ):
        raise ValueError("paired account identity mismatch")
    _amount(state.get("cash"))
    _amount(state.get("fees_paid"))
    if not all(isinstance(state.get(key), list) for key in ("orders", "lots", "equity_curve")):
        raise ValueError("paired account state invalid")
    nav_dates = {row["fund_code"]: _day(row["nav_date"]) for row in history}
    funds = set(nav_dates)
    order_ids = {}
    for order in state["orders"]:
        if (
            not isinstance(order, dict)
            or order.get("fund_code") not in funds
            or not isinstance(order.get("order_id"), str)
            or not order["order_id"]
            or order["order_id"] in order_ids
            or order.get("submitted_at") is None
            or order.get("side") not in ("buy", "sell")
        ):
            raise ValueError("paired order invalid")
        order_ids[order["order_id"]] = order
        valid_statuses = (
            {"pending", "executed", "confirmed"}
            if order["side"] == "buy"
            else {"pending", "executed", "awaiting_payment", "paid"}
        )
        if order.get("status") not in valid_statuses:
            raise ValueError("paired order status invalid")
        if order["side"] == "buy" and order["status"] == "pending":
            _amount(order.get("amount"), positive=True)
        if order["side"] == "buy" and order["status"] == "executed":
            _amount(order.get("units"), positive=True)
            _amount(order.get("nav"), positive=True)
        if order["side"] == "sell" and order["status"] in ("executed", "awaiting_payment"):
            _amount(order.get("proceeds"))
        for field in (
            "submitted_at",
            "executed_recorded_at",
            "confirmed_recorded_at",
            "paid_recorded_at",
        ):
            if order.get(field) is not None and _timestamp(order[field]) > observed:
                raise ValueError("paired order after observation")
        if (
            order.get("status") != "pending"
            and _day(order["execution_date"]) > nav_dates[order["fund_code"]]
        ):
            raise ValueError("paired fund NAV precedes executed order")
    lot_buy_ids = set()
    for lot in state["lots"]:
        if not isinstance(lot, dict) or lot.get("fund_code") not in funds:
            raise ValueError("paired lot fund invalid")
        buy = order_ids.get(lot.get("buy_order_id"))
        if (
            not buy
            or buy.get("side") != "buy"
            or buy.get("status") != "confirmed"
            or buy.get("fund_code") != lot["fund_code"]
            or _day(lot["confirm_date"]) > observed.astimezone(_ZONE).date()
            or _day(lot.get("available_date", lot["confirm_date"])) < _day(lot["confirm_date"])
        ):
            raise ValueError("paired lot identity or time invalid")
        buy_id = lot["buy_order_id"]
        if buy_id in lot_buy_ids:
            raise ValueError("duplicate paired buy lot")
        lot_buy_ids.add(buy_id)
        units = _amount(lot.get("units"))
        if buy.get("units") is not None and units > _amount(buy["units"], positive=True):
            raise ValueError("paired lot exceeds original buy units")
    available_units = {fund: Decimal(0) for fund in funds}
    reserved_units = {fund: Decimal(0) for fund in funds}
    observation_day = observed.astimezone(_ZONE).date()
    for lot in state["lots"]:
        if _day(lot.get("available_date", lot["confirm_date"])) <= observation_day:
            available_units[lot["fund_code"]] += _amount(lot["units"])
    for order in state["orders"]:
        if order["side"] == "sell" and order["status"] == "pending":
            fund = order["fund_code"]
            units = _amount(order.get("units"), positive=True)
            submitted_day = _timestamp(order["submitted_at"]).astimezone(_ZONE).date()
            available_at_submission = sum(
                (
                    _amount(lot["units"])
                    for lot in state["lots"]
                    if lot["fund_code"] == fund
                    and _day(lot.get("available_date", lot["confirm_date"])) <= submitted_day
                ),
                Decimal(0),
            )
            if units > available_at_submission:
                raise ValueError("paired pending sell exceeds units available at submission")
            reserved_units[fund] += units
    if any(reserved_units[fund] > available_units[fund] for fund in funds):
        raise ValueError("paired pending sells exceed available units")
    dividends = state.get("cash_dividends", [])
    if not isinstance(dividends, list):
        raise ValueError("paired dividend state invalid")
    for dividend in dividends:
        if not isinstance(dividend, dict) or any(
            dividend.get(field) is not None and _timestamp(dividend[field]) > observed
            for field in ("recognized_at", "paid_at")
        ):
            raise ValueError("paired dividend time invalid")
        if dividend.get("status") not in ("registered", "receivable", "paid"):
            raise ValueError("paired dividend status invalid")
        _amount(dividend.get("amount_exact"))
    report = PaperStore._report_state(state, history, observed)
    equity = report["equity"]
    if (
        isinstance(equity, bool)
        or not isinstance(equity, (int, float))
        or not math.isfinite(equity)
        or equity < 0
    ):
        raise ValueError("paired equity unavailable")
    statuses = {}
    for order in state["orders"]:
        status = order.get("status")
        if status in ("pending", "executed", "confirmed", "awaiting_payment", "paid"):
            statuses[status] = statuses.get(status, 0) + 1
        else:
            raise ValueError("paired order status invalid")
    return Decimal(str(equity)), {
        "cash": report["cash"],
        "pending_cash": report["pending_cash"],
        "fees_paid": report["fees_paid"],
        "orders_by_status": statuses,
        "valuation_unavailable_funds": report["valuation_unavailable_funds"],
    }


def _drawdown(initial, equities):
    peak, worst = initial, Decimal(0)
    for equity in equities:
        peak = max(peak, equity)
        worst = max(worst, (peak - equity) / peak)
    return worst


def evaluate_paired_snapshots(*, identity, expected_dates, observations, as_of):
    """以共同价格和显式日期计算本地模拟双臂的暂定可比结果。"""
    policy, initial_states = _identity(identity)
    now = _timestamp(as_of)
    if not isinstance(expected_dates, list) or not isinstance(observations, list):
        raise ValueError("expected dates and observations must be lists")
    days = [_day(value) for value in expected_dates]
    if days != sorted(set(days)) or any(
        day < policy.start_at.astimezone(_ZONE).date()
        or day > policy.end_date
        or day > now.astimezone(_ZONE).date()
        for day in days
    ):
        raise ValueError("invalid expected observation dates")
    by_day = {}
    for item in observations:
        if not isinstance(item, dict) or set(item) != {
            "valuation_date",
            "observed_at",
            "coverage",
            "accounts",
        }:
            raise ValueError("invalid paired observation fields")
        day = _day(item["valuation_date"])
        if day in by_day or day not in days:
            raise ValueError("duplicate or unexpected observation date")
        by_day[day] = item
    expected = {state["policy"]["arm"]: state for state in initial_states}
    initial = _amount(initial_states[0]["initial_cash"], positive=True)
    points, series = [], {arm: [] for arm in _ARMS}
    with localcontext() as context:
        context.prec = 50
        for day in days:
            item = by_day.get(day)
            point = {"valuation_date": day.isoformat(), "status": "unknown", "reasons": []}
            if item is None:
                point["reasons"].append("observation_missing")
                points.append(point)
                continue
            try:
                observed = _timestamp(item["observed_at"])
                if (
                    observed > now
                    or observed < _timestamp(policy.start_at)
                    or observed.astimezone(_ZONE).date() != day
                ):
                    raise ValueError("observation time does not match valuation date")
                if not isinstance(item["accounts"], dict) or set(item["accounts"]) != set(_ARMS):
                    raise ValueError("both paired accounts required")
                history, versions, reasons = _history(item["coverage"], policy.funds, day, observed)
                point.update(observed_at=observed.isoformat(), nav_versions=versions)
                if reasons:
                    point["reasons"].append("fund_nav_unavailable")
                    point["fund_reasons"] = reasons
                    points.append(point)
                    continue
                values, reports = {}, {}
                for arm in _ARMS:
                    values[arm], reports[arm] = _state_report(
                        item["accounts"][arm], expected[arm], history, observed
                    )
                returns = {arm: values[arm] / initial - 1 for arm in _ARMS}
                point.update(
                    status="comparable",
                    accounts={
                        arm: {
                            "equity": str(values[arm]),
                            "total_return": str(returns[arm]),
                            **reports[arm],
                        }
                        for arm in _ARMS
                    },
                    excess_return=str(returns["candidate"] - returns["baseline"]),
                )
                for arm in _ARMS:
                    series[arm].append(values[arm])
            except (KeyError, TypeError, ValueError, ArithmeticError, OverflowError) as exc:
                point["reasons"].append(f"observation_invalid: {type(exc).__name__}: {exc}")
            points.append(point)
        unknown = sum(point["status"] != "comparable" for point in points)
        comparable = len(points) - unknown
        latest = points[-1] if points and points[-1]["status"] == "comparable" else None
        observed_drawdowns = (
            {arm: str(_drawdown(initial, series[arm])) for arm in _ARMS} if comparable else None
        )
        return {
            "schema": "provisional_paired_evaluation_v1",
            "policy_sha256": _digest(identity["protocol"]),
            "identity_sha256": _digest(identity),
            "observed_at": now.isoformat(),
            "scope": "provisional_paired_simulation",
            "input_authentication": "caller_supplied",
            "expected_dates_authentication": "caller_supplied",
            "source_authentication": "unknown",
            "corporate_action_coverage": "unknown",
            "account_totals_consistency": "not_verified",
            "completed_batch_verification": "unavailable",
            "included_in_account_win_rate": False,
            "formal_model_authorization": False,
            "expected_dates": len(days),
            "comparable_dates": comparable,
            "unknown_dates": unknown,
            "unknown_fraction": str(Decimal(unknown) / Decimal(len(days))) if days else None,
            "latest": latest,
            "max_drawdown": observed_drawdowns if comparable and not unknown else None,
            "observed_drawdown_lower_bound": observed_drawdowns,
            "points": points,
        }
