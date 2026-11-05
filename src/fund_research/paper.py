"""开放式基金模拟账户：保存申请、份额批次及确认和到账状态。

PaperStore 使用 SQLite 事务和调用方提供的净值快照，不访问网络或执行真实交易。
FundRules 保存假设费率、开放日和确认周期；未知公司行为会使报告标为暂定。
submit_order 冻结资金或份额；advance 仅以提交后取得的指定日净值推进状态；
report 是只读估值。金额使用 Decimal，时间必须带时区。
confirmed_units_at 按已保存订单重建指定收盘日的确认份额，供分红资格核验使用；
拒绝未收盘日期和该日前尚未定价的应确认订单，不使用已被后续交易改变的当前lots。
它不认证产品分红规则、不处理折算或派息，不改变账户或历史收益。
register_cash_dividend 为显式启用现金分红的账户冻结事件和登记日份额；
advance 在除息和模拟到账日推进应收与现金，SQLite 事务保证重复刷新不重复入账。
CashDividend 仅接受调用者已核验的公告身份、精确金额和显式模拟口径；不下载或认证公告，
也不支持公告更正、再投资和折算。缺少除息后净值时报告不计算总权益。
收益记录在权益或已取得的共同净值日期变化时追加，现金策略的零收益也保留日期。
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Literal

import exchange_calendars as xcals
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

D = Decimal


class FeeBand(BaseModel):
    max_days: int | None = Field(default=None, ge=1)
    fee_rate: Decimal = Field(ge=0, lt=1)


class FundRules(BaseModel):
    model_config = ConfigDict(extra="forbid")
    calendar: str
    closed_dates: list[date] = Field(default_factory=list)
    purchase_fee_rate: Decimal = Field(ge=0, lt=1)
    redemption_fee_bands: list[FeeBand]
    confirmation_sessions: int = Field(ge=1)
    redemption_available_sessions: int = Field(default=2, ge=1)
    redemption_payment_sessions: int = Field(ge=1)
    subscription_allowed: bool = True
    redemption_allowed: bool = True

    @model_validator(mode="after")
    def validate_bands(self):
        ends = [b.max_days for b in self.redemption_fee_bands]
        if not ends or ends[-1] is not None or any(x is None for x in ends[:-1]):
            raise ValueError("redemption fee bands must end with an unlimited band")
        if ends[:-1] != sorted(set(ends[:-1])):
            raise ValueError("redemption fee bands must have increasing upper bounds")
        if self.redemption_available_sessions < self.confirmation_sessions:
            raise ValueError("redemption availability precedes confirmation")
        if self.redemption_payment_sessions < self.confirmation_sessions:
            raise ValueError("payment precedes confirmation")
        xcals.get_calendar(self.calendar)
        return self


class CashDividend(BaseModel):
    """已核验公告的现金分红输入；日期和金额均由调用者显式提供。"""

    model_config = ConfigDict(extra="forbid")
    event_id: str = Field(min_length=1)
    fund_code: str = Field(min_length=1)
    source_url: str = Field(pattern=r"^https?://\S+$")
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    observed_at: datetime
    record_date: date
    ex_date: date
    payment_date: date
    amount_per_unit: Decimal = Field(gt=0, allow_inf_nan=False)
    entitlement_basis: Literal["confirmation_date_no_share_conversions"]
    payment_basis: Literal["simulated_payment_date_close"]
    rounding_basis: Literal["exact_decimal_no_channel_rounding"]

    @model_validator(mode="after")
    def validate_event(self):
        _instant(self.observed_at)
        if not self.record_date <= self.ex_date <= self.payment_date:
            raise ValueError("dividend dates must be record <= ex <= payment")
        return self


def _close(day):
    return datetime.combine(
        day, datetime.min.time(), tzinfo=timezone(timedelta(hours=8))
    ) + timedelta(hours=15)


def _instant(value):
    value = datetime.fromisoformat(value) if isinstance(value, str) else value
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timezone-aware timestamp required")
    return value.astimezone(timezone.utc)


def _day(value):
    return date.fromisoformat(value) if isinstance(value, str) else value


def _session(day, rules):
    return day not in rules.closed_dates and xcals.get_calendar(rules.calendar).is_session(
        pd.Timestamp(day)
    )


def _offset(day, count, rules):
    while count:
        day += timedelta(days=1)
        if _session(day, rules):
            count -= 1
    return day


class PaperStore:
    def __init__(self, path, clock=None):
        self.path = str(Path(path))
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        with closing(self._connect()) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS accounts (id TEXT PRIMARY KEY, state TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS requests (account TEXT, request TEXT, payload TEXT, order_id TEXT, PRIMARY KEY(account, request))"
            )

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def create_account(self, account_id, name, initial_cash, policy=None):
        cash = D(str(initial_cash))
        if not cash.is_finite() or cash <= 0:
            raise ValueError("initial cash must be positive")
        state = dict(
            account_id=account_id,
            name=name,
            initial_cash=str(cash),
            cash=str(cash),
            policy=policy or {},
            orders=[],
            lots=[],
            fees_paid="0",
            equity_curve=[],
        )
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT state FROM accounts WHERE id=?", (account_id,)).fetchone()
            if existing:
                prior = json.loads(existing[0])
                if (
                    prior["name"] != name
                    or D(prior["initial_cash"]) != cash
                    or prior["policy"] != (policy or {})
                ):
                    raise ValueError("account exists with different parameters")
                db.commit()
                return prior
            db.execute("INSERT INTO accounts VALUES (?, ?)", (account_id, json.dumps(state)))
            db.commit()
        return state

    def accounts(self):
        with closing(self._connect()) as db:
            return [row[0] for row in db.execute("SELECT id FROM accounts ORDER BY id")]

    def submit_order(
        self,
        account_id,
        request_id,
        fund_code,
        side: Literal["buy", "sell"],
        execution_date,
        rules,
        amount=None,
        units=None,
        prediction_id=None,
    ):
        rules = FundRules.model_validate(rules)
        execution_date = _day(execution_date)
        amount = D(str(amount)) if amount is not None else None
        units = D(str(units)) if units is not None else None
        if (
            side not in ("buy", "sell")
            or (side == "buy" and (amount is None or units is not None))
            or (side == "sell" and (units is None or amount is not None))
        ):
            raise ValueError("buy requires amount; sell requires units")
        value = amount if side == "buy" else units
        if not value.is_finite() or value <= 0:
            raise ValueError("order quantity must be positive")
        payload = json.dumps(
            dict(
                fund_code=fund_code,
                side=side,
                execution_date=execution_date.isoformat(),
                rules=rules.model_dump(mode="json"),
                amount=str(amount) if amount is not None else None,
                units=str(units) if units is not None else None,
                prediction_id=prediction_id,
            ),
            sort_keys=True,
        )
        now = _instant(self.clock())
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT payload, order_id FROM requests WHERE account=? AND request=?",
                (account_id, request_id),
            ).fetchone()
            if existing:
                if existing[0] != payload:
                    raise ValueError("idempotency key reused with different payload")
                state = self._load(db, account_id)
                return next(o for o in state["orders"] if o["order_id"] == existing[1])
            state = self._load(db, account_id)
            if execution_date != _offset(
                now.astimezone(timezone(timedelta(hours=8))).date(), 1, rules
            ):
                raise ValueError("execution date must be a future open session")
            if not (rules.subscription_allowed if side == "buy" else rules.redemption_allowed):
                raise ValueError("fund is closed to this transaction")
            if any(
                o["fund_code"] == fund_code and o["status"] not in ("paid", "confirmed")
                for o in state["orders"]
            ):
                raise ValueError("fund has a pending order")
            if side == "buy":
                if D(state["cash"]) < amount:
                    raise ValueError("insufficient cash")
                state["cash"] = str(D(state["cash"]) - amount)
            else:
                available = sum(
                    (
                        D(lot["units"])
                        for lot in state["lots"]
                        if lot["fund_code"] == fund_code
                        and _day(lot.get("available_date", lot["confirm_date"]))
                        <= now.astimezone(timezone(timedelta(hours=8))).date()
                    ),
                    D(0),
                )
                if available < units:
                    raise ValueError("insufficient confirmed units")
            order = dict(
                json.loads(payload),
                order_id=uuid.uuid4().hex,
                submitted_at=now.isoformat(),
                status="pending",
                fee=None,
                nav=None,
                confirm_date=None,
                payment_date=None,
            )
            state["orders"].append(order)
            db.execute(
                "INSERT INTO requests VALUES (?,?,?,?)",
                (account_id, request_id, payload, order["order_id"]),
            )
            self._save(db, state)
            db.commit()
            return order

    @staticmethod
    def _load(db, account_id):
        row = db.execute("SELECT state FROM accounts WHERE id=?", (account_id,)).fetchone()
        if not row:
            raise ValueError("unknown account")
        return json.loads(row[0])

    @staticmethod
    def _save(db, state):
        db.execute(
            "UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), state["account_id"])
        )

    def advance(self, history, corporate_actions=None):
        if corporate_actions:
            raise ValueError("corporate actions are not supported; valuation remains provisional")
        now = _instant(self.clock())
        rows = [
            dict(
                r,
                nav_date=_day(r["nav_date"]),
                observed_at=_instant(r["observed_at"]),
                nav=D(str(r["nav"])),
            )
            for r in history
        ]
        if any(
            not r["nav"].is_finite()
            or r["nav"] <= 0
            or r["observed_at"] > now
            or r["nav_date"] > r["observed_at"].astimezone(timezone(timedelta(hours=8))).date()
            for r in rows
        ):
            raise ValueError("invalid or future NAV observation")
        latest_dates = {}
        for row in rows:
            code = row["fund_code"]
            latest_dates[code] = max(latest_dates.get(code, row["nav_date"]), row["nav_date"])
        valuation_date = str(min(latest_dates.values())) if latest_dates else None
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            ids = [r[0] for r in db.execute("SELECT id FROM accounts")]
            for account_id in ids:
                state = self._load(db, account_id)
                for o in state["orders"]:
                    rules = FundRules.model_validate(o["rules"])
                    execution = _day(o["execution_date"])
                    if o["status"] == "pending":
                        matches = [
                            r
                            for r in rows
                            if r["fund_code"] == o["fund_code"]
                            and r["nav_date"] == execution
                            and r["observed_at"] > _instant(o["submitted_at"])
                            and r["observed_at"].astimezone(timezone(timedelta(hours=8)))
                            >= datetime.combine(
                                execution, datetime.min.time(), tzinfo=timezone(timedelta(hours=8))
                            )
                            + timedelta(hours=15)
                        ]
                        if not matches:
                            continue
                        matches.sort(key=lambda r: r["observed_at"])
                        nav = matches[0]["nav"]
                        o["nav"] = str(nav)
                        o["confirm_date"] = _offset(
                            execution, rules.confirmation_sessions, rules
                        ).isoformat()
                        o["payment_date"] = _offset(
                            execution, rules.redemption_payment_sessions, rules
                        ).isoformat()
                        o["available_date"] = _offset(
                            execution, rules.redemption_available_sessions, rules
                        ).isoformat()
                        if o["side"] == "buy":
                            amount = D(o["amount"])
                            net = amount / (1 + rules.purchase_fee_rate)
                            o["fee"] = str(amount - net)
                            o["units"] = str(net / nav)
                        else:
                            remaining, proceeds, fee = D(o["units"]), D(0), D(0)
                            for lot in state["lots"]:
                                if (
                                    lot["fund_code"] != o["fund_code"]
                                    or remaining <= 0
                                    or _day(lot.get("available_date", lot["confirm_date"]))
                                    > _instant(o["submitted_at"])
                                    .astimezone(timezone(timedelta(hours=8)))
                                    .date()
                                ):
                                    continue
                                take = min(D(lot["units"]), remaining)
                                days = (_day(o["confirm_date"]) - _day(lot["confirm_date"])).days
                                band = next(
                                    b
                                    for b in rules.redemption_fee_bands
                                    if b.max_days is None or days < b.max_days
                                )
                                gross = take * nav
                                fee += gross * band.fee_rate
                                proceeds += gross * (1 - band.fee_rate)
                                lot["units"] = str(D(lot["units"]) - take)
                                remaining -= take
                            if remaining:
                                raise ValueError("insufficient units at execution")
                            o["fee"], o["proceeds"] = str(fee), str(proceeds)
                        state["fees_paid"] = str(D(state["fees_paid"]) + D(o["fee"]))
                        o["status"] = "executed"
                    if o["status"] == "executed" and now.astimezone(
                        timezone(timedelta(hours=8))
                    ).date() >= _day(o["confirm_date"]):
                        if o["side"] == "buy":
                            state["lots"].append(
                                dict(
                                    fund_code=o["fund_code"],
                                    units=o["units"],
                                    confirm_date=o["confirm_date"],
                                    available_date=o["available_date"],
                                )
                            )
                            o["status"] = "confirmed"
                        else:
                            o["status"] = "awaiting_payment"
                    if o["status"] == "awaiting_payment" and now.astimezone(
                        timezone(timedelta(hours=8))
                    ).date() >= _day(o["payment_date"]):
                        state["cash"] = str(D(state["cash"]) + D(o["proceeds"]))
                        o["status"] = "paid"
                for dividend in state.get("cash_dividends", []):
                    event = dividend["event"]
                    if dividend["status"] == "registered" and now >= _close(_day(event["ex_date"])):
                        dividend["status"] = "receivable"
                        dividend["recognized_at"] = now.isoformat()
                    if dividend["status"] == "receivable" and now >= _close(
                        _day(event["payment_date"])
                    ):
                        state["cash"] = str(D(state["cash"]) + D(dividend["amount_exact"]))
                        dividend["status"] = "paid"
                        dividend["paid_at"] = now.isoformat()
                snapshot = self._report_state(state, history, now)
                if snapshot["equity"] is not None:
                    point = dict(
                        observed_at=now.isoformat(),
                        valuation_date=valuation_date,
                        equity=snapshot["equity"],
                        total_return=snapshot["total_return"],
                    )
                    if (
                        not state["equity_curve"]
                        or state["equity_curve"][-1]["equity"] != point["equity"]
                        or state["equity_curve"][-1].get("valuation_date") != valuation_date
                    ):
                        state["equity_curve"].append(point)
                self._save(db, state)
            db.commit()

    def report(self, account_id, history):
        with closing(self._connect()) as db:
            state = self._load(db, account_id)
        return self._report_state(state, history, _instant(self.clock()))

    def confirmed_units_at(self, account_id, fund_code, record_date):
        """只读重建当前无折算模型下的收盘确认份额，保留订单计算依据。"""
        with closing(self._connect()) as db:
            state = self._load(db, account_id)
        return self._confirmed_units(state, fund_code, _day(record_date), _instant(self.clock()))

    def register_cash_dividend(self, account_id, event):
        """冻结已核验事件与份额；同一身份内容冲突时拒绝，刷新负责实际入账。"""
        event = CashDividend.model_validate(event)
        now = _instant(self.clock())
        if _instant(event.observed_at) > now:
            raise ValueError("future dividend observation")
        payload = event.model_dump(mode="json")
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            state = self._load(db, account_id)
            if state["policy"].get("distribution_mode") != "cash":
                raise ValueError("account requires explicit cash distribution policy")
            dividends = state.setdefault("cash_dividends", [])
            for prior in dividends:
                if (prior["event"]["fund_code"], prior["event"]["event_id"]) == (
                    event.fund_code,
                    event.event_id,
                ):
                    if prior["event"] != payload:
                        raise ValueError(
                            "dividend identity reused with different payload; correction unsupported"
                        )
                    return prior
            entitlement = self._confirmed_units(state, event.fund_code, event.record_date, now)
            dividend = dict(
                event=payload,
                entitlement=entitlement,
                amount_exact=str(D(entitlement["units_exact"]) * event.amount_per_unit),
                registered_at=now.isoformat(),
                status="registered",
                recognized_at=None,
                paid_at=None,
            )
            dividends.append(dividend)
            self._save(db, state)
            db.commit()
            return dividend

    @staticmethod
    def _confirmed_units(state, fund_code, day, now):
        if now < _close(day):
            raise ValueError("record date has not closed")
        units, contributions = D(0), []
        for order in state["orders"]:
            if order["fund_code"] != fund_code:
                continue
            if order["status"] == "pending":
                rules = FundRules.model_validate(order["rules"])
                expected = _offset(
                    _day(order["execution_date"]), rules.confirmation_sessions, rules
                )
                if expected <= day:
                    raise ValueError("unresolved order prevents confirmed unit reconstruction")
                continue
            if order["status"] not in ("executed", "confirmed", "awaiting_payment", "paid"):
                raise ValueError("unsupported order status in confirmed unit reconstruction")
            if _day(order["confirm_date"]) > day:
                continue
            quantity = D(order["units"])
            signed = quantity if order["side"] == "buy" else -quantity
            units += signed
            contributions.append({"order_id": order["order_id"], "units_change": str(signed)})
        if units < 0:
            raise ValueError("negative reconstructed confirmed units")
        return {
            "account_id": state["account_id"],
            "fund_code": fund_code,
            "record_date": day.isoformat(),
            "calculated_at": now.isoformat(),
            "basis": "confirmation_date_no_share_conversions",
            "units_exact": str(units),
            "contributions": contributions,
        }

    @staticmethod
    def _report_state(state, history, now):
        account_id = state["account_id"]
        positions = []
        for code in sorted({lot["fund_code"] for lot in state["lots"] if D(lot["units"]) > 0}):
            units = sum(
                (D(lot["units"]) for lot in state["lots"] if lot["fund_code"] == code), D(0)
            )
            available_units = sum(
                (
                    D(lot["units"])
                    for lot in state["lots"]
                    if lot["fund_code"] == code
                    and _day(lot.get("available_date", lot["confirm_date"]))
                    <= now.astimezone(timezone(timedelta(hours=8))).date()
                ),
                D(0),
            )
            available_units -= sum(
                (
                    D(o["units"])
                    for o in state["orders"]
                    if o["fund_code"] == code and o["side"] == "sell" and o["status"] == "pending"
                ),
                D(0),
            )
            rows = [
                r
                for r in history
                if r["fund_code"] == code
                and _instant(r["observed_at"]) <= now
                and _day(r["nav_date"])
                <= _instant(r["observed_at"]).astimezone(timezone(timedelta(hours=8))).date()
            ]
            row = (
                max(rows, key=lambda r: (_day(r["nav_date"]), _instant(r["observed_at"])))
                if rows
                else None
            )
            nav = D(str(row["nav"])) if row else None
            positions.append(
                dict(
                    fund_code=code,
                    units=float(units),
                    units_exact=str(units),
                    available_units_exact=str(available_units),
                    nav=float(nav) if nav else None,
                    nav_date=str(row["nav_date"]) if row else None,
                    market_value=float(units * nav) if nav else None,
                )
            )
        pending = sum(
            (
                D(o["amount"])
                for o in state["orders"]
                if o["side"] == "buy" and o["status"] == "pending"
            ),
            D(0),
        )
        pending += sum(
            (
                D(o["proceeds"])
                for o in state["orders"]
                if o["side"] == "sell" and o["status"] in ("executed", "awaiting_payment")
            ),
            D(0),
        )
        valuation_marks = [(position["fund_code"], position["nav_date"]) for position in positions]
        # Executed purchases use the latest available NAV, falling back to execution NAV.
        pending_units_value = D(0)
        for order in state["orders"]:
            if order["side"] == "buy" and order["status"] == "executed":
                candidates = [
                    r
                    for r in history
                    if r["fund_code"] == order["fund_code"]
                    and _instant(r["observed_at"]) <= now
                    and _day(r["nav_date"])
                    <= _instant(r["observed_at"]).astimezone(timezone(timedelta(hours=8))).date()
                    and _day(r["nav_date"]) >= _day(order["execution_date"])
                ]
                latest = (
                    max(candidates, key=lambda r: (_day(r["nav_date"]), _instant(r["observed_at"])))
                    if candidates
                    else None
                )
                pending_units_value += D(order["units"]) * (
                    D(str(latest["nav"])) if latest else D(order["nav"])
                )
                valuation_marks.append(
                    (order["fund_code"], latest["nav_date"] if latest else order["execution_date"])
                )
        dividends = state.get("cash_dividends", [])
        dividend_receivable = sum(
            (D(item["amount_exact"]) for item in dividends if item["status"] == "receivable"), D(0)
        )
        stale_dividend_nav = any(
            item["status"] in ("receivable", "paid")
            and item["event"]["fund_code"] == code
            and (nav_date is None or _day(nav_date) < _day(item["event"]["ex_date"]))
            for item in dividends
            for code, nav_date in valuation_marks
        )
        equity = (
            None
            if stale_dividend_nav or any(p["market_value"] is None for p in positions)
            else float(
                D(state["cash"])
                + pending
                + pending_units_value
                + dividend_receivable
                + sum((D(str(p["market_value"])) for p in positions), D(0))
            )
        )
        curve = state["equity_curve"]
        values = pd.Series(
            [float(state["initial_cash"])] + [point["equity"] for point in curve], dtype=float
        )
        drawdown = float((values / values.cummax() - 1).min())
        return dict(
            account_id=account_id,
            name=state["name"],
            initial_cash=float(state["initial_cash"]),
            cash=float(state["cash"]),
            pending_cash=float(pending),
            pending_units_value=float(pending_units_value),
            dividend_receivable=float(dividend_receivable),
            cash_dividends=dividends,
            equity=equity,
            total_return=equity / float(state["initial_cash"]) - 1 if equity is not None else None,
            max_drawdown=drawdown,
            fees_paid=float(state["fees_paid"]),
            positions=positions,
            equity_curve=curve,
            orders=state["orders"],
            provisional=True,
            warnings=["公司行为可能不完整；净值可能滞后，收益为暂定值。"]
            + (["缺少除息后净值，暂不计算总权益。"] if stale_dividend_nav else []),
        )
