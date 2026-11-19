"""开放式基金模拟账户：保存申请、份额批次及确认和到账状态。

PaperStore 使用 SQLite 事务和调用方提供的净值快照，不访问网络或执行真实交易。
FundRules 保存假设费率、开放日和确认周期；未知公司行为会使报告标为暂定。
submit_order 冻结资金或份额；advance 仅以提交后取得的指定日净值推进状态；
report 是只读估值。金额使用 Decimal，时间必须带时区。
advance 可关闭本次权益曲线记录，继续推进已有订单与分红；_advance_tx 在调用方
持有的 SQLite 写事务内执行相同行为并由调用方提交或回滚，供配对批次原子更新使用。
report 可显式指定本次
不可用基金，相关持仓与已成交待确认买入的估值及总权益保持未知，现金仍单独报告。
confirmed_units_at 按已保存订单重建指定收盘日的确认份额，供分红资格核验使用；
拒绝未收盘日期和该日前尚未定价的应确认订单，不使用已被后续交易改变的当前lots。
影子账户的显式初始持仓按场景创建时点纳入重建；更早登记日拒绝推断。
它不认证产品分红规则、不处理折算或派息，不改变账户或历史收益。
register_cash_dividend 为显式启用现金分红的账户冻结事件和登记日份额；
advance 在除息和模拟到账日推进应收与现金，SQLite 事务保证重复刷新不重复入账。
CashDistributionElection 为旧账户另存一次性现金分红选择，不改初始policy、订单或曲线；
elect_cash_distribution 验证初始政策哈希，在同一事务写入全部账户，生效日收盘前才可新设。
distribution_policies 返回已有账户的政策指纹与选择；policy_sha256 使用固定规范JSON。
require_existing_accounts 以SQLite只读模式检查数据库和指定账户，供CLI构造会话前使用，
避免配置路径错误时创建空数据库；不初始化表或目录。
register_cash_dividend_batch 复用单账户核心，全部账户登记同一公告后统一提交；
登记日早于选择生效日、份额未知或身份冲突均回滚，既有相同记录可幂等重试。
CashDividend 仅接受调用者已核验的公告身份、精确金额和显式模拟口径；不下载或认证公告，
也不支持公告更正、再投资和折算。缺少除息后净值时报告不计算总权益。
收益记录在权益或已取得的共同净值日期变化时追加，现金策略的零收益也保留日期。
AdviceIntent 与 record_advice_batch 将策略意图保存在对应账户状态中；resolve_advice
记录执行结果并在 SQLite 同一事务中核对订单请求身份。已记录意图及结果幂等重试，
record_advice_batch 可启用严格截止，在取得 SQLite 写锁后拒绝过期的新增批次。
find_order_by_request 支持提交订单后、记录结果前中断的恢复；旧账户缺字段按空列表读取。
reconcile_advices 不依赖行情，在本地事务中恢复订单关联和已过截止的意图；advance
同样执行该校验，重复调用不生成订单或改写已完成结果。
reconcile_advice 在同一写事务内核对完整冻结意图，仅恢复指定请求。
新确认买入批次保存来源订单和含申购费的剩余成本；卖出按已有FIFO逐批保存份额、
成本、赎回费和净额，使用固定28位半偶Decimal计算。旧批次缺成本时分配成本为空。
订单分别留存净值获取和状态推进的实际时间；这些字段为模拟记录，不自动归因分红。
现金分红登记时尝试根据确认订单和卖出分配重建登记日各买入批次的权益份额。
缺少历史分配或核对不一致时保留未知；该重建沿用现有确认日权益假设。
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal

import exchange_calendars as xcals
import pandas as pd
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictFloat, model_validator

D = Decimal
ALLOCATION_CONTEXT = Context(prec=28, rounding=ROUND_HALF_EVEN)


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


class AdviceIntent(BaseModel):
    """一个账户、基金与目标日上的策略意图；金额由执行时的账户约束确定。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    request_id: str = Field(pattern=r"^\S+$")
    fund_code: str = Field(pattern=r"^\S+$")
    prediction_id: str = Field(pattern=r"^\S+$")
    execution_date: date
    deadline: AwareDatetime
    probability: StrictFloat = Field(ge=0, le=1, allow_inf_nan=False)
    action: Literal["buy", "sell", "hold"]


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


class CashDistributionElection(BaseModel):
    """明确选择模拟现金分红；绑定全部目标账户的初始政策，不回改原政策。"""

    model_config = ConfigDict(extra="forbid")
    election_id: str = Field(pattern=r"^\S+$")
    distribution_mode: Literal["cash"]
    effective_from: date
    reason: str = Field(pattern=r"\S")
    expected_initial_policy_sha256: dict[str, Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]]

    @model_validator(mode="after")
    def validate_accounts(self):
        _account_ids(list(self.expected_initial_policy_sha256))
        return self


def policy_sha256(policy):
    """sha256-canonical-json-v1：UTF-8、键排序、紧凑分隔符、禁止非有限数值。"""
    raw = json.dumps(
        policy, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return sha256(raw.encode("utf-8")).hexdigest()


def _account_ids(values):
    if (
        not isinstance(values, list)
        or not values
        or any(not isinstance(value, str) or not value.strip() for value in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError("account IDs must be a nonempty unique list")
    return values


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
    @staticmethod
    def require_existing_accounts(path, account_ids):
        """打开前的只读检查；数据库缺失、结构不符或账户不齐时明确拒绝。"""
        account_ids = _account_ids(account_ids)
        try:
            uri = Path(path).resolve(strict=True).as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as db:
                known = {row[0] for row in db.execute("SELECT id FROM accounts")}
        except (OSError, sqlite3.Error) as exc:
            raise ValueError("existing paper account database required") from exc
        if set(account_ids) - known:
            raise ValueError("required paper accounts are not initialized")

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

    def record_advice_batch(self, account_id, intents, *, reject_expired=False):
        """在一个事务内冻结本轮全部意图；请求身份冲突会整批回滚。"""
        parsed = [AdviceIntent.model_validate(item) for item in intents]
        if len({item.request_id for item in parsed}) != len(parsed):
            raise ValueError("duplicate advice request identity")
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            if reject_expired and any(
                _instant(self.clock()) > _instant(item.deadline) for item in parsed
            ):
                raise ValueError("advice deadline has passed")
            result = self._record_advice_batch_tx(db, account_id, parsed)
            db.commit()
            return result

    def _record_advice_batch_tx(self, db, account_id, parsed):
        """调用者须使用本 store 的连接并先执行 BEGIN IMMEDIATE。

        此处仅检查事务存在；数据库身份和写锁由调用者保证，连接和事务由调用者管理。
        """
        if not db.in_transaction:
            raise ValueError("active transaction required")
        parsed = [AdviceIntent.model_validate(item) for item in parsed]
        if len({item.request_id for item in parsed}) != len(parsed):
            raise ValueError("duplicate advice request identity")
        now = _instant(self.clock())
        state = self._load(db, account_id)
        records = state.setdefault("advices", [])
        indexed = {row["intent"]["request_id"]: row for row in records}
        if len(indexed) != len(records):
            raise ValueError("duplicate stored advice identity")
        changed = False
        for intent in parsed:
            payload = intent.model_dump(mode="json")
            prior = indexed.get(intent.request_id)
            if prior is not None:
                if prior["intent"] != payload:
                    raise ValueError("advice identity reused with different intent")
                continue
            row = {
                "intent": payload,
                "recorded_at": now.isoformat(),
                "status": "pending",
                "result": None,
            }
            records.append(row)
            indexed[intent.request_id] = row
            changed = True
        changed = self._reconcile_advice_state(db, state, now) or changed
        if changed:
            self._save(db, state)
        return {item.request_id: indexed[item.request_id] for item in parsed}

    def find_order_by_request(self, account_id, request_id):
        """只读查找订单幂等键，用于恢复已提交但结果尚未记录的意图。"""
        with closing(self._connect()) as db:
            db.execute("BEGIN")
            row = db.execute(
                "SELECT order_id FROM requests WHERE account=? AND request=?",
                (account_id, request_id),
            ).fetchone()
            if row is None:
                return None
            state = self._load(db, account_id)
            matches = [item for item in state["orders"] if item["order_id"] == row[0]]
            if len(matches) != 1:
                raise ValueError("order request points to a missing or duplicate order")
            return matches[0]

    def resolve_advice(self, account_id, request_id, *, status, reason, order_id=None):
        """记录意图处理结果；订单结果必须与现有请求和意图一致。"""
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            result = self._resolve_advice_tx(
                db, account_id, request_id, status=status, reason=reason, order_id=order_id
            )
            db.commit()
            return result

    def _resolve_advice_tx(self, db, account_id, request_id, *, status, reason, order_id=None):
        """调用者须使用本 store 的连接并先执行 BEGIN IMMEDIATE。

        此处仅检查事务存在；数据库身份和写锁由调用者保证，连接和事务由调用者管理。
        """
        if not db.in_transaction:
            raise ValueError("active transaction required")
        if (
            status not in {"submitted", "blocked", "hold"}
            or not isinstance(reason, str)
            or not reason.strip()
        ):
            raise ValueError("invalid advice outcome")
        if (status == "submitted") != (order_id is not None):
            raise ValueError("submitted advice requires an order identity")
        now = _instant(self.clock()).isoformat()
        state = self._load(db, account_id)
        matches = [a for a in state.get("advices", []) if a["intent"]["request_id"] == request_id]
        if len(matches) != 1:
            raise ValueError("advice request must identify one intent")
        advice = matches[0]
        intent = AdviceIntent.model_validate(advice["intent"])
        if status == "submitted":
            request_row = db.execute(
                "SELECT order_id FROM requests WHERE account=? AND request=?",
                (account_id, request_id),
            ).fetchone()
            orders = [o for o in state["orders"] if o["order_id"] == order_id]
            if request_row is None or request_row[0] != order_id or len(orders) != 1:
                raise ValueError("advice order does not match request")
            order = orders[0]
            if (
                order["fund_code"],
                order["side"],
                order["execution_date"],
                order["prediction_id"],
            ) != (
                intent.fund_code,
                intent.action,
                intent.execution_date.isoformat(),
                intent.prediction_id,
            ):
                raise ValueError("advice order does not match intent")
        elif status == "hold" and intent.action != "hold":
            raise ValueError("hold outcome requires a hold intent")
        if (
            status != "submitted"
            and db.execute(
                "SELECT 1 FROM requests WHERE account=? AND request=?", (account_id, request_id)
            ).fetchone()
        ):
            raise ValueError("advice has an order; reconcile before recording a blocked result")
        result = {"status": status, "reason": reason, "order_id": order_id}
        if advice["result"] is not None:
            old = {key: advice["result"][key] for key in result}
            if old != result or advice["status"] != status:
                raise ValueError("advice outcome conflicts with existing result")
            return advice
        if advice["status"] != "pending":
            raise ValueError("advice state is inconsistent")
        advice["status"] = status
        advice["result"] = {**result, "recorded_at": now}
        self._save(db, state)
        return advice

    @staticmethod
    def _reconcile_advice_state(db, state, now, *, only_request=None):
        """同事务恢复已提交订单；截止后的未提交意图标记过期，不生成订单。"""
        changed = False
        for advice in state.get("advices", []):
            if only_request is not None and advice["intent"]["request_id"] != only_request:
                continue
            if advice["status"] != "pending":
                continue
            intent = AdviceIntent.model_validate(advice["intent"])
            row = db.execute(
                "SELECT order_id FROM requests WHERE account=? AND request=?",
                (state["account_id"], intent.request_id),
            ).fetchone()
            if row:
                matches = [o for o in state["orders"] if o["order_id"] == row[0]]
                if len(matches) != 1:
                    raise ValueError("advice request points to a missing or duplicate order")
                order = matches[0]
                if (
                    order["fund_code"],
                    order["side"],
                    order["execution_date"],
                    order["prediction_id"],
                ) != (
                    intent.fund_code,
                    intent.action,
                    intent.execution_date.isoformat(),
                    intent.prediction_id,
                ):
                    raise ValueError("advice order does not match intent")
                status, reason, order_id = "submitted", "order_submitted", order["order_id"]
            elif now > _instant(intent.deadline):
                status, reason, order_id = "blocked", "deadline_expired", None
            else:
                continue
            advice["status"] = status
            advice["result"] = {
                "status": status,
                "reason": reason,
                "order_id": order_id,
                "recorded_at": now.isoformat(),
            }
            changed = True
        return changed

    def reconcile_advices(self):
        """在同一事务内恢复所有账户的建议状态，不读取净值或创建订单。"""
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            now = _instant(self.clock())
            ids = [row[0] for row in db.execute("SELECT id FROM accounts")]
            changed = []
            for account_id in ids:
                state = self._load(db, account_id)
                if self._reconcile_advice_state(db, state, now):
                    self._save(db, state)
                    changed.append(account_id)
            db.commit()
            return changed

    def reconcile_advice(self, account_id, expected_intent):
        """先核验完整意图，再在同一事务内恢复该请求的已有结果。"""
        expected = AdviceIntent.model_validate(expected_intent).model_dump(mode="json")
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            state = self._load(db, account_id)
            matches = [
                advice
                for advice in state.get("advices", [])
                if advice["intent"]["request_id"] == expected["request_id"]
            ]
            if len(matches) > 1 or (matches and matches[0]["intent"] != expected):
                raise ValueError("申请与建议冻结身份不一致")
            if matches and self._reconcile_advice_state(
                db, state, _instant(self.clock()), only_request=expected["request_id"]
            ):
                self._save(db, state)
            db.commit()

    @staticmethod
    def _distribution_policy(state):
        return {
            "name": state["name"],
            "initial_cash_exact": state["initial_cash"],
            "initial_policy_sha256": policy_sha256(state["policy"]),
            "hash_format": "sha256-canonical-json-v1",
            "initial_distribution_mode": state["policy"].get("distribution_mode"),
            "election": state.get("cash_distribution_election"),
        }

    def distribution_policies(self, account_ids):
        """读取同一数据库快照中的政策与选择，不创建账户或更新资金。"""
        account_ids = _account_ids(account_ids)
        with closing(self._connect()) as db:
            db.execute("BEGIN")
            return {key: self._distribution_policy(self._load(db, key)) for key in account_ids}

    def elect_cash_distribution(self, request):
        """一次性显式选择；同载荷全组重试返回原记录，失败全组回滚。"""
        request = CashDistributionElection.model_validate(request)
        payload = request.model_dump(mode="json")
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            # 写锁可能等待其他进程；取得锁后才核对截止，不能使用等待前的旧时间。
            now = _instant(self.clock())
            states = {key: self._load(db, key) for key in request.expected_initial_policy_sha256}
            for key, state in states.items():
                if policy_sha256(state["policy"]) != request.expected_initial_policy_sha256[key]:
                    raise ValueError("initial account policy hash mismatch")
                if state["policy"].get("distribution_mode") is not None:
                    raise ValueError("initial account already has an explicit distribution policy")
            prior = {key: state.get("cash_distribution_election") for key, state in states.items()}
            if any(value is not None for value in prior.values()):
                if not all(value and value["request"] == payload for value in prior.values()):
                    raise ValueError("conflicting or partially applied cash distribution election")
                return prior
            if now >= _close(request.effective_from):
                raise ValueError("new cash distribution election must precede effective-date close")
            entry = {"request": payload, "recorded_at": now.isoformat()}
            for state in states.values():
                state["cash_distribution_election"] = entry
                self._save(db, state)
            db.commit()
            return {key: entry for key in states}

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
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            result = self._submit_order_tx(
                db,
                account_id,
                request_id,
                fund_code,
                side,
                execution_date,
                rules,
                amount,
                units,
                prediction_id,
            )
            db.commit()
            return result

    def _submit_order_tx(
        self,
        db,
        account_id,
        request_id,
        fund_code,
        side,
        execution_date,
        rules,
        amount=None,
        units=None,
        prediction_id=None,
    ):
        """调用者须使用本 store 的连接并先执行 BEGIN IMMEDIATE。

        此处仅检查事务存在；数据库身份和写锁由调用者保证，连接和事务由调用者管理。
        """
        if not db.in_transaction:
            raise ValueError("active transaction required")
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
        advice = next(
            (a for a in state.get("advices", []) if a["intent"]["request_id"] == request_id),
            None,
        )
        if advice is not None:
            intent = AdviceIntent.model_validate(advice["intent"])
            if advice["status"] != "pending":
                raise ValueError("resolved advice cannot create a new order")
            if (
                intent.fund_code,
                intent.action,
                intent.execution_date,
                intent.prediction_id,
            ) != (fund_code, side, execution_date, prediction_id):
                raise ValueError("order does not match advice intent")
            now = _instant(self.clock())
            if now > _instant(intent.deadline):
                raise ValueError("advice deadline has passed")
        if execution_date != _offset(now.astimezone(timezone(timedelta(hours=8))).date(), 1, rules):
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

    def _prepare_advance(self, history, corporate_actions, record_equity):
        """按既有规则解析行情，并固定本次估值日期。"""
        if type(record_equity) is not bool:
            raise ValueError("record_equity must be boolean")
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
        return rows, valuation_date

    def advance(self, history, corporate_actions=None, *, record_equity=True):
        """在独立事务内推进所有账户，并在成功后提交。"""
        rows, valuation_date = self._prepare_advance(history, corporate_actions, record_equity)
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            self._advance_prepared_tx(db, history, rows, valuation_date, record_equity)
            db.commit()

    def _advance_tx(self, db, history, corporate_actions=None, *, record_equity=True):
        """使用调用方持有的写事务推进全部账户；提交和回滚由调用方负责。"""
        if not db.in_transaction:
            raise ValueError("active transaction required")
        rows, valuation_date = self._prepare_advance(history, corporate_actions, record_equity)
        self._advance_prepared_tx(db, history, rows, valuation_date, record_equity)

    def _advance_prepared_tx(self, db, history, rows, valuation_date, record_equity):
        """消费已验证行情，事务和数据库身份由调用方保证。"""
        if not db.in_transaction:
            raise ValueError("active transaction required")
        now = _instant(self.clock())
        ids = [r[0] for r in db.execute("SELECT id FROM accounts")]
        for account_id in ids:
            state = self._load(db, account_id)
            self._reconcile_advice_state(db, state, now)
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
                    o["nav_observed_at"] = matches[0]["observed_at"].isoformat()
                    o["executed_recorded_at"] = now.isoformat()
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
                        with localcontext(ALLOCATION_CONTEXT):
                            net = amount / (1 + rules.purchase_fee_rate)
                            o["fee"] = str(amount - net)
                            o["units"] = str(net / nav)
                    else:
                        remaining, proceeds, fee = D(o["units"]), D(0), D(0)
                        allocations = []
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
                            units_before = D(lot["units"])
                            if not units_before.is_finite() or units_before < 0:
                                raise ValueError("invalid lot units")
                            if units_before == 0:
                                continue
                            if ("cost_remaining_exact" in lot) != (
                                bool(lot.get("buy_order_id")) ^ bool(lot.get("initial_holding_id"))
                            ):
                                raise ValueError("incomplete lot cost identity")
                            take = min(units_before, remaining)
                            days = (_day(o["confirm_date"]) - _day(lot["confirm_date"])).days
                            band = next(
                                b
                                for b in rules.redemption_fee_bands
                                if b.max_days is None or days < b.max_days
                            )
                            with localcontext(ALLOCATION_CONTEXT):
                                gross = take * nav
                                lot_fee = gross * band.fee_rate
                                net = gross - lot_fee
                                fee += lot_fee
                                proceeds += net
                                cost = None
                                if "cost_remaining_exact" in lot:
                                    prior_cost = D(lot["cost_remaining_exact"])
                                    if not prior_cost.is_finite() or prior_cost < 0:
                                        raise ValueError("invalid lot remaining cost")
                                    cost = (
                                        prior_cost
                                        if take == units_before
                                        else prior_cost * take / units_before
                                    )
                                    lot["cost_remaining_exact"] = str(prior_cost - cost)
                                lot["units"] = str(units_before - take)
                                remaining -= take
                                allocations.append(
                                    {
                                        "buy_order_id": lot.get("buy_order_id"),
                                        "initial_holding_id": lot.get("initial_holding_id"),
                                        "units_exact": str(take),
                                        "allocated_cost_exact": str(cost)
                                        if cost is not None
                                        else None,
                                        "gross_exact": str(gross),
                                        "fee_exact": str(lot_fee),
                                        "net_exact": str(net),
                                        "fee_rate": str(band.fee_rate),
                                        "holding_days": days,
                                        "price_pnl_before_distributions_exact": str(net - cost)
                                        if cost is not None
                                        else None,
                                    }
                                )
                        if remaining:
                            raise ValueError("insufficient units at execution")
                        o["fee"], o["proceeds"] = str(fee), str(proceeds)
                        o["allocations"] = allocations
                        o["allocation_policy"] = "fifo_decimal28_half_even_v1"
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
                                buy_order_id=o["order_id"],
                                initial_units_exact=o["units"],
                                initial_cost_exact=o["amount"],
                                cost_remaining_exact=o["amount"],
                            )
                        )
                        o["status"] = "confirmed"
                    else:
                        o["status"] = "awaiting_payment"
                    o["confirmed_recorded_at"] = now.isoformat()
                if o["status"] == "awaiting_payment" and now.astimezone(
                    timezone(timedelta(hours=8))
                ).date() >= _day(o["payment_date"]):
                    state["cash"] = str(D(state["cash"]) + D(o["proceeds"]))
                    o["status"] = "paid"
                    o["paid_recorded_at"] = now.isoformat()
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
            snapshot = self._report_state(state, history, now) if record_equity else None
            if snapshot is not None and snapshot["equity"] is not None:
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

    def report(self, account_id, history, *, unavailable_funds=None):
        with closing(self._connect()) as db:
            state = self._load(db, account_id)
        return self._report_state(
            state, history, _instant(self.clock()), unavailable_funds=unavailable_funds
        )

    def confirmed_units_at(self, account_id, fund_code, record_date):
        """只读重建当前无折算模型下的收盘确认份额，保留订单计算依据。"""
        with closing(self._connect()) as db:
            state = self._load(db, account_id)
        return self._confirmed_units(state, fund_code, _day(record_date), _instant(self.clock()))

    def register_cash_dividend(self, account_id, event):
        """冻结已核验事件与份额；同一身份内容冲突时拒绝，刷新负责实际入账。"""
        return self.register_cash_dividend_batch([account_id], event)[account_id]

    def register_cash_dividend_batch(self, account_ids, event):
        """在同一事务中登记全部账户，复用既有相同记录且不重算其权益。"""
        account_ids = _account_ids(account_ids)
        event = CashDividend.model_validate(event)
        now = _instant(self.clock())
        if _instant(event.observed_at) > now:
            raise ValueError("future dividend observation")
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            output = {}
            for account_id in account_ids:
                state = self._load(db, account_id)
                output[account_id] = self._register_cash_dividend_state(state, event, now)
                self._save(db, state)
            db.commit()
            return output

    @classmethod
    def _register_cash_dividend_state(cls, state, event, now):
        """仅修改事务内载入的状态；支付和报告仍由原advance完成。"""
        if state["policy"].get("distribution_mode") != "cash":
            election = state.get("cash_distribution_election")
            if not election:
                raise ValueError("account requires explicit cash distribution policy")
            if event.record_date < _day(election["request"]["effective_from"]):
                raise ValueError("dividend record date precedes cash distribution election")
        payload = event.model_dump(mode="json")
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
        entitlement = cls._confirmed_units(state, event.fund_code, event.record_date, now)
        with localcontext(ALLOCATION_CONTEXT):
            amount = D(entitlement["units_exact"]) * event.amount_per_unit
        dividend = dict(
            event=payload,
            entitlement=entitlement,
            lot_entitlement=cls._dividend_lot_entitlement(state, entitlement),
            amount_exact=str(amount),
            registered_at=now.isoformat(),
            status="registered",
            recognized_at=None,
            paid_at=None,
        )
        dividends.append(dividend)
        return dividend

    @staticmethod
    def _dividend_lot_entitlement(state, entitlement):
        """按登记日确认订单复演份额；旧卖单缺少批次分配时保持未知。"""
        orders = {order["order_id"]: order for order in state["orders"]}
        units = {}
        with localcontext(ALLOCATION_CONTEXT):
            for contribution in entitlement["contributions"]:
                if contribution.get("initial_holding_id"):
                    units[("initial_holding", contribution["initial_holding_id"])] = D(
                        contribution["units_change"]
                    )
                    continue
                order = orders[contribution["order_id"]]
                if order["side"] == "buy":
                    units[("buy_order", order["order_id"])] = D(order["units"])
                    continue
                allocations = order.get("allocations")
                if not allocations:
                    return {"status": "unknown", "reason": "missing_sale_allocations"}
                allocated = D(0)
                for allocation in allocations:
                    buy_id = allocation.get("buy_order_id")
                    initial_id = allocation.get("initial_holding_id")
                    if bool(buy_id) == bool(initial_id):
                        return {"status": "unknown", "reason": "invalid_sale_allocation"}
                    buy_id = ("buy_order", buy_id) if buy_id else ("initial_holding", initial_id)
                    quantity = D(allocation["units_exact"])
                    if buy_id not in units or not quantity.is_finite() or quantity < 0:
                        return {"status": "unknown", "reason": "invalid_sale_allocation"}
                    units[buy_id] -= quantity
                    allocated += quantity
                    if units[buy_id] < 0:
                        return {"status": "unknown", "reason": "invalid_sale_allocation"}
                if allocated != D(order["units"]):
                    return {"status": "unknown", "reason": "sale_allocation_mismatch"}
            if sum(units.values(), D(0)) != D(entitlement["units_exact"]):
                return {"status": "unknown", "reason": "entitlement_mismatch"}
        return {
            "status": "known",
            "basis": "confirmation_date_fifo_allocations_v1",
            "lots": [
                (
                    {"buy_order_id": source_id, "units_exact": str(quantity)}
                    if kind == "buy_order"
                    else {
                        "source_type": kind,
                        "initial_holding_id": source_id,
                        "units_exact": str(quantity),
                    }
                )
                for (kind, source_id), quantity in units.items()
                if quantity > 0
            ],
        }

    @staticmethod
    def _confirmed_units(state, fund_code, day, now):
        if now < _close(day):
            raise ValueError("record date has not closed")
        units, contributions = D(0), []
        initial = state.get("initial_holding")
        if initial and initial["fund_code"] == fund_code:
            if _close(day) < _instant(initial["created_at"]):
                raise ValueError("initial holding cannot establish earlier dividend entitlement")
            if _day(initial["confirm_date"]) <= day:
                with localcontext(ALLOCATION_CONTEXT):
                    units += D(initial["units"])
                contributions.append(
                    {
                        "initial_holding_id": initial["initial_holding_id"],
                        "units_change": initial["units"],
                    }
                )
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
            with localcontext(ALLOCATION_CONTEXT):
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
    def _report_state(state, history, now, *, unavailable_funds=None):
        if unavailable_funds is None:
            unavailable = set()
        else:
            if isinstance(unavailable_funds, (str, bytes)):
                raise ValueError("unavailable_funds must be a collection of fund codes")
            try:
                unavailable = set(unavailable_funds)
            except TypeError as exc:
                raise ValueError("unavailable_funds must be a collection of fund codes") from exc
            if any(
                not isinstance(code, str) or not code.strip() or code != code.strip()
                for code in unavailable
            ):
                raise ValueError("unavailable_funds must contain valid fund codes")
        account_id = state["account_id"]
        positions = []
        unavailable_reasons = {}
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
                if rows and code not in unavailable
                else None
            )
            if code in unavailable:
                unavailable_reasons.setdefault(code, []).append("position")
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
        pending_units_unavailable = False
        for order in state["orders"]:
            if order["side"] == "buy" and order["status"] == "executed":
                if order["fund_code"] in unavailable:
                    pending_units_unavailable = True
                    reasons = unavailable_reasons.setdefault(order["fund_code"], [])
                    if "executed_buy" not in reasons:
                        reasons.append("executed_buy")
                    continue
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
            if stale_dividend_nav
            or pending_units_unavailable
            or any(p["market_value"] is None for p in positions)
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
            pending_units_value=None if pending_units_unavailable else float(pending_units_value),
            dividend_receivable=float(dividend_receivable),
            cash_dividends=dividends,
            distribution_policy=PaperStore._distribution_policy(state),
            equity=equity,
            total_return=equity / float(state["initial_cash"]) - 1 if equity is not None else None,
            max_drawdown=drawdown,
            fees_paid=float(state["fees_paid"]),
            positions=positions,
            equity_curve=curve,
            orders=state["orders"],
            advices=state.get("advices", []),
            provisional=True,
            valuation_unavailable_funds=unavailable_reasons,
            warnings=["公司行为可能不完整；净值可能滞后，收益为暂定值。"]
            + (["缺少除息后净值，暂不计算总权益。"] if stale_dividend_nav else [])
            + (
                ["本次行情不可用，无法估值基金：" + "、".join(sorted(unavailable_reasons))]
                if unavailable_reasons
                else []
            ),
        )
