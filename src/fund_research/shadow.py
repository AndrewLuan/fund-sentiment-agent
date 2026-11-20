"""独立影子场景的买入基础，复用 paper.PaperStore 的模拟订单计算。

ShadowStore 要求专属 SQLite 路径并验证数据库标记；create_buy 冻结建议身份、
截止时间、建议身份、周期快照哈希声明和完整假设；卖出场景在一个事务中建立假设持仓与场景记录，订单支持幂等恢复。
advance 和 report 接受调用方提供的净值，不访问网络；时间必须带时区且不能晚于
调用时钟。create_sell 保存显式初始持仓与净值来源，复用原有卖出结算。
advance 可暂停权益曲线记录；report 将本次不可用基金传给 PaperStore 报告未知估值。
list_shadow_advice 以只读事务列出冻结建议及状态，供恢复与报告使用。
本模块尚未接入生产调度、胜率统计或主账户；不得将场景结果视作真实交易。
"""

import hashlib
import json
import os
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

from .paper import AdviceIntent, FundRules, PaperStore, _day, _instant, _offset


def scenario_identity(strategy_account, advice_request_id, scenario_version):
    """由策略账户、原建议请求和显式版本派生稳定场景 ID。"""
    fields = (strategy_account, advice_request_id, scenario_version)
    if not all(isinstance(x, str) and x.strip() and x == x.strip() for x in fields):
        raise ValueError("nonempty canonical scenario identity required")
    payload = json.dumps(fields, ensure_ascii=False, separators=(",", ":"))
    return "shadow-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def holding_control_identity(source_scenario_id, binding_id):
    """由原卖出场景和事前期限绑定确定持有对照账户身份。"""
    if not re.fullmatch(r"shadow-[0-9a-f]{64}", source_scenario_id or "") or not re.fullmatch(
        r"[0-9a-f]{64}", binding_id or ""
    ):
        raise ValueError("invalid holding control identity")
    payload = json.dumps(
        ["shadow-holding-control-v1", source_scenario_id, binding_id], separators=(",", ":")
    )
    return "shadow-control-" + hashlib.sha256(payload.encode()).hexdigest()


def _identity(
    scenario_id, strategy_account, advice_request_id, scenario_version, snapshot_sha256, method_id
):
    if scenario_id != scenario_identity(strategy_account, advice_request_id, scenario_version):
        raise ValueError("scenario identity mismatch")
    if not isinstance(snapshot_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", snapshot_sha256):
        raise ValueError("invalid snapshot sha256")
    if method_id is not None and (not isinstance(method_id, str) or not method_id.strip()):
        raise ValueError("invalid method identity")
    return dict(
        strategy_account=strategy_account,
        advice_request_id=advice_request_id,
        scenario_version=scenario_version,
        snapshot_sha256=snapshot_sha256,
        method_id=method_id,
    )


def list_shadow_advice(path):
    """以一致的只读视图列出影子建议，不读取证明正文。"""
    try:
        uri = Path(path).resolve(strict=True).as_uri() + "?mode=ro"
    except OSError as exc:
        raise ValueError("existing shadow database required") from exc
    try:
        with closing(sqlite3.connect(uri, uri=True, isolation_level=None)) as db:
            db.execute("BEGIN")
            marker = db.execute("SELECT value FROM shadow_meta WHERE key='kind'").fetchone()
            if marker != ("shadow-v1",):
                raise ValueError("dedicated shadow database required")
            exists = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='shadow_advice'"
            ).fetchone()
            if not exists:
                db.commit()
                return []
            rows = db.execute(
                "SELECT id, payload, status, detail, updated_at FROM shadow_advice ORDER BY id"
            ).fetchall()
            result = [
                dict(
                    scenario_id=row[0],
                    payload=json.loads(row[1]),
                    status=row[2],
                    detail=row[3],
                    updated_at=row[4],
                )
                for row in rows
            ]
            db.commit()
            return result
    except sqlite3.Error as exc:
        raise ValueError("invalid shadow database") from exc


def _checked_history(history, now):
    rows = list(history)
    for row in rows:
        observed = _instant(row["observed_at"])
        nav = Decimal(str(row["nav"]))
        if observed > now:
            raise ValueError("future NAV observation")
        if (
            not nav.is_finite()
            or nav <= 0
            or _day(row["nav_date"]) > observed.astimezone(timezone(timedelta(hours=8))).date()
        ):
            raise ValueError("invalid NAV observation")
    return rows


class ShadowStore:
    def __init__(self, path, clock):
        self.path = str(Path(path))
        self.clock = clock
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            with closing(
                sqlite3.connect(f"{Path(self.path).resolve().as_uri()}?mode=ro", uri=True)
            ) as db:
                try:
                    marker = db.execute("SELECT value FROM shadow_meta WHERE key='kind'").fetchone()
                except sqlite3.Error as exc:
                    raise ValueError("dedicated shadow database required") from exc
                if marker != ("shadow-v1",):
                    raise ValueError("dedicated shadow database required")
        else:
            os.close(fd)
            with closing(sqlite3.connect(self.path)) as db:
                db.execute("CREATE TABLE shadow_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
                db.execute("INSERT INTO shadow_meta VALUES ('kind', 'shadow-v1')")
                db.execute("CREATE TABLE scenarios (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
                db.commit()
        self.paper = PaperStore(self.path, clock=clock)

    @staticmethod
    def _initial_holding_state(scenario_id, initial, distribution_mode):
        """用同一构造规则生成影子卖出和持有对照的初始账户。"""
        return dict(
            account_id=scenario_id,
            name=scenario_id,
            initial_cash=initial["cost"],
            cash="0",
            policy={"kind": "shadow", "distribution_mode": distribution_mode},
            orders=[],
            lots=[
                dict(
                    fund_code=initial["fund_code"],
                    units=initial["units"],
                    confirm_date=initial["confirm_date"],
                    available_date=initial["available_date"],
                    initial_holding_id=scenario_id,
                    initial_units_exact=initial["units"],
                    initial_cost_exact=initial["cost"],
                    cost_remaining_exact=initial["cost"],
                )
            ],
            initial_holding=initial,
            fees_paid="0",
            equity_curve=[],
        )

    def create_buy(
        self,
        scenario_id,
        *,
        advice_id,
        strategy_account,
        advice_request_id,
        scenario_version,
        snapshot_sha256,
        method_id,
        fund_code,
        execution_date,
        cutoff,
        amount,
        rules,
        probability,
    ):
        if not all(isinstance(x, str) and x.strip() for x in (scenario_id, advice_id, fund_code)):
            raise ValueError("nonempty scenario, advice and fund identities required")
        identity = _identity(
            scenario_id,
            strategy_account,
            advice_request_id,
            scenario_version,
            snapshot_sha256,
            method_id,
        )
        deadline = _instant(cutoff)
        execution = datetime.fromisoformat(str(execution_date)).date()
        money = Decimal(str(amount))
        if not money.is_finite() or money <= 0:
            raise ValueError("positive finite amount required")
        rule = FundRules.model_validate(rules)
        intent = AdviceIntent(
            request_id=scenario_id,
            fund_code=fund_code,
            prediction_id=advice_id,
            execution_date=execution,
            deadline=deadline,
            probability=probability,
            action="buy",
        )
        payload = json.dumps(
            dict(
                advice_id=advice_id,
                identity=identity,
                fund_code=fund_code,
                execution_date=execution.isoformat(),
                cutoff=deadline.isoformat(),
                amount=str(money),
                probability=probability,
                rules=rule.model_dump(mode="json"),
            ),
            sort_keys=True,
        )
        with closing(sqlite3.connect(self.path, timeout=30, isolation_level=None)) as db:
            db.execute("BEGIN IMMEDIATE")
            now = _instant(self.clock())
            prior = db.execute(
                "SELECT payload FROM scenarios WHERE id=?", (scenario_id,)
            ).fetchone()
            if prior and prior[0] != payload:
                raise ValueError("scenario identity reused with different assumptions")
            if not prior:
                if now > deadline:
                    raise ValueError("scenario cutoff passed")
                if execution != _offset(
                    now.astimezone(timezone(timedelta(hours=8))).date(), 1, rule
                ):
                    raise ValueError("execution date must be a future open session")
                db.execute("INSERT INTO scenarios VALUES (?, ?)", (scenario_id, payload))
            db.commit()
        self.paper.create_account(scenario_id, scenario_id, money, policy={"kind": "shadow"})
        self.paper.record_advice_batch(scenario_id, [intent])
        # 订单写锁内复核截止；已存在请求由 PaperStore 直接恢复。
        return self.paper.submit_order(
            scenario_id,
            scenario_id,
            fund_code,
            "buy",
            execution,
            rule,
            amount=money,
            prediction_id=advice_id,
        )

    def create_sell(
        self,
        scenario_id,
        *,
        advice_id,
        strategy_account,
        advice_request_id,
        scenario_version,
        snapshot_sha256,
        method_id,
        fund_code,
        execution_date,
        cutoff,
        units,
        cost,
        confirm_date,
        available_date,
        nav_observation,
        nav_source,
        rules,
        probability,
        distribution_mode=None,
    ):
        if distribution_mode not in (None, "cash"):
            raise ValueError("unsupported distribution mode")
        if not all(
            isinstance(x, str) and x.strip()
            for x in (scenario_id, advice_id, fund_code, nav_source)
        ):
            raise ValueError("nonempty identities and NAV source required")
        identity = _identity(
            scenario_id,
            strategy_account,
            advice_request_id,
            scenario_version,
            snapshot_sha256,
            method_id,
        )
        deadline = _instant(cutoff)
        execution, confirmed, available = map(_day, (execution_date, confirm_date, available_date))
        quantity, basis = Decimal(str(units)), Decimal(str(cost))
        if any(not x.is_finite() or x <= 0 for x in (quantity, basis)):
            raise ValueError("positive finite units and cost required")
        if confirmed > available:
            raise ValueError("availability precedes confirmation")
        rule = FundRules.model_validate(rules)
        intent = AdviceIntent(
            request_id=scenario_id,
            fund_code=fund_code,
            prediction_id=advice_id,
            execution_date=execution,
            deadline=deadline,
            probability=probability,
            action="sell",
        )
        observed = _instant(nav_observation["observed_at"])
        nav_date = _day(nav_observation["nav_date"])
        nav = Decimal(str(nav_observation["nav"]))
        if (
            nav_observation["fund_code"] != fund_code
            or observed > deadline
            or not nav.is_finite()
            or nav <= 0
            or nav_date > observed.astimezone(timezone(timedelta(hours=8))).date()
        ):
            raise ValueError("invalid initial NAV observation")
        initial = dict(
            initial_holding_id=scenario_id,
            fund_code=fund_code,
            units=str(quantity),
            cost=str(basis),
            confirm_date=confirmed.isoformat(),
            available_date=available.isoformat(),
            nav_date=nav_date.isoformat(),
            nav=str(nav),
            observed_at=observed.isoformat(),
            nav_source=nav_source,
        )
        payload = json.dumps(
            dict(
                action="sell",
                advice_id=advice_id,
                identity=identity,
                fund_code=fund_code,
                execution_date=execution.isoformat(),
                cutoff=deadline.isoformat(),
                initial=initial,
                rules=rule.model_dump(mode="json"),
                probability=probability,
                distribution_mode=distribution_mode,
            ),
            sort_keys=True,
        )
        with closing(sqlite3.connect(self.path, timeout=30, isolation_level=None)) as db:
            db.execute("BEGIN IMMEDIATE")
            now = _instant(self.clock())
            prior = db.execute(
                "SELECT payload FROM scenarios WHERE id=?", (scenario_id,)
            ).fetchone()
            if prior and prior[0] != payload:
                raise ValueError("scenario identity reused with different assumptions")
            if not prior:
                local_day = now.astimezone(timezone(timedelta(hours=8))).date()
                if now > deadline or observed > now:
                    raise ValueError(
                        "scenario cutoff or NAV observation is in the future or expired"
                    )
                if execution != _offset(local_day, 1, rule):
                    raise ValueError("execution date must be a future open session")
                if available > local_day:
                    raise ValueError("initial units are not available")
                initial["created_at"] = now.isoformat()
                state = self._initial_holding_state(scenario_id, initial, distribution_mode)
                db.execute("INSERT INTO scenarios VALUES (?, ?)", (scenario_id, payload))
                db.execute("INSERT INTO accounts VALUES (?, ?)", (scenario_id, json.dumps(state)))
            db.commit()
        self.paper.record_advice_batch(scenario_id, [intent])
        return self.paper.submit_order(
            scenario_id,
            scenario_id,
            fund_code,
            "sell",
            execution,
            rule,
            units=quantity,
            prediction_id=advice_id,
        )

    def _create_hold_control_tx(self, db, *, source_scenario_id, binding_id):
        """在调用方的活动写事务中建立或验证独立持仓。"""
        if not db.in_transaction:
            raise ValueError("active transaction required")
        if (
            db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='trigger' AND tbl_name IN ('accounts','scenarios') LIMIT 1"
            ).fetchone()
            or db.execute(
                "SELECT 1 FROM sqlite_temp_master WHERE type='trigger' AND tbl_name IN ('accounts','scenarios') LIMIT 1"
            ).fetchone()
        ):
            raise ValueError("holding control database trigger unavailable")
        control_id = holding_control_identity(source_scenario_id, binding_id)
        marker = db.execute("SELECT value FROM shadow_meta WHERE key='kind'").fetchone()
        source = db.execute(
            "SELECT payload FROM scenarios WHERE id=?", (source_scenario_id,)
        ).fetchone()
        advice = db.execute(
            "SELECT payload,status,detail FROM shadow_advice WHERE id=?", (source_scenario_id,)
        ).fetchone()
        verified = db.execute(
            "SELECT payload_sha256 FROM shadow_advice_verified WHERE id=?",
            (source_scenario_id,),
        ).fetchone()
        source_account = db.execute(
            "SELECT state FROM accounts WHERE id=?", (source_scenario_id,)
        ).fetchone()
        if (
            marker != ("shadow-v1",)
            or source is None
            or advice is None
            or verified is None
            or source_account is None
        ):
            raise ValueError("source sell scenario unavailable")
        if (
            advice[1] != "submitted"
            or hashlib.sha256(advice[0].encode()).hexdigest() != verified[0]
        ):
            raise ValueError("source sell verification unavailable")
        original, state = json.loads(source[0]), json.loads(source_account[0])
        initial = original.get("initial")
        source_initial = state.get("initial_holding")
        if (
            original.get("action") != "sell"
            or not isinstance(initial, dict)
            or not isinstance(source_initial, dict)
            or {key: value for key, value in source_initial.items() if key != "created_at"}
            != initial
            or initial.get("initial_holding_id") != source_scenario_id
        ):
            raise ValueError("source initial holding changed")
        control_initial = {**initial, "initial_holding_id": control_id}
        payload = json.dumps(
            {
                "schema": "shadow_hold_control_v1",
                "source_scenario_id": source_scenario_id,
                "binding_id": binding_id,
                "source_scenario_sha256": hashlib.sha256(source[0].encode()).hexdigest(),
                "source_advice_sha256": verified[0],
                "initial": control_initial,
                "rules": original["rules"],
                "distribution_mode": original.get("distribution_mode"),
                "cutoff": original["cutoff"],
            },
            sort_keys=True,
        )
        previous = db.execute("SELECT payload FROM scenarios WHERE id=?", (control_id,)).fetchone()
        existing = db.execute("SELECT state FROM accounts WHERE id=?", (control_id,)).fetchone()
        if previous is not None or existing is not None:
            if previous != (payload,) or existing is None:
                raise ValueError("holding control identity conflict")
            saved = json.loads(existing[0])
            saved_initial = saved.get("initial_holding", {})
            if {
                key: value for key, value in saved_initial.items() if key != "created_at"
            } != control_initial or saved.get("account_id") != control_id:
                raise ValueError("holding control account changed")
            return {"status": "existing", "scenario_id": control_id, "created": False}
        now = _instant(self.clock())
        source_orders = [
            order for order in state.get("orders", []) if order.get("order_id") == advice[2]
        ]
        if (
            now >= _instant(original["cutoff"])
            or _instant(source_initial["created_at"]) > now
            or len(source_orders) != 1
            or source_orders[0].get("status") != "pending"
        ):
            raise ValueError("holding control creation timing unavailable")
        control_initial["created_at"] = now.isoformat()
        control = self._initial_holding_state(
            control_id, control_initial, original.get("distribution_mode")
        )
        db.execute("INSERT INTO scenarios VALUES (?, ?)", (control_id, payload))
        db.execute("INSERT INTO accounts VALUES (?, ?)", (control_id, json.dumps(control)))
        return {"status": "created", "scenario_id": control_id, "created": True}

    def create_hold_control(self, *, source_scenario_id, binding_id):
        """为已登记卖出场景建立独立持仓，调用方核验事前绑定。"""
        with closing(sqlite3.connect(self.path, timeout=30, isolation_level=None)) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                result = self._create_hold_control_tx(
                    db, source_scenario_id=source_scenario_id, binding_id=binding_id
                )
                db.commit()
                return result
            finally:
                db.rollback()

    def advance(self, history, *, record_equity=True):
        self.paper.advance(
            _checked_history(history, _instant(self.clock())), record_equity=record_equity
        )

    def report(self, scenario_id, history, *, unavailable_funds=None):
        return self.paper.report(
            scenario_id,
            _checked_history(history, _instant(self.clock())),
            unavailable_funds=unavailable_funds,
        )
