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
                state = dict(
                    account_id=scenario_id,
                    name=scenario_id,
                    initial_cash=str(basis),
                    cash="0",
                    policy={"kind": "shadow", "distribution_mode": distribution_mode},
                    orders=[],
                    lots=[
                        dict(
                            fund_code=fund_code,
                            units=str(quantity),
                            confirm_date=confirmed.isoformat(),
                            available_date=available.isoformat(),
                            initial_holding_id=scenario_id,
                            initial_units_exact=str(quantity),
                            initial_cost_exact=str(basis),
                            cost_remaining_exact=str(basis),
                        )
                    ],
                    initial_holding=initial,
                    fees_paid="0",
                    equity_curve=[],
                )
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
