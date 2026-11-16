"""独立影子场景的买入基础，复用 paper.PaperStore 的模拟订单计算。

ShadowStore 要求专属 SQLite 路径并验证数据库标记；create_buy 冻结建议身份、
截止时间和完整假设，分步创建账户及订单，使用 PaperStore 幂等接口支持中断恢复。
advance 和 report 接受调用方提供的净值，不访问网络；时间必须带时区且不能晚于
调用时钟。卖出假设持仓尚无安全初始化入口，create_sell 明确返回待支持。
本模块尚未接入生产调度、胜率统计或主账户；不得将场景结果视作真实交易。
"""

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

from .paper import AdviceIntent, FundRules, PaperStore, _day, _instant, _offset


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
        fund_code,
        execution_date,
        cutoff,
        amount,
        rules,
        probability,
    ):
        if not all(isinstance(x, str) and x.strip() for x in (scenario_id, advice_id, fund_code)):
            raise ValueError("nonempty scenario, advice and fund identities required")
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

    def create_sell(self, *args, **kwargs):
        raise NotImplementedError("shadow sell initial holdings are not supported")

    def advance(self, history):
        self.paper.advance(_checked_history(history, _instant(self.clock())))

    def report(self, scenario_id, history):
        return self.paper.report(scenario_id, _checked_history(history, _instant(self.clock())))
