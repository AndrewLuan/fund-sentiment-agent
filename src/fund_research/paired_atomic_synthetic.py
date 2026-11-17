# 功能概述：在专用临时配对数据库演示两臂建议和订单的同事务提交与恢复。
# 主要职责：freeze 固定合成请求及账户状态；commit 在写锁内复核身份与状态，
# 复用 PaperStore 的事务 helper 同时写入两臂建议、订单及结果。
# 代码库关系：复用 paired_store marker、AdviceIntent 和 FundRules；身份仅供合成
# 测试，协议 event 必须带 synthetic: 前缀且库位于系统临时目录。
# 输入输出与副作用：写指定临时 SQLite；失败回滚；不提供 CLI 或真实执行授权。
# synthetic 前缀和临时路径属于调用方约定；硬链接与外部路径替换不构成安全隔离。

import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from . import paired_store
from .paired_portfolio_protocol import _digest
from .paper import AdviceIntent, PaperStore, _instant


def _open(path, clock):
    path = Path(path)
    if path.is_symlink():
        raise ValueError("symlink database rejected")
    path = path.resolve(strict=True)
    if not path.is_relative_to(Path(tempfile.gettempdir()).resolve()):
        raise ValueError("synthetic temporary database required")
    db = sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, isolation_level=None, timeout=2)
    store = object.__new__(PaperStore)
    store.path, store.clock = str(path), clock
    return db, store


def _check(db):
    view = paired_store._inspect(db)
    if not view["identity"]["protocol_event_id"].startswith("synthetic:"):
        raise ValueError("synthetic protocol identity required")
    return view


def _parse(view, actions):
    if not isinstance(actions, dict) or set(actions) != {"candidate", "baseline"}:
        raise ValueError("both arms required")
    ids = {state["policy"]["arm"]: key for key, state in view["accounts"].items()}
    parsed = {}
    for arm in ("candidate", "baseline"):
        item = actions[arm]
        if not isinstance(item, dict) or set(item) != {"intent", "amount", "units"}:
            raise ValueError("invalid action")
        intent = AdviceIntent.model_validate(item["intent"])
        if any(
            value is not None and not isinstance(value, str)
            for value in (item["amount"], item["units"])
        ):
            raise ValueError("quantities must be decimal strings")
        if intent.fund_code not in view["identity"]["protocol"]["funds"]:
            raise ValueError("fund outside frozen protocol")
        if intent.action == "hold" and (item["amount"] is not None or item["units"] is not None):
            raise ValueError("hold cannot have quantity")
        parsed[arm] = dict(
            account_id=ids[arm],
            intent=intent.model_dump(mode="json"),
            amount=item["amount"],
            units=item["units"],
        )
    a, b = (parsed[arm]["intent"] for arm in ("baseline", "candidate"))
    if any(
        a[key] != b[key]
        for key in ("fund_code", "prediction_id", "execution_date", "deadline", "probability")
    ):
        raise ValueError("paired intent identity mismatch")
    return parsed


def freeze(path, *, actions, clock):
    """冻结双臂合成意图、协议身份及账本状态。"""
    db, _ = _open(path, clock)
    with closing(db):
        db.execute("BEGIN IMMEDIATE")
        view = _check(db)
        parsed = _parse(view, actions)
        now = _instant(clock())
        if any(now > _instant(item["intent"]["deadline"]) for item in parsed.values()):
            raise ValueError("deadline passed")
        identity = dict(
            store_sha256=view["identity_sha256"],
            states={k: _digest(v) for k, v in view["accounts"].items()},
            actions=parsed,
        )
        plan_id = _digest(identity)
        db.execute(
            "CREATE TABLE IF NOT EXISTS paired_synthetic_plans (id TEXT PRIMARY KEY, payload TEXT NOT NULL, result TEXT)"
        )
        prior = db.execute(
            "SELECT payload FROM paired_synthetic_plans WHERE id=?", (plan_id,)
        ).fetchone()
        payload = json.dumps(identity, sort_keys=True)
        if prior and prior[0] != payload:
            raise ValueError("plan identity conflict")
        if not prior:
            db.execute("INSERT INTO paired_synthetic_plans VALUES (?, ?, NULL)", (plan_id, payload))
        db.commit()
        return dict(plan_id=plan_id, execution_authorized=False, scope="synthetic_only")


def commit(path, *, plan_id, clock):
    """原子提交两臂冻结操作；重试返回已完成结果。"""
    db, store = _open(path, clock)
    with closing(db):
        db.execute("BEGIN IMMEDIATE")
        view = _check(db)
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='paired_synthetic_plans'"
        ).fetchone():
            raise ValueError("frozen plan missing")
        row = db.execute(
            "SELECT payload,result FROM paired_synthetic_plans WHERE id=?", (plan_id,)
        ).fetchone()
        if row is None:
            raise ValueError("frozen plan missing")
        plan = json.loads(row[0])
        if _digest(plan) != plan_id or plan["store_sha256"] != view["identity_sha256"]:
            raise ValueError("frozen plan identity invalid")
        frozen_actions = {
            arm: {key: item[key] for key in ("intent", "amount", "units")}
            for arm, item in plan["actions"].items()
        }
        if _parse(view, frozen_actions) != plan["actions"]:
            raise ValueError("frozen action identity invalid")
        if row[1] is not None:
            result = json.loads(row[1])
            if (
                result.get("plan_id") != plan_id
                or result.get("execution_authorized") is not False
                or result.get("scope") != "synthetic_only"
                or set(result.get("results", {})) != {"baseline", "candidate"}
            ):
                raise ValueError("stored result identity invalid")
            for arm, item in plan["actions"].items():
                state = view["accounts"][item["account_id"]]
                matches = [
                    a
                    for a in state.get("advices", [])
                    if a.get("intent", {}).get("request_id") == item["intent"]["request_id"]
                ]
                if (
                    len(matches) != 1
                    or matches[0] != result["results"][arm]
                    or matches[0]["intent"] != item["intent"]
                ):
                    raise ValueError("stored advice identity invalid")
                if item["intent"]["action"] != "hold":
                    order_id = matches[0]["result"]["order_id"]
                    request = db.execute(
                        "SELECT order_id, payload FROM requests WHERE account=? AND request=?",
                        (item["account_id"], item["intent"]["request_id"]),
                    ).fetchone()
                    orders = [
                        order for order in state["orders"] if order.get("order_id") == order_id
                    ]
                    if request is None or request[0] != order_id or len(orders) != 1:
                        raise ValueError("stored order identity invalid")
                    payload = json.loads(request[1])
                    intent = item["intent"]
                    expected_rules = view["identity"]["protocol"]["funds"][intent["fund_code"]][
                        "rules"
                    ]
                    if payload != {
                        "fund_code": intent["fund_code"],
                        "side": intent["action"],
                        "execution_date": intent["execution_date"],
                        "rules": expected_rules,
                        "amount": item["amount"],
                        "units": item["units"],
                        "prediction_id": intent["prediction_id"],
                    } or any(orders[0].get(key) != value for key, value in payload.items()):
                        raise ValueError("stored order payload invalid")
            return dict(result, created=False)
        if plan["states"] != {k: _digest(v) for k, v in view["accounts"].items()}:
            raise ValueError("account state changed")
        results = {}
        for arm in ("baseline", "candidate"):
            item = plan["actions"][arm]
            intent = AdviceIntent.model_validate(item["intent"])
            if _instant(clock()) > _instant(intent.deadline):
                raise ValueError("deadline passed")
            store._record_advice_batch_tx(db, item["account_id"], [intent])
            if intent.action == "hold":
                result = store._resolve_advice_tx(
                    db,
                    item["account_id"],
                    intent.request_id,
                    status="hold",
                    reason="synthetic_hold",
                )
            else:
                rules = view["identity"]["protocol"]["funds"][intent.fund_code]["rules"]
                order = store._submit_order_tx(
                    db,
                    item["account_id"],
                    intent.request_id,
                    intent.fund_code,
                    intent.action,
                    intent.execution_date,
                    rules,
                    amount=item["amount"],
                    units=item["units"],
                    prediction_id=intent.prediction_id,
                )
                result = store._resolve_advice_tx(
                    db,
                    item["account_id"],
                    intent.request_id,
                    status="submitted",
                    reason="order_submitted",
                    order_id=order["order_id"],
                )
            results[arm] = result
        now = _instant(clock())
        if any(now > _instant(item["intent"]["deadline"]) for item in plan["actions"].values()):
            raise ValueError("deadline passed before commit")
        result = dict(
            plan_id=plan_id, results=results, scope="synthetic_only", execution_authorized=False
        )
        db.execute(
            "UPDATE paired_synthetic_plans SET result=? WHERE id=?",
            (json.dumps(result, sort_keys=True), plan_id),
        )
        db.commit()
        return dict(result, created=True)
