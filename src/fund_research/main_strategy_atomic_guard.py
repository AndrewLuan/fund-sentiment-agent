# 功能概述：检查模拟主账户目标日的独立策略占位，供未来接线原型复用。
# 主要职责：在调用方已有 SQLite 事务中识别占位，并只允许核验占位之前的既有订单关联。
# 代码库关系：独立于 PaperStore 交易入口；未来上层需把账本计划、资格和占位做联合核验。
# 输入输出与副作用：只读当前事务中的表和账户，不创建表、占位、建议或订单；现阶段不授权执行。
# 无表或无行只描述本机观察，账本一致性、连接身份和事务写锁均由调用方提供且保持未知。

import json
import re
from datetime import date, datetime

_TABLE = "main_strategy_atomic_claims_v1"
_DDL = (
    "CREATE TABLE main_strategy_atomic_claims_v1 ("
    "account_id TEXT NOT NULL, target_nav_date TEXT NOT NULL, "
    "claim_id TEXT NOT NULL, plan_id TEXT NOT NULL, "
    "state TEXT NOT NULL, claimed_at TEXT NOT NULL, "
    "PRIMARY KEY (account_id, target_nav_date))"
)
_HASH = re.compile(r"[0-9a-f]{64}\Z")


def _instant(value):
    try:
        result = datetime.fromisoformat(value) if isinstance(value, str) else value
        if not isinstance(result, datetime) or result.tzinfo is None or result.utcoffset() is None:
            raise ValueError
        return result
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("guard time unavailable") from exc


def _target(value):
    try:
        result = date.fromisoformat(value) if isinstance(value, str) else value
        if type(result) is not date:
            raise ValueError
        if isinstance(value, str) and result.isoformat() != value:
            raise ValueError
        return result.isoformat()
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("guard target date unavailable") from exc


def _claim(db, target, observed_at):
    found = db.execute("SELECT type,sql FROM main.sqlite_master WHERE name=?", (_TABLE,)).fetchone()
    if found is None:
        return None
    if (
        found != ("table", _DDL)
        or db.execute(
            "SELECT 1 FROM main.sqlite_master WHERE type='trigger' AND tbl_name=? LIMIT 1",
            (_TABLE,),
        ).fetchone()
    ):
        raise ValueError("guard schema or triggers unavailable")
    rows = db.execute(
        "SELECT account_id,target_nav_date,claim_id,plan_id,state,claimed_at "
        "FROM main.main_strategy_atomic_claims_v1 ORDER BY account_id,target_nav_date"
    ).fetchall()
    seen = set()
    selected = None
    for account, day, claim_id, plan_id, state, claimed_at in rows:
        if (
            account != "sentiment"
            or _target(day) != day
            or not isinstance(claim_id, str)
            or _HASH.fullmatch(claim_id) is None
            or not isinstance(plan_id, str)
            or _HASH.fullmatch(plan_id) is None
            or state not in {"pending", "active", "uncertain"}
            or (account, day) in seen
        ):
            raise ValueError("guard claim unavailable")
        if _instant(claimed_at) > observed_at:
            raise ValueError("guard claim is later than observed time")
        seen.add((account, day))
        if day == target:
            selected = {
                "account_id": account,
                "target_nav_date": day,
                "claim_id": claim_id,
                "plan_id": plan_id,
                "state": state,
                "claimed_at": claimed_at,
            }
    return selected


def _prior_order(db, target, request_id, claim):
    if not isinstance(request_id, str) or not request_id.strip():
        raise ValueError("existing request identity unavailable")
    request = db.execute(
        "SELECT payload,order_id FROM main.requests WHERE account=? AND request=?",
        ("sentiment", request_id),
    ).fetchone()
    account = db.execute("SELECT state FROM main.accounts WHERE id=?", ("sentiment",)).fetchone()
    if request is None or account is None:
        raise ValueError("prior order unavailable")
    try:
        payload, state = json.loads(request[0]), json.loads(account[0])
        matches = [order for order in state["orders"] if order["order_id"] == request[1]]
        if len(matches) != 1 or state["account_id"] != "sentiment":
            raise ValueError("prior order unavailable")
        order = matches[0]
        fields = (
            "fund_code",
            "side",
            "execution_date",
            "rules",
            "amount",
            "units",
            "prediction_id",
        )
        if (
            not isinstance(payload, dict)
            or set(payload) != set(fields)
            or any(payload[key] != order[key] for key in fields)
            or payload["execution_date"] != target
            or _instant(order["submitted_at"]) >= _instant(claim["claimed_at"])
        ):
            raise ValueError("prior order identity or timing unavailable")
        return order["order_id"]
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("prior order unavailable") from exc


def inspect_legacy_write_tx(db, *, account_id, target_date, observed_at, existing_request_id=None):
    """仅对已有订单开放关联检查；调用方持有并认证主库写事务及账本锁。"""
    if not db.in_transaction:
        raise ValueError("active transaction required")
    target = _target(target_date)
    observed = _instant(observed_at)
    if account_id != "sentiment":
        raise ValueError("sentiment account required")
    claim = _claim(db, target, observed)
    if claim is None:
        status, prior = "no_local_claim", None
    elif existing_request_id is not None:
        prior = _prior_order(db, target, existing_request_id, claim)
        status = "prior_order_only"
    else:
        raise ValueError("future strategy claim blocks legacy write")
    return {
        "status": status,
        "claim": claim,
        "prior_order_id": prior,
        "scope": "caller_declared_local_sqlite_transaction",
        "ledger_consistency_authentication": "unknown",
        "transaction_lock_authentication": "caller_declared",
        "observation_time_authentication": "caller_declared",
        "connection_identity_authentication": "caller_declared",
        "execution_authorized": False,
    }
