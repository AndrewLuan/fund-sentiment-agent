"""生成策略模拟账户的日常状态及保守提醒决策。

输入须为调用方在同一账户数据库视图运行 trade_success.audit_batches 的结果；本模块
核对逐批次与汇总，当前公司行为覆盖尚无可认证完成来源，提醒固定为待核验。
本模块不读取账户、不写入文件、不发送通知，事件身份供调用方后续持久化去重。
"""

import hashlib
import json
from decimal import Decimal, InvalidOperation


def _canonical_decimal(amount):
    """以系数与指数表示等值金额，不受 Decimal 精度上下文影响。"""
    if amount.is_zero():
        return "0"
    sign, digits, exponent = amount.as_tuple()
    digits = list(digits)
    while digits[-1] == 0:
        digits.pop()
        exponent += 1
    return ("-" if sign else "") + "".join(map(str, digits)) + "e" + str(exponent)


def decide(account_id, audit):
    """重新核对已审计批次，返回候选门槛与当前可发送性。"""
    if account_id not in ("frequency", "sentiment"):
        raise ValueError("explicit strategy account required")
    try:
        summary = audit["summary"]
        batches = audit["batches"]
        if summary["account_id"] != account_id or not isinstance(batches, list):
            raise ValueError("audit account mismatch")
        seen = set()
        completed, wins, holding, pending, unresolved = 0, 0, 0, 0, 0
        frozen = []
        for batch in batches:
            buy_id = batch["buy_order_id"]
            if not isinstance(buy_id, str) or not buy_id or buy_id in seen:
                raise ValueError("invalid or duplicate buy identity")
            seen.add(buy_id)
            status = batch["status"]
            if status == "completed":
                if batch["reasons"] or not isinstance(batch["verified_snapshot"], dict):
                    raise ValueError("completed batch evidence unavailable")
                amount = Decimal(str(batch["final_profit_exact"]))
                if not amount.is_finite():
                    raise ValueError("invalid final profit")
                completed += 1
                wins += int(amount > 0)
                frozen.append(
                    dict(
                        buy_order_id=buy_id,
                        status=status,
                        final_profit_exact=_canonical_decimal(amount),
                    )
                )
            elif status == "holding":
                holding += 1
                frozen.append(dict(buy_order_id=buy_id, status=status))
            elif status == "pending_payment":
                pending += 1
                frozen.append(dict(buy_order_id=buy_id, status=status))
            elif status == "unresolved":
                unresolved += 1
                frozen.append(dict(buy_order_id=buy_id, status=status))
            else:
                raise ValueError("invalid batch status")
        expected = dict(
            completed=completed,
            profitable=wins,
            unresolved=unresolved,
            holding_count=holding,
            pending_payment_count=pending,
        )
        if any(type(summary.get(k)) is not int or summary[k] != v for k, v in expected.items()):
            raise ValueError("audit summary mismatch")
        candidate = unresolved == 0 and completed >= 20 and wins * 2 > completed
        if type(summary.get("threshold_met")) is not bool or summary["threshold_met"] != candidate:
            raise ValueError("audit threshold mismatch")
        identity = dict(
            account_id=account_id,
            batches=sorted(frozen, key=lambda x: x["buy_order_id"]),
            coverage_status="unverified",
            protocol="daily_trade_alert_v1",
        )
        event_id = hashlib.sha256(
            json.dumps(
                identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        ).hexdigest()
        return dict(
            account_id=account_id,
            status="coverage_unknown",
            candidate_threshold_met=candidate,
            notify=False,
            reasons=["corporate_action_coverage_unverified"],
            completed=completed,
            profitable=wins,
            unresolved=unresolved,
            holding=holding,
            pending_payment=pending,
            event_id=event_id,
        )
    except (KeyError, TypeError, InvalidOperation, AttributeError) as exc:
        raise ValueError("invalid audited batches") from exc
