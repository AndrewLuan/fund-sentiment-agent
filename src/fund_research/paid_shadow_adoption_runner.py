# 功能概述：发现已绑定的独立采用研究账户并逐项推进。
# 主要职责：按冻结窗口发现当前账户，隔离单账户异常，并使用已有批次结算历史账户。
# 代码库关系：组合本地事件证明、账户绑定、配对动作周期及现有净值结算器。
# 输入输出与副作用：只处理已登记账户；推进模拟订单或结算时复用各入口的锁和事务。

from datetime import date
from zoneinfo import ZoneInfo

from . import local_event_proofs as proofs
from . import paid_shadow_adoption_carrier as carriers
from . import paid_shadow_adoption_carrier_plan as plans
from . import paid_shadow_adoption_cycle as cycle
from . import provisional_paired_refresh as refresh
from . import shadow_advice_horizon_batches as batches
from .paper import _instant


def _discover(session):
    now = _instant(session.clock())
    events, _, finals = proofs._records(session.ledger, now, *carriers._EVENTS)
    plan_events, _, plan_finals = proofs._records(session.ledger, now, *plans._EVENTS)
    by_id = {
        event["record_id"]: event
        for event in plan_events.values()
        if event["event_id"] in plan_finals
    }
    result = []
    for event in events.values():
        if event["event_id"] not in finals:
            result.append(
                {
                    "binding_id": event["record_id"],
                    "status": "unknown",
                    "reason": "binding_incomplete",
                }
            )
            continue
        plan = by_id.get(event["identity"]["plan_id"])
        if plan is None or plan["event_sha256"] != event["identity"]["plan_event_sha256"]:
            result.append(
                {
                    "binding_id": event["record_id"],
                    "status": "unknown",
                    "reason": "plan_unavailable",
                }
            )
            continue
        try:
            policy = plan["identity"]["dependencies"]["carrier"]["protocol"]
            if not isinstance(policy, dict):
                raise ValueError("invalid policy")
            result.append(
                {"binding_id": event["record_id"], "status": "discovered", "policy": policy}
            )
        except (KeyError, TypeError, ValueError):
            result.append(
                {
                    "binding_id": event["record_id"],
                    "status": "unknown",
                    "reason": "policy_unavailable",
                }
            )
    return sorted(result, key=lambda x: x["binding_id"])


def _run(session, *, batch=None, settle=False):
    with session.lock, session.ledger.lock:
        try:
            discovered = _discover(session)
        except Exception as exc:
            return {
                "status": "unknown",
                "reason": "discovery_unavailable",
                "detail": f"{type(exc).__name__}: {exc}",
                "items": [],
            }
        now = _instant(session.clock())
        items = []
        for entry in discovered:
            binding_id = entry["binding_id"]
            if entry["status"] != "discovered":
                items.append(entry)
                continue
            policy = entry["policy"]
            try:
                if not settle:
                    local = now.astimezone(ZoneInfo(policy.get("timezone", "Asia/Shanghai"))).date()
                    if now < _instant(policy["start_at"]) or local > date.fromisoformat(
                        policy["end_date"]
                    ):
                        continue
                else:
                    batch_codes = [row["fund_code"] for row in batch["results"]]
                    if len(batch_codes) != len(set(batch_codes)) or set(batch_codes) != set(
                        policy["funds"]
                    ):
                        items.append(
                            {
                                "binding_id": binding_id,
                                "status": "waiting",
                                "reason": "batch_fund_scope_mismatch",
                            }
                        )
                        continue
                    saved, _, _, _ = refresh._read_batch(session, batch, policy["funds"], now)
                    if _instant(saved["assembled_at"]) < _instant(policy["start_at"]):
                        items.append(
                            {
                                "binding_id": binding_id,
                                "status": "waiting",
                                "reason": "batch_predates_carrier",
                            }
                        )
                        continue
                result = (
                    refresh.refresh_adoption_paired(session, binding_id, batch)
                    if settle
                    else cycle.advance(session, binding_id)
                )
                if not isinstance(result, dict):
                    raise ValueError("account result unavailable")
                if settle and isinstance(result.get("created"), bool):
                    status = "observed" if result.get("coverage_complete") is True else "waiting"
                else:
                    status = result.get("status", "unknown")
            except Exception as exc:
                result = {
                    "status": "unknown",
                    "reason": "account_stage_unavailable",
                    "detail": f"{type(exc).__name__}: {exc}",
                }
                status = "unknown"
            items.append({"binding_id": binding_id, "status": status, "result": result})
        statuses = [x["status"] for x in items]
        return {
            "status": "partial"
            if any(x not in {"observed", "waiting"} for x in statuses)
            else "waiting"
            if "waiting" in statuses
            else "observed",
            "items": items,
            "main_strategy_authorized": False,
        }


def advance_registered(session):
    """推进窗口内账户；缺少账户时返回空观察。"""
    return _run(session)


def refresh_registered(session, batch):
    """按已保存净值批次结算匹配基金范围的账户。"""
    return _run(session, batch=batch, settle=True)


def refresh_latest(session):
    """使用已验证的最近批次结算已登记账户。"""
    with session.lock, session.ledger.lock:
        try:
            if not _discover(session):
                return {"status": "observed", "items": [], "main_strategy_authorized": False}
            latest = batches.latest_refresh_batch(session)
            if latest.get("status") != "available":
                return {
                    "status": latest.get("status", "unknown"),
                    "batch": latest,
                    "items": [],
                    "main_strategy_authorized": False,
                }
            return refresh_registered(session, latest["batch"])
        except Exception as exc:
            return {
                "status": "unknown",
                "reason": "latest_batch_unavailable",
                "detail": f"{type(exc).__name__}: {exc}",
                "items": [],
            }
