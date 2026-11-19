# 功能概述：只读发现已登记的暂定配对协议，供协调者识别比较窗口与待处理账户。
# 主要职责：discover_paired_comparisons 校验协议账本，逐项展示当前依赖、受控
# 库绑定、窗口阶段及订单、持仓和分红的未完成状态；_outstanding 统计账户状态。
# 代码库关系：复用 provisional_comparison_registry 的协议和依赖检查、
# provisional_paired_control 的绑定验证、provisional_paired_refresh 的现有数据库
# 固定机制，以及 provisional_trade_cases 的主账户保留锁。锁顺序与现有刷新一致。
# 输入输出与副作用：接受已有 LiveSession，返回内存报告；仅打开现有账户库并回滚
# 查询事务，同步既有证明文件，不建立配对库或订单。时钟和来源认证沿用控制层边界。

import sqlite3
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from zoneinfo import ZoneInfo

from . import paired_portfolio_protocol as directories
from . import provisional_comparison_registry as registry
from . import provisional_paired_control as control
from . import provisional_paired_refresh as refresh
from . import provisional_trade_cases as cases
from .paper import _instant


def _error(exc):
    return f"{type(exc).__name__}: {exc}"


def _window(policy, now):
    if now < _instant(policy["start_at"]):
        return "before_start"
    if now.astimezone(ZoneInfo(policy["timezone"])).date() <= date.fromisoformat(
        policy["end_date"]
    ):
        return "active"
    return "ended"


def _outstanding(accounts):
    """从已绑定账户读取订单、仍有份额的批次及待处理分红数量。"""
    result = {}
    for state in accounts.values():
        arm = state["policy"]["arm"]
        if arm in result or arm not in ("baseline", "candidate"):
            raise ValueError("paired account arm invalid")
        orders = state["orders"]
        lots = state["lots"]
        dividends = state.get("cash_dividends", [])
        if not all(isinstance(value, list) for value in (orders, lots, dividends)):
            raise ValueError("paired account activity invalid")
        pending = 0
        for order in orders:
            statuses = {
                "buy": {"pending", "executed", "confirmed"},
                "sell": {"pending", "executed", "awaiting_payment", "paid"},
            }
            side, status = order["side"], order["status"]
            if side not in statuses or status not in statuses[side]:
                raise ValueError("paired order state invalid")
            pending += status not in ("confirmed", "paid")
        open_lots = 0
        for lot in lots:
            try:
                units = Decimal(str(lot["units"]))
                if not units.is_finite() or units < 0:
                    raise ValueError("paired lot units invalid")
            except (InvalidOperation, TypeError) as exc:
                raise ValueError("paired lot units invalid") from exc
            open_lots += units > 0
        waiting_dividends = 0
        for dividend in dividends:
            status = dividend["status"]
            if status not in ("registered", "receivable", "paid"):
                raise ValueError("paired dividend state invalid")
            waiting_dividends += status != "paid"
        result[arm] = {
            "account_id": state["account_id"],
            "pending_orders": pending,
            "open_lots": open_lots,
            "pending_dividends": waiting_dividends,
        }
    if set(result) != {"baseline", "candidate"}:
        raise ValueError("both paired accounts required")
    return result


def discover_paired_comparisons(session):
    """返回协议发现结果；逐条失败会保留原因，账本整体损坏时返回整体错误。"""
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        result = {
            "schema": "provisional_paired_discovery_v1",
            "observed_at": now.isoformat(),
            "forward_enabled": session.settings.enabled is True,
            "registry_status": "valid",
            "registry_error": None,
            "protocols": [],
            "identity_authentication": "local_controlled_records",
            "independent_time_authentication": "unknown",
        }
        try:
            events, receipts = registry._records(session.ledger, now)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            result.update(registry_status="invalid", registry_error=_error(exc))
            check()
            return result
        if not events:
            check()
            return result
        with cases._reserve_account(session) as reserved:
            for protocol_id, event in sorted(events.items()):
                policy = event["identity"]["policy"]
                receipt = receipts.get(event["event_id"])
                path = Path(session.root) / "provisional-paired" / f"{protocol_id}.sqlite3"
                entry = {
                    "protocol_id": protocol_id,
                    "paired_path": str(path),
                    "start_at": policy["start_at"],
                    "end_date": policy["end_date"],
                    "nav_method_id": policy["nav_method_id"],
                    "candidate_model_id": policy["candidate_model_id"],
                    "funds": sorted(policy["funds"]),
                    "window_status": _window(policy, now),
                    "protocol_receipt_status": "available" if receipt else "missing",
                    "dependencies": {},
                    "store_status": "unknown",
                    "store_error": None,
                    "binding_status": "unknown",
                    "binding_timing_status": "unknown",
                    "settlement_status": "unknown",
                    "accounts": None,
                }
                try:
                    current = registry._with_current_status(
                        session, event, registry._result(event, receipt, created=False), reserved
                    )
                    entry["dependencies"].update(
                        configuration=current["current_configuration_status"],
                        model=current["current_model_status"],
                        source=current["current_source_status"],
                    )
                except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
                    entry["dependencies"].update(status="unavailable", error=_error(exc))
                try:
                    registry._verify_bound_records(session, event, now)
                    entry["dependencies"]["records"] = "verified"
                except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
                    entry["dependencies"].update(records="invalid", records_error=_error(exc))
                try:
                    if path.parent.is_symlink() or path.is_symlink():
                        raise ValueError("symlink paired database rejected")
                    if not path.exists():
                        entry["store_status"] = "missing"
                    else:
                        with refresh._database(path, session.clock) as (db, view, check_pair):
                            db.execute("PRAGMA query_only = ON")
                            binding = control.verify_controlled_binding(
                                session, path, protocol_id, reserved_account=reserved, db=db
                            )
                            entry["store_status"] = "verified"
                            entry["binding_status"] = binding["status"]
                            entry["binding_timing_status"] = binding["timing_status"]
                            entry["accounts"] = _outstanding(view["accounts"])
                            entry["settlement_status"] = (
                                "pending"
                                if any(
                                    item["pending_orders"]
                                    or item["open_lots"]
                                    or item["pending_dividends"]
                                    for item in entry["accounts"].values()
                                )
                                else "clear"
                            )
                            check_pair()
                except (
                    OSError,
                    sqlite3.Error,
                    ValueError,
                    TypeError,
                    KeyError,
                    RuntimeError,
                ) as exc:
                    entry.update(
                        store_status="unavailable",
                        store_error=_error(exc),
                        binding_status="unknown",
                        binding_timing_status="unknown",
                        settlement_status="unknown",
                        accounts=None,
                    )
                result["protocols"].append(entry)
            check()
        return result
