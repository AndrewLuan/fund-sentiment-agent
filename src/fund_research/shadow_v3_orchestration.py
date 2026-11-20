# 功能概述：为已产生模拟账户回执的 V3 买卖建议接入逐建议影子场景。
# 主要职责：prepare_action 复核单个动作的当前建议及回执；scan_actions 发现并逐条处理历史动作。
# 代码库关系：复用 rolling action 登记、模拟账户只读回执检查和 shadow_v3_advice.prepare_v3。
# 输入输出与副作用：使用周期锁和账本锁；允许既有入口建立、恢复或记录过期影子场景。
# 未观察到回执的动作保持未知；逐项错误不阻止其他动作，账本整体不可读时返回全局未知。
# 扫描报告完整标志只统计场景准备；后续期限绑定和每日监督由其他入口独立报告。

import sqlite3

from . import main_strategy_atomic_executor as executor
from . import main_strategy_rolling_action as rolling
from . import shadow_v3_advice
from .paper import _instant


def prepare_action(session, *, action_id):
    """根据已观察的实际建议与回执尝试创建或恢复对应影子场景。"""
    with session.lock, session.ledger.lock:
        try:
            observed = executor.inspect_existing_execution(session, action_id=action_id)
            if observed.get("status") != "observed":
                return {
                    "action_id": action_id,
                    "status": "unknown",
                    "reason": "receipt_unavailable",
                    "execution": observed,
                }
            receipt, advice = observed["receipt"], observed["advice"]
            intent = advice["intent"]
            if (
                receipt.get("action_id") != action_id
                or receipt.get("intent") != intent
                or advice.get("status") not in {"submitted", "blocked", "hold"}
                or intent.get("action") not in {"buy", "sell", "hold"}
            ):
                raise ValueError("observed advice and receipt identity mismatch")
            if intent["action"] == "hold":
                return {
                    "action_id": action_id,
                    "status": "skipped_hold",
                    "reason": "no_trade_advice",
                }
            return {
                "action_id": action_id,
                **shadow_v3_advice.prepare_v3(session, action_id=action_id),
            }
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            RuntimeError,
            sqlite3.Error,
        ) as exc:
            return {
                "action_id": action_id,
                "status": "unknown",
                "reason": "shadow_orchestration_unavailable",
                "detail": f"{type(exc).__name__}: {exc}",
            }


def scan_actions(session):
    """扫描可验证的登记动作，逐项处理并保留未知结果。"""
    with session.lock, session.ledger.lock:
        try:
            events, _, _ = rolling._records(session, _instant(session.clock()))
            action_ids = [event["record_id"] for event in events.values()]
            if any(not isinstance(item, str) or not item for item in action_ids) or len(
                set(action_ids)
            ) != len(action_ids):
                raise ValueError("action list identity invalid")
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            RuntimeError,
            sqlite3.Error,
        ) as exc:
            return {
                "status": "unknown",
                "reason": "action_scan_unavailable",
                "detail": f"{type(exc).__name__}: {exc}",
                "supervision_complete": False,
                "supervision_scope": "shadow_scenario_preparation",
                "items": [],
            }
        items = [prepare_action(session, action_id=action_id) for action_id in sorted(action_ids)]
        complete = all(item.get("status") in {"submitted", "skipped_hold"} for item in items)
        return {
            "status": "observed" if complete else "partial",
            "supervision_complete": complete,
            "supervision_scope": "shadow_scenario_preparation",
            "items": items,
        }
