# 功能概述：按冻结契约版本选择 V3 主账户历史读取器。
# 主要职责：发现唯一动作和计划，并分派到已审定的静态历史实现。
# 代码库关系：V1 读取器固定在 main_strategy_v3_history_v1；后续版本独立增加。
# 输入输出与副作用：只读已有记录，不执行记录内归档源码或改写历史。

from . import main_strategy_policy_v3 as plans
from . import main_strategy_rolling_action as rolling
from . import main_strategy_v3_history_contract as history_contract
from . import main_strategy_v3_history_v1 as v1
from .paper import _instant


def verify_v3_trade_locked(session, db, *, prediction, intent, order):
    """只分派受支持的冻结契约，具体记录与账户由对应版本复核。"""
    now = _instant(session.clock())
    actions, _, _ = rolling._records(session, now)
    matches = [
        event
        for event in actions.values()
        if event["identity"]["fund_code"] == intent.fund_code
        and event["identity"]["target_date"] == intent.execution_date.isoformat()
        and event["identity"]["action"]["prediction_id"] == prediction.prediction_id
    ]
    if len(matches) != 1:
        raise ValueError("V3 action unavailable or ambiguous")
    plans_by_event, _, _ = plans._records(session.ledger, now)
    matching_plans = [
        item
        for item in plans_by_event.values()
        if item["record_id"] == matches[0]["identity"]["policy_id"]
    ]
    if len(matching_plans) != 1:
        raise ValueError("V3 plan unavailable or ambiguous")
    identity = matching_plans[0]["identity"]["implementation_identity"]
    contract = identity.get("history_contract")
    if not isinstance(contract, dict) or contract.get("schema") != history_contract._SCHEMA:
        raise ValueError("V3 historical contract version unavailable")
    return v1.verify_v3_trade_locked(session, db, prediction=prediction, intent=intent, order=order)
