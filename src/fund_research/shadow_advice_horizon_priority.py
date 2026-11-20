# 功能概述：为逐建议影子场景提供确定性发现顺序。
# 代码库关系：消费已有建议表行与绑定事件身份，具体业务入口继续独立核验。
# 输入输出与副作用：纯排序；新且截止前的买卖建议优先，历史及无效记录保留。

import json
from datetime import datetime, timezone

from .paper import AdviceIntent, _instant


def order_rows(rows, *, now, bound_scenarios):
    """先处理未绑定且仍准时的建议，组内按截止与场景 ID 排序。"""
    now = _instant(now)
    bound = set(bound_scenarios)
    if len({row[0] for row in rows}) != len(rows):
        raise ValueError("duplicate shadow scenario identity")

    def key(row):
        scenario, raw, status, _detail = row
        try:
            intent = AdviceIntent.model_validate(json.loads(raw)["intent"])
            deadline = _instant(intent.deadline)
            eligible = (
                status == "submitted"
                and intent.action in {"buy", "sell"}
                and deadline > now
                and scenario not in bound
            )
        except (ValueError, KeyError, TypeError, AttributeError):
            deadline = datetime.max.replace(tzinfo=timezone.utc)
            eligible = False
        return (0 if eligible else 1, deadline, scenario)

    return sorted(rows, key=key)
