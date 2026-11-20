# 功能概述：日常发现未来窗口并推进到账影子模型采用研究。
# 主要职责：prepare_policies 按当前配置为事前窗口登记政策；assess_policies 逐项评价已登记政策。
# 代码库关系：复用 future 计划、adoption_policy、adoption_assessment 和 Ledger 事件证明。
# 输入输出与副作用：政策登记可能写本地账本；研究评价沿用到账复核入口，逐项保留等待与异常。
# 比较结果用于独立研究，不提交订单、不自动切换主账户策略。

import json
from pathlib import Path

from . import local_event_proofs as proofs
from . import paid_shadow_adoption_assessment as assessment
from . import paid_shadow_adoption_policy as policies
from . import paid_shadow_future as future
from .paper import _instant


def load_defaults(project_root):
    """读取未来政策的显式配置，并在登记前校验。"""
    path = Path(project_root) / "config/paid-shadow-adoption-defaults.json"
    return policies.PolicyRequest.model_validate(json.loads(path.read_bytes())).model_dump(
        mode="json"
    )


def prepare_policies(session, *, defaults):
    """为实际登记的未来计划准备政策，已开始的未登记窗口保留原状态。"""
    request = policies.PolicyRequest.model_validate(defaults).model_dump(mode="json")
    with session.lock, session.ledger.lock:
        now = _instant(session.clock())
        events, _, _ = proofs._records(session.ledger, now, *future._PLAN)
        items = []
        for plan_id in sorted(event["record_id"] for event in events.values()):
            try:
                result = policies.register_policy(session, plan_id, request)
            except Exception as exc:
                result = {
                    "status": "unknown",
                    "reason": "policy_prepare_unavailable",
                    "detail": str(exc),
                }
            items.append({"plan_id": plan_id, "result": result})
        return {
            "status": "partial"
            if any(item["result"]["status"] in {"unknown", "conflict"} for item in items)
            else "observed",
            "items": items,
            "main_strategy_authorized": False,
        }


def assess_policies(session):
    """独立评价已登记政策；保留未结束、未到账及异常的逐项状态。"""
    with session.lock, session.ledger.lock:
        now = _instant(session.clock())
        events, _, _ = proofs._records(session.ledger, now, *policies._NAMES)
        items = []
        for policy_id in sorted(event["record_id"] for event in events.values()):
            try:
                result = assessment.assess_policy(session, policy_id)
            except Exception as exc:
                result = {
                    "status": "unknown",
                    "reason": "assessment_unavailable",
                    "detail": str(exc),
                }
            items.append({"policy_id": policy_id, "result": result})
        return {
            "status": "partial"
            if any(item["result"]["status"] == "unknown" for item in items)
            else "waiting"
            if any(item["result"]["status"] == "waiting" for item in items)
            else "observed",
            "items": items,
            "main_strategy_authorized": False,
        }
