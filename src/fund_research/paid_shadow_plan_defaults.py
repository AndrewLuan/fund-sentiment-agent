# 功能概述：按配置为买入与卖出到账影子研究准备未来计划。
# 主要职责：load_defaults 读取本地工程设置及候选策略；prepare_default_plans 按北京时间日期固定截止。
# 代码库关系：复用 paid_shadow_freeze 的计划证明和 register_plan；选择策略沿用项目现有配置。
# 输入输出与副作用：持周期和账本锁登记新计划，重试沿用相同方向与截止的原计划；失败逐方向返回。
# 配置变化用于新计划，并在复用既有计划时标记；模型开发门槛与主账户胜率提醒分别处理。

import json
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field

from . import local_event_proofs as proofs
from . import paid_shadow_freeze as freeze
from .paper import _instant

_ZONE = ZoneInfo("Asia/Shanghai")


class PaidPlanDefaults(BaseModel):
    """固定日期截止、提前量与开发折设置。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    cutoff_time: time = time(23, 30)
    minimum_lead_minutes: int = Field(default=10, ge=1, le=1440, strict=True)
    n_splits: int = Field(default=2, ge=2, strict=True)
    min_train_samples: int = Field(default=4, ge=2, strict=True)
    source_overlap_policy: Literal["require_verified", "exploratory_unknown"] = "require_verified"


def load_defaults(project_root):
    """读取项目目录中的工程默认值和既有候选选择策略。"""
    root = Path(project_root)
    defaults = json.loads((root / "config/paid-shadow-plan-defaults.json").read_bytes())
    policy = json.loads((root / "config/trade-candidate-development-policy.json").read_bytes())
    return defaults, policy


def prepare_default_plans(session, *, defaults, selection_policy):
    """按唯一未来截止登记两个方向，返回各自的复用、冲突或失败状态。"""
    settings = PaidPlanDefaults.model_validate(defaults)
    if settings.cutoff_time.tzinfo is not None:
        raise ValueError("cutoff time must use Asia/Shanghai local time")
    if session.settings.enabled is not True or session.settings.shadow_enabled is not True:
        return {"status": "waiting", "reason": "shadow_disabled", "items": []}
    with session.lock, session.ledger.lock:
        try:
            now = _instant(session.clock())
            local = now.astimezone(_ZONE)
            cutoff = datetime.combine(local.date(), settings.cutoff_time, _ZONE)
            if _instant(cutoff) <= now + timedelta(minutes=settings.minimum_lead_minutes):
                cutoff = datetime.combine(
                    local.date() + timedelta(days=1), settings.cutoff_time, _ZONE
                )
            cutoff_text = _instant(cutoff).isoformat()
            events, _, _ = proofs._records(session.ledger, now, *freeze._PLAN)
            output = []
            for action in ("buy", "sell"):
                request = {
                    "action": action,
                    "training_cutoff": cutoff_text,
                    "source_overlap_policy": settings.source_overlap_policy,
                    "n_splits": settings.n_splits,
                    "min_train_samples": settings.min_train_samples,
                    "selection_policy": selection_policy,
                }
                expected = freeze._plan(request)
                matches = [
                    event
                    for event in events.values()
                    if event["identity"]["fund_code"] == action
                    and event["identity"]["target_date"] == cutoff_text
                ]
                if len(matches) > 1:
                    output.append(
                        {"action": action, "status": "unknown", "reason": "multiple_existing_plans"}
                    )
                    continue
                if matches:
                    event = matches[0]
                    result = freeze.read_plan(session, event["record_id"])
                    output.append(
                        {
                            "action": action,
                            **result,
                            "configuration_changed": event["identity"].get("plan") != expected,
                            "created": False,
                        }
                    )
                else:
                    result = freeze.register_plan(session, request)
                    output.append(
                        {
                            "action": action,
                            **result,
                            "configuration_changed": False,
                            "created": result.get("status") == "locally_recorded",
                        }
                    )
            return {
                "status": "observed"
                if all(row["status"] == "locally_recorded" for row in output)
                else "partial",
                "training_cutoff": cutoff_text,
                "timezone": "Asia/Shanghai",
                "items": output,
                "formal_model_authorization": False,
            }
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
            return {
                "status": "unknown",
                "reason": "default_plan_unavailable",
                "detail": f"{type(exc).__name__}: {exc}",
                "items": [],
            }
