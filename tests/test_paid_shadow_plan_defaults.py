# 功能概述：验证到账影子研究的默认截止、双方向登记和历史配置复用。
# 代码库关系：复用临时 Ledger 的冻结计划 fixture，使用真实计划登记和账本回执。
# 输入输出与副作用：仅访问合成数据和 pytest 临时目录。

from copy import deepcopy
from datetime import datetime, timezone
from types import SimpleNamespace

from test_paid_shadow_freeze import rig as rig

from fund_research import paid_shadow_plan_defaults as defaults


def test_both_plans_reuse_old_frozen_policy_after_config_change(rig):
    session, _, request = rig
    session.settings = SimpleNamespace(enabled=True, shadow_enabled=True)
    policy = request["selection_policy"]
    first = defaults.prepare_default_plans(session, defaults={}, selection_policy=policy)
    assert first["status"] == "observed"
    assert [row["action"] for row in first["items"]] == ["buy", "sell"]
    assert first["training_cutoff"] == "2026-12-30T15:30:00+00:00"
    assert all(row["created"] for row in first["items"])
    changed = deepcopy(policy)
    changed["min_cases"] += 1
    second = defaults.prepare_default_plans(session, defaults={}, selection_policy=changed)
    assert second["status"] == "observed"
    assert all(row["configuration_changed"] and not row["created"] for row in second["items"])
    assert [row["plan_id"] for row in first["items"]] == [row["plan_id"] for row in second["items"]]
    assert all(
        row["event"]["identity"]["plan"]["selection_policy"] == policy for row in second["items"]
    )


def test_insufficient_lead_uses_next_day_without_backfill(rig):
    session, now, request = rig
    session.settings = SimpleNamespace(enabled=True, shadow_enabled=True)
    now[0] = datetime(2026, 12, 30, 15, 20, tzinfo=timezone.utc)
    result = defaults.prepare_default_plans(
        session, defaults={}, selection_policy=request["selection_policy"]
    )
    assert result["training_cutoff"] == "2026-12-31T15:30:00+00:00"
    assert result["status"] == "observed"


def test_disabled_and_corrupt_history_are_explicit(rig):
    session, _, request = rig
    session.settings = SimpleNamespace(enabled=True, shadow_enabled=False)
    assert (
        defaults.prepare_default_plans(
            session, defaults={}, selection_policy=request["selection_policy"]
        )["reason"]
        == "shadow_disabled"
    )
    session.settings.shadow_enabled = True
    result = defaults.prepare_default_plans(
        session, defaults={}, selection_policy=request["selection_policy"]
    )
    assert result["status"] == "observed"
    path = session.ledger.root / f"{defaults.freeze._PLAN[0]}.jsonl"
    path.write_text("not json\n")
    broken = defaults.prepare_default_plans(
        session, defaults={}, selection_policy=request["selection_policy"]
    )
    assert broken["status"] == "unknown"


def test_one_direction_failure_preserves_other_direction(rig, monkeypatch):
    session, _, request = rig
    session.settings = SimpleNamespace(enabled=True, shadow_enabled=True)
    register = defaults.freeze.register_plan

    def isolated(actual, plan):
        if plan["action"] == "buy":
            return {"status": "unknown", "reason": "synthetic_failure"}
        return register(actual, plan)

    monkeypatch.setattr(defaults.freeze, "register_plan", isolated)
    result = defaults.prepare_default_plans(
        session, defaults={}, selection_policy=request["selection_policy"]
    )
    assert result["status"] == "partial"
    assert result["items"][0]["reason"] == "synthetic_failure"
    assert result["items"][1]["status"] == "locally_recorded"
