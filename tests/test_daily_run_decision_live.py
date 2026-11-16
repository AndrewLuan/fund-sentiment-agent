"""使用临时模拟账户验证日常决策只读视图及账户边界。"""

import os
from copy import deepcopy

import pytest
import test_live

from fund_research import daily_run_decision_live as module

rig = test_live.rig


def test_existing_account_read_only_and_missing_database(rig):
    live, _, _ = rig
    live.initialize()
    with live.paper._connect() as db:
        before = list(db.iterdump())
    result = module.decide_live(live, "frequency")
    assert result["completed"] == 0 and not result["notify"]
    assert result["status"] == "coverage_unknown"
    with live.paper._connect() as db:
        assert list(db.iterdump()) == before
    with pytest.raises(ValueError):
        module.decide_live(live, "shadow")
    os.unlink(live.paper.path)
    with pytest.raises(ValueError):
        module.decide_live(live, "frequency")
    assert not os.path.exists(live.paper.path)


def test_changed_view_and_policy_rejected(rig, monkeypatch):
    live, _, _ = rig
    live.initialize()
    original = module.read_account_snapshots
    first = original(live.paper.path, "frequency")
    second = deepcopy(first)
    second["state"]["initial_cash"] = "1"
    views = iter([first, second])
    monkeypatch.setattr(module, "read_account_snapshots", lambda *args: next(views))
    with pytest.raises(ValueError, match="view"):
        module.decide_live(live, "frequency")
    monkeypatch.setattr(module, "read_account_snapshots", lambda *args: second)
    with pytest.raises(ValueError, match="configuration"):
        module.decide_live(live, "frequency")
