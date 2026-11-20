# 功能概述：核验 V3 影子来源对已归档周期原件的恢复。
# 代码库关系：复用真实前向周期和 terra_handoff v2 内容寻址清单。
# 输入输出与副作用：仅使用临时合成账户；不创建 V3 订单。

from datetime import timedelta
from pathlib import Path

import pytest
import test_live

from fund_research import shadow_v3_advice as origin
from fund_research.terra_handoff_live import freeze

rig = test_live.rig


def test_historical_v3_cycle_recovers_original_and_rejects_corruption(rig):
    live, clock, market = rig
    live.cycle()
    clock[0] += timedelta(seconds=1)
    handoff = freeze(live, {"search": 2, "open": 1, "read": 1})
    cycle_id = handoff["cycle_archive"]["cycle_id"]
    original, no_archive = origin._cycle_for_action(live, cycle_id)
    assert no_archive is None and original["registry"]["cycle_id"] == cycle_id
    clock[0] += timedelta(days=1)
    market["last"] = clock[0].date()
    live.cycle()
    restored, handoff_id = origin._cycle_for_action(live, cycle_id)
    assert restored == original and handoff_id == handoff["plan_id"]
    archive = Path(handoff["cycle_archive"]["root"]) / (handoff["cycle_archive"]["sha256"] + ".bin")
    archive.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="archive unavailable"):
        origin._cycle_for_action(live, cycle_id)


def test_historical_v3_cycle_rejects_ambiguous_or_absent_archive(rig):
    live, clock, market = rig
    live.cycle()
    clock[0] += timedelta(seconds=1)
    handoff = freeze(live, {"search": 2, "open": 1, "read": 1})
    cycle_id = handoff["cycle_archive"]["cycle_id"]
    clock[0] += timedelta(days=1)
    market["last"] = clock[0].date()
    live.cycle()
    live.ledger._append(origin.terra_handoff._PLANS, handoff)
    with pytest.raises(ValueError, match="missing or ambiguous"):
        origin._cycle_for_action(live, cycle_id)
    with pytest.raises(ValueError, match="missing or ambiguous"):
        origin._cycle_for_action(live, "0" * 64)
