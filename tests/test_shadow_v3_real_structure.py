# 功能概述：验证真实结构的舆情预测、V3 事务及影子场景之间的关联。
# 主要职责：复用现有临时前向周期和预测夹具，核对预测、回执及重复创建。
# 代码库关系：调用现有 V3 申请测试与 shadow_v3_advice；计划、资格和期限协议为合成替身。
# 输入输出与副作用：只使用 pytest 临时目录与合成行情，不访问真实账户或网络。

import json
import subprocess
import sys

import test_live
import test_main_strategy_auto_route as existing

from fund_research import main_strategy_atomic_executor as executor
from fund_research import shadow_v3_advice as origin


def test_real_prediction_and_receipt_link_to_shadow(tmp_path, monkeypatch):
    original_fixture = test_live.rig.__wrapped__
    original_apply = executor.apply_future_strategy
    captured = {}

    def rig_with_shadow(path):
        live, clock, state = original_fixture(path)
        codes = list(live.funds)
        live.settings = live.settings.model_copy(
            update={
                "shadow_enabled": True,
                "shadow_buy_amounts": {code: "100" for code in codes},
                "shadow_buy_sources": {code: "synthetic" for code in codes},
            }
        )
        return live, clock, state

    def capture(session, **kwargs):
        result = original_apply(session, **kwargs)
        captured.update(session=session, action_id=kwargs["action_id"])
        return result

    monkeypatch.setattr(test_live.rig, "__wrapped__", rig_with_shadow)
    monkeypatch.setattr(executor, "apply_future_strategy", capture)
    monkeypatch.setattr(origin, "_horizon", lambda *_: {"event": {"record_id": "horizon"}})
    existing.test_matching_adjusted_forecast_executes_v3_with_real_prediction_proof(
        tmp_path, monkeypatch
    )
    first = origin.prepare_v3(captured["session"], action_id=captured["action_id"])
    assert first["status"] == "submitted"
    assert (
        origin.prepare_v3(captured["session"], action_id=captured["action_id"])["detail"]
        == first["detail"]
    )
    settings_file = tmp_path / "synthetic-settings.json"
    settings_file.write_text(captured["session"].settings.model_dump_json())
    program = """
import json, sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from fund_research.live import LiveSession, LiveSettings
from fund_research.shadow_v3_advice import prepare_v3
root = Path(sys.argv[1])
settings = LiveSettings.model_validate_json((root / "synthetic-settings.json").read_text())
session = LiveSession(settings, root, clock=lambda: datetime(2025, 3, 4, 20, 31, tzinfo=ZoneInfo("Asia/Shanghai")))
print(json.dumps(prepare_v3(session, action_id=sys.argv[2])))
"""
    process = subprocess.run(
        [sys.executable, "-c", program, str(tmp_path), captured["action_id"]],
        capture_output=True,
        text=True,
        timeout=45,
        check=True,
    )
    restored = json.loads(process.stdout)
    assert restored["detail"] == first["detail"]
    assert restored["created"] is False
    assert restored["historical_completion_authentication"] == "unknown"
