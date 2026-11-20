# 功能概述：以合成数据验证 V3 建议影子编排和失败隔离。
# 代码库关系：复用真实 prepare_v3 模拟库测试 fixture，扫描边界使用显式替身。
# 输入输出与副作用：只操作 pytest 临时目录，不访问行情和真实模拟账户。

from copy import deepcopy

import pytest
from test_shadow_v3_advice import prepared as prepared

from fund_research import shadow_v3_orchestration as orchestration


@pytest.mark.parametrize("status", ["submitted", "blocked"])
def test_existing_receipt_creates_and_recovers_one_order(prepared, monkeypatch, status):
    session, _, _, _ = prepared
    original = orchestration.executor.inspect_existing_execution
    original_source = orchestration.shadow_v3_advice._source
    writer = orchestration.shadow_v3_advice.writer_identity
    monkeypatch.setattr(
        writer,
        "capture_writer",
        lambda session: {"captured_at": session.clock().isoformat(), "fixture": True},
    )
    monkeypatch.setattr(writer, "verify_writer", lambda *_a, **_k: None)

    def inspect(*args, **kwargs):
        result = deepcopy(original(*args, **kwargs))
        result["advice"]["status"] = status
        return result

    monkeypatch.setattr(orchestration.executor, "inspect_existing_execution", inspect)

    def source(*args, **kwargs):
        result = list(original_source(*args, **kwargs))
        result[1] = deepcopy(result[1])
        result[1]["advice"]["status"] = status
        return tuple(result)

    monkeypatch.setattr(orchestration.shadow_v3_advice, "_source", source)
    first = orchestration.prepare_action(session, action_id="a" * 64)
    second = orchestration.prepare_action(session, action_id="a" * 64)
    assert first["status"] == second["status"] == "submitted"
    assert first["created"] is True and second["created"] is False
    assert first["detail"] == second["detail"]


def test_late_action_records_expiry_and_hold_never_creates_order(prepared, monkeypatch):
    from datetime import timedelta

    session, now, intent, _ = prepared
    now[0] += timedelta(hours=3)
    expired = orchestration.prepare_action(session, action_id="a" * 64)
    assert expired["status"] == "expired"
    assert expired["observation"]["observed_at"] == now[0].isoformat()
    assert not (session.root / "shadow.sqlite3").exists()
    intent["action"] = "hold"
    hold = orchestration.prepare_action(session, action_id="a" * 64)
    assert hold["status"] == "skipped_hold"
    assert not (session.root / "shadow.sqlite3").exists()


def test_scan_continues_after_unknown_and_never_prepares_missing_receipt(prepared, monkeypatch):
    session, _, _, _ = prepared
    monkeypatch.setattr(
        orchestration.rolling,
        "_records",
        lambda *_: ({str(i): {"record_id": str(i)} for i in range(3)}, {}, {}),
    )
    calls = []

    def inspect(_, *, action_id):
        if action_id == "0":
            return {"status": "unknown", "reason": "missing"}
        intent = {"action": "buy"}
        return {
            "status": "observed",
            "receipt": {"action_id": action_id, "intent": intent},
            "advice": {"intent": intent, "status": "blocked"},
        }

    def prepare(_, *, action_id):
        calls.append(action_id)
        if action_id == "1":
            raise RuntimeError("synthetic fault")
        return {"status": "submitted", "scenario_id": "existing"}

    monkeypatch.setattr(orchestration.executor, "inspect_existing_execution", inspect)
    monkeypatch.setattr(orchestration.shadow_v3_advice, "prepare_v3", prepare)
    result = orchestration.scan_actions(session)
    assert result["status"] == "partial"
    assert result["supervision_complete"] is False
    assert [row["status"] for row in result["items"]] == ["unknown", "unknown", "submitted"]
    assert result["items"][0]["reason"] == "receipt_unavailable"
    assert "synthetic fault" in result["items"][1]["detail"]
    assert calls == ["1", "2"]


def test_scan_global_corruption_is_explicit(prepared, monkeypatch):
    session, _, _, _ = prepared

    def fail(*_):
        raise ValueError("corrupt records")

    monkeypatch.setattr(orchestration.rolling, "_records", fail)
    result = orchestration.scan_actions(session)
    assert result["status"] == "unknown"
    assert result["supervision_complete"] is False
    assert result["items"] == []
    assert "corrupt records" in result["detail"]


@pytest.mark.parametrize(
    ("statuses", "expected_complete"),
    [
        (["submitted", "skipped_hold"], True),
        (["submitted", "waiting"], False),
        (["submitted", "expired"], False),
        (["submitted", "unknown"], False),
    ],
)
def test_scan_completion_is_limited_to_scenario_preparation(
    prepared, monkeypatch, statuses, expected_complete
):
    session, _, _, _ = prepared
    monkeypatch.setattr(
        orchestration.rolling,
        "_records",
        lambda *_: ({str(i): {"record_id": str(i)} for i in range(len(statuses))}, {}, {}),
    )
    monkeypatch.setattr(
        orchestration,
        "prepare_action",
        lambda _session, *, action_id: {"action_id": action_id, "status": statuses[int(action_id)]},
    )
    result = orchestration.scan_actions(session)
    assert result["status"] == ("observed" if expected_complete else "partial")
    assert result["supervision_complete"] is expected_complete
    assert result["supervision_scope"] == "shadow_scenario_preparation"
    assert [item["status"] for item in result["items"]] == statuses
