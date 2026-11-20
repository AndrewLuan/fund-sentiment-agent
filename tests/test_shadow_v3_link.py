# 功能概述：验证 V3 动作与逐建议影子场景的只读身份关联。
# 代码库关系：隔离测试链接层，真实历史账本与订单审计分别在集成测试覆盖。
# 输入输出与副作用：使用合成动作和回执；不访问网络或真实账户。

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from fund_research import shadow_advice_horizon_binding as binding
from fund_research import shadow_v3_link as link


@pytest.mark.parametrize("order", [None, {"order_id": "order"}])
def test_v3_link_verifies_original_action_and_receipt(monkeypatch, order):
    # 链接行为测试使用来源身份替身；归档独立测试使用真实实现。
    monkeypatch.setattr(link.writer_identity, "verify_writer", lambda *_, **__: None)
    now = datetime(2026, 11, 20, 12, tzinfo=timezone.utc)
    prediction = SimpleNamespace(
        prediction_id="prediction", model_dump=lambda **_: {"id": "prediction"}
    )
    intent = SimpleNamespace(
        deadline=now + timedelta(minutes=1), model_dump=lambda **_: {"action": "buy"}
    )
    advice = {"intent": {"action": "buy"}, "recorded_at": now.isoformat()}
    event = {"record_id": "action"}
    receipt = {"receipt_sha256": "receipt"}
    proof = {
        "origin": "main_strategy_v3",
        "horizon_protocol_id": "protocol",
        "prediction": {"id": "prediction"},
        "original_advice": advice,
        "v3_action_id": "action",
        "v3_action_event": event,
        "v3_receipt": receipt,
        "cycle": {"registry": {"cycle_id": "cycle"}},
    }
    verified = {
        "status": "local_records_verified",
        "action_id": "action",
        "action_event": event,
        "receipt": receipt,
        "prediction_id": "prediction",
        "cycle_id": "cycle",
        "original_completion_authentication": "unknown",
    }

    def verify(*_, **__):
        return verified

    monkeypatch.setattr(link.history_v1, "verify_v3_trade_locked", verify)
    monkeypatch.setattr(link, "_HISTORY_VERIFY", verify)
    protocol = {"event": {"record_id": "protocol"}}
    result = link.verify_v3_link_locked(
        None,
        None,
        prediction=prediction,
        intent=intent,
        order=order,
        advice=advice,
        proof=proof,
        protocol=protocol,
    )
    assert result["origin"] == "main_strategy_v3"
    assert result["independent_time_authentication"] == "unknown"
    handoff = {"plan_id": "handoff"}
    monkeypatch.setattr(link.terra_handoff, "_read_plan", lambda *_: handoff)
    monkeypatch.setattr(link.terra_handoff, "historical_sources_match", lambda *_, **__: True)
    monkeypatch.setattr(link.terra_handoff, "_stored_cycle", lambda *_: proof["cycle"])
    archived = {**proof, "cycle_handoff_plan_id": "handoff"}
    session = SimpleNamespace(ledger=object())
    assert (
        link.verify_v3_link_locked(
            session,
            None,
            prediction=prediction,
            intent=intent,
            order=order,
            advice=advice,
            proof=archived,
            protocol=protocol,
        )["origin"]
        == "main_strategy_v3"
    )
    monkeypatch.setattr(link.terra_handoff, "historical_sources_match", lambda *_, **__: False)
    with pytest.raises(ValueError, match="historical cycle archive unavailable"):
        link.verify_v3_link_locked(
            session,
            None,
            prediction=prediction,
            intent=intent,
            order=order,
            advice=advice,
            proof=archived,
            protocol=protocol,
        )
    for key in ("horizon_protocol_id", "v3_action_id", "v3_action_event", "v3_receipt"):
        changed = {**proof, key: "different"}
        with pytest.raises(ValueError, match="differs"):
            link.verify_v3_link_locked(
                None,
                None,
                prediction=prediction,
                intent=intent,
                order=order,
                advice=advice,
                proof=changed,
                protocol=protocol,
            )


def test_v3_source_identity_checks_loaded_verifier(monkeypatch):
    source = link.source_identity()
    assert source["module_sha256"]
    assert "main_strategy_v3_history_v1" in source["dependencies"]
    monkeypatch.setattr(link.history_v1, "verify_v3_trade_locked", lambda *_, **__: None)
    with pytest.raises(ValueError, match="source checker changed"):
        link.source_identity()


@pytest.mark.parametrize(
    "module,name",
    [
        ("main_strategy_order_identity", "_valid_sale"),
        ("main_strategy_order_identity", "_valid_pending"),
        ("paired_portfolio_protocol", "_digest"),
        ("sentiment_forecast_intent", "_persistence_observations"),
        ("sentiment_forecast_intent", "_prediction_rows"),
    ],
)
def test_v3_source_rejects_replaced_receipt_and_forecast_helpers(monkeypatch, module, name):
    import importlib

    target = importlib.import_module(f"fund_research.{module}")
    monkeypatch.setattr(target, name, lambda *_, **__: True)
    with pytest.raises(ValueError):
        link.source_identity()


@pytest.mark.parametrize(
    "names",
    [
        ("source_identity",),
        ("verify_v3_link_locked",),
        ("source_identity", "verify_v3_link_locked"),
    ],
)
def test_binding_rejects_replaced_v3_entrypoints(monkeypatch, names):
    for name in names:
        monkeypatch.setattr(link, name, lambda *_, **__: {})
    with pytest.raises(ValueError):
        binding._v3_source(None)
