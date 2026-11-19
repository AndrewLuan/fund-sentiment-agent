# 功能概述：验证受控配对比较从合成模型到双臂买卖、共同净值和评价的离线闭环。
# 主要职责：_forecast 固定指定基金的合成预测；_sentiment_state 读取主账户状态；
# 测试覆盖模型收益门控、缺信号回退、订单结算、重复调用和配对收益评价。
# 代码库关系：复用候选训练、v2 周期、配对初始化及净值采集的既有测试 fixture；
# 调用项目实际配对接口和模拟器。socket 连接被阻断，所有数据写入 pytest 临时目录。

import json
import socket
import sqlite3
from datetime import timedelta

import pytest
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_paired_daily import _prediction_for_second_fund
from test_provisional_paired_daily import setup as setup
from test_provisional_paired_refresh import _capture

from fund_research import provisional_future_signal as signals
from fund_research import provisional_paired_control as control
from fund_research import provisional_paired_daily as daily
from fund_research import provisional_paired_live_evaluation as evaluation
from fund_research import provisional_paired_refresh as refresh
from fund_research import sentiment_forecast_intent as forecasts
from fund_research import sentiment_input_registry as inputs
from fund_research.models import EvidenceInput, ForecastInput


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic paired chain attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


@pytest.fixture
def complete_setup(completed_run, tmp_path):
    # 保留既有训练结果，扩大协议终止时间，使支付日位于比较窗口之内。
    completed_run[1][0] += timedelta(days=7)
    return setup.__wrapped__(completed_run, tmp_path)


def _sentiment_state(live):
    with sqlite3.connect(live.paper.path) as db:
        account = db.execute("SELECT state FROM accounts WHERE id = 'sentiment'").fetchone()
        requests = db.execute(
            "SELECT request, payload, order_id FROM requests WHERE account = 'sentiment' "
            "ORDER BY request"
        ).fetchall()
    return account, requests


def _forecast(live, clock, cycle, method_id, code, probability):
    evidence = live.ledger.add_evidence(
        EvidenceInput(
            url=f"https://example.org/synthetic-sell-{code}",
            content="合成卖出观点",
            query="synthetic",
            observed_at=clock[0],
            related_funds=[code],
        )
    )
    cutoff = clock[0] + timedelta(seconds=3)
    bundle = inputs.freeze_sentiment_inputs(
        live.ledger,
        live.paper,
        cycle_id=cycle["registry"]["cycle_id"],
        fund_code=code,
        method_id=method_id,
        evidence_ids=[evidence.evidence_id],
        information_cutoff=cutoff,
    )
    clock[0] += timedelta(seconds=1)
    request = ForecastInput(
        fund_code=code,
        base_nav_date=cycle["base_nav_date"],
        target_nav_date=cycle["target_nav_date"],
        information_cutoff=cutoff,
        deadline=cycle["deadline"],
        p_up=probability,
        method_id=method_id,
        evidence_ids=[evidence.evidence_id],
        data_snapshot_sha256=cycle["snapshot_sha256"],
        rationale="synthetic paired sell",
    )
    intent = forecasts.freeze_forecast_intent(
        live.ledger, live.paper, bundle_id=bundle["event"]["bundle_id"], request=request
    )
    clock[0] = cutoff + timedelta(seconds=1)
    prediction = forecasts.add_sentiment_forecast(
        live.ledger, live.paper, intent_id=intent["event"]["intent_id"]
    )["prediction"]
    clock[0] += timedelta(seconds=1)
    return intent, prediction


def test_synthetic_controlled_pair_buy_sell_and_saved_evaluation(complete_setup):
    setup = complete_setup
    live, clock, path, protocol, model, first_intent, first_prediction = setup
    codes = sorted(live.funds)
    assert first_prediction.fund_code == codes[0]
    assert json.loads((live.root / "cycle-latest.json").read_bytes())["registry"]["schema"] == (
        "forward_cycle_registry_v2"
    )
    initial_main = _sentiment_state(live)
    initialized = control.initialize_comparison(live, protocol["protocol"])
    assert initialized["paired_path"] == str(path)
    assert initialized["status"] == "ready"
    assert initialized["store"]["started_at"] < protocol["protocol"]["start_at"]

    signal = signals.freeze_provisional_profit_signal(
        live,
        model_id=model["model_id"],
        intent_id=first_intent["event"]["intent_id"],
        prediction_id=first_prediction.prediction_id,
    )
    clock[0] += timedelta(seconds=1)
    first_args = dict(
        protocol_id=protocol["protocol_id"],
        intent_id=first_intent["event"]["intent_id"],
        prediction_id=first_prediction.prediction_id,
        signal_id=signal["signal_id"],
    )
    first = daily.freeze_action(live, path, **first_args)
    assert first["decision"]["comparison"]["signal_status"] == "signal_available"
    assert first["decision"]["comparison"]["baseline_action"] == "buy"
    assert first["decision"]["comparison"]["candidate_action"] == "hold"
    assert daily.freeze_action(live, path, **first_args)["decision_id"] == first["decision_id"]
    clock[0] += timedelta(seconds=1)
    first_applied = daily.apply_decision(live, path, decision_id=first["decision_id"])
    assert first_applied["arms"]["baseline"]["advice"]["status"] == "submitted"
    assert first_applied["arms"]["candidate"]["advice"]["status"] == "hold"
    assert not daily.apply_decision(live, path, decision_id=first["decision_id"])["created"]

    second_intent, second_prediction = _prediction_for_second_fund(setup)
    second = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=second_intent["event"]["intent_id"],
        prediction_id=second_prediction.prediction_id,
    )
    assert second["decision"]["comparison"]["signal_status"] == "signal_missing"
    assert second["decision"]["comparison"]["baseline_action"] == "buy"
    assert second["decision"]["comparison"]["candidate_action"] == "buy"
    clock[0] += timedelta(seconds=1)
    second_applied = daily.apply_decision(live, path, decision_id=second["decision_id"])
    assert {a["advice"]["status"] for a in second_applied["arms"].values()} == {"submitted"}
    assert _sentiment_state(live) == initial_main

    first_batch = _capture(setup, "2026-05-19")
    executed = refresh.refresh_paired(live, path, first_batch)
    assert refresh.refresh_paired(live, path, first_batch)["accounts"] == executed["accounts"]
    for arm, state in executed["accounts"].items():
        assert len(state["orders"]) == (2 if arm == "baseline" else 1)
        for order in state["orders"]:
            assert order["status"] == "executed"
            assert order["nav"] == executed["coverage"][order["fund_code"]]["nav"]
            assert (
                order["nav_observed_at"] == executed["coverage"][order["fund_code"]]["observed_at"]
            )
    confirmed = refresh.refresh_paired(live, path, _capture(setup, "2026-05-20"))
    assert all(
        o["status"] == "confirmed" for s in confirmed["accounts"].values() for o in s["orders"]
    )
    assert _sentiment_state(live) == initial_main

    live.cycle()
    cycle = json.loads((live.root / "cycle-latest.json").read_bytes())
    assert cycle["registry"]["schema"] == "forward_cycle_registry_v2"
    # 新周期本身更新主账户权益曲线，配对链路的隔离以前后的账户状态分别核对。
    main_after_cycle = _sentiment_state(live)
    method_id = first_intent["request"].method_id
    for code in codes:
        clock[0] += timedelta(seconds=1)
        sell_intent, sell_prediction = _forecast(live, clock, cycle, method_id, code, 0.2)
        sell = daily.freeze_action(
            live,
            path,
            protocol_id=protocol["protocol_id"],
            intent_id=sell_intent["event"]["intent_id"],
            prediction_id=sell_prediction.prediction_id,
        )
        assert sell["decision"]["comparison"]["baseline_action"] == "sell"
        assert sell["decision"]["comparison"]["candidate_action"] == "sell"
        clock[0] += timedelta(seconds=1)
        applied = daily.apply_decision(live, path, decision_id=sell["decision_id"])
        assert applied["arms"]["baseline"]["advice"]["status"] == "submitted"
        expected = "blocked" if code == codes[0] else "submitted"
        assert applied["arms"]["candidate"]["advice"]["status"] == expected
        assert not daily.apply_decision(live, path, decision_id=sell["decision_id"])["created"]
    assert _sentiment_state(live) == main_after_cycle

    sold = refresh.refresh_paired(live, path, _capture(setup, "2026-05-21"))
    assert all(
        o["status"] == "executed"
        for state in sold["accounts"].values()
        for o in state["orders"]
        if o["side"] == "sell"
    )
    payment_batch = _capture(setup, "2026-05-25")
    paid = refresh.refresh_paired(live, path, payment_batch)
    assert refresh.refresh_paired(live, path, payment_batch)["accounts"] == paid["accounts"]
    assert all(
        o["status"] == "paid"
        for state in paid["accounts"].values()
        for o in state["orders"]
        if o["side"] == "sell"
    )
    report = evaluation.evaluate_saved_paired(live, path)
    assert report["input_authentication"] == "local_controlled_records"
    assert report["included_in_account_win_rate"] is False
    points = {p["valuation_date"]: p for p in report["points"]}
    for day in ("2026-05-19", "2026-05-20", "2026-05-21", "2026-05-25"):
        assert points[day]["status"] == "comparable", points[day]
        assert set(points[day]["nav_provenance"]) == set(codes)
    assert points["2026-05-22"]["reasons"] == ["observation_missing"]
    assert points["2026-05-25"]["saved_batch_id"] == paid["batch_id"]
    assert _sentiment_state(live) == main_after_cycle
