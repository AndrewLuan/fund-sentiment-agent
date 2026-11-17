"""使用合成视图测试冻结信号与模拟批次的关联。"""

from copy import deepcopy
from datetime import datetime, timezone

import pytest
import test_live

from fund_research import trade_signal_supervision as module

rig = test_live.rig


def setup_views(live, clock, monkeypatch):
    clock[0] = datetime(2027, 1, 4, tzinfo=timezone.utc)
    prediction = dict(prediction_id="p", fund_code="000001", target_nav_date="2027-01-04", p_up=0.6)
    signal = dict(
        timing_verification="verified",
        signal_completed_at="2027-01-03T00:30:00+00:00",
        signal_id="s",
        event_id="e",
        identity={"prediction_id": "p"},
        recorded_at="2027-01-03T00:00:00+00:00",
        deadline="2027-01-03T12:00:00+00:00",
        result=dict(
            source_independence="candidate_independent",
            source_overlap={"evidence_ids": [], "urls": []},
            net_profit_probability=0.7,
        ),
    )
    intent = dict(
        request_id="r",
        fund_code="000001",
        prediction_id="p",
        execution_date="2027-01-04",
        deadline=signal["deadline"],
        probability=0.6,
        action="buy",
    )
    order = dict(
        order_id="b",
        side="buy",
        prediction_id="p",
        fund_code="000001",
        execution_date="2027-01-04",
        submitted_at="2027-01-03T01:00:00+00:00",
        rules={},
        amount="100",
    )
    payload = {
        k: order[k]
        for k in ("side", "prediction_id", "fund_code", "execution_date", "rules", "amount")
    }
    view = dict(
        state=dict(
            orders=[order],
            lots=[dict(buy_order_id="b", fund_code="000001")],
            advices=[
                dict(
                    intent=intent,
                    status="submitted",
                    recorded_at=order["submitted_at"],
                    result=dict(
                        status="submitted", order_id="b", recorded_at=order["submitted_at"]
                    ),
                )
            ],
        ),
        requests=[dict(request="r", order_id="b", payload=payload)],
        snapshots=[],
    )
    case = dict(
        account_id="frequency",
        buy_order_id="b",
        status="completed",
        label="positive",
        final_profit_exact="2",
        label_available_at="2027-01-04T00:00:00+00:00",
        reasons=[],
    )
    monkeypatch.setattr(module.trade_forward_signals, "_records", lambda *args: [signal])
    monkeypatch.setattr(live.ledger, "records", lambda name: [prediction])
    monkeypatch.setattr(module, "read_account_snapshots", lambda *args, **kwargs: deepcopy(view))
    monkeypatch.setattr(
        module.trade_cases,
        "build_live_trade_cases",
        lambda *args: {"cases": [deepcopy(case)], "generated_at": clock[0].isoformat()},
    )
    return signal, view, case


def test_completed_and_pending_source_unknown(rig, monkeypatch):
    live, clock, _ = rig
    signal, view, case = setup_views(live, clock, monkeypatch)
    row = module.supervise_live_signals(live, ["frequency"])["signals"][0]
    assert row["batches"][0]["label"] == "positive" and row["strategy_usage"] == "unknown"
    case.update(status="pending_payment", label="unknown", reasons=["payment pending"])
    assert (
        module.supervise_live_signals(live, ["frequency"])["signals"][0]["batches"][0]["label"]
        == "unknown"
    )
    case.update(status="completed", label="positive")
    signal["result"]["source_independence"] = "unknown"
    batch = module.supervise_live_signals(live, ["frequency"])["signals"][0]["batches"][0]
    assert batch["label"] == "unknown" and batch["reason"] == "source_independence_unknown"


@pytest.mark.parametrize(
    "change", ["before_signal", "after_deadline", "missing_lot", "bad_request"]
)
def test_wrong_identity_or_timing_unresolved(rig, monkeypatch, change):
    live, clock, _ = rig
    _, view, _ = setup_views(live, clock, monkeypatch)
    if change == "before_signal":
        view["state"]["orders"][0]["submitted_at"] = "2027-01-02T00:00:00+00:00"
    elif change == "after_deadline":
        view["state"]["orders"][0]["submitted_at"] = "2027-01-03T13:00:00+00:00"
    elif change == "missing_lot":
        view["state"]["lots"] = []
    else:
        view["requests"][0]["request"] = "other"
    batch = module.supervise_live_signals(live, ["frequency"])["signals"][0]["batches"][0]
    assert batch["status"] == "unknown" and batch["label"] == "unknown"


def test_no_buy_stays_unknown(rig, monkeypatch):
    live, clock, _ = rig
    _, view, _ = setup_views(live, clock, monkeypatch)
    view["state"]["orders"] = []
    row = module.supervise_live_signals(live, ["frequency"])["signals"][0]
    assert row["association_status"] == "unknown" and row["reason"] == "no_buy_batch"


def test_later_label_and_clock_rollback(rig, monkeypatch):
    from datetime import timedelta

    live, clock, _ = rig
    _, _, case = setup_views(live, clock, monkeypatch)
    start = clock[0]
    original = module.trade_cases.build_live_trade_cases

    def advance(*args):
        clock[0] = start + timedelta(seconds=1)
        case["label_available_at"] = clock[0].isoformat()
        return original(*args)

    monkeypatch.setattr(module.trade_cases, "build_live_trade_cases", advance)
    output = module.supervise_live_signals(live, ["frequency"])
    batch = output["signals"][0]["batches"][0]
    assert batch["label_available_at"] == output["generated_at"] and batch["label"] == "positive"
    case["label_available_at"] = (clock[0] + timedelta(days=1)).isoformat()
    monkeypatch.setattr(module.trade_cases, "build_live_trade_cases", original)
    batch = module.supervise_live_signals(live, ["frequency"])["signals"][0]["batches"][0]
    assert batch["label"] == "unknown" and "after supervision" in batch["reason"]

    def rollback(*args):
        result = original(*args)
        clock[0] -= timedelta(seconds=1)
        return result

    monkeypatch.setattr(module.trade_cases, "build_live_trade_cases", rollback)
    with pytest.raises(ValueError, match="clock"):
        module.supervise_live_signals(live, ["frequency"])


def test_real_temporary_paper_holding(rig, monkeypatch):
    from datetime import date, timedelta

    live, clock, market = rig
    live.cycle()
    prediction = live.ledger.records("predictions")[0]
    signal = dict(
        timing_verification="verified",
        signal_completed_at=(
            datetime.fromisoformat(prediction["issued_at"]) - timedelta(microseconds=1)
        ).isoformat(),
        signal_id="s",
        event_id="e",
        identity={"prediction_id": prediction["prediction_id"]},
        recorded_at=prediction["issued_at"],
        deadline=prediction["deadline"],
        result=dict(
            source_independence="candidate_independent",
            source_overlap={"evidence_ids": [], "urls": []},
            net_profit_probability=0.7,
        ),
    )
    monkeypatch.setattr(module.trade_forward_signals, "_records", lambda *args: [signal])
    clock[0] += timedelta(days=1)
    market["last"] = date(2025, 3, 4)
    live.refresh()
    clock[0] += timedelta(days=1)
    market["last"] = date(2025, 3, 5)
    live.refresh()
    result = module.supervise_live_signals(live, ["frequency"])["signals"][0]
    assert len(result["batches"]) == 1
    assert result["batches"][0]["status"] == "holding", result["batches"][0]["reason"]
    assert result["batches"][0]["label"] == "unknown"


def test_signal_persistence_must_strictly_precede_order(rig, monkeypatch):
    live, clock, _ = rig
    signal, _, _ = setup_views(live, clock, monkeypatch)
    signal["signal_completed_at"] = "2027-01-03T01:00:00+00:00"
    batch = module.supervise_live_signals(live, ["frequency"])["signals"][0]["batches"][0]
    assert batch["status"] == "unknown" and "persistence must precede" in batch["reason"]
    signal["signal_completed_at"] = "2027-01-03T00:59:59+00:00"
    batch = module.supervise_live_signals(live, ["frequency"])["signals"][0]["batches"][0]
    assert batch["status"] == "completed" and batch["label"] == "positive"
