"""以合成预测和收益信号验证配对动作、回退及时间边界。"""

from copy import deepcopy
from uuid import uuid4

import pytest

from fund_research import provisional_future_signal as signals
from fund_research.paired_portfolio_protocol import _digest
from fund_research.provisional_comparison_policy import (
    ProvisionalComparisonPolicy,
    compare_actions,
)


def policy():
    return {
        "policy_name": "synthetic",
        "nav_method_id": "nav-method",
        "candidate_model_id": "model-1",
        "candidate_model_sha256": "b" * 64,
        "frozen_at": "2026-01-01T10:00:00+08:00",
        "start_at": "2026-01-02T00:00:00+08:00",
        "end_date": "2026-01-31",
        "funds": {
            "003096": {
                "initial_budget": "1000",
                "rules": {
                    "calendar": "XSHG",
                    "purchase_fee_rate": "0",
                    "redemption_fee_bands": [{"max_days": None, "fee_rate": "0"}],
                    "confirmation_sessions": 1,
                    "redemption_available_sessions": 1,
                    "redemption_payment_sessions": 1,
                },
            }
        },
        "buy_threshold": 0.55,
        "sell_threshold": 0.45,
        "min_net_profit_probability": 0.6,
        "evaluation": {
            "min_completed": 20,
            "min_dates": 10,
            "min_excess_return": "0",
            "max_drawdown": "0.2",
            "max_unknown_fraction": "0.1",
        },
        "min_groups": 10,
        "min_per_class": 5,
        "min_brier_improvement": 0.01,
        "max_single_loss": "0.1",
    }


def forecast(p_up=0.8):
    return {
        "prediction_id": "prediction-1",
        "fund_code": "003096",
        "base_nav_date": "2025-12-31",
        "target_nav_date": "2026-01-05",
        "information_cutoff": "2026-01-02T20:38:00+08:00",
        "issued_at": "2026-01-02T20:39:00+08:00",
        "deadline": "2026-01-02T20:45:00+08:00",
        "p_up": p_up,
        "method_id": "nav-method",
        "evidence_ids": ["evidence-1"],
        "data_snapshot_sha256": "a" * 64,
        "rationale": "synthetic",
        "mode": "forward",
        "late": False,
    }


def signal(q=0.7):
    identity = {
        "model_id": "model-1",
        "intent_id": "intent-1",
        "prediction_id": "prediction-1",
        "protocol": signals._SCHEMA,
    }
    event = {
        "schema": signals._SCHEMA,
        "signal_id": _digest(identity),
        "event_id": uuid4().hex,
        "identity": identity,
        "dependency_sha256": "c" * 64,
        "started_at": "2026-01-02T20:39:01+08:00",
        "recorded_at": "2026-01-02T20:39:02+08:00",
        "deadline": "2026-01-02T20:45:00+08:00",
        "result": {
            "net_profit_probability": q,
            "model_sha256": "b" * 64,
            "probability_target": signals._TARGET,
            "label_quality": signals._QUALITY,
            "formal_model_authorization": False,
            "fund_code": "003096",
            "target_nav_date": "2026-01-05",
            "nav_p_up": 0.8,
            "information_cutoff": "2026-01-02T20:38:00+08:00",
            "evidence_ids": ["evidence-1"],
        },
    }
    event["event_sha256"] = _digest(event)
    receipt = {
        "event_id": event["event_id"],
        "signal_id": event["signal_id"],
        "event_sha256": event["event_sha256"],
        "observed_at": "2026-01-02T20:39:03+08:00",
    }
    receipt["receipt_sha256"] = _digest(receipt)
    return {**event, "durability_receipt": receipt, "timing_status": "within_deadline"}


def decide(*, p=None, f=None, s=None, model=None, observed="2026-01-02T20:39:04+08:00"):
    return compare_actions(
        p or policy(),
        f or forecast(),
        signal=s,
        model_status=model if model is not None else {"model_id": "model-1", "status": "available"},
        observed_at=observed,
    )


@pytest.mark.parametrize("q,expected", [(0.6, "buy"), (0.59, "hold"), (0, "hold"), (1, "buy")])
def test_candidate_buy_gate_and_unchanged_baseline(q, expected):
    source, p = signal(q), policy()
    before = deepcopy((source, p))
    result = decide(p=p, s=source)
    assert result["baseline_action"] == "buy"
    assert result["candidate_action"] == expected
    assert result["net_profit_probability"] == q
    assert result["probability_target"] == signals._TARGET
    assert result["formal_model_authorization"] is False
    assert (source, p) == before


@pytest.mark.parametrize("value,expected", [(0.45, "sell"), (0.5, "hold")])
def test_sell_and_hold_remain_nav_actions(value, expected):
    result = decide(f=forecast(value))
    assert result["baseline_action"] == result["candidate_action"] == expected
    assert result["candidate_reason"] == "nav_threshold"


@pytest.mark.parametrize("kind", ["missing", "model", "receipt", "identity", "late", "same_time"])
def test_missing_invalid_or_unavailable_signal_falls_back_to_nav(kind):
    source = signal()
    model = {"model_id": "model-1", "status": "available"}
    observed = "2026-01-02T20:39:04+08:00"
    if kind == "missing":
        source = None
    elif kind == "model":
        model["status"] = "training_case_changed"
    elif kind == "receipt":
        source["durability_receipt"]["receipt_sha256"] = "0" * 64
    elif kind == "identity":
        source["identity"]["model_id"] = "other"
    elif kind == "late":
        source["timing_status"] = "after_deadline"
    elif kind == "same_time":
        observed = source["durability_receipt"]["observed_at"]
    result = decide(s=source, model=model, observed=observed)
    assert result["candidate_action"] == result["baseline_action"] == "buy"
    assert result["net_profit_probability"] is None
    assert result["candidate_reason"] != "net_profit_gate_met"


@pytest.mark.parametrize("field", ["fund", "method", "mode", "late", "too_early", "too_late"])
def test_invalid_nav_prediction_refuses_to_generate_actions(field):
    f = forecast()
    now = "2026-01-02T20:39:04+08:00"
    if field == "fund":
        f["fund_code"] = "022653"
    elif field == "method":
        f["method_id"] = "other"
    elif field == "mode":
        f["mode"] = "replay"
    elif field == "late":
        f["late"] = True
    elif field == "too_early":
        now = "2026-01-02T20:38:30+08:00"
    else:
        now = "2026-01-02T20:46:00+08:00"
    with pytest.raises(ValueError):
        decide(f=f, observed=now)


def test_protocol_scope_and_content_hash_change():
    p = policy()
    expected = decide(p=p)["policy_sha256"]
    p["funds"]["003096"]["initial_budget"] = "2000"
    assert decide(p=p)["policy_sha256"] != expected
    p["frozen_at"] = p["start_at"]
    with pytest.raises(ValueError):
        ProvisionalComparisonPolicy.model_validate(p)


@pytest.mark.parametrize(
    "base,target,deadline,observed",
    [
        # 同日净值日已进入晚间，模拟器实际申请目标应为下一开放日。
        ("2025-12-31", "2026-01-02", "2026-01-02T20:45:00+08:00", "2026-01-02T20:39:04+08:00"),
        # 周六是休市日，不能作为目标净值成交日。
        ("2025-12-31", "2026-01-03", "2026-01-02T20:45:00+08:00", "2026-01-02T20:39:04+08:00"),
        # UTC 时间已经跨入目标净值日，下一开放日为次日。
        ("2025-12-31", "2026-01-05", "2026-01-04T16:30:00+00:00", "2026-01-02T12:39:04+00:00"),
        # 忽略中间开放日会让预测目标与模拟器订单日期分离。
        ("2025-12-30", "2026-01-05", "2026-01-02T20:45:00+08:00", "2026-01-02T20:39:04+08:00"),
    ],
)
def test_target_must_match_fund_sessions_and_submission_window(base, target, deadline, observed):
    f = forecast()
    f.update(base_nav_date=base, target_nav_date=target, deadline=deadline)
    with pytest.raises(ValueError, match="next eligible fund session"):
        decide(f=f, observed=observed)


def test_declared_fund_closure_moves_the_next_execution_day():
    p, f = policy(), forecast()
    p["funds"]["003096"]["rules"]["closed_dates"] = ["2026-01-05"]
    with pytest.raises(ValueError, match="next eligible fund session"):
        decide(p=p, f=f)
    f["target_nav_date"] = "2026-01-06"
    result = decide(p=p, f=f)
    assert result["target_nav_date"] == "2026-01-06"
    assert result["baseline_action"] == "buy"


def test_utc_observation_uses_china_local_trading_date():
    f = forecast()
    f["information_cutoff"] = "2026-01-02T12:38:00+00:00"
    f["issued_at"] = "2026-01-02T12:39:00+00:00"
    f["deadline"] = "2026-01-02T12:45:00+00:00"
    result = decide(f=f, observed="2026-01-02T12:39:04+00:00")
    assert result["target_nav_date"] == "2026-01-05"
    assert result["baseline_action"] == "buy"


@pytest.mark.parametrize("value", [True, False, float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_signal_nav_probability_falls_back(value):
    prediction = forecast(1.0)
    candidate = signal(0.0)
    candidate["result"]["nav_p_up"] = value
    if value not in (float("inf"), float("-inf")) and value == value:
        candidate["event_sha256"] = _digest(
            {
                key: item
                for key, item in candidate.items()
                if key not in {"event_sha256", "durability_receipt", "timing_status"}
            }
        )
        receipt = candidate["durability_receipt"]
        receipt["event_sha256"] = candidate["event_sha256"]
        receipt["receipt_sha256"] = _digest(
            {key: item for key, item in receipt.items() if key != "receipt_sha256"}
        )
    result = decide(f=prediction, s=candidate)
    assert result["signal_status"] == "signal_invalid"
    assert result["candidate_action"] == result["baseline_action"] == "buy"


@pytest.mark.parametrize("value", [True, False, -0.1, 1.1])
def test_invalid_signal_profit_probability_falls_back(value):
    candidate = signal(value)
    result = decide(s=candidate)
    assert result["signal_status"] == "signal_invalid"
    assert result["candidate_action"] == result["baseline_action"] == "buy"
