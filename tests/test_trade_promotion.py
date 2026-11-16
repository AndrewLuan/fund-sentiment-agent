"""使用合成已认证投影测试晋升建议的时间与风险边界。"""

from copy import deepcopy

import pytest

from fund_research.trade_promotion import PromotionProtocol, propose_transition


def protocol():
    return PromotionProtocol(
        candidate_id="model",
        baseline_id="baseline",
        frozen_at="2026-12-01T00:00:00Z",
        window_start="2027-01-01",
        window_end="2027-01-02",
        min_groups=2,
        min_dates=2,
        min_per_class=1,
        min_brier_improvement=0.01,
        min_mean_net_return=-0.02,
        max_single_loss=0.1,
    )


def snapshot():
    rows = []
    for i, (day, net, p) in enumerate([("2027-01-01", "0.1", 0.9), ("2027-01-02", "-0.01", 0.1)]):
        rows.append(
            dict(
                case_id=f"b{i}",
                target_nav_date=day,
                independence_group=f"g{i}",
                coverage_verified=True,
                strategy_usage_verified=True,
                source_independence="candidate_independent",
                status="completed",
                label_available_at="2027-01-03T00:00:00Z",
                signal_recorded_at="2026-12-31T01:00:00Z",
                deadline="2026-12-31T02:00:00Z",
                candidate_probability=p,
                baseline_probability=0.5,
                net_return=net,
            )
        )
    return dict(
        candidate_id="model", baseline_id="baseline", observed_at="2027-01-03T01:00:00Z", rows=rows
    )


def test_eligible_and_immutable_protocol():
    value = propose_transition(protocol(), "observing", snapshot(), now="2027-01-03T02:00:00Z")
    assert value["proposed"] == "eligible" and value["metrics"]["improvement"] == pytest.approx(
        0.24
    )
    with pytest.raises(ValueError):
        protocol().candidate_id = "other"
    assert value == propose_transition(
        protocol(), "observing", snapshot(), now="2027-01-03T02:00:00Z"
    )


def test_unknown_and_risk_precedence():
    data = snapshot()
    data["rows"][0]["coverage_verified"] = False
    assert (
        propose_transition(protocol(), "observing", data, now="2027-01-03T02:00:00Z")["status"]
        == "unknown"
    )
    data["rows"][1]["net_return"] = "-0.11"
    assert (
        propose_transition(protocol(), "active", data, now="2027-01-03T02:00:00Z")["proposed"]
        == "rolled_back"
    )


@pytest.mark.parametrize(
    "damage", ["future", "missing_pair", "late_signal", "group_overlap", "zero", "missing_use"]
)
def test_incomplete_or_future_cannot_promote(damage):
    data = snapshot()
    if damage == "future":
        data["rows"][0]["label_available_at"] = "2027-02-01T00:00:00Z"
    elif damage == "missing_pair":
        del data["rows"][0]["baseline_probability"]
    elif damage == "late_signal":
        data["rows"][0]["signal_recorded_at"] = "2026-12-31T03:00:00Z"
    elif damage == "group_overlap":
        data["rows"][1]["independence_group"] = data["rows"][0]["independence_group"]
    elif damage == "zero":
        data["rows"][0]["net_return"] = "0"
    else:
        data["rows"][0]["strategy_usage_verified"] = False
    assert (
        propose_transition(protocol(), "observing", data, now="2027-01-03T02:00:00Z")["proposed"]
        == "observing"
    )


def test_risk_loss_and_terminal():
    data = snapshot()
    data["rows"][1]["net_return"] = "-0.11"
    assert (
        propose_transition(protocol(), "active", data, now="2027-01-03T02:00:00Z")["proposed"]
        == "rolled_back"
    )
    assert (
        propose_transition(protocol(), "rolled_back", deepcopy(data), now="2027-01-03T02:00:00Z")[
            "status"
        ]
        == "terminal"
    )


def test_invalid_probability_cannot_mask_independent_verified_loss():
    data = snapshot()
    data["rows"][0]["candidate_probability"] = float("nan")
    data["rows"][1]["net_return"] = "-0.11"
    result = propose_transition(protocol(), "active", data, now="2027-01-03T02:00:00Z")
    assert result["proposed"] == "rolled_back" and result["status"] == "risk_triggered"
    data["rows"][1]["coverage_verified"] = False
    result = propose_transition(protocol(), "active", data, now="2027-01-03T02:00:00Z")
    assert result["proposed"] == "suspended" and result["status"] == "unknown"


def test_old_window_end_snapshot_cannot_promote_after_window():
    data = snapshot()
    data["observed_at"] = "2027-01-02T15:59:59Z"
    for row in data["rows"]:
        row["label_available_at"] = "2027-01-02T15:00:00Z"
    result = propose_transition(protocol(), "observing", data, now="2027-01-03T02:00:00Z")
    assert result["proposed"] == "observing" and "evaluation_window_open" in result["reasons"]


@pytest.mark.parametrize("damage", ["identity", "coverage", "bad_probability", "pending"])
def test_active_unknown_suspends_to_baseline(damage):
    data = snapshot()
    if damage == "identity":
        data["candidate_id"] = "wrong"
    elif damage == "coverage":
        data["rows"][0]["coverage_verified"] = False
    elif damage == "bad_probability":
        data["rows"][0]["candidate_probability"] = float("nan")
    else:
        data["rows"][0]["status"] = "pending_payment"
    result = propose_transition(protocol(), "active", data, now="2027-01-03T02:00:00Z")
    assert result["proposed"] == "suspended" and result["execution_target"] == "baseline"


def test_suspended_never_auto_reactivates():
    result = propose_transition(protocol(), "suspended", snapshot(), now="2027-01-03T02:00:00Z")
    assert result["proposed"] == "suspended" and result["execution_target"] == "baseline"
    bad = snapshot()
    bad["rows"][1]["net_return"] = "-0.11"
    result = propose_transition(protocol(), "suspended", bad, now="2027-01-03T02:00:00Z")
    assert result["proposed"] == "rolled_back" and result["execution_target"] == "baseline"


def test_valid_active_keeps_candidate():
    result = propose_transition(protocol(), "active", snapshot(), now="2027-01-03T02:00:00Z")
    assert result["proposed"] == "active" and result["execution_target"] == "candidate"
