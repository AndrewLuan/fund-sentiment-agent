"""验证日度监督相对已验证净值批次的状态。"""

from copy import deepcopy

import pytest

from fund_research import shadow_advice_horizon_freshness as freshness


def inputs():
    item = {"action": "buy", "fund_code": "000001", "target_date": "2026-01-05"}
    row = {
        "valuation_date": "2026-01-06",
        "version": 1,
        "captured_at": "2026-01-06T12:00:00+00:00",
        "calculation_verified": True,
        "source_file_integrity": "verified",
        "source_sha256": "a" * 64,
        "input_nav": {
            "fund_code": "000001",
            "nav_date": "2026-01-06",
            "nav": "1.2",
            "observed_at": "2026-01-06T10:00:00+00:00",
        },
        "result": {"nav": {"fund_code": "000001", "nav_date": "2026-01-06", "nav": "1.2"}},
    }
    timeline = {"status": "observed", "observations": [row]}
    batch = {
        "status": "available",
        "coverage": {
            "000001": {
                "status": "available",
                "nav_date": "2026-01-06",
                "nav": "1.2",
                "source_sha256": "a" * 64,
            }
        },
    }
    return item, timeline, batch, {"status": "confirmed"}


def test_current_is_relative_to_validated_batch():
    item, timeline, batch, original = inputs()
    result = freshness.assess_freshness(item, timeline, batch, original, None)
    assert result["status"] == "current" and result["latest_nav_date"] == "2026-01-06"
    assert result["official_publication_completeness"] == "unknown"


@pytest.mark.parametrize(
    ("change", "status", "reason"),
    [
        ("older", "waiting", "latest_nav_snapshot_missing"),
        ("missing_nav", "waiting", "daily_snapshot_without_nav"),
        ("missing_source", "unknown", "daily_source_unavailable"),
        ("changed_nav", "waiting", "daily_nav_revision_pending"),
        ("different_batch", "waiting", "latest_batch_snapshot_missing"),
        ("failed_batch", "waiting", "fund_nav_unavailable"),
        ("pending_entry", "waiting", "entry_not_executed"),
        ("invalid_snapshot", "unknown", "daily_observation_unavailable"),
    ],
)
def test_missing_or_unverified_inputs_stay_visible(change, status, reason):
    item, timeline, batch, original = deepcopy(inputs())
    if change == "older":
        timeline["observations"][0]["valuation_date"] = "2026-01-05"
    elif change == "missing_nav":
        timeline["observations"][0]["result"]["nav"] = None
    elif change == "missing_source":
        timeline["observations"][0]["source_file_integrity"] = "missing"
    elif change == "changed_nav":
        batch["coverage"]["000001"]["nav"] = "1.3"
    elif change == "different_batch":
        batch["coverage"]["000001"]["source_sha256"] = "b" * 64
    elif change == "failed_batch":
        batch["coverage"]["000001"] = {"status": "unavailable"}
    elif change == "pending_entry":
        original["status"] = "pending"
    else:
        timeline["status"] = "unknown"
    result = freshness.assess_freshness(item, timeline, batch, original, None)
    assert (result["status"], result["reason"]) == (status, reason)


def test_latest_version_and_completed_sell_control():
    item, timeline, batch, original = inputs()
    later = deepcopy(timeline["observations"][0])
    later.update(version=2, captured_at="2026-01-06T13:00:00+00:00")
    later["result"]["nav"] = None
    timeline["observations"].append(later)
    assert (
        freshness.assess_freshness(item, timeline, batch, original, None)["reason"]
        == "daily_snapshot_without_nav"
    )
    item["action"] = "sell"
    original["status"] = "paid"
    control = {
        "status": "paid",
        "execution_date": "2026-01-06",
        "nav": "1.2",
        "executed_recorded_at": "2026-01-06T12:30:00+00:00",
    }
    later["input_nav"] = None
    assert (
        freshness.assess_freshness(item, timeline, batch, original, None, control_order=control)[
            "reason"
        ]
        == "daily_snapshot_without_nav"
    )
    later["result"]["nav"] = deepcopy(timeline["observations"][0]["result"]["nav"])
    later["input_nav"] = deepcopy(timeline["observations"][0]["input_nav"])
    late_order = {**control, "executed_recorded_at": "2026-01-06T13:30:00+00:00"}
    assert (
        freshness.assess_freshness(item, timeline, batch, original, None, control_order=late_order)[
            "status"
        ]
        == "unknown"
    )
    assert (
        freshness.assess_freshness(item, timeline, batch, original, None, control_order=control)[
            "status"
        ]
        == "ended"
    )
    assert (
        freshness.assess_freshness(
            item, timeline, batch, original, None, control_order={"status": "confirmed"}
        )["status"]
        == "current"
    )


def test_awaiting_sell_payment_and_missing_final_snapshot():
    item, timeline, batch, original = inputs()
    item["action"] = "sell"
    original["status"] = "awaiting_payment"
    assert (
        freshness.assess_freshness(
            item, timeline, batch, original, None, control_order={"status": "confirmed"}
        )["status"]
        == "current"
    )
    item["action"] = "buy"
    original["status"] = "confirmed"
    exit_order = {"status": "paid", "execution_date": "2026-01-07", "nav": "1.3"}
    result = freshness.assess_freshness(item, timeline, batch, original, exit_order)
    assert result["status"] == "waiting" and result["reason"] == "latest_nav_snapshot_missing"


def test_out_of_order_snapshot_versions_remain_unknown():
    item, timeline, batch, original = inputs()
    second = deepcopy(timeline["observations"][0])
    second.update(version=2, captured_at="2026-01-06T11:00:00+00:00")
    timeline["observations"].append(second)
    result = freshness.assess_freshness(item, timeline, batch, original, None)
    assert result["status"] == "unknown" and "time order" in result["detail"]
