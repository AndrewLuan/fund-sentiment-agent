"""验证未来窗口政策的日常准备与逐项评价。"""

from test_paid_shadow_freeze import rig as rig
from test_paid_shadow_future import setup_future as setup_future

from fund_research import paid_shadow_adoption_daily as daily
from fund_research import paid_shadow_future as future


def test_real_synthetic_plan_registers_policy_and_waits_for_window(setup_future):
    session, _, request, _ = setup_future
    plan = future.register_plan(session, request)
    assert plan["status"] == "locally_recorded"
    defaults = {"threshold": 0.5, "min_cases": 20, "min_dates": 10, "min_net_improvement": 0}
    prepared = daily.prepare_policies(session, defaults=defaults)
    assert prepared["items"][0]["result"]["status"] == "locally_recorded"
    identity = prepared["items"][0]["result"]["policy_id"]
    assert (
        daily.prepare_policies(session, defaults=defaults)["items"][0]["result"]["policy_id"]
        == identity
    )
    changed = daily.prepare_policies(session, defaults={**defaults, "threshold": 0.6})
    assert changed["items"][0]["result"]["status"] == "conflict"
    evaluated = daily.assess_policies(session)
    assert evaluated["status"] == "waiting"
    assert evaluated["items"][0]["result"]["reason"] == "future_window_open"


def test_assessment_failure_does_not_hide_other_policy(rig, monkeypatch):
    session, _, _ = rig
    monkeypatch.setattr(
        daily.proofs,
        "_records",
        lambda *_: ({"a": {"record_id": "one"}, "b": {"record_id": "two"}}, {}, {}),
    )

    def evaluate(_session, policy_id):
        if policy_id == "one":
            raise ValueError("synthetic failure")
        return {"status": "waiting", "reason": "future_window_open"}

    monkeypatch.setattr(daily.assessment, "assess_policy", evaluate)
    result = daily.assess_policies(session)
    assert result["status"] == "partial"
    assert result["items"][0]["result"]["reason"] == "assessment_unavailable"
    assert result["items"][1]["result"]["reason"] == "future_window_open"
