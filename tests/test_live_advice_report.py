"""验证逐建议报告的一致性和收益覆盖边界。"""

import test_live

rig = test_live.rig


def test_advice_report_masks_final_profit_and_preserves_price(rig, monkeypatch):
    live, _, _ = rig
    live.cycle()
    with live.paper._connect() as db:
        state = live.paper._load(db, "frequency")
    buy = next(o for o in state["orders"] if o["side"] == "buy")
    daily = dict(
        enabled=True,
        strategy=[
            dict(
                account_id="frequency",
                result=dict(
                    buy_order_id=buy["order_id"],
                    final_profit_exact="999",
                    provisional_price_direction="positive",
                    reasons=[],
                ),
            )
        ],
        shadow=[],
        shadow_sell=[],
        errors=[],
    )
    monkeypatch.setattr(live, "_daily_supervision_report", lambda: daily)
    report = live.write_report(None)
    assert report["advice_view"]["status"] == "available"
    item = next(
        x
        for x in report["advice_view"]["strategy"]
        if x["order"] and x["order"]["order_id"] == buy["order_id"]
    )
    result = item["observations"][0]["result"]
    assert (
        result["final_profit_exact"] is None and result["provisional_price_direction"] == "positive"
    )
    assert "coverage_verification_unavailable" in result["reasons"]
    public = report["daily_supervision"]["strategy"][0]["result"]
    assert public["final_profit_exact"] is None
    assert "coverage_verification_unavailable" in public["reasons"]
    assert daily["strategy"][0]["result"]["final_profit_exact"] == "999"


def test_shadow_error_visible_in_advice_view(rig, monkeypatch):
    live, _, _ = rig
    live.cycle()
    monkeypatch.setattr(
        live, "_shadow_report", lambda rows: {"accounts": [], "scenarios": [], "error": "broken db"}
    )
    report = live.write_report(None)
    assert report["advice_view"]["status"] == "unknown"
    assert any(
        "影子场景数据不可用" in e and "broken db" in e for e in report["advice_view"]["errors"]
    )
    assert report["accounts"] and report["forecasts"]


def test_changed_view_unknown_without_breaking_report(rig, monkeypatch):
    from fund_research import daily_supervision

    live, _, _ = rig
    live.cycle()
    original = daily_supervision.read_account_snapshots
    count = [0]

    def changed(*args, **kwargs):
        value = original(*args, **kwargs)
        count[0] += 1
        if count[0] == 3:
            value["state"]["cash"] = "changed"
        return value

    monkeypatch.setattr(daily_supervision, "read_account_snapshots", changed)
    report = live.write_report(None)
    assert report["advice_view"]["status"] == "unknown"
    assert "changed" in report["advice_view"]["errors"][0]
    assert report["accounts"] and report["forecasts"]


def test_advice_block_failure_isolated_and_no_network(rig, monkeypatch):
    from fund_research import advice_daily_view

    live, _, _ = rig
    live.cycle()

    def fail(*args):
        raise ValueError("synthetic bad view")

    monkeypatch.setattr(advice_daily_view, "build_advice_view", fail)
    monkeypatch.setattr(
        live, "fetcher", lambda *args: (_ for _ in ()).throw(AssertionError("network"))
    )
    with live.lock:
        report = live.write_report(None)
    assert report["advice_view"]["status"] == "unknown"
    assert "synthetic bad view" in report["advice_view"]["errors"][0]
    assert report["forecasts"]
