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


def test_shadow_error_visible_in_advice_view(rig, monkeypatch, tmp_path):
    live, _, _ = rig
    live.cycle()
    monkeypatch.setattr(
        live, "_shadow_report", lambda rows: {"accounts": [], "scenarios": [], "error": "broken db"}
    )
    report = live.write_report(None)
    assert report["advice_view"]["status"] == "partial"
    assert any(
        "影子场景数据不可用" in e and "broken db" in e for e in report["advice_view"]["errors"]
    )
    assert report["accounts"] and report["forecasts"]
    import json
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    path = tmp_path / "report.json"
    path.write_text(json.dumps(report, ensure_ascii=False))
    script = str(Path(__file__).resolve().parents[1] / "src/fund_research/dashboard.py")
    monkeypatch.setattr("sys.argv", [script, "--report", str(path)])
    app = AppTest.from_file(script).run()
    assert not app.exception
    assert any("影子模拟数据暂时无法核验" in x.value for x in app.warning)
    assert any("频率策略" in x.value for x in app.markdown)
    assert any("影子建议：未知" in x.value for x in app.caption)


def test_changed_view_unknown_without_breaking_report(rig, monkeypatch, tmp_path):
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
    import json
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    path = tmp_path / "report.json"
    path.write_text(json.dumps(report, ensure_ascii=False))
    script = str(Path(__file__).resolve().parents[1] / "src/fund_research/dashboard.py")
    monkeypatch.setattr("sys.argv", [script, "--report", str(path)])
    app = AppTest.from_file(script).run()
    assert not app.exception
    assert any("逐建议反馈暂时无法核验" in x.value for x in app.warning)
    assert not any("频率策略 ·" in x.value for x in app.markdown)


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


def test_unprepared_expired_advice_reaches_report_and_dashboard(rig, monkeypatch, tmp_path):
    import json
    from datetime import timedelta
    from pathlib import Path

    import pytest
    from streamlit.testing.v1 import AppTest

    import fund_research.shadow_advice as adapter

    class Interrupted(BaseException):
        pass

    live, clock, _ = rig
    codes = list(live.funds)
    live.settings = live.settings.model_copy(
        update={
            "shadow_enabled": True,
            "shadow_buy_amounts": {x: "100" for x in codes},
            "shadow_buy_sources": {x: "fixture" for x in codes},
        }
    )
    monkeypatch.setattr(adapter, "prepare", lambda *a, **k: (_ for _ in ()).throw(Interrupted()))
    with pytest.raises(Interrupted):
        live.cycle()
    clock[0] += timedelta(hours=1)
    live._record_expired_shadow_advice(strict=True)
    report = live.write_report(None)
    assert report["advice_view"]["status"] == "available"
    item = next(
        x
        for x in report["advice_view"]["strategy"]
        if any(s["status"] == "expired_unsubmitted" for s in x["shadow_statuses"])
    )
    assert item["request_id"]
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report, ensure_ascii=False))
    script = str(Path(__file__).resolve().parents[1] / "src/fund_research/dashboard.py")
    monkeypatch.setattr("sys.argv", [script, "--report", str(path)])
    app = AppTest.from_file(script).run()
    assert not app.exception
    assert any("影子建议：expired_unsubmitted" in x.value for x in app.caption)


def test_missing_enabled_shadow_library_is_visible_without_creating_it(rig, monkeypatch, tmp_path):
    import json
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    live, _, _ = rig
    codes = list(live.funds)
    live.settings = live.settings.model_copy(
        update={
            "shadow_enabled": True,
            "shadow_buy_amounts": {x: "100" for x in codes},
            "shadow_buy_sources": {x: "fixture" for x in codes},
        }
    )
    live.cycle()
    path = live.root / "shadow.sqlite3"
    path.unlink()
    live._shadow_error = None
    report = live.write_report(None)
    assert not path.exists()
    assert report["advice_view"]["status"] == "partial"
    assert any(
        x["shadow_statuses"][0]["status"] == "unknown"
        for x in report["advice_view"]["strategy"]
        if x["shadow_statuses"]
    )
    out = tmp_path / "report.json"
    out.write_text(json.dumps(report, ensure_ascii=False))
    script = str(Path(__file__).resolve().parents[1] / "src/fund_research/dashboard.py")
    monkeypatch.setattr("sys.argv", [script, "--report", str(out)])
    app = AppTest.from_file(script).run()
    assert not app.exception
    assert any("影子建议：未知" in x.value for x in app.caption)
    assert not path.exists()


def test_disabled_shadow_without_database_is_not_error(rig):
    live, _, _ = rig
    live.cycle()
    assert not (live.root / "shadow.sqlite3").exists()
    assert live.write_report(None)["advice_view"]["status"] == "available"


def test_unknown_frozen_shadow_config_preserves_verified_strategy(rig):
    import json

    live, _, _ = rig
    live.cycle()
    path = live.root / "cycle-latest.json"
    original = path.read_bytes()
    cycle = json.loads(original)
    variants = [
        None,
        b"not json",
        json.dumps({**cycle, "shadow_config": {}}).encode(),
        json.dumps({**cycle, "shadow_config": {"enabled": "false"}}).encode(),
    ]
    for payload in variants:
        if payload is None:
            path.unlink(missing_ok=True)
        else:
            path.write_bytes(payload)
        view = live._advice_daily_report([])
        assert view["status"] == "partial"
        assert view["strategy"]
        assert any("frozen shadow configuration unknown" in error for error in view["errors"])
        assert all(
            x["shadow_statuses"][0]["status"] == "unknown"
            for x in view["strategy"]
            if x["action"] in ("buy", "sell")
        )
    path.write_bytes(original)


def test_freshness_preserves_old_observation_and_does_not_assume_daily_nav(rig, monkeypatch):
    from datetime import datetime, timezone

    live, _, _ = rig
    live.cycle()
    old = {
        "verified": True,
        "captured_at": "2025-02-28T12:00:00+00:00",
        "result": {"valuation_date": "2025-02-28", "nav": {"nav": "1"}},
    }
    view = {
        "status": "available",
        "strategy": [{"observations": [old]}],
        "shadow": [],
        "errors": [],
    }
    monkeypatch.setattr(
        live,
        "_advice_daily_report",
        lambda rows: view.copy() | {"strategy": [dict(observations=[old])], "shadow": []},
    )
    context = {
        "started_at": datetime(2025, 3, 2, 12, tzinfo=timezone.utc).isoformat(),
        "before": {"strategy": [old], "errors": []},
    }
    live._daily_errors = []
    result = live.write_report(None, supervision_context=context)["advice_view"]
    assert result["strategy"][0]["latest_observation_date"] == "2025-02-28"
    assert result["strategy"][0]["observation_update_status"] == "not_updated"
    live._daily_errors = [{"error": "missing NAV"}]
    result = live.write_report(None, supervision_context=context)["advice_view"]
    assert result["supervision_status"] == "failed"
    assert result["strategy"][0]["observation_update_status"] == "unknown"
    assert result["strategy"][0]["latest_observation_date"] == "2025-02-28"


def test_report_freshness_requires_new_version_and_bounded_times(rig, monkeypatch):
    from copy import deepcopy
    from datetime import timedelta

    live, clock, _ = rig
    live.cycle()
    now = clock[0]
    entry = {
        "account_id": "frequency",
        "version": 1,
        "verified": True,
        "captured_at": now.isoformat(),
        "result": {"buy_order_id": "b", "valuation_date": "2025-03-03", "nav": {"nav": "1"}},
    }
    current = [deepcopy(entry)]
    monkeypatch.setattr(
        live,
        "_advice_daily_report",
        lambda rows: {
            "status": "available",
            "strategy": [{"observations": deepcopy(current)}],
            "shadow": [],
            "errors": [],
        },
    )
    context = {
        "started_at": now.isoformat(),
        "before": {"strategy": [deepcopy(entry)], "errors": []},
    }
    assert (
        live.write_report(None, supervision_context=context)["advice_view"]["strategy"][0][
            "observation_update_status"
        ]
        == "not_updated"
    )
    current[0]["version"] = 2
    assert (
        live.write_report(None, supervision_context=context)["advice_view"]["strategy"][0][
            "observation_update_status"
        ]
        == "updated"
    )
    current[0]["captured_at"] = (now + timedelta(seconds=1)).isoformat()
    assert (
        live.write_report(None, supervision_context=context)["advice_view"]["strategy"][0][
            "observation_update_status"
        ]
        == "unknown"
    )
    context["started_at"] = (now + timedelta(seconds=2)).isoformat()
    assert (
        live.write_report(None, supervision_context=context)["advice_view"]["strategy"][0][
            "observation_update_status"
        ]
        == "unknown"
    )
    live._supervision_attempt = now.isoformat()
    assert live.write_report(None)["advice_view"]["supervision_status"] == "not_run"


def test_new_unverified_observation_is_unknown_with_reason(rig, monkeypatch):
    from copy import deepcopy

    live, clock, _ = rig
    live.cycle()
    now = clock[0].isoformat()
    entry = {
        "account_id": "frequency",
        "version": 2,
        "verified": False,
        "verification_error": "source_unavailable",
        "captured_at": now,
        "result": {"buy_order_id": "b", "valuation_date": "2025-03-03"},
    }
    monkeypatch.setattr(
        live,
        "_advice_daily_report",
        lambda rows: {
            "status": "available",
            "strategy": [{"observations": [deepcopy(entry)]}],
            "shadow": [],
            "errors": [],
        },
    )
    context = {"started_at": now, "before": {"strategy": [], "errors": []}}
    item = live.write_report(None, supervision_context=context)["advice_view"]["strategy"][0]
    assert item["observation_update_status"] == "unknown"
    assert item["observation_update_reasons"] == ["source_unavailable"]
    entry["verified"] = True
    item = live.write_report(None, supervision_context=context)["advice_view"]["strategy"][0]
    assert item["observation_update_status"] == "not_updated"
