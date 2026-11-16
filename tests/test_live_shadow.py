"""使用临时合成周期检查影子配置冻结、刷新边界与隔离。"""

from test_live import rig as rig


def test_shadow_disabled_by_default(rig):
    live, _, _ = rig
    report = live.cycle()
    assert report["shadow"]["accounts"] == []
    assert not (live.root / "shadow.sqlite3").exists()


def test_shadow_cycle_freeze_retry_and_refresh(rig):
    live, clock, _ = rig
    codes = list(live.funds)
    live.settings = live.settings.model_copy(
        update={
            "shadow_enabled": True,
            "shadow_buy_amounts": {code: "100" for code in codes},
            "shadow_buy_sources": {code: "fixture budget" for code in codes},
        }
    )
    report = live.cycle()
    shadow = report["shadow"]
    assert len(shadow["scenarios"]) == 2
    assert all(x["status"] == "submitted" for x in shadow["scenarios"])
    assert all(
        x["frozen_config"]["buy_sources"][x["fund_code"]] == "fixture budget"
        for x in shadow["scenarios"]
    )
    assert len(shadow["accounts"]) == 2
    assert all(len(account["orders"]) == 1 for account in shadow["accounts"])
    live.settings = live.settings.model_copy(
        update={"shadow_buy_amounts": {code: "200" for code in codes}}
    )
    retry = live.cycle()
    assert all(x["assumptions"]["buy_amount"] == "100" for x in retry["shadow"]["scenarios"])
    before = {x["id"] for x in retry["shadow"]["scenarios"]}
    clock[0] = clock[0].replace(hour=21)
    refreshed = live.refresh()
    assert {x["id"] for x in refreshed["shadow"]["scenarios"]} == before
    assert all(len(account["orders"]) == 1 for account in refreshed["shadow"]["accounts"])


def test_shadow_failure_isolated_and_retry(rig, monkeypatch):
    import fund_research.shadow_advice as adapter

    live, _, _ = rig
    codes = list(live.funds)
    live.settings = live.settings.model_copy(
        update={
            "shadow_enabled": True,
            "shadow_buy_amounts": {code: "100" for code in codes},
            "shadow_buy_sources": {code: "fixture" for code in codes},
        }
    )
    original = adapter.prepare

    def fail_one(*args, **kwargs):
        if kwargs["intent"]["fund_code"] == codes[0]:
            raise ValueError("synthetic failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(adapter, "prepare", fail_one)
    report = live.cycle()
    assert sorted(x["status"] for x in report["shadow"]["scenarios"]) == ["error", "submitted"]
    assert len(report["accounts"]) == 3
    monkeypatch.setattr(adapter, "prepare", original)
    retry = live.cycle()
    assert all(x["status"] == "submitted" for x in retry["shadow"]["scenarios"])


def test_refresh_does_not_start_shadow_for_old_cycle(rig):
    live, clock, _ = rig
    live.cycle()
    codes = list(live.funds)
    live.settings = live.settings.model_copy(
        update={
            "shadow_enabled": True,
            "shadow_buy_amounts": {code: "100" for code in codes},
            "shadow_buy_sources": {code: "fixture" for code in codes},
        }
    )
    clock[0] = clock[0].replace(hour=21)
    report = live.refresh()
    assert report["shadow"]["accounts"] == []
    assert not (live.root / "shadow.sqlite3").exists()


def test_blocked_strategy_still_creates_shadow(rig, monkeypatch):
    live, _, _ = rig
    codes = list(live.funds)
    live.settings = live.settings.model_copy(
        update={
            "shadow_enabled": True,
            "shadow_buy_amounts": {code: "100" for code in codes},
            "shadow_buy_sources": {code: "fixture" for code in codes},
        }
    )
    original = live.paper.submit_order

    def blocked(account_id, request_id, fund_code, *args, **kwargs):
        if account_id == "frequency" and fund_code == codes[0]:
            raise ValueError("insufficient cash")
        return original(account_id, request_id, fund_code, *args, **kwargs)

    monkeypatch.setattr(live.paper, "submit_order", blocked)
    report = live.cycle()
    account = next(a for a in report["accounts"] if a["account_id"] == "frequency")
    assert (
        next(a for a in account["advices"] if a["intent"]["fund_code"] == codes[0])["status"]
        == "blocked"
    )
    assert (
        next(s for s in report["shadow"]["scenarios"] if s["fund_code"] == codes[0])["status"]
        == "submitted"
    )


def test_sentiment_apply_creates_shadow_and_retries(rig):
    from pathlib import Path

    from fund_research.context_adjustment import adjusted_probability, read_policy
    from fund_research.models import EvidenceInput, Forecast, ForecastInput

    live, clock, _ = rig
    codes = list(live.funds)
    live.settings = live.settings.model_copy(
        update={
            "shadow_enabled": True,
            "shadow_buy_amounts": {code: "100" for code in codes},
            "shadow_buy_sources": {code: "fixture" for code in codes},
        }
    )
    live.cycle()
    cycle = __import__("json").loads((live.root / "cycle-latest.json").read_text())
    baselines = [Forecast.model_validate(row) for row in live.ledger.records("predictions")]
    evidence = live.ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/synthetic",
            content="synthetic",
            observed_at=clock[0],
            query="fixture",
            related_funds=codes,
        )
    )
    method = live.ledger.add_method(
        name="synthetic bounded",
        hypothesis="synthetic",
        files={
            "config/context-adjustment-policy.json": Path(
                "config/context-adjustment-policy.json"
            ).read_text()
        },
    )
    for baseline in baselines:
        request = baseline.model_dump(include=set(ForecastInput.model_fields))
        request.update(
            method_id=method.method_id,
            evidence_ids=[evidence.evidence_id],
            p_up=adjusted_probability(baseline.p_up, -0.1, read_policy(method)),
            information_cutoff=clock[0],
            rationale="synthetic",
            context_adjustment={
                "baseline_prediction_id": baseline.prediction_id,
                "delta": -0.1,
                "support": "directional",
            },
        )
        live.ledger.add_forecast(
            ForecastInput.model_validate(request), snapshot=Path(cycle["snapshot"])
        )
    report = live.apply_sentiment(method.method_id)
    scenarios = [x for x in report["shadow"]["scenarios"] if x["account_id"] == "sentiment"]
    assert len(scenarios) == 2
    assert all(x["status"] == "submitted" for x in scenarios)
    again = live.apply_sentiment(method.method_id)
    assert len(again["shadow"]["accounts"]) == 4


def test_refresh_advances_existing_shadow_only(rig):
    from datetime import date, timedelta

    live, clock, source = rig
    codes = list(live.funds)
    live.settings = live.settings.model_copy(
        update={
            "shadow_enabled": True,
            "shadow_buy_amounts": {code: "100" for code in codes},
            "shadow_buy_sources": {code: "fixture" for code in codes},
        }
    )
    first = live.cycle()
    original = {a["account_id"] for a in first["shadow"]["accounts"]}
    source["last"] = date(2025, 3, 4)
    clock[0] += timedelta(days=1)
    report = live.refresh()
    assert {a["account_id"] for a in report["shadow"]["accounts"]} == original
    assert all(a["orders"][0]["status"] == "executed" for a in report["shadow"]["accounts"])


def test_dynamic_sell_assumptions_freeze_each_cycle_and_reject_late(rig):
    import json
    from datetime import date, timedelta
    from decimal import Decimal

    live, clock, market = rig
    codes = list(live.funds)
    from fund_research.paper import FundRules

    updated = []
    for fund in live.settings.fund_codes:
        rules = fund.rules.model_dump()
        rules["redemption_fee_bands"] = [
            {"max_days": 15, "fee_rate": "0.1"},
            {"max_days": None, "fee_rate": "0"},
        ]
        updated.append(fund.model_copy(update={"rules": FundRules.model_validate(rules)}))
    live.settings = live.settings.model_copy(update={"fund_codes": updated})
    live.funds = {f.code: f for f in updated}
    fetch = live.fetcher

    def falling(code):
        frame = fetch(code)
        frame["unit_nav"] = list(reversed(frame["unit_nav"].tolist()))
        if market["last"] > date(2025, 3, 3):
            frame["unit_nav"] *= 2
        return frame

    live.fetcher = falling
    policies = {
        code: dict(
            units="10",
            holding_days=10,
            cost_basis="units_times_latest_nav",
            assumption_source="fixture assumption",
            nav_source="fixture",
        )
        for code in codes
    }
    live.settings = live.settings.model_copy(
        update={
            "shadow_enabled": True,
            "shadow_buy_amounts": {code: "100" for code in codes},
            "shadow_buy_sources": {code: "fixture" for code in codes},
            "shadow_sell_policies": policies,
        }
    )
    first = live.cycle()
    assert all(s["status"] == "submitted" for s in first["shadow"]["scenarios"])
    cycle_path = live.root / "cycle-latest.json"
    initial = json.loads(cycle_path.read_text())
    saved = initial["shadow_config"]["sell_assumptions"][codes[0]]
    assert Decimal(saved["cost"]) == Decimal(saved["units"]) * Decimal(
        saved["nav_observation"]["nav"]
    )
    assert saved["nav_source"] == "fixture"
    assert (date(2025, 3, 5) - date.fromisoformat(saved["confirm_date"])).days == 10
    live.settings.shadow_sell_policies[codes[0]]["holding_days"] = 20
    live.cycle()
    assert (
        json.loads(cycle_path.read_text())["shadow_config"]["sell_assumptions"][codes[0]] == saved
    )
    clock[0] += timedelta(days=1)
    market["last"] = date(2025, 3, 4)
    live.cycle()
    next_cycle = json.loads(cycle_path.read_text())
    report = live.refresh()
    old = next(
        a
        for a in report["shadow"]["accounts"]
        if a["orders"][0]["fund_code"] == codes[0]
        and a["orders"][0]["execution_date"] == "2025-03-04"
    )
    assert old["orders"][0]["allocations"][0]["holding_days"] == 10
    assert Decimal(old["orders"][0]["allocations"][0]["fee_rate"]) == Decimal("0.1")
    new = next_cycle["shadow_config"]["sell_assumptions"][codes[0]]
    assert Decimal(new["nav_observation"]["nav"]) == 2 * Decimal(saved["nav_observation"]["nav"])
    _, history = live._history()
    late = history.copy()
    late.loc[late.fund_code == codes[0], "observed_at"] = clock[0] + timedelta(minutes=1)
    assert codes[0] not in live._freeze_shadow_sell_assumptions(late, date(2025, 3, 5), clock[0])
    missing = history[history.fund_code != codes[0]]
    assert codes[0] not in live._freeze_shadow_sell_assumptions(missing, date(2025, 3, 5), clock[0])


def test_interrupt_after_shadow_order_refresh_recovers_only_existing(rig, monkeypatch):
    import pytest

    import fund_research.shadow_advice as adapter

    class Interrupted(BaseException):
        pass

    live, clock, _ = rig
    codes = list(live.funds)
    live.settings = live.settings.model_copy(
        update={
            "shadow_enabled": True,
            "shadow_buy_amounts": {code: "100" for code in codes},
            "shadow_buy_sources": {code: "fixture" for code in codes},
        }
    )
    original = adapter.prepare

    def interrupt(*a, **kw):
        original(*a, **kw)
        raise Interrupted()

    monkeypatch.setattr(adapter, "prepare", interrupt)
    with pytest.raises(Interrupted):
        live.cycle()
    monkeypatch.setattr(adapter, "prepare", original)
    clock[0] = clock[0].replace(hour=21)
    report = live.refresh()
    assert len(report["shadow"]["scenarios"]) == 1
    assert report["shadow"]["scenarios"][0]["status"] == "submitted"
    assert len(report["shadow"]["accounts"]) == 1
    assert len(report["shadow"]["accounts"][0]["orders"]) == 1


def test_shadow_valuation_and_error_cleared_with_history(rig, monkeypatch):
    import sqlite3
    from datetime import date, timedelta

    from fund_research.shadow import ShadowStore

    live, clock, source = rig
    codes = list(live.funds)
    live.settings = live.settings.model_copy(
        update={
            "shadow_enabled": True,
            "shadow_buy_amounts": {code: "100" for code in codes},
            "shadow_buy_sources": {code: "fixture" for code in codes},
        }
    )
    live.cycle()
    original = ShadowStore.advance

    def fail(*a, **kw):
        raise ValueError("synthetic shadow error")

    monkeypatch.setattr(ShadowStore, "advance", fail)
    assert "synthetic shadow error" in live.refresh()["shadow"]["error"]
    monkeypatch.setattr(ShadowStore, "advance", original)
    source["last"] = date(2025, 3, 4)
    clock[0] += timedelta(days=1)
    report = live.refresh()
    assert report["shadow"]["error"] is None
    assert all(a["pending_units_value"] > 0 for a in report["shadow"]["accounts"])
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        assert (
            db.execute("SELECT count(*) FROM shadow_live_events WHERE status='error'").fetchone()[0]
            >= 1
        )
    _, history = live._history()
    path = live.root / "shadow.sqlite3"
    before = path.read_bytes()
    live._shadow_report(live._paper_history(history))
    assert path.read_bytes() == before


def test_restart_rejects_rule_drift(rig):
    import pytest

    from fund_research.live import LiveSession
    from fund_research.paper import FundRules

    live, clock, _ = rig
    live.cycle()
    funds = list(live.settings.fund_codes)
    rules = funds[0].rules.model_dump()
    rules["purchase_fee_rate"] = "0.1"
    funds[0] = funds[0].model_copy(update={"rules": FundRules.model_validate(rules)})
    changed = live.settings.model_copy(update={"fund_codes": funds})
    reopened = LiveSession(
        changed, live.root.parents[1], clock=lambda: clock[0], fetcher=live.fetcher
    )
    with pytest.raises(ValueError, match="different parameters"):
        reopened.refresh()


def test_wrong_database_is_never_modified(rig):
    import sqlite3

    live, _, _ = rig
    codes = list(live.funds)
    live.settings = live.settings.model_copy(
        update={
            "shadow_enabled": True,
            "shadow_buy_amounts": {code: "100" for code in codes},
            "shadow_buy_sources": {code: "fixture" for code in codes},
        }
    )
    path = live.root / "shadow.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE user_data (message TEXT)")
        db.execute("INSERT INTO user_data VALUES ('keep')")
        before = list(db.iterdump())
    report = live.cycle()
    assert report["shadow"]["error"]
    with sqlite3.connect(path) as db:
        assert list(db.iterdump()) == before


def test_invalid_shadow_version_is_rejected_and_isolated(rig):
    import json

    import pytest

    from fund_research.live import LiveSettings

    live, _, _ = rig
    data = live.settings.model_dump(mode="json")
    data["shadow_version"] = " 1 "
    with pytest.raises(ValueError, match="影子版本"):
        LiveSettings.model_validate(data)
    live.cycle()
    cycle = json.loads((live.root / "cycle-latest.json").read_text())
    cycle["shadow_config"] = dict(
        enabled=True, version=" 1 ", buy_amounts={}, buy_sources={}, sell_assumptions={}
    )
    live._run_shadow(cycle, "frequency", cycle["frequency_method_id"])
    assert "canonical scenario identity" in live._shadow_error


def test_explicit_sell_snapshot_binding(rig):
    from copy import deepcopy
    from datetime import timedelta

    live, clock, _ = rig
    codes = list(live.funds)
    fetch = live.fetcher

    def falling(code):
        frame = fetch(code)
        frame["unit_nav"] = list(reversed(frame["unit_nav"].tolist()))
        return frame

    live.fetcher = falling

    def assumption(code):
        return dict(
            units="10",
            cost="12",
            confirm_date="2025-02-01",
            available_date="2025-02-03",
            nav_observation=dict(
                fund_code=code, nav_date="2025-03-03", nav="1.0", observed_at=clock[0].isoformat()
            ),
            nav_source="fixture",
        )

    valid = assumption(codes[0])
    late = assumption(codes[1])
    late["nav_observation"]["observed_at"] = (clock[0] + timedelta(minutes=1)).isoformat()
    live.settings = live.settings.model_copy(
        update={
            "shadow_enabled": True,
            "shadow_buy_amounts": {c: "100" for c in codes},
            "shadow_buy_sources": {c: "fixture" for c in codes},
            "shadow_sell_assumptions": {codes[0]: valid, codes[1]: late},
        }
    )
    report = live.cycle()
    assert (
        next(s for s in report["shadow"]["scenarios"] if s["fund_code"] == codes[0])["status"]
        == "submitted"
    )
    assert (
        next(s for s in report["shadow"]["scenarios"] if s["fund_code"] == codes[1])["status"]
        == "missing_sell_assumption"
    )
    _, history = live._history()
    for field, value in [("nav", "99"), ("nav_date", "2025-02-28"), ("fund_code", codes[1])]:
        bad = deepcopy(valid)
        bad["nav_observation"][field] = value
        live.settings = live.settings.model_copy(
            update={"shadow_sell_assumptions": {codes[0]: bad}}
        )
        assert codes[0] not in live._freeze_shadow_sell_assumptions(
            history, clock[0].date() + timedelta(days=1), clock[0]
        )
    bad = deepcopy(valid)
    bad["nav_source"] = "wrong source"
    live.settings = live.settings.model_copy(update={"shadow_sell_assumptions": {codes[0]: bad}})
    assert codes[0] not in live._freeze_shadow_sell_assumptions(
        history, clock[0].date() + timedelta(days=1), clock[0]
    )


def test_bad_shadow_account_json_is_isolated(rig):
    import sqlite3

    live, _, _ = rig
    codes = list(live.funds)
    live.settings = live.settings.model_copy(
        update={
            "shadow_enabled": True,
            "shadow_buy_amounts": {c: "100" for c in codes},
            "shadow_buy_sources": {c: "fixture" for c in codes},
        }
    )
    report = live.cycle()
    broken_id = report["shadow"]["accounts"][0]["account_id"]
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        db.execute("UPDATE accounts SET state=? WHERE id=?", ("{broken", broken_id))
    _, history = live._history()
    result = live._shadow_report(live._paper_history(history))
    assert len(result["accounts"]) == 2
    assert next(a for a in result["accounts"] if a["account_id"] == broken_id)["error"]
    assert next(a for a in result["accounts"] if a["account_id"] != broken_id)["orders"]


def test_refresh_recovers_shadow_link_before_failed_fetch(rig):
    import sqlite3

    import pytest

    live, clock, source = rig
    codes = list(live.funds)
    live.settings = live.settings.model_copy(
        update={
            "shadow_enabled": True,
            "shadow_buy_amounts": {c: "100" for c in codes},
            "shadow_buy_sources": {c: "fixture" for c in codes},
        }
    )
    report = live.cycle()
    identity = report["shadow"]["scenarios"][0]["id"]
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        db.execute(
            "UPDATE shadow_advice SET status='prepared', detail=NULL WHERE id=?", (identity,)
        )
        db.execute("DELETE FROM shadow_live_status WHERE id=?", (identity,))
    clock[0] = clock[0].replace(hour=21)
    source["fail"] = True
    with pytest.raises(ValueError, match="fetch"):
        live.refresh()
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        assert (
            db.execute("SELECT status FROM shadow_advice WHERE id=?", (identity,)).fetchone()[0]
            == "submitted"
        )
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 2


def test_shadow_report_reads_single_wal_snapshot(rig, monkeypatch):
    import json
    import sqlite3
    import threading

    from fund_research.paper import PaperStore

    live, _, _ = rig
    codes = list(live.funds)
    live.settings = live.settings.model_copy(
        update={
            "shadow_enabled": True,
            "shadow_buy_amounts": {c: "100" for c in codes},
            "shadow_buy_sources": {c: "fixture" for c in codes},
        }
    )
    live.cycle()
    db_path = live.root / "shadow.sqlite3"
    with sqlite3.connect(db_path) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        row = db.execute(
            "SELECT id, frozen_config FROM shadow_live_status ORDER BY id LIMIT 1"
        ).fetchone()
    scenario_id, old_config = row
    started, written = threading.Event(), threading.Event()
    errors = []

    def writer():
        try:
            assert started.wait(5)
            changed = json.loads(old_config)
            changed["concurrent_marker"] = "after"
            with sqlite3.connect(db_path) as db:
                db.execute(
                    "UPDATE shadow_live_status SET frozen_config=? WHERE id=?",
                    (json.dumps(changed), scenario_id),
                )
                db.commit()
        except BaseException as exc:
            errors.append(exc)
        finally:
            written.set()

    original = PaperStore._report_state

    def intercept(state, rows, now):
        started.set()
        assert written.wait(5)
        return original(state, rows, now)

    monkeypatch.setattr(PaperStore, "_report_state", staticmethod(intercept))
    worker = threading.Thread(target=writer)
    worker.start()
    try:
        result = live._shadow_report([])
    finally:
        worker.join(5)
    assert not worker.is_alive() and not errors
    scenario = next(x for x in result["scenarios"] if x["id"] == scenario_id)
    assert "concurrent_marker" not in scenario["frozen_config"]
    with sqlite3.connect(db_path) as db:
        updated = json.loads(
            db.execute(
                "SELECT frozen_config FROM shadow_live_status WHERE id=?", (scenario_id,)
            ).fetchone()[0]
        )
    assert updated["concurrent_marker"] == "after"


def test_daily_supervision_missing_late_and_independent_accounts(rig):
    from datetime import date, timedelta

    from fund_research.daily_supervision import read_account_snapshots

    live, clock, source = rig
    codes = list(live.funds)
    live.settings = live.settings.model_copy(
        update={
            "daily_supervision_enabled": True,
            "shadow_enabled": True,
            "shadow_buy_amounts": {c: "100" for c in codes},
            "shadow_buy_sources": {c: "fixture" for c in codes},
        }
    )
    live.cycle()
    clock[0] += timedelta(days=1)
    missing = live.refresh()
    assert len(missing["daily_supervision"]["strategy"]) == 2
    assert len(missing["daily_supervision"]["shadow"]) == 2
    assert all(
        x["result"]["buy_status"] == "pending" for x in missing["daily_supervision"]["strategy"]
    )
    first = missing["daily_supervision"]["strategy"][0]
    import hashlib
    from pathlib import Path

    assert (
        hashlib.sha256(Path(first["source"]["path"]).read_bytes()).hexdigest()
        == first["source"]["sha256"]
    )
    state = read_account_snapshots(live.paper.path, "frequency")
    assert all(x["inputs"]["nav"] is None for x in state["snapshots"])
    source["last"] = date(2025, 3, 4)
    clock[0] = clock[0].replace(hour=21)
    late = live.refresh()
    assert all(x["version"] == 2 for x in late["daily_supervision"]["strategy"])
    assert all(
        x["result"]["buy_status"] == "executed" for x in late["daily_supervision"]["strategy"]
    )
    source["last"] = date(2025, 3, 5)
    clock[0] += timedelta(days=1)
    report = live.refresh()
    items = [
        x
        for x in report["daily_supervision"]["strategy"] + report["daily_supervision"]["shadow"]
        if x["result"]["valuation_date"] == "2025-03-05"
    ]
    assert len(items) == 4
    assert all("event_coverage_unknown" in x["result"]["reasons"] for x in items)
    assert all(x["result"]["final_profit_exact"] is None for x in items)
    assert all(x["result"]["provisional_price_direction"] != "unknown" for x in items)
    assert all(len(a["orders"]) <= 2 for a in report["accounts"])
    assert all(len(a["orders"]) == 1 for a in report["shadow"]["accounts"])


def test_daily_failure_isolated_and_persisted(rig, monkeypatch):
    import sqlite3

    import fund_research.daily_supervision as daily

    live, _, _ = rig
    live.settings = live.settings.model_copy(update={"daily_supervision_enabled": True})
    live.cycle()
    original = daily.refresh
    calls = []

    def fail_one(store, account_id, buy_id, *args, **kwargs):
        calls.append(buy_id)
        if len(calls) == 1:
            raise ValueError("synthetic batch failure")
        return original(store, account_id, buy_id, *args, **kwargs)

    monkeypatch.setattr(daily, "refresh", fail_one)
    report = live.refresh()
    assert len(report["daily_supervision"]["strategy"]) == 1
    assert len(report["daily_supervision"]["errors"]) == 1
    assert "synthetic batch failure" in report["daily_supervision"]["errors"][0]["error"]
    with sqlite3.connect(live.paper.path) as db:
        assert db.execute("SELECT count(*) FROM daily_supervision_failures").fetchone()[0] == 1


def test_daily_supervision_rejects_modified_market_snapshot(rig, monkeypatch):
    live, _, _ = rig
    live.settings = live.settings.model_copy(update={"daily_supervision_enabled": True})
    live.cycle()
    fetch = live._fetch

    def tamper():
        path, history = fetch()
        path.write_bytes(b"altered")
        return path, history

    monkeypatch.setattr(live, "_fetch", tamper)
    report = live.refresh()
    assert not report["daily_supervision"]["strategy"]
    assert any("snapshot mismatch" in e["error"] for e in report["daily_supervision"]["errors"])


def test_daily_report_selects_newest_version_at_same_capture_time(rig, monkeypatch):
    import hashlib
    from datetime import date, timedelta
    from pathlib import Path

    from fund_research.daily_supervision import read_account_snapshots

    live, clock, market = rig
    live.settings = live.settings.model_copy(update={"daily_supervision_enabled": True})
    live.cycle()
    clock[0] += timedelta(days=2)
    market["last"] = date(2025, 3, 5)
    first = live.refresh()
    first_records = first["daily_supervision"]["strategy"]
    assert len(first_records) == 2
    fetch = live.fetcher

    def changed(code):
        frame = fetch(code)
        frame.loc[frame.index[-1], "unit_nav"] += 0.25
        return frame

    live.fetcher = changed
    second = live.refresh()
    records = second["daily_supervision"]["strategy"]
    assert len(records) == 2
    assert all(item["version"] == 2 for item in records)
    assert all(item["captured_at"] == first_records[0]["captured_at"] for item in records)
    assert all(
        hashlib.sha256(Path(item["source"]["path"]).read_bytes()).hexdigest()
        == item["source"]["sha256"]
        for item in records
    )
    assert all(item["source"]["sha256"] != first_records[0]["source"]["sha256"] for item in records)
    snapshots = read_account_snapshots(live.paper.path, "frequency")["snapshots"]
    assert len(snapshots) == 4
    assert all(item["result"]["nav"]["nav"] == "1.49" for item in records)
    import copy

    import fund_research.daily_supervision as daily

    original = daily.read_account_snapshots
    for conflict_kind in ("date", "version"):

        def conflicting(path, account_id):
            data = original(path, account_id)
            if account_id == "frequency":
                duplicate = copy.deepcopy(data["snapshots"][-1])
                if conflict_kind == "date":
                    duplicate["result"]["valuation_date"] = "2025-03-04"
                else:
                    duplicate["result"]["final_profit_exact"] = "999"
                data["snapshots"].append(duplicate)
            return data

        monkeypatch.setattr(daily, "read_account_snapshots", conflicting)
        invalid = live._daily_supervision_report()
        if conflict_kind == "date":
            assert not invalid["errors"]
        else:
            assert any("conflicting supervision" in error["error"] for error in invalid["errors"])
        monkeypatch.setattr(daily, "read_account_snapshots", original)


def test_daily_supervision_cross_midnight_late_nav(rig):
    from datetime import date, timedelta

    from fund_research.daily_supervision import read_account_snapshots

    live, clock, market = rig
    live.settings = live.settings.model_copy(update={"daily_supervision_enabled": True})
    live.cycle()
    clock[0] += timedelta(days=1)
    first = live.refresh()
    assert all(
        item["result"]["valuation_date"] == "2025-03-04"
        for item in first["daily_supervision"]["strategy"]
    )
    assert all(
        item["result"]["buy_status"] == "pending" for item in first["daily_supervision"]["strategy"]
    )
    clock[0] += timedelta(days=1)
    market["last"] = date(2025, 3, 4)
    report = live.refresh()
    rows = report["daily_supervision"]["strategy"]
    yesterday = [item for item in rows if item["result"]["valuation_date"] == "2025-03-04"]
    today = [item for item in rows if item["result"]["valuation_date"] == "2025-03-05"]
    assert len(yesterday) == len(today) == 2
    assert all(item["version"] == 2 and item["result"]["nav"] is not None for item in yesterday)
    assert all(item["captured_at"].startswith("2025-03-05") for item in yesterday)
    assert all(item["result"]["nav"]["observed_at"].startswith("2025-03-05") for item in yesterday)
    assert all(item["result"]["nav"] is None for item in today)
    before = read_account_snapshots(live.paper.path, "frequency")["snapshots"]
    live.refresh()
    after = read_account_snapshots(live.paper.path, "frequency")["snapshots"]
    assert len(after) == len(before)


def test_historical_nav_observation_and_source_corrections_are_versioned(rig):
    from datetime import date, timedelta

    from fund_research.daily_supervision import read_account_snapshots

    live, clock, market = rig
    live.settings = live.settings.model_copy(update={"daily_supervision_enabled": True})
    live.cycle()
    clock[0] += timedelta(days=2)
    market["last"] = date(2025, 3, 4)
    fetch = live.fetcher
    phase = ["early"]

    def observed(code):
        frame = fetch(code)
        if phase[0] == "early":
            frame.loc[frame["nav_date"].dt.date == date(2025, 3, 4), "observed_at"] = (
                "2025-03-04T06:00:00+00:00"
            )
        if phase[0] == "source_changed":
            frame["source"] = "corrected fixture source"
        return frame

    live.fetcher = observed
    live.refresh()
    initial = [
        x
        for x in read_account_snapshots(live.paper.path, "frequency")["snapshots"]
        if x["result"]["valuation_date"] == "2025-03-04"
    ]
    assert len(initial) == 2
    assert all(x["inputs"]["nav"]["observed_at"].startswith("2025-03-04") for x in initial)
    clock[0] += timedelta(minutes=1)
    phase[0] = "late"
    live.refresh()
    later = [
        x
        for x in read_account_snapshots(live.paper.path, "frequency")["snapshots"]
        if x["result"]["valuation_date"] == "2025-03-04"
    ]
    assert len(later) == 4
    assert all(
        x["inputs"]["nav"]["observed_at"].startswith("2025-03-05")
        for x in later
        if x["version"] == 2
    )
    clock[0] += timedelta(minutes=1)
    phase[0] = "source_changed"
    live.refresh()
    corrected = [
        x
        for x in read_account_snapshots(live.paper.path, "frequency")["snapshots"]
        if x["result"]["valuation_date"] == "2025-03-04"
    ]
    assert len(corrected) == 6
    assert all(
        x["inputs"]["nav"]["source"] == "corrected fixture source"
        for x in corrected
        if x["version"] == 3
    )
    assert {x["inputs"]["source"]["sha256"] for x in corrected if x["version"] == 2} != {
        x["inputs"]["source"]["sha256"] for x in corrected if x["version"] == 3
    }
