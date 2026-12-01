"""使用临时合成周期检查影子配置冻结、刷新边界与隔离。"""

import pytest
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

    from live_proof_fixtures import add_proven_forecast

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
        add_proven_forecast(live, clock, cycle, ForecastInput.model_validate(request))
    report = live.apply_sentiment(method.method_id)
    scenarios = [x for x in report["shadow"]["scenarios"] if x["account_id"] == "sentiment"]
    assert len(scenarios) == 2
    assert all(x["status"] == "submitted" for x in scenarios)
    again = live.apply_sentiment(method.method_id)
    assert len(again["shadow"]["accounts"]) == 4


def test_missing_advice_freeze_blocks_new_sentiment_shadow(rig):
    import sqlite3

    from test_live_partial_apply import prepare

    from fund_research import sentiment_advice_freeze as freezes

    live, _, _ = rig
    codes = list(live.funds)
    live.settings = live.settings.model_copy(
        update={
            "shadow_enabled": True,
            "shadow_buy_amounts": {code: "100" for code in codes},
            "shadow_buy_sources": {code: "fixture" for code in codes},
        }
    )
    live, _, _, method, add = prepare(rig)
    code = codes[0]
    add(code)
    original = live._run_shadow
    live._run_shadow = lambda *args, **kwargs: None
    live.apply_sentiment(method.method_id, code)
    live._run_shadow = original
    (live.ledger.root / f"{freezes._EVENTS}.jsonl").unlink()
    report = live.apply_sentiment(method.method_id, code)
    scenario = next(s for s in report["shadow"]["scenarios"] if s["account_id"] == "sentiment")
    assert scenario["status"] == "dependency_verification_pending"
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        assert (
            db.execute(
                "SELECT COUNT(*) FROM requests WHERE account=?", (scenario["id"],)
            ).fetchone()[0]
            == 0
        )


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
    statuses = [row["status"] for row in report["shadow"]["scenarios"]]
    assert statuses.count("submitted") == 1
    assert statuses.count("expired_unsubmitted") == 1
    assert len(report["shadow"]["accounts"]) == 1
    assert len(report["shadow"]["accounts"][0]["orders"]) == 1
    again = live.refresh()
    assert [row["status"] for row in again["shadow"]["scenarios"]] == statuses
    assert len(again["shadow"]["accounts"][0]["orders"]) == 1


def test_expired_shadow_diagnostics_preserve_preparation_and_deadline(rig, monkeypatch):
    import json
    import sqlite3
    from datetime import datetime, timedelta

    import pytest

    import fund_research.shadow_advice as adapter
    from fund_research.shadow import ShadowStore, scenario_identity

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
    monkeypatch.setattr(adapter, "prepare", lambda *a, **kw: (_ for _ in ()).throw(Interrupted()))
    with pytest.raises(Interrupted):
        live.cycle()
    cycle = json.loads((live.root / "cycle-latest.json").read_bytes())
    with live.paper._connect() as db:
        state = live.paper._load(db, "frequency")
    intents = [a["intent"] for a in state["advices"] if a["intent"]["action"] in ("buy", "sell")]
    assert len(intents) == 2
    store = ShadowStore(live.root / "shadow.sqlite3", clock=live.clock)
    ids = [
        scenario_identity("frequency", x["request_id"], cycle["shadow_config"]["version"])
        for x in intents
    ]
    with sqlite3.connect(store.path) as db:
        db.execute(
            "CREATE TABLE shadow_advice (id TEXT PRIMARY KEY, payload TEXT NOT NULL, status TEXT NOT NULL, detail TEXT, updated_at TEXT NOT NULL)"
        )
        db.execute(
            "INSERT INTO shadow_advice VALUES (?, '{}', 'prepared', NULL, 'fixture')", (ids[0],)
        )
    clock[0] = datetime.fromisoformat(cycle["deadline"])
    live._record_expired_shadow_advice()
    with sqlite3.connect(store.path) as db:
        assert (
            db.execute(
                "SELECT count(*) FROM sqlite_master WHERE name='shadow_live_status'"
            ).fetchone()[0]
            == 0
        )
    clock[0] += timedelta(microseconds=1)
    live._record_expired_shadow_advice()
    live._record_expired_shadow_advice()
    with sqlite3.connect(store.path) as db:
        rows = db.execute(
            "SELECT id, status, detail FROM shadow_live_status ORDER BY id"
        ).fetchall()
        assert len(rows) == 2 and all(row[1] == "expired_unsubmitted" for row in rows)
        assert any("prepared" in row[2] for row in rows)
        assert any("no shadow preparation before deadline" in row[2] for row in rows)
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM scenarios").fetchone()[0] == 0


def test_old_cycle_diagnostics_survive_switch_interruption(rig, monkeypatch):
    import json
    import sqlite3
    from datetime import date, timedelta

    import pytest

    import fund_research.shadow_advice as adapter

    class Interrupted(BaseException):
        pass

    live, clock, source = rig
    codes = list(live.funds)
    live.settings = live.settings.model_copy(
        update={
            "shadow_enabled": True,
            "shadow_buy_amounts": {code: "100" for code in codes},
            "shadow_buy_sources": {code: "fixture" for code in codes},
        }
    )
    original_prepare = adapter.prepare
    monkeypatch.setattr(adapter, "prepare", lambda *a, **kw: (_ for _ in ()).throw(Interrupted()))
    with pytest.raises(Interrupted):
        live.cycle()
    monkeypatch.setattr(adapter, "prepare", original_prepare)
    cycle_path = live.root / "cycle-latest.json"
    old = cycle_path.read_bytes()
    assert json.loads(old)["baseline_status"] == "ready"
    clock[0] += timedelta(days=1)
    source["last"] = date(2025, 3, 4)
    original_fetch = live._fetch
    monkeypatch.setattr(
        live, "_fetch", lambda: (_ for _ in ()).throw(RuntimeError("interrupted after diagnostics"))
    )
    with pytest.raises(RuntimeError, match="interrupted after diagnostics"):
        live.cycle()
    assert cycle_path.read_bytes() == old
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        before = db.execute(
            "SELECT id, status, detail FROM shadow_live_status ORDER BY id"
        ).fetchall()
        assert len(before) == 2 and all(row[1] == "expired_unsubmitted" for row in before)
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 0
    monkeypatch.setattr(live, "_fetch", original_fetch)
    live.cycle()
    assert json.loads(cycle_path.read_bytes())["target_nav_date"] == "2025-03-05"
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        for identity, status, detail in before:
            assert db.execute(
                "SELECT status, detail FROM shadow_live_status WHERE id=?", (identity,)
            ).fetchone() == (status, detail)


def test_cycle_switch_rejects_unexpired_previous(rig, monkeypatch):
    import json
    from datetime import timedelta

    import pytest

    import fund_research.live as live_module

    live, clock, _ = rig
    live.cycle()
    path = live.root / "cycle-latest.json"
    old = json.loads(path.read_bytes())
    old["deadline"] = (clock[0] + timedelta(days=1)).isoformat()
    path.write_text(json.dumps(old))
    before = path.read_bytes()
    base = clock[0].date()
    monkeypatch.setattr(live_module, "valuation_dates", lambda *_: (base, base + timedelta(days=2)))
    with pytest.raises(ValueError, match="尚未超过截止"):
        live.cycle()
    assert path.read_bytes() == before


@pytest.mark.parametrize("config", [None, {}, {"enabled": None}])
def test_strict_expired_diagnostics_reject_unknown_frozen_config(rig, config):
    import json
    from datetime import timedelta

    import pytest

    live, clock, _ = rig
    live.cycle()
    path = live.root / "cycle-latest.json"
    cycle = json.loads(path.read_bytes())
    if config is None:
        cycle.pop("shadow_config")
    else:
        cycle["shadow_config"] = config
    path.write_text(json.dumps(cycle))
    clock[0] += timedelta(days=1)
    with pytest.raises(ValueError, match="影子配置无法核验"):
        live._record_expired_shadow_advice(strict=True)


def test_pre_shadow_manifest_without_advice_can_roll_over(rig):
    import json
    from datetime import timedelta

    live, clock, _ = rig
    live.initialize()
    cycle = dict(
        generated_at=clock[0].isoformat(),
        target_nav_date="2025-03-04",
        base_nav_date="2025-03-03",
        snapshot="old-market.csv",
        frequency_method_id="legacy",
        deadline=clock[0].isoformat(),
        bootstrap=True,
        sentiment_status="awaiting_codex_forecasts",
    )
    path = live.root / "cycle-latest.json"
    path.write_text(json.dumps(cycle))
    clock[0] += timedelta(days=1)
    live._record_expired_shadow_advice(strict=True)
    assert json.loads(path.read_bytes()) == cycle
    assert not (live.root / "shadow.sqlite3").exists()
    live.paper.record_advice_batch(
        "sentiment",
        [
            dict(
                request_id="old-sell",
                fund_code="000002",
                prediction_id="old-prediction",
                execution_date=cycle["target_nav_date"],
                deadline=cycle["deadline"],
                probability=0.2,
                action="sell",
            )
        ],
    )
    with pytest.raises(ValueError, match="旧周期含有买卖建议"):
        live._record_expired_shadow_advice(strict=True)
    assert json.loads(path.read_bytes()) == cycle
    assert not (live.root / "shadow.sqlite3").exists()


def test_registered_manifest_cannot_be_downgraded_to_pre_shadow_shape(rig):
    import json
    from datetime import timedelta

    live, clock, _ = rig
    live.cycle()
    path = live.root / "cycle-latest.json"
    cycle = json.loads(path.read_bytes())
    keys = (
        "generated_at",
        "target_nav_date",
        "base_nav_date",
        "snapshot",
        "frequency_method_id",
        "deadline",
        "bootstrap",
        "sentiment_status",
    )
    path.write_text(json.dumps({k: cycle[k] for k in keys}))
    clock[0] += timedelta(days=1)
    with pytest.raises(ValueError, match="缺少登记标记"):
        live._record_expired_shadow_advice(strict=True)


def test_strict_expired_diagnostics_reject_clock_rollback(rig):
    import pytest

    live, _, _ = rig
    live.cycle()
    with pytest.raises(ValueError, match="尚未超过截止"):
        live._record_expired_shadow_advice(strict=True)


@pytest.mark.parametrize("field", ["account_id", "fund_code", "frozen_config"])
@pytest.mark.parametrize("status", ["submitted", "expired_unsubmitted", "unknown"])
def test_existing_shadow_diagnostic_identity_mismatch_is_not_overwritten(rig, field, status):
    import sqlite3
    from datetime import timedelta

    import pytest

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
    path = live.root / "shadow.sqlite3"
    with sqlite3.connect(path) as db:
        identity = db.execute("SELECT id FROM shadow_live_status LIMIT 1").fetchone()[0]
        value = "{}" if field == "frozen_config" else "wrong"
        db.execute("UPDATE shadow_live_status SET status=? WHERE id=?", (status, identity))
        db.execute(f"UPDATE shadow_live_status SET {field}=? WHERE id=?", (value, identity))
        before = db.execute("SELECT * FROM shadow_live_status ORDER BY id").fetchall()
    clock[0] += timedelta(days=1)
    with pytest.raises(ValueError, match="identity conflict"):
        live._record_expired_shadow_advice(strict=True)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT * FROM shadow_live_status ORDER BY id").fetchall() == before


def test_missing_shadow_database_remains_unknown_after_retry(rig, monkeypatch):
    from datetime import date, timedelta

    import fund_research.shadow_advice as adapter

    class Interrupted(BaseException):
        pass

    live, clock, source = rig
    codes = list(live.funds)
    live.settings = live.settings.model_copy(
        update={
            "shadow_enabled": True,
            "shadow_buy_amounts": {code: "100" for code in codes},
            "shadow_buy_sources": {code: "fixture" for code in codes},
        }
    )
    original_prepare = adapter.prepare
    monkeypatch.setattr(adapter, "prepare", lambda *a, **kw: (_ for _ in ()).throw(Interrupted()))
    with pytest.raises(Interrupted):
        live.cycle()
    path = live.root / "shadow.sqlite3"
    path.unlink()
    clock[0] += timedelta(days=1)
    original_append = live.ledger._append

    def interrupt_after_write(name, item):
        result = original_append(name, item)
        if name == "shadow_missing_diagnostics":
            raise OSError("interrupted after diagnostic write")
        return result

    monkeypatch.setattr(live.ledger, "_append", interrupt_after_write)
    with pytest.raises(OSError, match="interrupted after diagnostic write"):
        live._record_expired_shadow_advice(strict=True)
    assert not path.exists()
    monkeypatch.setattr(live.ledger, "_append", original_append)
    for _ in range(2):
        live._record_expired_shadow_advice()
        assert not path.exists()
        live._record_expired_shadow_advice(strict=True)
        assert not path.exists()
    report = live._shadow_report([])
    assert len(report["missing_database_diagnostics"]) == 1
    assert all(
        x["status"] == "unknown" for x in report["missing_database_diagnostics"][0]["intents"]
    )
    monkeypatch.setattr(adapter, "prepare", original_prepare)
    source["last"] = date(2025, 3, 4)
    report = live.cycle()
    assert path.exists()
    assert len(report["shadow"]["missing_database_diagnostics"]) == 1
    assert all(
        x["status"] == "unknown"
        for x in report["shadow"]["missing_database_diagnostics"][0]["intents"]
    )


def test_shadow_diagnostic_conflict_rolls_back_prior_updates(rig):
    import sqlite3
    from datetime import timedelta

    from fund_research.shadow import scenario_identity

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
    with live.paper._connect() as db:
        state = live.paper._load(db, "frequency")
    intents = [a["intent"] for a in state["advices"] if a["intent"]["action"] in ("buy", "sell")]
    assert len(intents) == 2
    ids = [
        scenario_identity("frequency", item["request_id"], live.settings.shadow_version)
        for item in intents
    ]
    path = live.root / "shadow.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM requests WHERE account IN (?, ?)", ids)
        db.execute(
            "UPDATE shadow_advice SET status='prepared', detail='first' WHERE id=?", (ids[0],)
        )
        db.execute(
            "UPDATE shadow_live_status SET status='prepared', detail='first' WHERE id=?", (ids[0],)
        )
        db.execute("UPDATE shadow_live_status SET fund_code='wrong' WHERE id=?", (ids[1],))
        before = db.execute("SELECT * FROM shadow_live_status ORDER BY id").fetchall()
    clock[0] += timedelta(days=1)
    with pytest.raises(ValueError, match="identity conflict"):
        live._record_expired_shadow_advice(strict=True)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT * FROM shadow_live_status ORDER BY id").fetchall() == before


@pytest.mark.parametrize("change", ["delete", "replace"])
def test_shadow_database_changed_before_diagnostic_open_fails_closed(rig, monkeypatch, change):
    import os
    import shutil
    import sqlite3
    from datetime import timedelta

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
    path = live.root / "shadow.sqlite3"
    replacement = live.root / "replacement.sqlite3"
    shutil.copyfile(path, replacement)
    before = replacement.read_bytes()
    original = sqlite3.connect
    changed = []

    def interrupt(database, *args, **kwargs):
        if not changed and str(database).endswith("?mode=rw"):
            changed.append(True)
            if change == "delete":
                path.unlink()
            else:
                os.replace(replacement, path)
        return original(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", interrupt)
    clock[0] += timedelta(days=1)
    with pytest.raises((OSError, sqlite3.Error, ValueError)):
        live._record_expired_shadow_advice(strict=True)
    assert changed
    if change == "delete":
        assert not path.exists()
    else:
        assert path.read_bytes() == before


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
    clock[0] = clock[0].replace(hour=21)
    live._record_expired_shadow_advice()
    report = live._shadow_report(live._paper_history(history))
    missing = next(s for s in report["scenarios"] if s["fund_code"] == codes[1])
    assert missing["status"] == "expired_unsubmitted"
    assert "missing_sell_assumption" in missing["detail"]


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
    from pathlib import Path

    live, _, _ = rig
    live.settings = live.settings.model_copy(update={"daily_supervision_enabled": True})
    live.cycle()
    capture = live._capture_refresh_history

    def tamper():
        history, sources, failures, batch = capture()
        for source in sources.values():
            Path(source["path"]).write_bytes(b"altered")
        return history, sources, failures, batch

    monkeypatch.setattr(live, "_capture_refresh_history", tamper)
    report = live.refresh()
    assert not report["daily_supervision"]["strategy"]
    assert any(
        "snapshot hash mismatch" in e["error"] for e in report["daily_supervision"]["errors"]
    )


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

    original = daily._read_account_snapshots

    def conflicting(kind, path, account_id, **kwargs):
        data = original(kind, path, account_id, **kwargs)
        if kind == "buy" and account_id == "frequency":
            duplicate = copy.deepcopy(data["snapshots"][-1])
            duplicate["result"]["final_profit_exact"] = "999"
            data["snapshots"].append(duplicate)
        return data

    monkeypatch.setattr(daily, "_read_account_snapshots", conflicting)
    invalid = live._daily_supervision_report()
    assert any("conflicting supervision" in error["error"] for error in invalid["errors"])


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
    clock[0] += timedelta(days=1)
    market["last"] = date(2025, 3, 4)
    fetch = live.fetcher
    phase = ["early"]

    def observed(code):
        frame = fetch(code)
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
    clock[0] += timedelta(days=1)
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


def test_shadow_sell_daily_late_nav_payment_and_identity_isolation(rig):
    import json
    import sqlite3
    from datetime import date, timedelta

    live, clock, market = rig
    codes = list(live.funds)
    fetch = live.fetcher

    def falling(code):
        frame = fetch(code)
        frame["unit_nav"] = list(reversed(frame["unit_nav"].tolist()))
        return frame

    live.fetcher = falling
    policies = {
        c: dict(
            units="10",
            holding_days=10,
            cost_basis="units_times_latest_nav",
            assumption_source="fixture",
            nav_source="fixture",
        )
        for c in codes
    }
    live.settings = live.settings.model_copy(
        update={
            "daily_supervision_enabled": True,
            "shadow_enabled": True,
            "shadow_buy_amounts": {c: "100" for c in codes},
            "shadow_buy_sources": {c: "fixture" for c in codes},
            "shadow_sell_policies": policies,
        }
    )
    cycle = live.cycle()
    assert len(cycle["shadow"]["accounts"]) == 2
    ids = {a["account_id"] for a in cycle["shadow"]["accounts"]}
    clock[0] += timedelta(days=1)
    missing = live.refresh()
    today = [
        x
        for x in missing["daily_supervision"]["shadow_sell"]
        if x["result"]["valuation_date"] == "2025-03-04"
    ]
    assert len(today) == 2
    assert all(
        x["execution_status"] == "pending"
        and x["result"]["provisional_price_direction"] == "unknown"
        for x in today
    )
    clock[0] += timedelta(days=1)
    market["last"] = date(2025, 3, 4)
    delayed = live.refresh()
    historic = [
        x
        for x in delayed["daily_supervision"]["shadow_sell"]
        if x["result"]["valuation_date"] == "2025-03-04"
    ]
    assert len(historic) == 2
    assert all(x["captured_at"].startswith("2025-03-05") for x in historic)
    assert all(x["result"]["final_profit_exact"] is None for x in historic)
    assert all(x["execution_status"] == "awaiting_payment" for x in historic)
    clock[0] += timedelta(days=1)
    market["last"] = date(2025, 3, 5)
    paid = live.refresh()
    assert {a["account_id"] for a in paid["shadow"]["accounts"]} == ids
    assert all(a["orders"][0]["status"] == "paid" for a in paid["shadow"]["accounts"])
    assert all(len(a["orders"]) == 1 for a in paid["shadow"]["accounts"])
    assert all(
        x["result"]["final_profit_exact"] is None for x in paid["daily_supervision"]["shadow_sell"]
    )
    broken = next(iter(ids))
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        payload = json.loads(
            db.execute("SELECT payload FROM scenarios WHERE id=?", (broken,)).fetchone()[0]
        )
        payload["initial"]["cost"] = "999"
        db.execute("UPDATE scenarios SET payload=? WHERE id=?", (json.dumps(payload), broken))
    clock[0] += timedelta(minutes=1)
    isolated = live.refresh()
    assert any(
        e.get("kind") == "shadow_sell" and e["account_id"] == broken
        for e in isolated["daily_supervision"]["errors"]
    )
    assert any(
        x["account_id"] != broken and x["captured_at"].startswith("2025-03-06")
        for x in isolated["daily_supervision"]["shadow_sell"]
    )


def test_shadow_sell_initial_holding_without_order_is_awaiting(rig, monkeypatch):
    from datetime import timedelta

    from fund_research.paper import PaperStore

    live, clock, _ = rig
    codes = list(live.funds)
    fetch = live.fetcher

    def falling(code):
        frame = fetch(code)
        frame["unit_nav"] = list(reversed(frame["unit_nav"].tolist()))
        return frame

    live.fetcher = falling
    policies = {
        c: dict(
            units="10",
            holding_days=10,
            cost_basis="units_times_latest_nav",
            assumption_source="fixture",
            nav_source="fixture",
        )
        for c in codes
    }
    live.settings = live.settings.model_copy(
        update={
            "daily_supervision_enabled": True,
            "shadow_enabled": True,
            "shadow_buy_amounts": {c: "100" for c in codes},
            "shadow_buy_sources": {c: "fixture" for c in codes},
            "shadow_sell_policies": policies,
        }
    )
    original = PaperStore.record_advice_batch

    def interrupted(store, account_id, intents):
        if str(account_id).startswith("shadow-"):
            raise RuntimeError("after initial holding")
        return original(store, account_id, intents)

    monkeypatch.setattr(PaperStore, "record_advice_batch", interrupted)
    live.cycle()
    monkeypatch.setattr(PaperStore, "record_advice_batch", original)
    clock[0] += timedelta(days=1)
    report = live.refresh()
    observations = report["daily_supervision"]["shadow_sell"]
    assert observations
    assert all(x["execution_status"] == "awaiting_order" for x in observations)
    assert all(not a["orders"] for a in report["shadow"]["accounts"])


@pytest.mark.parametrize("tamper", ["scenario", "request", "verified"])
def test_shadow_sell_guard_blocks_pre_write_identity_races(tmp_path, rig, monkeypatch, tamper):
    import json
    import sqlite3
    import threading
    from datetime import timedelta

    import fund_research.shadow_sell_supervision as sell
    from fund_research.daily_supervision import _read_account_snapshots

    live, clock, _ = rig
    codes = list(live.funds)
    fetch = live.fetcher

    def falling(code):
        frame = fetch(code)
        frame["unit_nav"] = list(reversed(frame["unit_nav"].tolist()))
        return frame

    live.fetcher = falling
    policies = {
        c: dict(
            units="10",
            holding_days=10,
            cost_basis="units_times_latest_nav",
            assumption_source="fixture",
            nav_source="fixture",
        )
        for c in codes
    }
    live.settings = live.settings.model_copy(
        update={
            "daily_supervision_enabled": True,
            "shadow_enabled": True,
            "shadow_buy_amounts": {c: "100" for c in codes},
            "shadow_buy_sources": {c: "fixture" for c in codes},
            "shadow_sell_policies": policies,
        }
    )
    cycle = live.cycle()
    targets = [a["account_id"] for a in cycle["shadow"]["accounts"]]
    target = targets[0]
    original = sell.refresh
    entered, release = threading.Event(), threading.Event()
    results, errors = [], []

    def delayed(store, account_id, *a, **kw):
        if account_id == target and not entered.is_set():
            entered.set()
            assert release.wait(5)
        return original(store, account_id, *a, **kw)

    monkeypatch.setattr(sell, "refresh", delayed)
    clock[0] += timedelta(days=1)

    def run():
        try:
            results.append(live.refresh())
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=run)
    worker.start()
    try:
        assert entered.wait(5)
        with sqlite3.connect(live.root / "shadow.sqlite3") as db:
            if tamper == "scenario":
                row = db.execute("SELECT payload FROM scenarios WHERE id=?", (target,)).fetchone()
                changed = json.loads(row[0])
                changed["initial"]["cost"] = "999"
                db.execute(
                    "UPDATE scenarios SET payload=? WHERE id=?", (json.dumps(changed), target)
                )
            elif tamper == "request":
                row = db.execute(
                    "SELECT payload FROM requests WHERE account=?", (target,)
                ).fetchone()
                changed = json.loads(row[0])
                changed["units"] = "999"
                db.execute(
                    "UPDATE requests SET payload=? WHERE account=?", (json.dumps(changed), target)
                )
            else:
                db.execute(
                    "UPDATE shadow_advice_verified SET proof=? WHERE id=?", ("changed", target)
                )
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive() and not errors
    assert any(
        e.get("kind") == "shadow_sell" and e["account_id"] == target
        for e in results[0]["daily_supervision"]["errors"]
    )
    assert (
        _read_account_snapshots("shadow_sell", live.root / "shadow.sqlite3", target)["snapshots"]
        == []
    )
    other = next(x for x in targets if x != target)
    saved = _read_account_snapshots("shadow_sell", live.root / "shadow.sqlite3", other)["snapshots"]
    assert saved and saved[0]["inputs"]["guard_identity"]["scenario_id"] == other
    assert all(len(a["orders"]) == 1 for a in results[0]["shadow"]["accounts"])


@pytest.mark.parametrize("mode", ["buy", "sell"])
@pytest.mark.parametrize("tamper", ["result", "inputs", "method", "guard", "malformed"])
def test_daily_report_quarantines_tampered_batch(rig, mode, tamper):
    import json
    import sqlite3
    from datetime import date, timedelta

    live, clock, market = rig
    codes = list(live.funds)
    updates = {"daily_supervision_enabled": True}
    if mode == "sell":
        fetch = live.fetcher

        def falling(code):
            frame = fetch(code)
            frame["unit_nav"] = list(reversed(frame["unit_nav"].tolist()))
            return frame

        live.fetcher = falling
        updates.update(
            shadow_enabled=True,
            shadow_buy_amounts={c: "100" for c in codes},
            shadow_buy_sources={c: "fixture" for c in codes},
            shadow_sell_policies={
                c: dict(
                    units="10",
                    holding_days=10,
                    cost_basis="units_times_latest_nav",
                    assumption_source="fixture",
                    nav_source="fixture",
                )
                for c in codes
            },
        )
    live.settings = live.settings.model_copy(update=updates)
    live.cycle()
    clock[0] += timedelta(days=2)
    market["last"] = date(2025, 3, 5)
    before = live.refresh()
    section = "strategy" if mode == "buy" else "shadow_sell"
    assert len(before["daily_supervision"][section]) == 2
    assert all(x["verified"] for x in before["daily_supervision"][section])
    path = live.paper.path if mode == "buy" else live.root / "shadow.sqlite3"
    table = "daily_supervision" if mode == "buy" else "shadow_sell_supervision"
    identity_key = "buy_order_id" if mode == "buy" else "initial_holding_id"
    chosen = before["daily_supervision"][section][0]
    identity = chosen["result"][identity_key]
    account = chosen["account_id"]
    with sqlite3.connect(path) as db:
        row = db.execute(
            f"SELECT rowid, input_json, result_json FROM {table} WHERE account_id=? AND {identity_key}=? ORDER BY rowid DESC LIMIT 1",
            (account, identity),
        ).fetchone()
        rowid, raw_inputs, raw_result = row
        inputs, result = json.loads(raw_inputs), json.loads(raw_result)
        if tamper == "result":
            result["provisional_price_direction"] = (
                "positive" if result["provisional_price_direction"] != "positive" else "negative"
            )
        elif tamper == "inputs":
            inputs["source"]["sha256"] = "0" * 64
        elif tamper == "guard":
            inputs["guard_identity"] = {
                "algorithm": "sha256-canonical-json-v1",
                "scenario_id": account,
                "initial_holding_id": identity,
                "sha256": "f" * 64,
            }
        if tamper == "method":
            db.execute(f"UPDATE {table} SET method_sha256=? WHERE rowid=?", ("0" * 64, rowid))
        elif tamper == "malformed":
            db.execute(f"UPDATE {table} SET result_json=? WHERE rowid=?", ("{broken", rowid))
        else:
            db.execute(
                f"UPDATE {table} SET input_json=?, result_json=? WHERE rowid=?",
                (json.dumps(inputs), json.dumps(result), rowid),
            )
    report = live._daily_supervision_report()
    items = report[section]
    assert len(items) == 2
    invalid = next(x for x in items if x["result"][identity_key] == identity)
    valid = next(x for x in items if x["result"][identity_key] != identity)
    assert not invalid["verified"] and invalid["result"]["provisional_price_direction"] == "unknown"
    assert invalid["result"]["final_profit_exact"] is None
    assert valid["verified"]
    assert any(e.get(identity_key) == identity for e in report["errors"])


@pytest.mark.parametrize("mode", ["buy", "sell"])
@pytest.mark.parametrize("failure", ["modified", "missing", "legacy"])
def test_daily_report_revalidates_source_independently(rig, tmp_path, mode, failure):
    import hashlib
    import json
    import sqlite3
    from datetime import date, timedelta
    from pathlib import Path

    from fund_research import daily_supervision as daily
    from fund_research import shadow_sell_supervision as sell
    from fund_research.shadow import ShadowStore

    live, clock, market = rig
    codes = list(live.funds)
    updates = {"daily_supervision_enabled": True}
    if mode == "sell":
        fetch = live.fetcher

        def falling(code):
            frame = fetch(code)
            frame["unit_nav"] = list(reversed(frame["unit_nav"].tolist()))
            return frame

        live.fetcher = falling
        updates.update(
            shadow_enabled=True,
            shadow_buy_amounts={c: "100" for c in codes},
            shadow_buy_sources={c: "fixture" for c in codes},
            shadow_sell_policies={
                c: dict(
                    units="10",
                    holding_days=10,
                    cost_basis="units_times_latest_nav",
                    assumption_source="fixture",
                    nav_source="fixture",
                )
                for c in codes
            },
        )
    live.settings = live.settings.model_copy(update=updates)
    live.cycle()
    clock[0] += timedelta(days=2)
    market["last"] = date(2025, 3, 5)
    report = live.refresh()
    section = "strategy" if mode == "buy" else "shadow_sell"
    chosen = report["daily_supervision"][section][0]
    assert chosen["verified"] and chosen["source_status"] == "verified"
    identity_key = "buy_order_id" if mode == "buy" else "initial_holding_id"
    identity, account = chosen["result"][identity_key], chosen["account_id"]
    path = live.paper.path if mode == "buy" else live.root / "shadow.sqlite3"
    store = live.paper if mode == "buy" else ShadowStore(path, clock=live.clock).paper
    kind = "buy" if mode == "buy" else "shadow_sell"
    prior = next(
        x
        for x in daily._read_account_snapshots(kind, path, account)["snapshots"]
        if x["result"][identity_key] == identity
    )
    copied = tmp_path / f"independent-{mode}.csv"
    copied.write_bytes(Path(prior["inputs"]["source"]["path"]).read_bytes())
    source = {"path": str(copied), "sha256": hashlib.sha256(copied.read_bytes()).hexdigest()}
    clock[0] += timedelta(minutes=1)
    if mode == "buy":
        saved = daily.refresh(
            store,
            account,
            identity,
            prior["result"]["valuation_date"],
            prior["inputs"]["nav"],
            None,
            source=source,
        )
    else:
        guard = prior["inputs"]["guard_identity"]
        saved = sell.refresh(
            store,
            account,
            identity,
            prior["result"]["valuation_date"],
            prior["inputs"]["nav"],
            None,
            source=source,
            transaction_guard=lambda db, state: guard,
        )
    assert daily.verify_snapshot(kind, saved, account)["verified"]
    assert daily.verify_source(source) == "verified"
    if failure == "modified":
        copied.write_bytes(b"changed")
    elif failure == "missing":
        copied.unlink()
    else:
        inputs = saved["inputs"].copy()
        inputs.pop("source")
        comparable = saved["result"].copy()
        comparable.pop("snapshot_at")
        content = dict(**inputs, method_sha256=saved["method_sha256"], result=comparable)
        fingerprint = hashlib.sha256(daily._json(content).encode()).hexdigest()
        table = "daily_supervision" if mode == "buy" else "shadow_sell_supervision"
        with sqlite3.connect(path) as db:
            db.execute(
                f"UPDATE {table} SET input_json=?, fingerprint=? WHERE account_id=? AND {identity_key}=? AND valuation_date=? AND version=?",
                (
                    json.dumps(inputs),
                    fingerprint,
                    account,
                    identity,
                    saved["result"]["valuation_date"],
                    saved["version"],
                ),
            )
        legacy = dict(saved, inputs=inputs, fingerprint=fingerprint)
        assert daily.verify_snapshot(kind, legacy, account)["verified"]
    after = live._daily_supervision_report()[section]
    invalid = next(x for x in after if x["result"][identity_key] == identity)
    good = next(x for x in after if x["result"][identity_key] != identity)
    assert not invalid["verified"] and invalid["result"]["provisional_price_direction"] == "unknown"
    assert invalid["verification_error"] == (
        "source_hash_mismatch" if failure == "modified" else "source_unavailable"
    )
    assert good["verified"]


def test_shadow_order_status_is_separate_and_requires_request_identity(rig):
    import sqlite3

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
    report = live._shadow_report([])
    submitted = next(x for x in report["scenarios"] if x["status"] == "submitted")
    assert submitted["order_status"] == "pending"
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        db.execute("UPDATE requests SET order_id='wrong' WHERE account=?", (submitted["id"],))
    changed = next(x for x in live._shadow_report([])["scenarios"] if x["id"] == submitted["id"])
    assert changed["status"] == "submitted" and changed["order_status"] == "unknown"


def test_shadow_order_status_advances_from_real_paper_state(rig):
    from datetime import date, timedelta

    live, clock, market = rig
    codes = list(live.funds)
    live.settings = live.settings.model_copy(
        update={
            "shadow_enabled": True,
            "shadow_buy_amounts": {x: "100" for x in codes},
            "shadow_buy_sources": {x: "fixture" for x in codes},
        }
    )
    initial = live.cycle()
    assert {x["order_status"] for x in initial["shadow"]["scenarios"]} == {"pending"}
    clock[0] += timedelta(days=1)
    market["last"] = date(2025, 3, 4)
    executed = live.refresh()
    assert {x["order_status"] for x in executed["shadow"]["scenarios"]} == {"executed"}
    import json
    import sqlite3

    identity = executed["shadow"]["scenarios"][0]["id"]
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        original = db.execute("SELECT state FROM accounts WHERE id=?", (identity,)).fetchone()[0]
    for key, value in (("nav", "NaN"), ("nav", "999"), ("units", "-1"), ("fee", "-1")):
        state = json.loads(original)
        state["orders"][0][key] = value
        with sqlite3.connect(live.root / "shadow.sqlite3") as db:
            db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), identity))
        assert (
            next(x for x in live._shadow_report([])["scenarios"] if x["id"] == identity)[
                "order_status"
            ]
            == "unknown"
        )
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        db.execute("UPDATE accounts SET state=? WHERE id=?", (original, identity))
    clock[0] += timedelta(days=1)
    market["last"] = date(2025, 3, 5)
    confirmed = live.refresh()
    assert {x["order_status"] for x in confirmed["shadow"]["scenarios"]} == {"confirmed"}


def test_shadow_sell_status_advances_from_real_paper_state(rig):
    from datetime import date, timedelta

    live, clock, market = rig
    fetch = live.fetcher

    def falling(code):
        frame = fetch(code)
        frame["unit_nav"] = list(reversed(frame["unit_nav"].tolist()))
        return frame

    live.fetcher = falling
    codes = list(live.funds)
    policies = {
        c: dict(
            units="10",
            holding_days=10,
            cost_basis="units_times_latest_nav",
            assumption_source="fixture",
            nav_source="fixture",
        )
        for c in codes
    }
    live.settings = live.settings.model_copy(
        update={
            "shadow_enabled": True,
            "shadow_buy_amounts": {x: "100" for x in codes},
            "shadow_buy_sources": {x: "fixture" for x in codes},
            "shadow_sell_policies": policies,
        }
    )
    initial = live.cycle()
    assert {x["order_status"] for x in initial["shadow"]["scenarios"]} == {"pending"}
    import json
    import sqlite3

    scenario_id = initial["shadow"]["scenarios"][0]["id"]
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        original = db.execute(
            "SELECT payload FROM scenarios WHERE id=?", (scenario_id,)
        ).fetchone()[0]
        altered = json.loads(original)
        altered["initial"]["cost"] = "999"
        db.execute("UPDATE scenarios SET payload=? WHERE id=?", (json.dumps(altered), scenario_id))
    assert (
        next(x for x in live._shadow_report([])["scenarios"] if x["id"] == scenario_id)[
            "order_status"
        ]
        == "unknown"
    )
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        db.execute("UPDATE scenarios SET payload=? WHERE id=?", (original, scenario_id))
    clock[0] += timedelta(days=1)
    market["last"] = date(2025, 3, 4)
    executed = live.refresh()
    assert {x["order_status"] for x in executed["shadow"]["scenarios"]} == {"executed"}
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        saved_state = db.execute(
            "SELECT state FROM accounts WHERE id=?", (scenario_id,)
        ).fetchone()[0]
        damaged = json.loads(saved_state)
        damaged["lots"][0]["units"] = "1"
        db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(damaged), scenario_id))
    assert (
        next(x for x in live._shadow_report([])["scenarios"] if x["id"] == scenario_id)[
            "order_status"
        ]
        == "unknown"
    )
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        db.execute("UPDATE accounts SET state=? WHERE id=?", (saved_state, scenario_id))
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        original_state = db.execute(
            "SELECT state FROM accounts WHERE id=?", (scenario_id,)
        ).fetchone()[0]
        altered_state = json.loads(original_state)
        altered_state["orders"][0]["allocations"][0]["net_exact"] = "999"
        db.execute(
            "UPDATE accounts SET state=? WHERE id=?", (json.dumps(altered_state), scenario_id)
        )
    assert (
        next(x for x in live._shadow_report([])["scenarios"] if x["id"] == scenario_id)[
            "order_status"
        ]
        == "unknown"
    )
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        db.execute("UPDATE accounts SET state=? WHERE id=?", (original_state, scenario_id))
    clock[0] += timedelta(days=1)
    market["last"] = date(2025, 3, 5)
    confirmed = live.refresh()
    assert {x["order_status"] for x in confirmed["shadow"]["scenarios"]} == {"awaiting_payment"}
    clock[0] += timedelta(days=1)
    market["last"] = date(2025, 3, 6)
    paid = live.refresh()
    assert {x["order_status"] for x in paid["shadow"]["scenarios"]} == {"paid"}


def test_shadow_status_rejects_forged_state_and_sell_assumptions(rig):
    import json
    import sqlite3
    from datetime import timedelta

    live, clock, _ = rig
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
    identity = live._shadow_report([])["scenarios"][0]["id"]
    with sqlite3.connect(path) as db:
        original = db.execute("SELECT state FROM accounts WHERE id=?", (identity,)).fetchone()[0]
    for mutation in ("cross_side", "missing_execution", "future"):
        state = json.loads(original)
        order = state["orders"][0]
        if mutation == "cross_side":
            order["status"] = "paid"
        elif mutation == "missing_execution":
            order["status"] = "executed"
        else:
            order["submitted_at"] = (clock[0] + timedelta(days=1)).isoformat()
        with sqlite3.connect(path) as db:
            db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), identity))
        item = next(x for x in live._shadow_report([])["scenarios"] if x["id"] == identity)
        assert item["order_status"] == "unknown"
    with sqlite3.connect(path) as db:
        db.execute("UPDATE accounts SET state=? WHERE id=?", (original, identity))


def test_shadow_order_status_rejects_tampered_request_payload(rig):
    import json
    import sqlite3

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
    identity = live._shadow_report([])["scenarios"][0]["id"]
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        payload = json.loads(
            db.execute("SELECT payload FROM requests WHERE account=?", (identity,)).fetchone()[0]
        )
        payload["amount"] = "999"
        db.execute("UPDATE requests SET payload=? WHERE account=?", (json.dumps(payload), identity))
    item = next(x for x in live._shadow_report([])["scenarios"] if x["id"] == identity)
    assert item["order_status"] == "unknown"
