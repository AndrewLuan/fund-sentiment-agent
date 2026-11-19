"""用合成净值验证双账户共同批次、缺价、回滚和幂等恢复。"""

import json
import sqlite3
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_paired_daily import setup as setup

from fund_research import paired_portfolio_protocol as directories
from fund_research import provisional_comparison_registry as registry
from fund_research import provisional_paired_control as control
from fund_research import provisional_paired_daily as daily
from fund_research import provisional_paired_evaluation as evaluation
from fund_research import provisional_paired_refresh as refresh
from fund_research import provisional_paired_store as paired
from fund_research.paper import PaperStore


def _order(setup):
    live, clock, path, protocol, _, intent, prediction = setup
    frozen = daily.freeze_action(
        live,
        path,
        protocol_id=protocol["protocol_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    clock[0] += timedelta(seconds=1)
    daily.apply_decision(live, path, decision_id=frozen["decision_id"])
    return intent["request"].fund_code


def _capture(setup, day, unavailable=()):
    live, clock, *_ = setup
    clock[0] = datetime.fromisoformat(day).replace(
        hour=20, minute=30, tzinfo=ZoneInfo("Asia/Shanghai")
    )

    def fetch(code):
        if code in unavailable:
            raise ValueError("synthetic unavailable")
        dates = pd.bdate_range(end=clock[0].date(), periods=25)
        return pd.DataFrame(
            dict(
                fund_code=code,
                nav_date=dates,
                unit_nav=[1 + index * 0.01 for index in range(len(dates))],
                observed_at=clock[0].isoformat(),
                source="synthetic",
            )
        )

    live.fetcher = fetch
    return live._capture_refresh_history()[3]


def test_complete_shared_batch_and_idempotent_retry(setup):
    live, clock, path, *_ = setup
    code = _order(setup)
    batch = _capture(setup, "2026-05-19")
    result = refresh.refresh_paired(live, path, batch)
    assert result["created"] and result["coverage_complete"]
    assert set(result["accounts"]) == {"baseline", "candidate"}
    assert set(result["coverage"]) == set(live.funds)
    projection = evaluation.evaluate_paired_snapshots(
        identity=paired.inspect(path, clock=live.clock)["identity"],
        expected_dates=[result["valuation_date"]],
        observations=[
            {key: result[key] for key in ("valuation_date", "observed_at", "coverage", "accounts")}
        ],
        as_of=clock[0],
    )
    assert projection["points"][0]["status"] == "comparable"
    for state in result["accounts"].values():
        assert state["orders"][0]["status"] == "executed"
        assert state["orders"][0]["nav"] == result["coverage"][code]["nav"]
        assert state["orders"][0]["nav_observed_at"] == result["coverage"][code]["observed_at"]
        assert state["equity_curve"]
    later = refresh.refresh_paired(live, path, batch)
    assert later == {**result, "created": False}
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM paired_valuation_batches").fetchone()[0] == 1


@pytest.mark.parametrize("offset", [0, 1])
def test_protocol_observation_must_precede_initialization(setup, offset):
    live, _, path, protocol, *_ = setup
    receipt = datetime.fromisoformat(protocol["durability_receipt"]["observed_at"])
    started_at = (receipt - timedelta(microseconds=offset)).isoformat()
    with sqlite3.connect(path) as db:
        db.execute("UPDATE paired_initialization SET started_at = ?", (started_at,))
        raw = db.execute("SELECT payload FROM paired_initialization_observations").fetchone()[0]
        observation = json.loads(raw)
        observation["started_at"] = started_at
        observation["sha256"] = directories._digest(
            {key: value for key, value in observation.items() if key != "sha256"}
        )
        db.execute(
            "UPDATE paired_initialization_observations SET payload = ?", (json.dumps(observation),)
        )
    batch = _capture(setup, "2026-05-19")
    with pytest.raises(ValueError, match="protocol proof invalid"):
        refresh.refresh_paired(live, path, batch)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM paired_valuation_batches").fetchone()[0] == 0


def test_partial_missing_fund_keeps_order_pending_without_equity(setup):
    live, clock, path, *_ = setup
    code = _order(setup)
    batch = _capture(setup, "2026-05-19", unavailable={code})
    result = refresh.refresh_paired(live, path, batch)
    assert not result["coverage_complete"]
    assert result["coverage"][code]["status"] == "unavailable"
    for state in result["accounts"].values():
        assert state["orders"][0]["status"] == "pending"
        assert state["equity_curve"] == []
    batch = _capture(setup, "2026-05-20")
    result = refresh.refresh_paired(live, path, batch)
    for state in result["accounts"].values():
        assert state["orders"][0]["status"] == "confirmed"
        assert len(state["lots"]) == 1


def test_existing_buy_settles_after_model_or_method_becomes_unavailable(setup, monkeypatch):
    live, _, path, protocol, *_ = setup
    _order(setup)
    model_sha = protocol["protocol"]["candidate_model_sha256"]
    (live.root / "provisional-trade-models" / f"{model_sha}.bin").unlink()
    monkeypatch.setattr(registry, "_source_hash", lambda: "f" * 64)
    executed = refresh.refresh_paired(live, path, _capture(setup, "2026-05-19"))
    assert all(
        state["orders"][0]["status"] == "executed" for state in executed["accounts"].values()
    )
    confirmed = refresh.refresh_paired(live, path, _capture(setup, "2026-05-20"))
    assert all(
        state["orders"][0]["status"] == "confirmed" for state in confirmed["accounts"].values()
    )


def test_existing_buy_settles_when_configuration_disabled(setup):
    live, _, path, *_ = setup
    _order(setup)
    live.settings = live.settings.model_copy(update={"enabled": False})
    executed = refresh.refresh_paired(live, path, _capture(setup, "2026-05-19"))
    assert all(
        state["orders"][0]["status"] == "executed" for state in executed["accounts"].values()
    )
    confirmed = refresh.refresh_paired(live, path, _capture(setup, "2026-05-20"))
    assert all(
        state["orders"][0]["status"] == "confirmed" for state in confirmed["accounts"].values()
    )


def test_missing_control_binding_cannot_adopt_existing_store(setup):
    live, _, path, *_ = setup
    _order(setup)
    batch = _capture(setup, "2026-05-19")
    before = paired.inspect(path, clock=live.clock)["accounts"]
    (live.ledger.root / f"{control._BINDINGS}.jsonl").unlink()
    with pytest.raises(ValueError, match="paired control binding unavailable"):
        refresh.refresh_paired(live, path, batch)
    assert paired.inspect(path, clock=live.clock)["accounts"] == before
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM paired_valuation_batches").fetchone()[0] == 0
    assert not (live.ledger.root / f"{control._BINDINGS}.jsonl").exists()


def test_control_binding_failure_before_commit_rolls_back(setup, monkeypatch):
    live, _, path, *_ = setup
    _order(setup)
    batch = _capture(setup, "2026-05-19")
    before = paired.inspect(path, clock=live.clock)["accounts"]
    original = control.verify_controlled_binding
    calls = 0

    def changed(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ValueError("synthetic binding changed")
        return original(*args, **kwargs)

    monkeypatch.setattr(control, "verify_controlled_binding", changed)
    with pytest.raises(ValueError, match="synthetic binding changed"):
        refresh.refresh_paired(live, path, batch)
    assert calls == 2
    assert paired.inspect(path, clock=live.clock)["accounts"] == before
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM paired_valuation_batches").fetchone()[0] == 0


def test_partial_other_fund_advances_and_confirm_retry_once(setup):
    live, clock, path, *_ = setup
    code = _order(setup)
    missing = next(fund for fund in live.funds if fund != code)
    batch = _capture(setup, "2026-05-19", unavailable={missing})
    first = refresh.refresh_paired(live, path, batch)
    for state in first["accounts"].values():
        assert state["orders"][0]["status"] == "executed"
        assert state["equity_curve"] == []
    batch = _capture(setup, "2026-05-20", unavailable={missing})
    confirmed = refresh.refresh_paired(live, path, batch)
    assert refresh.refresh_paired(live, path, batch)["accounts"] == confirmed["accounts"]
    for state in confirmed["accounts"].values():
        assert state["orders"][0]["status"] == "confirmed"
        assert len(state["lots"]) == 1
        assert state["equity_curve"] == []


def test_interruption_after_advance_rolls_back_both_accounts(setup, monkeypatch):
    live, clock, path, *_ = setup
    _order(setup)
    batch = _capture(setup, "2026-05-19")
    before = paired.inspect(path, clock=live.clock)["accounts"]
    original = PaperStore._advance_tx

    def interrupted(store, *args, **kwargs):
        original(store, *args, **kwargs)
        raise OSError("synthetic interruption")

    monkeypatch.setattr(PaperStore, "_advance_tx", interrupted)
    with pytest.raises(OSError, match="synthetic interruption"):
        refresh.refresh_paired(live, path, batch)
    assert paired.inspect(path, clock=live.clock)["accounts"] == before
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM paired_valuation_batches").fetchone()[0] == 0
    monkeypatch.setattr(PaperStore, "_advance_tx", original)
    assert refresh.refresh_paired(live, path, batch)["created"]


def test_post_commit_sync_failure_recovers_without_replaying(setup, monkeypatch):
    live, clock, path, *_ = setup
    _order(setup)
    batch = _capture(setup, "2026-05-19")
    original = paired._sync_file_and_directory
    monkeypatch.setattr(
        paired,
        "_sync_file_and_directory",
        lambda path: (_ for _ in ()).throw(OSError("sync failed")),
    )
    with pytest.raises(OSError, match="sync failed"):
        refresh.refresh_paired(live, path, batch)
    monkeypatch.setattr(paired, "_sync_file_and_directory", original)
    recovered = refresh.refresh_paired(live, path, batch)
    assert not recovered["created"]
    for state in recovered["accounts"].values():
        assert len(state["orders"]) == 1


def test_modified_snapshot_fails_before_any_account_change(setup):
    live, clock, path, *_ = setup
    _order(setup)
    batch = _capture(setup, "2026-05-19")
    before = paired.inspect(path, clock=live.clock)["accounts"]
    snapshot = next(item["snapshot"] for item in batch["results"] if item["usable_for_settlement"])
    with open(snapshot["path"], "ab") as file:
        file.write(b"corrupted")
    with pytest.raises(ValueError):
        refresh.refresh_paired(live, path, batch)
    assert paired.inspect(path, clock=live.clock)["accounts"] == before


def test_redemption_payment_not_duplicated_on_retry(setup):
    live, clock, path, *_ = setup
    code = _order(setup)
    refresh.refresh_paired(live, path, _capture(setup, "2026-05-19"))
    confirmed = refresh.refresh_paired(live, path, _capture(setup, "2026-05-20"))
    store = PaperStore(path, clock=live.clock)
    for arm, state in confirmed["accounts"].items():
        store.submit_order(
            state["account_id"],
            "sell-" + arm,
            code,
            "sell",
            "2026-05-21",
            live.funds[code].rules,
            units=state["lots"][0]["units"],
        )
    sold = refresh.refresh_paired(live, path, _capture(setup, "2026-05-21"))
    assert all(state["orders"][-1]["status"] == "executed" for state in sold["accounts"].values())
    batch = _capture(setup, "2026-05-25")
    paid = refresh.refresh_paired(live, path, batch)
    repeated = refresh.refresh_paired(live, path, batch)
    assert repeated["accounts"] == paid["accounts"]
    later = refresh.refresh_paired(live, path, _capture(setup, "2026-05-26"))
    for state in paid["accounts"].values():
        assert state["orders"][-1]["status"] == "paid"
        assert len(state["orders"]) == 2
    for arm, state in later["accounts"].items():
        assert state["cash"] == paid["accounts"][arm]["cash"]
