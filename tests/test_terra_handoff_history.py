"""验证前向交接的周期原件、合法轮换、旧记录和同步恢复。"""

import json
from copy import deepcopy
from datetime import timedelta
from pathlib import Path

import pytest
import test_live

from fund_research import paired_portfolio_protocol as directories
from fund_research import terra_handoff
from fund_research.terra_handoff_live import freeze

rig = test_live.rig


def _budget():
    return {"search": 2, "open": 1, "read": 1}


def _advance(live, clock, market):
    clock[0] += timedelta(days=1)
    market["last"] = clock[0].date()
    live.cycle()


def test_v2_handoff_freezes_ready_bytes_and_survives_legitimate_next_cycle(rig):
    live, clock, market = rig
    live.cycle()
    path = live.root / "cycle-latest.json"
    original = path.read_bytes()
    clock[0] += timedelta(seconds=1)
    plan = freeze(live, _budget())
    assert plan["schema"] == "terra_handoff_history_v2"
    assert plan["cycle_archive"]["cycle_id"] == json.loads(original)["registry"]["cycle_id"]
    artifact = Path(plan["cycle_archive"]["root"]) / (plan["cycle_archive"]["sha256"] + ".bin")
    assert artifact.read_bytes() == original
    assert freeze(live, _budget()) == plan
    assert terra_handoff._sources_match(plan)
    assert not terra_handoff.historical_sources_match(
        live.ledger, plan, expected_cycle_id=plan["cycle_archive"]["cycle_id"]
    )
    _advance(live, clock, market)
    assert path.read_bytes() != original
    assert not terra_handoff._sources_match(plan)
    assert terra_handoff.historical_sources_match(
        live.ledger, plan, expected_cycle_id=plan["cycle_archive"]["cycle_id"]
    )
    assert not terra_handoff.historical_sources_match(live.ledger, plan, expected_cycle_id="f" * 64)
    artifact.write_bytes(b"changed")
    assert not terra_handoff.historical_sources_match(
        live.ledger, plan, expected_cycle_id=plan["cycle_archive"]["cycle_id"]
    )


def test_same_day_latest_change_cannot_be_treated_as_history(rig):
    live, _, _ = rig
    live.cycle()
    path = live.root / "cycle-latest.json"
    plan = freeze(live, _budget())
    current = json.loads(path.read_bytes())
    current["target_nav_date"] = "2099-01-01"
    path.write_text(json.dumps(current), encoding="utf-8")
    assert not terra_handoff._sources_match(plan)
    assert not terra_handoff.historical_sources_match(
        live.ledger, plan, expected_cycle_id=plan["cycle_archive"]["cycle_id"]
    )


def test_historical_snapshot_replaced_during_current_cycle_check_is_unknown(rig, monkeypatch):
    live, clock, market = rig
    live.cycle()
    clock[0] += timedelta(seconds=1)
    plan = freeze(live, _budget())
    _advance(live, clock, market)
    snapshot = Path(plan["cycle"]["snapshot"])
    registered_cycle = terra_handoff._registered_cycle
    calls = 0

    def replace_snapshot(*args, **kwargs):
        nonlocal calls
        result = registered_cycle(*args, **kwargs)
        calls += 1
        if calls == 2:
            snapshot.write_bytes(b"changed while reading current cycle")
        return result

    monkeypatch.setattr(terra_handoff, "_registered_cycle", replace_snapshot)
    assert not terra_handoff.historical_sources_match(
        live.ledger, plan, expected_cycle_id=plan["cycle_archive"]["cycle_id"]
    )


def test_historical_plan_argument_must_match_registered_record(rig):
    live, clock, market = rig
    live.cycle()
    clock[0] += timedelta(seconds=1)
    plan = freeze(live, _budget())
    _advance(live, clock, market)
    altered = deepcopy(plan)
    altered["budget"]["search"] += 1
    assert not terra_handoff.historical_sources_match(
        live.ledger, altered, expected_cycle_id=plan["cycle_archive"]["cycle_id"]
    )


def test_historical_plan_changed_during_read_is_unknown(rig, monkeypatch):
    live, clock, market = rig
    live.cycle()
    clock[0] += timedelta(seconds=1)
    plan = freeze(live, _budget())
    _advance(live, clock, market)
    path = live.ledger.root / "terra_handoff_plans.jsonl"
    registered_cycle = terra_handoff._registered_cycle
    calls = 0

    def replace_plan(*args, **kwargs):
        nonlocal calls
        result = registered_cycle(*args, **kwargs)
        calls += 1
        if calls == 2:
            altered = json.loads(path.read_bytes())
            altered["budget"]["search"] += 1
            path.write_text(json.dumps(altered) + "\n", encoding="utf-8")
        return result

    monkeypatch.setattr(terra_handoff, "_registered_cycle", replace_plan)
    assert not terra_handoff.historical_sources_match(
        live.ledger, plan, expected_cycle_id=plan["cycle_archive"]["cycle_id"]
    )


def test_equal_cycle_observation_and_handoff_time_remains_unknown(rig):
    live, clock, market = rig
    live.cycle()
    plan = freeze(live, _budget())
    _advance(live, clock, market)
    assert not terra_handoff.historical_sources_match(
        live.ledger, plan, expected_cycle_id=plan["cycle_archive"]["cycle_id"]
    )


def test_cycle_replaced_during_artifact_write_does_not_append_plan(rig, monkeypatch):
    live, _, _ = rig
    live.cycle()
    path = live.root / "cycle-latest.json"
    put = terra_handoff.trusted_model_bytes.put_bytes

    def replace_cycle(root, raw):
        digest = put(root, raw)
        path.write_text("{}", encoding="utf-8")
        return digest

    monkeypatch.setattr(terra_handoff.trusted_model_bytes, "put_bytes", replace_cycle)
    with pytest.raises(ValueError, match="cycle changed"):
        freeze(live, _budget())
    assert live.ledger._read("terra_handoff_plans") == []


def test_v2_plan_record_timestamp_tampering_is_rejected(rig):
    live, _, _ = rig
    live.cycle()
    plan = freeze(live, _budget())
    path = live.ledger.root / "terra_handoff_plans.jsonl"
    stored = json.loads(path.read_text())
    stored["recorded_at"] = "2000-01-01T00:00:00+00:00"
    path.write_text(json.dumps(stored) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="v2 handoff record"):
        terra_handoff._read_plan(live.ledger, plan["plan_id"])


def test_existing_legacy_handoff_is_not_rewritten_or_retroactively_preserved(rig):
    live, clock, market = rig
    live.cycle()
    path = live.root / "cycle-latest.json"
    cycle = json.loads(path.read_bytes())
    legacy = terra_handoff.freeze_plan(
        live.ledger, cycle=cycle, fund_codes=list(live.funds), budget=_budget(), cycle_path=path
    )
    before = (live.ledger.root / "terra_handoff_plans.jsonl").read_bytes()
    assert freeze(live, _budget()) == legacy
    assert (live.ledger.root / "terra_handoff_plans.jsonl").read_bytes() == before
    assert not (live.ledger.root / "terra-handoff-cycles").exists()
    _advance(live, clock, market)
    assert not terra_handoff.historical_sources_match(
        live.ledger, legacy, expected_cycle_id=cycle["registry"]["cycle_id"]
    )


def test_v2_plan_sync_failure_retries_existing_event_without_backdating(rig, monkeypatch):
    live, clock, _ = rig
    live.cycle()
    journal = live.ledger.root / "terra_handoff_plans.jsonl"
    original = directories._sync_ledger_directory

    def fail_after_append(obj):
        if Path(obj.root) == live.ledger.root and journal.exists():
            raise OSError("synthetic plan directory sync failure")
        return original(obj)

    monkeypatch.setattr(directories, "_sync_ledger_directory", fail_after_append)
    with pytest.raises(OSError, match="synthetic plan"):
        freeze(live, _budget())
    rows = live.ledger._read("terra_handoff_plans")
    assert len(rows) == 1
    written = journal.read_bytes()
    monkeypatch.setattr(directories, "_sync_ledger_directory", original)
    clock[0] += timedelta(seconds=1)
    assert freeze(live, _budget()) == rows[0]
    assert journal.read_bytes() == written
