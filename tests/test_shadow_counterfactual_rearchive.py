"""验证方法更新后的案例重审及训练截止时间。"""

import json
import sqlite3
from datetime import timedelta
from decimal import Decimal

import pytest
from test_provisional_candidate_selection import completed_run as completed_run
from test_shadow_counterfactual_audit import _completed
from test_shadow_counterfactual_scenario import setup as setup

from fund_research import shadow_counterfactual_archive as archive
from fund_research import shadow_counterfactual_rearchive as rearchive


def prior_method_case(setup, monkeypatch):
    live, clock, *_ = setup
    _, key, _, _ = _completed(setup)
    current_source = archive._LOADED_SOURCE
    source_hash = archive._source_hash
    with monkeypatch.context() as patch:
        patch.setattr(archive, "_LOADED_SOURCE", "a" * 64)
        patch.setattr(archive, "_source_hash", lambda: "a" * 64)
        first = archive.archive_scenario(live, scenario_key=key)
    assert archive._LOADED_SOURCE == current_source and archive._source_hash is source_hash
    return live, clock, key, first


def test_rearchive_preserves_old_event_and_uses_new_confirmation_time(setup, monkeypatch):
    live, clock, key, first = prior_method_case(setup, monkeypatch)
    original = live.ledger._read(archive._EVENTS)[0]
    clock[0] += timedelta(seconds=1)
    old_cutoff = clock[0]
    result = rearchive.rearchive_stale(live)
    assert result["status"] == "observed", result
    assert result["items"][0]["case_status"] == "observed"
    assert result["items"][0]["prior_event_id"] == first["event"]["event_id"]
    events = live.ledger._read(archive._EVENTS)
    assert len(events) == 2 and events[0] == original
    assert events[1]["previous_event_id"] == original["event_id"]
    assert events[1]["case"]["archive_method_sha256"] == archive._LOADED_SOURCE
    assert archive.training_cases(live, training_cutoff=old_cutoff)["samples"] == []
    clock[0] += timedelta(seconds=1)
    current = archive.training_cases(live, training_cutoff=clock[0])
    assert [row["case"]["scenario_key"] for row in current["samples"]] == [key]
    assert rearchive.rearchive_stale(live)["items"] == []


def test_unconfirmed_old_event_stays_waiting(setup, monkeypatch):
    live, clock, _, _ = prior_method_case(setup, monkeypatch)
    (live.ledger.root / f"{archive._CONFIRMATIONS}.jsonl").unlink()
    clock[0] += timedelta(seconds=1)
    result = rearchive.rearchive_stale(live)
    assert result["status"] == "waiting"
    assert result["items"][0]["reason"] == "prior_confirmation_unavailable"
    assert len(live.ledger._read(archive._EVENTS)) == 1


def test_unknown_reaudit_can_recover_after_evidence_is_restored(setup, monkeypatch):
    live, clock, key, _ = prior_method_case(setup, monkeypatch)
    scene = archive.scenarios._read(live.ledger, live.clock())[0][key]
    path = live.root / "shadow-counterfactual" / f"{scene['scenario_id']}.sqlite3"
    with sqlite3.connect(path) as db:
        account, original = db.execute("SELECT id,state FROM accounts").fetchone()
        state = json.loads(original)
        state["cash"] = str(Decimal(state["cash"]) + 1)
        db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), account))
    clock[0] += timedelta(seconds=1)
    first = rearchive.rearchive_stale(live)
    assert first["status"] == "partial" and first["items"][0]["case_status"] == "unknown"
    original_audit = archive.audit.audit_scenario

    def revised_reason(*args, **kwargs):
        result = original_audit(*args, **kwargs)
        if result["status"] == "unknown":
            result["reason"] += "; synthetic changed diagnostic"
        return result

    monkeypatch.setattr(archive.audit, "audit_scenario", revised_reason)
    clock[0] += timedelta(seconds=1)
    second = rearchive.rearchive_stale(live)
    assert second["status"] == "partial" and second["items"][0]["created"] is True
    monkeypatch.setattr(archive.audit, "audit_scenario", original_audit)
    with sqlite3.connect(path) as db:
        db.execute("UPDATE accounts SET state=? WHERE id=?", (original, account))
    clock[0] += timedelta(seconds=1)
    restored = rearchive.rearchive_stale(live)
    assert restored["status"] == "observed", restored
    assert restored["items"][0]["case_status"] == "observed"
    assert len(live.ledger._read(archive._EVENTS)) == 4


@pytest.mark.parametrize("failure_name", [archive._EVENTS, archive._RECEIPTS])
def test_rearchive_recovers_interrupted_new_version_at_actual_time(
    setup, monkeypatch, failure_name
):
    live, clock, _, first = prior_method_case(setup, monkeypatch)
    clock[0] += timedelta(seconds=1)
    sync = archive.registry._sync

    def interrupt(ledger, name, check):
        sync(ledger, name, check)
        if name == failure_name and len(ledger._read(name)) >= 2:
            raise OSError("synthetic interruption")

    monkeypatch.setattr(archive.registry, "_sync", interrupt)
    interrupted = rearchive.rearchive_stale(live)
    assert interrupted["status"] == "partial", interrupted
    assert interrupted["items"][0]["reason"] == "rearchive_unavailable"
    monkeypatch.setattr(archive.registry, "_sync", sync)
    clock[0] += timedelta(seconds=1)
    before_retry = clock[0]
    resumed = rearchive.rearchive_stale(live)
    assert resumed["status"] == "observed", resumed
    assert resumed["items"][0]["case_status"] == "observed"
    events = live.ledger._read(archive._EVENTS)
    assert events[0] == first["event"]
    assert len(events) == (2 if failure_name == archive._EVENTS else 3)
    assert archive.training_cases(live, training_cutoff=before_retry)["samples"] == []
    clock[0] += timedelta(seconds=1)
    assert len(archive.training_cases(live, training_cutoff=clock[0])["samples"]) == 1


@pytest.mark.parametrize("failure_name", [archive._EVENTS, archive._RECEIPTS])
def test_interrupted_unknown_review_can_later_recover(setup, monkeypatch, failure_name):
    live, clock, key, _ = prior_method_case(setup, monkeypatch)
    scene = archive.scenarios._read(live.ledger, live.clock())[0][key]
    path = live.root / "shadow-counterfactual" / f"{scene['scenario_id']}.sqlite3"
    with sqlite3.connect(path) as db:
        account, original = db.execute("SELECT id,state FROM accounts").fetchone()
        state = json.loads(original)
        state["cash"] = str(Decimal(state["cash"]) + 1)
        db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), account))
    sync = archive.registry._sync

    def interrupt(ledger, name, check):
        sync(ledger, name, check)
        if name == failure_name and len(ledger._read(name)) >= 2:
            raise OSError("synthetic interruption")

    clock[0] += timedelta(seconds=1)
    monkeypatch.setattr(archive.registry, "_sync", interrupt)
    assert rearchive.rearchive_stale(live)["status"] == "partial"
    monkeypatch.setattr(archive.registry, "_sync", sync)
    clock[0] += timedelta(seconds=1)
    still_unknown = rearchive.rearchive_stale(live)
    assert still_unknown["status"] == "partial", still_unknown
    assert still_unknown["items"][0]["case_status"] == "unknown"
    with sqlite3.connect(path) as db:
        db.execute("UPDATE accounts SET state=? WHERE id=?", (original, account))
    clock[0] += timedelta(seconds=1)
    restored = rearchive.rearchive_stale(live)
    assert restored["status"] == "observed", restored
    assert restored["items"][0]["case_status"] == "observed"
