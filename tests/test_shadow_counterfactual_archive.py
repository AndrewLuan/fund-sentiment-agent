"""验证固定期限影子案例的版本、真实回执和训练截止隔离。

复用稳定净值的合成闭环，验证严格截止、零收益和延迟排除、修订撤销、
写入中断及来源变化；所有账户和账本位于 pytest 临时目录。
"""

import json
import sqlite3
from datetime import timedelta
from decimal import Decimal

import pytest
from test_provisional_candidate_selection import completed_run as completed_run
from test_shadow_counterfactual_audit import _capture, _completed
from test_shadow_counterfactual_scenario import cold_setup as cold_setup
from test_shadow_counterfactual_scenario import setup as setup

from fund_research import shadow_counterfactual_archive as archive


def test_observed_case_is_idempotent_and_cutoff_is_strict(setup):
    live, clock, *_ = setup
    _, key, _, _ = _completed(setup)
    first = archive.archive_scenario(live, scenario_key=key)
    assert first["event"]["case"]["status"] == "observed"
    assert first["label_available_at"] == first["confirmation"]["confirmed_at"]
    second = archive.archive_scenario(live, scenario_key=key)
    assert second["created"] is False
    assert second["event"]["event_id"] == first["event"]["event_id"]
    assert second["receipt"] == first["receipt"]
    exact = archive.training_cases(live, training_cutoff=first["label_available_at"])
    assert exact["samples"] == []
    assert exact["excluded"][0]["reason"] == "label_not_available_before_cutoff"
    clock[0] += timedelta(seconds=1)
    later = archive.training_cases(live, training_cutoff=clock[0])
    assert len(later["samples"]) == 1
    sample = later["samples"][0]
    assert sample["label"] == 1
    assert sample["event_id"] == first["event"]["event_id"]
    assert sample["label_available_at"] == first["label_available_at"]
    assert later["corporate_action_coverage"] == "unknown"


def test_model_free_v2_paid_case_is_archived_and_selectable_only_after_confirmation(cold_setup):
    live, clock, plan, _, _, _ = cold_setup
    entry, key, _, _ = _completed(cold_setup)
    assert entry["event"]["signal"] == {
        "status": "model_not_bound",
        "signal_id": None,
        "probability": None,
        "source": None,
    }
    assert plan["protocol"]["candidate_model_id"] is None
    reviewed = archive.audit.audit_scenario(live, scenario_key=key)
    assert reviewed["status"] == "observed", reviewed
    assert reviewed["candidate_model_id"] is None
    saved = archive.archive_scenario(live, scenario_key=key)
    assert saved["event"]["case"]["candidate_model_id"] is None
    assert (
        archive.training_cases(live, training_cutoff=saved["label_available_at"])["samples"] == []
    )
    clock[0] += timedelta(seconds=1)
    selected = archive.training_cases(live, training_cutoff=clock[0])
    assert len(selected["samples"]) == 1
    assert selected["samples"][0]["case"]["candidate_model_id"] is None
    assert selected["samples"][0]["label"] == 1


@pytest.mark.parametrize("kind", ["zero", "delayed"])
def test_zero_and_delayed_are_archived_but_never_training_labels(setup, kind):
    live, clock, *_ = setup
    _, key, _, _ = _completed(setup, flat=kind == "zero", delayed=kind == "delayed")
    saved = archive.archive_scenario(live, scenario_key=key)
    assert saved["label_available_at"] is None
    assert saved["event"]["case"]["binary_label"] is None
    clock[0] += timedelta(seconds=1)
    selected = archive.training_cases(live, training_cutoff=clock[0])
    assert selected["samples"] == []
    assert selected["excluded"][0]["reason"] == "not_binary_observed"


def test_corrupt_account_revokes_label_and_restoration_creates_new_version(setup):
    live, clock, *_ = setup
    entry, key, _, _ = _completed(setup)
    first = archive.archive_scenario(live, scenario_key=key)
    with sqlite3.connect(entry["scenario_path"]) as db:
        account, raw = db.execute("SELECT id,state FROM accounts").fetchone()
        state = json.loads(raw)
        state["cash"] = str(Decimal(state["cash"]) + 1)
        db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), account))
    clock[0] += timedelta(seconds=1)
    stale = archive.training_cases(live, training_cutoff=clock[0])
    assert stale["samples"] == []
    assert stale["excluded"][0]["reason"] == "current_audit_changed_or_unknown"
    revoked = archive.archive_scenario(live, scenario_key=key)
    assert revoked["event"]["case"]["status"] == "unknown"
    assert revoked["event"]["previous_event_id"] == first["event"]["event_id"]
    assert revoked["label_available_at"] is None
    with sqlite3.connect(entry["scenario_path"]) as db:
        db.execute("UPDATE accounts SET state=? WHERE id=?", (raw, account))
    restored = archive.archive_scenario(live, scenario_key=key)
    assert restored["event"]["previous_event_id"] == revoked["event"]["event_id"]
    assert restored["event"]["event_id"] != first["event"]["event_id"]
    assert len(live.ledger._read(archive._EVENTS)) == 3


def test_nav_revision_revokes_previous_case(setup):
    live, _, *_ = setup
    _, key, prediction, payment = _completed(setup)
    first = archive.archive_scenario(live, scenario_key=key)
    next_day = exits_next(live, prediction, payment)
    _capture(
        setup,
        next_day.isoformat(),
        revise=(prediction.fund_code, prediction.target_nav_date.isoformat()),
    )
    changed = archive.archive_scenario(live, scenario_key=key)
    assert changed["event"]["case"]["status"] == "unknown"
    assert changed["event"]["previous_event_id"] == first["event"]["event_id"]


def exits_next(live, prediction, payment):
    from fund_research.paper import _offset

    return _offset(payment, 1, live.funds[prediction.fund_code].rules)


def test_unconfirmed_receipt_is_not_retroactively_recovered(setup, monkeypatch):
    live, clock, *_ = setup
    _, key, _, _ = _completed(setup)
    sync = archive.registry._sync

    def interrupt(ledger, name, check):
        sync(ledger, name, check)
        if name == archive._RECEIPTS:
            raise OSError("synthetic receipt interruption")

    monkeypatch.setattr(archive.registry, "_sync", interrupt)
    with pytest.raises(OSError, match="synthetic receipt interruption"):
        archive.archive_scenario(live, scenario_key=key)
    monkeypatch.setattr(archive.registry, "_sync", sync)
    with pytest.raises(ValueError, match="unconfirmed"):
        archive.archive_scenario(live, scenario_key=key)
    clock[0] += timedelta(seconds=1)
    selected = archive.training_cases(live, training_cutoff=clock[0])
    assert selected["samples"] == []
    assert selected["excluded"][0]["reason"] == "receipt_or_confirmation_missing"
    old_event = live.ledger._read(archive._EVENTS)[0]
    old_receipt = live.ledger._read(archive._RECEIPTS)[0]
    old_cutoff = clock[0]
    recovered = archive.archive_scenario(live, scenario_key=key, fresh_review=True)
    assert recovered["created"] is True
    assert recovered["event"]["previous_event_id"] == old_event["event_id"]
    assert recovered["confirmation"]["confirmed_at"] > old_receipt["observed_at"]
    assert live.ledger._read(archive._RECEIPTS)[0] == old_receipt
    assert archive.training_cases(live, training_cutoff=old_cutoff)["samples"] == []
    exact = archive.training_cases(live, training_cutoff=recovered["confirmation"]["confirmed_at"])
    assert exact["samples"] == []
    clock[0] += timedelta(seconds=1)
    assert len(archive.training_cases(live, training_cutoff=clock[0])["samples"]) == 1
    assert archive.archive_scenario(live, scenario_key=key, fresh_review=True)["created"] is False


def test_account_change_between_audit_and_reservation_blocks_archive(setup, monkeypatch):
    live, _, *_ = setup
    entry, key, _, _ = _completed(setup)
    original = archive.audit.audit_scenario

    def changed(*args, **kwargs):
        result = original(*args, **kwargs)
        with sqlite3.connect(entry["scenario_path"]) as db:
            account, raw = db.execute("SELECT id,state FROM accounts").fetchone()
            state = json.loads(raw)
            state["cash"] = str(Decimal(state["cash"]) + 1)
            db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), account))
        return result

    monkeypatch.setattr(archive.audit, "audit_scenario", changed)
    with pytest.raises(ValueError, match="account state changed"):
        archive.archive_scenario(live, scenario_key=key)
    assert live.ledger._read(archive._EVENTS) == []


@pytest.mark.parametrize("table", ["requests", "scenarios", "refresh"])
def test_store_change_between_audit_and_reservation_blocks_archive(setup, monkeypatch, table):
    live, _, *_ = setup
    entry, key, _, _ = _completed(setup)
    original = archive.audit.audit_scenario

    def changed(*args, **kwargs):
        result = original(*args, **kwargs)
        with sqlite3.connect(entry["scenario_path"]) as db:
            if table == "requests":
                db.execute("DELETE FROM requests WHERE request LIKE 'exit:%'")
            elif table == "scenarios":
                db.execute("UPDATE scenarios SET payload=payload || ' '")
            else:
                db.execute(f"UPDATE {archive.exits._TABLE} SET payload=payload || ' '")
        return result

    monkeypatch.setattr(archive.audit, "audit_scenario", changed)
    with pytest.raises(ValueError, match="store snapshot changed"):
        archive.archive_scenario(live, scenario_key=key)
    assert live.ledger._read(archive._EVENTS) == []


def test_target_upgrade_does_not_break_historical_version_validation(setup, monkeypatch):
    live, _, *_ = setup
    _, key, _, _ = _completed(setup)
    saved = archive.archive_scenario(live, scenario_key=key)
    monkeypatch.setattr(archive.plans, "_SHADOW_TARGET", "future_target_version")
    latest, _, _ = archive._records(live.ledger, live.clock())
    assert latest[key]["event_id"] == saved["event"]["event_id"]
    assert latest[key]["case"]["case_schema_version"] == "shadow_counterfactual_case_v1"


def test_legacy_unversioned_case_remains_readable_but_requires_new_review(setup):
    live, clock, *_ = setup
    _, key, _, _ = _completed(setup)
    archive.archive_scenario(live, scenario_key=key)
    event_path = live.ledger.root / f"{archive._EVENTS}.jsonl"
    receipt_path = live.ledger.root / f"{archive._RECEIPTS}.jsonl"
    confirmation_path = live.ledger.root / f"{archive._CONFIRMATIONS}.jsonl"
    event, receipt, confirmation = [
        json.loads(path.read_text()) for path in (event_path, receipt_path, confirmation_path)
    ]
    event["case"].pop("case_schema_version")
    event["case_sha256"] = archive.directories._digest(event["case"])
    event["event_sha256"] = archive.directories._digest(
        {k: v for k, v in event.items() if k != "event_sha256"}
    )
    receipt.update(event_sha256=event["event_sha256"], case_sha256=event["case_sha256"])
    receipt["receipt_sha256"] = archive.directories._digest(
        {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    )
    confirmation.update(
        event_sha256=event["event_sha256"], receipt_sha256=receipt["receipt_sha256"]
    )
    confirmation["confirmation_sha256"] = archive.directories._digest(
        {k: v for k, v in confirmation.items() if k != "confirmation_sha256"}
    )
    for path, row in (
        (event_path, event),
        (receipt_path, receipt),
        (confirmation_path, confirmation),
    ):
        path.write_text(json.dumps(row) + "\n")
    latest, _, _ = archive._records(live.ledger, live.clock())
    assert latest[key]["event_id"] == event["event_id"]
    clock[0] += timedelta(seconds=1)
    result = archive.training_cases(live, training_cutoff=clock[0])
    assert result["samples"] == []
    assert result["excluded"][0]["reason"] == "archive_schema_changed"


def test_account_change_during_training_selection_excludes_case(setup, monkeypatch):
    live, clock, *_ = setup
    entry, key, _, _ = _completed(setup)
    archive.archive_scenario(live, scenario_key=key)
    clock[0] += timedelta(seconds=1)
    original = archive.audit.audit_scenario

    def changed(*args, **kwargs):
        result = original(*args, **kwargs)
        with sqlite3.connect(entry["scenario_path"]) as db:
            account, raw = db.execute("SELECT id,state FROM accounts").fetchone()
            state = json.loads(raw)
            state["cash"] = str(Decimal(state["cash"]) + 1)
            db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), account))
        return result

    monkeypatch.setattr(archive.audit, "audit_scenario", changed)
    selected = archive.training_cases(live, training_cutoff=clock[0])
    assert selected["samples"] == []
    assert selected["excluded"][0]["reason"].startswith("current_proof_unavailable")


def test_event_sync_interruption_recovers_with_actual_later_observation(setup, monkeypatch):
    live, clock, *_ = setup
    _, key, _, _ = _completed(setup)
    sync = archive.registry._sync
    interrupted = []

    def fail_once(ledger, name, check):
        sync(ledger, name, check)
        if name == archive._EVENTS and not interrupted:
            interrupted.append(True)
            raise OSError("synthetic event sync interruption")

    monkeypatch.setattr(archive.registry, "_sync", fail_once)
    with pytest.raises(OSError, match="event sync interruption"):
        archive.archive_scenario(live, scenario_key=key)
    prior = live.ledger._read(archive._EVENTS)[0]
    clock[0] += timedelta(minutes=1)
    recovered = archive.archive_scenario(live, scenario_key=key)
    assert recovered["created"] is False
    assert recovered["event"]["event_id"] == prior["event_id"]
    assert recovered["receipt"]["observed_at"] > prior["recorded_at"]


def test_future_cutoff_rejected(setup):
    live, clock, *_ = setup
    with pytest.raises(ValueError, match="future"):
        archive.training_cases(live, training_cutoff=clock[0] + timedelta(days=1))
