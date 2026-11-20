"""以真实临时配对库验证采用账户的事前初始化和恢复。"""

import json
import os
import shutil
import sqlite3
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from test_paid_shadow_adoption_carrier_plan import rig

from fund_research import paid_shadow_adoption_action as actions
from fund_research import paid_shadow_adoption_carrier as carrier
from fund_research import paid_shadow_adoption_carrier_plan as plans
from fund_research import paid_shadow_adoption_transaction as transaction
from fund_research import provisional_paired_refresh as refresh
from fund_research import provisional_paired_store as paired


def prepared(tmp_path, monkeypatch):
    session, clock, generic, _ = rig(tmp_path, monkeypatch)
    session.root = tmp_path
    generic["protocol"]["frozen_at"] = "2025-12-31T20:00:00+08:00"
    plan = plans.register_plan(session, "a" * 64, {"buy": "archive", "sell": None})
    assert plan["status"] == "locally_recorded", plan
    clock[0] += timedelta(seconds=1)
    return session, clock, plan["plan_id"]


def test_independent_account_creation_retry_and_binding(tmp_path, monkeypatch):
    session, _, plan_id = prepared(tmp_path, monkeypatch)
    result = carrier.initialize(session, plan_id)
    assert result["status"] == "locally_recorded", result
    assert Path(result["account_path"]).parent == tmp_path / "paid-adoption-paired"
    assert result["archives_by_action"] == {"buy": "archive", "sell": None}
    assert carrier.read_carrier(session, result["binding_id"])["status"] == "locally_recorded"
    assert carrier.initialize(session, plan_id)["binding_id"] == result["binding_id"]
    with sqlite3.connect(result["account_path"]) as db:
        assert db.execute("SELECT COUNT(*) FROM accounts").fetchone()[0] == 2


def test_late_creation_does_not_create_account(tmp_path, monkeypatch):
    session, clock, plan_id = prepared(tmp_path, monkeypatch)
    clock[0] = datetime(2026, 1, 1, 16, tzinfo=timezone.utc)
    assert carrier.initialize(session, plan_id)["reason"] == "carrier_window_started"
    assert not (tmp_path / "paid-adoption-paired").exists()


def test_interrupted_pristine_account_can_resume_before_start(tmp_path, monkeypatch):
    session, _, plan_id = prepared(tmp_path, monkeypatch)
    original = carrier.paired.initialize

    def interrupt(*args, **kwargs):
        original(*args, **kwargs)
        raise OSError("synthetic interruption")

    monkeypatch.setattr(carrier.paired, "initialize", interrupt)
    assert carrier.initialize(session, plan_id)["status"] == "unknown"
    monkeypatch.setattr(carrier.paired, "initialize", original)
    recovered = carrier.initialize(session, plan_id)
    assert recovered["status"] == "locally_recorded", recovered


def test_interrupted_account_with_activity_is_not_rebound(tmp_path, monkeypatch):
    session, _, plan_id = prepared(tmp_path, monkeypatch)
    original = carrier.paired.initialize

    def interrupt(*args, **kwargs):
        original(*args, **kwargs)
        raise OSError("synthetic interruption")

    monkeypatch.setattr(carrier.paired, "initialize", interrupt)
    assert carrier.initialize(session, plan_id)["status"] == "unknown"
    path = tmp_path / "paid-adoption-paired" / f"{plan_id}.sqlite3"
    with sqlite3.connect(path) as db:
        account, raw = db.execute("SELECT id, state FROM accounts LIMIT 1").fetchone()
        state = json.loads(raw)
        state["cash"] = "1"
        db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), account))
    monkeypatch.setattr(carrier.paired, "initialize", original)
    result = carrier.initialize(session, plan_id)
    assert result["status"] == "unknown"
    assert "paired_account_not_pristine" in result["detail"]


def test_replaced_account_file_is_not_reauthenticated(tmp_path, monkeypatch):
    session, _, plan_id = prepared(tmp_path, monkeypatch)
    result = carrier.initialize(session, plan_id)
    assert result["status"] == "locally_recorded"
    path = Path(result["account_path"])
    replacement = path.with_suffix(".replacement")
    shutil.copyfile(path, replacement)
    os.replace(replacement, path)
    checked = carrier.read_carrier(session, result["binding_id"])
    assert checked["status"] == "unknown"
    assert "carrier_binding_identity_or_time_invalid" in checked["detail"]


def test_binding_remains_valid_after_actual_paired_advice(tmp_path, monkeypatch):
    session, clock, plan_id = prepared(tmp_path, monkeypatch)
    bound = carrier.initialize(session, plan_id)
    assert bound["status"] == "locally_recorded"
    clock[0] = datetime(2026, 1, 4, tzinfo=timezone.utc)
    deps = {
        "assessment": {"identity": {"policy_id": "policy"}, "event_sha256": "a"},
        "signal": {"event_sha256": "b"},
        "policy": {"event_sha256": "c"},
        "proposal": {
            "assessment_id": "assessment",
            "signal_id": "signal",
            "fund_code": "003096",
            "target_date": "2026-01-05",
            "nav_p_up": "0.7",
            "prediction_id": "prediction",
            "original_action": "buy",
            "candidate_action": "hold",
            "deadline": "2026-01-05T00:00:00Z",
        },
    }
    monkeypatch.setattr(actions, "_dependencies", lambda *_, **_kwargs: deepcopy(deps))
    frozen = actions.freeze_action(session, "assessment", "signal")
    assert frozen["status"] == "locally_recorded"
    verified = actions.read_action(session, frozen["action_id"])
    with sqlite3.connect(bound["account_path"], isolation_level=None) as db:
        db.execute("BEGIN IMMEDIATE")
        result = transaction.apply_pair_tx(
            db,
            paired_path=bound["account_path"],
            clock=session.clock,
            verified_action=verified,
            carrier_identity_sha256=bound["carrier_identity_sha256"],
        )
        assert result["status"] == "staged"
        db.commit()
    assert carrier.read_carrier(session, bound["binding_id"])["status"] == "locally_recorded"


def test_settlement_reads_original_binding_after_source_and_config_change(tmp_path, monkeypatch):
    session, _, plan_id = prepared(tmp_path, monkeypatch)
    bound = carrier.initialize(session, plan_id)
    assert bound["status"] == "locally_recorded", bound
    monkeypatch.setattr(carrier, "_source", lambda: {"changed": "source"})
    monkeypatch.setattr(carrier.plans, "read_plan", lambda *_: {"status": "unknown"})
    session.settings = SimpleNamespace(enabled=False)
    assert carrier.read_carrier(session, bound["binding_id"])["status"] == "unknown"
    historical = carrier.read_carrier_for_settlement(session, bound["binding_id"])
    assert historical["status"] == "locally_recorded", historical
    assert historical["carrier_identity_sha256"] == bound["carrier_identity_sha256"]
    assert historical["carrier_protocol_id"] == "a" * 64
    with sqlite3.connect(bound["account_path"], isolation_level=None) as db:
        db.execute("BEGIN IMMEDIATE")
        view = paired._inspect_db(db, now=session.clock())
        refresh._verified_binding(
            session, bound["account_path"], "a" * 64, None, db, view, bound["binding_id"]
        )
        db.rollback()


def test_settlement_rejects_replaced_bound_account(tmp_path, monkeypatch):
    session, _, plan_id = prepared(tmp_path, monkeypatch)
    bound = carrier.initialize(session, plan_id)
    path = Path(bound["account_path"])
    replacement = path.with_suffix(".replacement")
    shutil.copyfile(path, replacement)
    os.replace(replacement, path)
    assert carrier.read_carrier_for_settlement(session, bound["binding_id"])["status"] == "unknown"
