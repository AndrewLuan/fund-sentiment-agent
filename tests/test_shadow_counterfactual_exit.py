"""以合成净值验证固定期限影子赎回、到账、缺价与幂等。

复用准时影子买入 fixture 和本地模拟净值批次；所有数据位于 pytest 临时目录，
不访问真实金融接口。测试验证实际基金开放日及跨截止后的延迟退出。
"""

import json
import socket
import sqlite3
from datetime import timedelta

import pytest
from test_provisional_candidate_selection import POLICY
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_paired_refresh import _capture
from test_shadow_counterfactual_scenario import _tamper_cold_signal
from test_shadow_counterfactual_scenario import cold_setup as cold_setup
from test_shadow_counterfactual_scenario import setup as setup

from fund_research import provisional_model_registry as models
from fund_research import shadow_counterfactual_exit as exit_workflow
from fund_research import shadow_counterfactual_scenario as scenarios
from fund_research.paper import _offset


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic shadow exit attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


def _entry(setup):
    live, _, plan, _, intent, prediction = setup
    return scenarios.create_scenario(
        live,
        plan_id=plan["plan_id"],
        intent_id=intent["event"]["intent_id"],
        prediction_id=prediction.prediction_id,
    )


def test_fixed_horizon_exit_and_payment_are_idempotent(setup):
    live, _, plan, _, _, prediction = setup
    entry = _entry(setup)
    key = entry["event"]["scenario_key"]
    code = prediction.fund_code
    first_batch = _capture(setup, "2026-05-19", unavailable={code})
    first = exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=first_batch)
    assert first["reason"] == "buy_confirmation_pending"
    assert first["buy_status"] == "pending"
    assert first["redemption_status"] == {"status": None, "source": "frozen_simulation_rules"}
    confirmed = exit_workflow.refresh_scenario(
        live, scenario_key=key, nav_batch=_capture(setup, "2026-05-20")
    )
    assert confirmed["buy_status"] == "confirmed"
    assert confirmed["reason"] == "fixed_holding_period"
    rules = live.funds[code].rules
    planned = _offset(prediction.target_nav_date, plan["protocol"]["holding_sessions"], rules)
    submit_day = exit_workflow._previous_session(planned, rules)
    sale_batch = _capture(setup, submit_day.isoformat())
    submitted = exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=sale_batch)
    assert submitted["status"] == "submitted"
    assert submitted["exit_order_persistence"]["status"] == "within_deadline"
    assert submitted["delayed"] is False
    assert submitted["planned_exit_date"] == planned.isoformat()
    again = exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=sale_batch)
    assert again["created"] is False
    assert again["exit_order_id"] == submitted["exit_order_id"]
    waiting = exit_workflow.refresh_scenario(
        live, scenario_key=key, nav_batch=_capture(setup, planned.isoformat())
    )
    assert waiting["reason"] == "exit_settlement_pending"
    payment_day = _offset(planned, rules.redemption_payment_sessions, rules)
    paid_batch = _capture(setup, payment_day.isoformat())
    paid = exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=paid_batch)
    assert paid["status"] == "paid"
    assert paid["exit_order_id"] == submitted["exit_order_id"]
    assert paid["exit_id"] == submitted["exit_id"]
    assert paid["delayed"] is False
    assert paid["exit_order_persistence"]["status"] == "within_deadline"
    assert (
        exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=paid_batch)["status"]
        == "paid"
    )


def test_cold_scenario_completes_on_schedule_after_model_appears(cold_setup):
    live, _, plan, run, _, prediction = cold_setup
    entry = _entry(cold_setup)
    key = entry["event"]["scenario_key"]
    assert entry["event"]["signal"]["status"] == "model_not_bound"
    with sqlite3.connect(live.paper.path) as db:
        main_before = db.execute("SELECT state FROM accounts WHERE id='sentiment'").fetchone()
    assert models.publish_provisional_candidate(live, run["run_id"], POLICY)["model_id"]
    live.settings = live.settings.model_copy(update={"enabled": False})
    first_batch = _capture(cold_setup, "2026-05-19", unavailable={prediction.fund_code})
    first = exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=first_batch)
    assert first["buy_status"] == "pending"
    confirmed = exit_workflow.refresh_scenario(
        live, scenario_key=key, nav_batch=_capture(cold_setup, "2026-05-20")
    )
    assert confirmed["buy_status"] == "confirmed"
    rules = live.funds[prediction.fund_code].rules
    planned = _offset(prediction.target_nav_date, plan["protocol"]["holding_sessions"], rules)
    submission_day = exit_workflow._previous_session(planned, rules)
    batch = _capture(cold_setup, submission_day.isoformat())
    sale = exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=batch)
    assert sale["status"] == "submitted" and sale["delayed"] is False
    assert sale["exit_order_persistence"]["status"] == "within_deadline"
    assert not exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=batch)["created"]
    payment_day = _offset(planned, rules.redemption_payment_sessions, rules)
    paid_batch = _capture(cold_setup, payment_day.isoformat())
    paid = exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=paid_batch)
    assert paid["status"] == "paid" and paid["delayed"] is False
    assert paid["exit_order_id"] == sale["exit_order_id"]
    assert not exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=paid_batch)[
        "created"
    ]
    with sqlite3.connect(live.paper.path) as db:
        assert (
            db.execute("SELECT state FROM accounts WHERE id='sentiment'").fetchone() == main_before
        )


def test_cold_exit_rejects_rehashed_signal_tampering(cold_setup):
    live, _, *_ = cold_setup
    entry = _entry(cold_setup)
    _tamper_cold_signal(live)
    batch = _capture(cold_setup, "2026-05-19")
    with pytest.raises(ValueError, match="model-free counterfactual signal proof invalid"):
        exit_workflow.refresh_scenario(
            live, scenario_key=entry["event"]["scenario_key"], nav_batch=batch
        )


def test_paused_redemption_waits_then_uses_actual_delayed_session(setup):
    live, _, plan, _, _, prediction = setup
    entry = _entry(setup)
    key, code = entry["event"]["scenario_key"], prediction.fund_code
    exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=_capture(setup, "2026-05-19"))
    exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=_capture(setup, "2026-05-20"))
    fund = live.funds[code]
    rules = fund.rules
    planned = _offset(prediction.target_nav_date, plan["protocol"]["holding_sessions"], rules)
    submission_day = exit_workflow._previous_session(planned, rules)
    live.funds[code] = fund.model_copy(
        update={"rules": rules.model_copy(update={"redemption_allowed": False})}
    )
    paused = exit_workflow.refresh_scenario(
        live, scenario_key=key, nav_batch=_capture(setup, submission_day.isoformat())
    )
    assert paused["status"] == "waiting" and paused["reason"] == "redemption_closed"
    live.funds[code] = fund
    resumed = exit_workflow.refresh_scenario(
        live, scenario_key=key, nav_batch=_capture(setup, planned.isoformat())
    )
    assert resumed["status"] == "submitted" and resumed["delayed"] is True
    assert resumed["planned_exit_date"] == planned.isoformat()


@pytest.mark.parametrize("status", ["closed", "unknown"])
def test_declared_redemption_blocks_new_order_and_later_reopens(setup, status):
    live, _, plan, _, _, prediction = setup
    entry = _entry(setup)
    key = entry["event"]["scenario_key"]
    first = exit_workflow.refresh_scenario(
        live, scenario_key=key, nav_batch=_capture(setup, "2026-05-19"), redemption_status=status
    )
    assert first["redemption_status"] == {"status": status, "source": "caller_declared"}
    confirmed = exit_workflow.refresh_scenario(
        live, scenario_key=key, nav_batch=_capture(setup, "2026-05-20"), redemption_status=status
    )
    assert confirmed["buy_status"] == "confirmed"
    rules = live.funds[prediction.fund_code].rules
    planned = _offset(prediction.target_nav_date, plan["protocol"]["holding_sessions"], rules)
    submit_day = exit_workflow._previous_session(planned, rules)
    batch = _capture(setup, submit_day.isoformat())
    paused = exit_workflow.refresh_scenario(
        live, scenario_key=key, nav_batch=batch, redemption_status=status
    )
    assert paused["reason"] == f"redemption_{status}"
    assert paused["exit_order_id"] is None
    retry = exit_workflow.refresh_scenario(
        live, scenario_key=key, nav_batch=batch, redemption_status="open"
    )
    assert retry["created"] is False
    assert retry["redemption_status"] == paused["redemption_status"]
    assert retry["exit_order_id"] is None
    resumed = exit_workflow.refresh_scenario(
        live,
        scenario_key=key,
        nav_batch=_capture(setup, planned.isoformat()),
        redemption_status="open",
    )
    assert resumed["status"] == "submitted" and resumed["delayed"] is True
    assert resumed["redemption_status"] == {"status": "open", "source": "caller_declared"}
    exit_day = _offset(planned, 1, rules)
    payment_day = _offset(exit_day, rules.redemption_payment_sessions, rules)
    paid = exit_workflow.refresh_scenario(
        live,
        scenario_key=key,
        nav_batch=_capture(setup, payment_day.isoformat()),
        redemption_status=status,
    )
    assert paid["status"] == "paid"
    assert paid["exit_order_id"] == resumed["exit_order_id"]
    assert paid["redemption_status"] == {"status": status, "source": "caller_declared"}


@pytest.mark.parametrize("status", ["OPEN", "", 1, {}, []])
def test_invalid_redemption_declaration_is_rejected(setup, status):
    live, *_ = setup
    with pytest.raises(ValueError, match="invalid counterfactual redemption status"):
        exit_workflow.refresh_scenario(
            live, scenario_key="invalid", nav_batch={}, redemption_status=status
        )


def test_changed_rules_before_commit_rollback_exit_order(setup, monkeypatch):
    live, _, plan, _, _, prediction = setup
    entry = _entry(setup)
    key, code = entry["event"]["scenario_key"], prediction.fund_code
    exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=_capture(setup, "2026-05-19"))
    exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=_capture(setup, "2026-05-20"))
    fund = live.funds[code]
    planned = _offset(prediction.target_nav_date, plan["protocol"]["holding_sessions"], fund.rules)
    submit_day = exit_workflow._previous_session(planned, fund.rules)
    batch = _capture(setup, submit_day.isoformat())
    original = exit_workflow.PaperStore._submit_order_tx

    def close_after_submission(*args, **kwargs):
        result = original(*args, **kwargs)
        live.funds[code] = fund.model_copy(
            update={"rules": fund.rules.model_copy(update={"redemption_allowed": False})}
        )
        return result

    monkeypatch.setattr(exit_workflow.PaperStore, "_submit_order_tx", close_after_submission)
    with pytest.raises(ValueError, match="redemption status changed before commit"):
        exit_workflow.refresh_scenario(
            live, scenario_key=key, nav_batch=batch, redemption_status="open"
        )
    with sqlite3.connect(entry["scenario_path"]) as db:
        state = json.loads(db.execute("SELECT state FROM accounts").fetchone()[0])
        assert all(order["side"] != "sell" for order in state["orders"])
        assert (
            db.execute(
                f"SELECT COUNT(*) FROM {exit_workflow._TABLE} WHERE batch_id=?",
                (batch["batch_id"],),
            ).fetchone()[0]
            == 0
        )


def test_cutoff_passed_waits_without_backdating(setup):
    live, clock, plan, _, _, prediction = setup
    entry = _entry(setup)
    key, code = entry["event"]["scenario_key"], prediction.fund_code
    exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=_capture(setup, "2026-05-19"))
    exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=_capture(setup, "2026-05-20"))
    rules = live.funds[code].rules
    planned = _offset(prediction.target_nav_date, plan["protocol"]["holding_sessions"], rules)
    submission_day = exit_workflow._previous_session(planned, rules)
    batch = _capture(setup, submission_day.isoformat())
    clock[0] += timedelta(minutes=16)
    result = exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=batch)
    assert result["status"] == "waiting" and result["reason"] == "exit_cutoff_passed"
    assert not live.ledger._read(exit_workflow._EVENTS)


def test_missing_nav_and_unavailable_model_do_not_fake_or_block_settlement(setup):
    live, _, plan, model, _, prediction = setup
    entry = _entry(setup)
    key, code = entry["event"]["scenario_key"], prediction.fund_code
    (live.root / "provisional-trade-models" / f"{model['model_sha256']}.bin").unlink()
    executed = exit_workflow.refresh_scenario(
        live, scenario_key=key, nav_batch=_capture(setup, "2026-05-19")
    )
    assert executed["reason"] == "buy_confirmation_pending"
    confirmed = exit_workflow.refresh_scenario(
        live, scenario_key=key, nav_batch=_capture(setup, "2026-05-20")
    )
    assert confirmed["buy_status"] == "confirmed"
    rules = live.funds[code].rules
    planned = _offset(prediction.target_nav_date, plan["protocol"]["holding_sessions"], rules)
    submit_day = exit_workflow._previous_session(planned, rules)
    missing = exit_workflow.refresh_scenario(
        live,
        scenario_key=key,
        nav_batch=_capture(setup, submit_day.isoformat(), unavailable={code}),
    )
    assert missing["reason"] == "nav_unavailable"
    assert not live.ledger._read(exit_workflow._EVENTS)
    delayed = exit_workflow.refresh_scenario(
        live, scenario_key=key, nav_batch=_capture(setup, planned.isoformat())
    )
    assert delayed["status"] == "submitted" and delayed["delayed"] is True
    assert delayed["exit_order_persistence"]["status"] == "within_deadline"


def test_deadline_crossing_before_commit_rolls_back_exit(setup, monkeypatch):
    live, clock, plan, _, _, prediction = setup
    entry = _entry(setup)
    key, code = entry["event"]["scenario_key"], prediction.fund_code
    exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=_capture(setup, "2026-05-19"))
    exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=_capture(setup, "2026-05-20"))
    rules = live.funds[code].rules
    planned = _offset(prediction.target_nav_date, plan["protocol"]["holding_sessions"], rules)
    submit_day = exit_workflow._previous_session(planned, rules)
    batch = _capture(setup, submit_day.isoformat())
    read = exit_workflow.nav_batches._read_batch
    calls = []

    def cross_deadline(*args):
        result = read(*args)
        calls.append(True)
        if len(calls) == 2:
            clock[0] += timedelta(minutes=16)
        return result

    monkeypatch.setattr(exit_workflow.nav_batches, "_read_batch", cross_deadline)
    with pytest.raises(ValueError, match="crossed deadline before commit"):
        exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=batch)
    with sqlite3.connect(entry["scenario_path"]) as db:
        state = json.loads(db.execute("SELECT state FROM accounts").fetchone()[0])
        assert [order["side"] for order in state["orders"]] == ["buy"]
        assert (
            db.execute(
                f"SELECT COUNT(*) FROM {exit_workflow._TABLE} WHERE batch_id=?",
                (batch["batch_id"],),
            ).fetchone()[0]
            == 0
        )


def test_exit_interruption_reuses_frozen_decision_without_duplicate_order(setup, monkeypatch):
    live, _, plan, _, _, prediction = setup
    entry = _entry(setup)
    key, code = entry["event"]["scenario_key"], prediction.fund_code
    exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=_capture(setup, "2026-05-19"))
    exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=_capture(setup, "2026-05-20"))
    rules = live.funds[code].rules
    planned = _offset(prediction.target_nav_date, plan["protocol"]["holding_sessions"], rules)
    submit_day = exit_workflow._previous_session(planned, rules)
    batch = _capture(setup, submit_day.isoformat())
    read = exit_workflow.nav_batches._read_batch
    calls = []

    def interrupt(*args):
        result = read(*args)
        calls.append(True)
        if len(calls) == 2:
            raise OSError("synthetic batch interruption")
        return result

    monkeypatch.setattr(exit_workflow.nav_batches, "_read_batch", interrupt)
    with pytest.raises(OSError, match="synthetic batch interruption"):
        exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=batch)
    monkeypatch.setattr(exit_workflow.nav_batches, "_read_batch", read)
    first = exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=batch)
    again = exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=batch)
    assert first["status"] == "submitted"
    assert again["exit_order_id"] == first["exit_order_id"]
    assert len(live.ledger._read(exit_workflow._EVENTS)) == 1
    assert len(live.ledger._read(exit_workflow._RECEIPTS)) == 1


def _ready_exit(setup):
    live, _, plan, _, _, prediction = setup
    entry = _entry(setup)
    key, code = entry["event"]["scenario_key"], prediction.fund_code
    exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=_capture(setup, "2026-05-19"))
    exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=_capture(setup, "2026-05-20"))
    rules = live.funds[code].rules
    planned = _offset(prediction.target_nav_date, plan["protocol"]["holding_sessions"], rules)
    day = exit_workflow._previous_session(planned, rules)
    return entry, key, _capture(setup, day.isoformat())


@pytest.mark.parametrize("damage", ["units", "cost", "fee", "cash"])
def test_exit_rejects_corrupt_entry_before_freezing_order(setup, damage):
    live, *_ = setup
    entry, key, batch = _ready_exit(setup)
    with sqlite3.connect(entry["scenario_path"]) as db:
        account, raw = db.execute("SELECT id, state FROM accounts").fetchone()
        state = json.loads(raw)
        if damage == "units":
            state["lots"][0]["units"] = "9999"
        elif damage == "cost":
            state["lots"][0]["cost_remaining_exact"] = "1"
        elif damage == "fee":
            state["orders"][0]["fee"] = "1"
        else:
            state["cash"] = "1000"
        db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), account))
    with pytest.raises(ValueError, match="counterfactual entry state unverified"):
        exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=batch)
    assert live.ledger._read(exit_workflow._EVENTS) == []
    with sqlite3.connect(entry["scenario_path"]) as db:
        state = json.loads(db.execute("SELECT state FROM accounts").fetchone()[0])
        assert [order["side"] for order in state["orders"]] == ["buy"]


def test_exit_rechecks_buy_request_under_write_lock(setup, monkeypatch):
    live, *_ = setup
    entry, key, batch = _ready_exit(setup)
    original = exit_workflow.nav_batches._read_batch
    calls = []

    def change_buy_after_precheck(*args):
        result = original(*args)
        if not calls:
            calls.append(1)
            with sqlite3.connect(entry["scenario_path"]) as db:
                account, raw = db.execute("SELECT id, state FROM accounts").fetchone()
                state = json.loads(raw)
                state["orders"][0]["amount"] = "1.00"
                db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), account))
        return result

    monkeypatch.setattr(exit_workflow.nav_batches, "_read_batch", change_buy_after_precheck)
    with pytest.raises(ValueError, match="counterfactual order identity mismatch"):
        exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=batch)
    assert live.ledger._read(exit_workflow._EVENTS) == []
    with sqlite3.connect(entry["scenario_path"]) as db:
        state = json.loads(db.execute("SELECT state FROM accounts").fetchone()[0])
        assert [order["side"] for order in state["orders"]] == ["buy"]


def test_disabled_configuration_still_allows_frozen_exit(setup):
    live, *_ = setup
    _, key, batch = _ready_exit(setup)
    live.settings = live.settings.model_copy(update={"enabled": False})
    result = exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=batch)
    assert result["status"] == "submitted"
    assert result["exit_order_persistence"]["status"] == "within_deadline"


def test_exit_postcommit_crossing_cutoff_stays_unknown_on_retry(setup, monkeypatch):
    live, clock, *_ = setup
    _, key, batch = _ready_exit(setup)
    sync = exit_workflow.paired_store._sync_file_and_directory

    def cross(path):
        result = sync(path)
        clock[0] += timedelta(minutes=16)
        return result

    monkeypatch.setattr(exit_workflow.paired_store, "_sync_file_and_directory", cross)
    result = exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=batch)
    assert result["status"] == "submitted"
    assert result["exit_order_persistence"]["status"] == "unknown"
    assert result["exit_order_persistence"]["confirmation"] is None
    again = exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=batch)
    assert again["exit_order_persistence"]["status"] == "unknown"
    assert again["exit_order_id"] == result["exit_order_id"]


def test_interrupted_observation_never_gets_retroactive_confirmation(setup, monkeypatch):
    live, _, *_ = setup
    _, key, batch = _ready_exit(setup)
    sync = exit_workflow.registry._sync

    def interrupt(ledger, name, check):
        sync(ledger, name, check)
        if name == exit_workflow._OBSERVATIONS:
            raise OSError("synthetic observation interruption")

    monkeypatch.setattr(exit_workflow.registry, "_sync", interrupt)
    with pytest.raises(OSError, match="synthetic observation interruption"):
        exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=batch)
    monkeypatch.setattr(exit_workflow.registry, "_sync", sync)
    retried = exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=batch)
    assert retried["status"] == "submitted"
    assert retried["exit_order_persistence"]["status"] == "unknown"
    assert live.ledger._read(exit_workflow._CONFIRMATIONS) == []


def test_postcommit_store_sync_failure_remains_unknown(setup, monkeypatch):
    live, _, *_ = setup
    _, key, batch = _ready_exit(setup)
    sync = exit_workflow.paired_store._sync_file_and_directory

    def fail(_path):
        raise OSError("synthetic store sync failure")

    monkeypatch.setattr(exit_workflow.paired_store, "_sync_file_and_directory", fail)
    with pytest.raises(OSError, match="synthetic store sync failure"):
        exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=batch)
    monkeypatch.setattr(exit_workflow.paired_store, "_sync_file_and_directory", sync)
    retried = exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=batch)
    assert retried["status"] == "submitted"
    assert retried["exit_order_persistence"]["status"] == "unknown"
    assert retried["exit_order_persistence"]["observation"] is None
    assert live.ledger._read(exit_workflow._CONFIRMATIONS) == []


def test_deleted_exit_request_is_not_recreated_on_retry(setup):
    live, _, *_ = setup
    entry, key, batch = _ready_exit(setup)
    result = exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=batch)
    with sqlite3.connect(entry["scenario_path"]) as db:
        db.execute("DELETE FROM requests WHERE order_id=?", (result["exit_order_id"],))
    with pytest.raises(ValueError, match="exit order or request disappeared"):
        exit_workflow.refresh_scenario(live, scenario_key=key, nav_batch=batch)
    with sqlite3.connect(entry["scenario_path"]) as db:
        assert (
            db.execute(
                "SELECT COUNT(*) FROM requests WHERE order_id=?", (result["exit_order_id"],)
            ).fetchone()[0]
            == 0
        )
