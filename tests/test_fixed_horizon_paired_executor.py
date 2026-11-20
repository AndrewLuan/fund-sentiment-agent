"""固定期限执行器的离线合成证明检查。"""

import json
import socket
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import pytest
from test_fixed_horizon_paired_evidence import fixed as fixed
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_policy import forecast
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_liquidation_terms import controlled as controlled
from test_provisional_paired_control import ticking_prepared as ticking_prepared
from test_shadow_counterfactual_scenario import cold_setup as cold_setup

from fund_research import fixed_horizon_paired_executor as executor
from fund_research.models import Forecast
from fund_research.paper import _instant


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic test attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


def test_unproved_advice_and_order_are_rejected():
    with sqlite3.connect(":memory:") as db:
        db.execute(
            "CREATE TABLE requests (account TEXT, request TEXT, payload TEXT, order_id TEXT)"
        )
        executor._table(db)
        state = {
            "policy": {"arm": "baseline"},
            "orders": [],
            "advices": [],
            "lots": [],
            "fees_paid": "0",
            "cash": "100",
            "initial_cash": "100",
        }
        view = {"accounts": {"a": state}}
        executor._validate_results(db, view, {})
        state["advices"].append({"intent": {"request_id": "unproved"}})
        with pytest.raises(ValueError, match="unproved paired advice"):
            executor._validate_results(db, view, {})
        state["advices"].clear()
        state["orders"].append(
            {"order_id": "unproved", "status": "pending", "side": "buy", "amount": "0"}
        )
        with pytest.raises(ValueError, match="unproved paired order"):
            executor._validate_results(db, view, {})


def test_unproved_request_is_rejected():
    with sqlite3.connect(":memory:") as db:
        db.execute(
            "CREATE TABLE requests (account TEXT, request TEXT, payload TEXT, order_id TEXT)"
        )
        executor._table(db)
        db.execute("INSERT INTO requests VALUES ('a', 'r', '{}', 'o')")
        with pytest.raises(ValueError, match="unproved paired request"):
            executor._validate_results(db, {"accounts": {}}, {})


@pytest.fixture
def execution(fixed, monkeypatch):
    live, clock, initialized, policy = fixed
    clock[0] = _instant("2026-04-27T20:11:00+08:00")
    value = forecast()
    value.update(
        fund_code=next(iter(policy["funds"])),
        method_id=policy["nav_method_id"],
        base_nav_date="2026-04-27",
        target_nav_date="2026-04-28",
        information_cutoff="2026-04-27T20:09:00+08:00",
        issued_at="2026-04-27T20:10:00+08:00",
        deadline="2026-04-27T20:20:00+08:00",
        p_up=0.8,
    )
    prediction = Forecast.model_validate(value)
    decision = executor.mapping.compare_fixed_horizon_actions(
        policy, prediction, intent_id="intent", observed_at=clock[0]
    )
    pe = {
        "event_id": "policy-event",
        "record_id": "policy",
        "event_sha256": "policy-hash",
        "identity": {
            "policy": policy,
            "source_identity": executor.evidence._LOADED_SOURCE,
            "evaluation": {"fixture": True},
        },
    }
    action = {
        "event_id": "action-event",
        "record_id": "action",
        "event_sha256": "action-hash",
        "identity": {
            "policy_id": "policy",
            "carrier_protocol_id": initialized["protocol"]["protocol_id"],
            "fund_code": prediction.fund_code,
            "target_date": prediction.target_nav_date.isoformat(),
            "prediction_observation_sha256": "proof",
            "policy_event_sha256": "policy-hash",
            "policy_final_sha256": "policy-final",
            "intent_id": "intent",
            "prediction_id": prediction.prediction_id,
            "decision": decision,
        },
    }
    obs = {"action-event": {"synthetic": True}}
    final = {"action-event": {"observed_at": "2026-04-27T20:10:59+08:00"}}

    def records(_ledger, _now, name, *_args):
        if name == executor.evidence._POLICIES:
            return (
                {"policy-event": pe},
                {"policy-event": {}},
                {"policy-event": {"final_sha256": "policy-final"}},
            )
        return {"action-event": action}, obs, final

    monkeypatch.setattr(executor.evidence, "_records", records)
    monkeypatch.setattr(executor.evidence, "_fixed_binding", lambda *_: {"fixture": True})
    monkeypatch.setattr(
        executor.evidence, "_source_identity", lambda: executor.evidence._LOADED_SOURCE
    )
    monkeypatch.setattr(
        executor.forecasts,
        "verify_forecast_prediction",
        lambda *_a, **_k: {
            "prediction": prediction,
            "persistence_observation": {"proof_sha256": "proof"},
            "prediction_persistence_status": "within_deadline",
        },
    )
    monkeypatch.setattr(executor.guard, "executor_identity", lambda: "synthetic-identity")
    monkeypatch.setattr(
        executor.guard, "_claims", lambda *_: {action["identity"]["carrier_protocol_id"]: {}}
    )
    monkeypatch.setattr(executor.guard, "_claim_matches", lambda *_: None)
    monkeypatch.setattr(executor.guard, "_activation", lambda *_: {"observation": True})
    monkeypatch.setattr(
        executor.guard,
        "_binding",
        lambda *_: {
            "binding": {"sha256": "binding"},
            "protocol": {
                "protocol_id": initialized["protocol"]["protocol_id"],
                "allocation": {"fund_order": sorted(policy["funds"])},
            },
        },
    )
    from fund_research import provisional_paired_store as paired

    store_hash = paired.inspect(initialized["paired_path"], clock=live.clock)["identity_sha256"]
    guard_record = {
        "state": "active",
        "policy_record_id": "policy",
        "policy_event_sha256": "policy-hash",
        "policy_final_sha256": "policy-final",
        "identity": {
            "carrier_protocol_id": initialized["protocol"]["protocol_id"],
            "store_sha256": store_hash,
            "carrier_binding_sha256": "binding",
            "executor_identity": "synthetic-identity",
        },
    }
    monkeypatch.setattr(executor.guard, "_read", lambda *_: guard_record)
    from fund_research import fixed_horizon_paired_skip as skip

    monkeypatch.setattr(skip, "records", lambda *_: ({}, {}, {}))
    monkeypatch.setattr(skip, "require_no_skip", lambda *_a, **_k: None)
    return live, clock, initialized["paired_path"]


def test_atomic_apply_then_idempotent_observed_retry(execution):
    live, _, path = execution
    first = executor.apply_fixed_action(live, path, policy_id="policy", action_id="action")
    again = executor.apply_fixed_action(live, path, policy_id="policy", action_id="action")
    assert first["created"] and first["observation_status"] == "observed"
    for result in (first, again):
        assert result["independent_time_authentication"] == "unknown"
        assert result["completion_durability_authentication"] == "unknown"
    assert not again["created"] and again["arms"] == first["arms"]
    assert again["observation"] == first["observation"]
    assert again["observation_status"] == "observed"
    assert all(item["advice"]["status"] == "submitted" for item in first["arms"].values())


def test_second_arm_failure_rolls_back_both(execution, monkeypatch):
    live, _, path = execution
    original = executor.daily._execute_arm
    calls = []

    def fail_second(*args):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("synthetic second arm failure")
        return original(*args)

    monkeypatch.setattr(executor.daily, "_execute_arm", fail_second)
    with pytest.raises(RuntimeError, match="second arm"):
        executor.apply_fixed_action(live, path, policy_id="policy", action_id="action")
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 0
        assert not db.execute(
            "SELECT 1 FROM sqlite_master WHERE name=?", (executor._TABLE,)
        ).fetchone()


def test_sync_failure_preserves_single_committed_result_without_observation(execution, monkeypatch):
    live, _, path = execution

    def fail_sync(_path):
        raise OSError("synthetic sync failure")

    monkeypatch.setattr(executor.paired, "_sync_file_and_directory", fail_sync)
    with pytest.raises(OSError, match="sync failure"):
        executor.apply_fixed_action(live, path, policy_id="policy", action_id="action")
    retried = executor.apply_fixed_action(live, path, policy_id="policy", action_id="action")
    assert not retried["created"] and retried["observation_status"] == "unknown"
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 2


def test_late_post_commit_observation_stays_unknown(execution, monkeypatch):
    live, clock, path = execution
    original = executor.paired._sync_file_and_directory

    def cross_deadline(value):
        result = original(value)
        clock[0] = _instant("2026-04-27T20:21:00+08:00")
        return result

    monkeypatch.setattr(executor.paired, "_sync_file_and_directory", cross_deadline)
    result = executor.apply_fixed_action(live, path, policy_id="policy", action_id="action")
    assert result["observation_status"] == "unknown" and result["observation"] is None
    retried = executor.apply_fixed_action(live, path, policy_id="policy", action_id="action")
    assert not retried["created"] and retried["observation_status"] == "unknown"


@pytest.mark.parametrize(
    "fail_on_commit,mode",
    [(3, "late"), (3, "write_then_raise"), (4, "late"), (4, "write_then_raise")],
)
def test_completion_commit_is_observed_after_actual_commit(
    execution, monkeypatch, fail_on_commit, mode
):
    live, clock, path = execution
    database = executor.daily._paired_database
    calls = []

    class ConnectionProxy:
        def __init__(self, db):
            self.db = db

        def __getattr__(self, key):
            return getattr(self.db, key)

        def commit(self):
            self.db.commit()
            calls.append(1)
            if len(calls) == fail_on_commit:
                if mode == "late":
                    clock[0] = _instant("2026-04-27T20:21:00+08:00")
                else:
                    raise OSError("synthetic commit result lost")

    @contextmanager
    def wrapped(*args, **kwargs):
        with database(*args, **kwargs) as (db, view, check):
            yield ConnectionProxy(db), view, check

    monkeypatch.setattr(executor.daily, "_paired_database", wrapped)
    if mode == "late":
        assert (
            executor.apply_fixed_action(live, path, policy_id="policy", action_id="action")[
                "observation_status"
            ]
            == "unknown"
        )
    else:
        with pytest.raises(OSError, match="commit result lost"):
            executor.apply_fixed_action(live, path, policy_id="policy", action_id="action")
    retry = executor.apply_fixed_action(live, path, policy_id="policy", action_id="action")
    assert not retry["created"] and retry["observation_status"] == "unknown"
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 2
        assert db.execute(f"SELECT COUNT(*) FROM {executor._TABLE}").fetchone()[0] == 1
        assert db.execute(f"SELECT COUNT(*) FROM {executor._COMPLETION_OBSERVATIONS}").fetchone()[
            0
        ] == (0 if fail_on_commit == 3 else 1)
        assert db.execute(f"SELECT COUNT(*) FROM {executor._COMPLETION_UNCERTAINTIES}").fetchone()[
            0
        ] == (0 if fail_on_commit == 3 else 1)


def test_missing_post_commit_observation_keeps_existing_orders_unknown(execution):
    live, _, path = execution
    first = executor.apply_fixed_action(live, path, policy_id="policy", action_id="action")
    assert first["observation_status"] == "observed"
    with sqlite3.connect(path) as db:
        db.execute(f"DELETE FROM {executor._COMPLETION_OBSERVATIONS}")
    retry = executor.apply_fixed_action(live, path, policy_id="policy", action_id="action")
    assert not retry["created"] and retry["observation_status"] == "unknown"
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 2


@pytest.mark.parametrize("failed_sync", [3, 4])
def test_completion_sync_failure_does_not_recreate_orders(execution, monkeypatch, failed_sync):
    live, _, path = execution
    sync = executor.paired._sync_file_and_directory
    calls = []

    def interrupted(value):
        calls.append(1)
        if len(calls) == failed_sync:
            raise OSError("synthetic completion sync failure")
        return sync(value)

    monkeypatch.setattr(executor.paired, "_sync_file_and_directory", interrupted)
    with pytest.raises(OSError, match="completion sync failure"):
        executor.apply_fixed_action(live, path, policy_id="policy", action_id="action")
    retry = executor.apply_fixed_action(live, path, policy_id="policy", action_id="action")
    assert not retry["created"] and retry["observation_status"] == "unknown"
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 2
        assert db.execute(f"SELECT COUNT(*) FROM {executor._TABLE}").fetchone()[0] == 1


def test_completion_readback_crossing_deadline_is_unknown(execution, monkeypatch):
    live, clock, path = execution
    original = executor._completion

    def delayed_readback(*args, **kwargs):
        result = original(*args, **kwargs)
        clock[0] = _instant("2026-04-27T20:21:00+08:00")
        return result

    monkeypatch.setattr(executor, "_completion", delayed_readback)
    result = executor.apply_fixed_action(live, path, policy_id="policy", action_id="action")
    assert result["observation_status"] == "unknown"
    monkeypatch.setattr(executor, "_completion", original)
    retry = executor.apply_fixed_action(live, path, policy_id="policy", action_id="action")
    assert not retry["created"] and retry["observation_status"] == "unknown"
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 2


def test_unproved_settled_state_is_rejected():
    with sqlite3.connect(":memory:") as db:
        db.execute(
            "CREATE TABLE requests (account TEXT, request TEXT, payload TEXT, order_id TEXT)"
        )
        executor._table(db)
        state = {
            "policy": {"arm": "baseline"},
            "orders": [],
            "advices": [],
            "lots": [{"units": "1"}],
            "fees_paid": "0",
            "cash": "100",
            "initial_cash": "100",
        }
        with pytest.raises(ValueError, match="settled paired state proof unavailable"):
            executor._validate_results(db, {"accounts": {"a": state}}, {})


def test_settled_history_binds_synthetic_nav_and_rejects_changed_cash(execution):
    from test_provisional_paired_refresh import _capture

    from fund_research import provisional_paired_control as control
    from fund_research import provisional_paired_refresh as refresh
    from fund_research import provisional_trade_cases as cases

    live, clock, path = execution
    executor.apply_fixed_action(live, path, policy_id="policy", action_id="action")
    batch = _capture((live, clock), "2026-04-28")
    refresh.refresh_paired(live, path, batch)
    with (
        live.lock,
        live.ledger.lock,
        cases._reserve_account(live) as reserved,
        executor.daily._paired_database(path, live.clock) as (db, view, _),
    ):
        carrier_id = executor.evidence._records(
            live.ledger, _instant(live.clock()), executor.evidence._ACTIONS, "", ""
        )[0]["action-event"]["identity"]["carrier_protocol_id"]
        protocol = control.verify_controlled_binding(
            live, path, carrier_id, reserved_account=reserved, db=db
        )["protocol"]
        actions = executor.evidence._records(
            live.ledger, _instant(live.clock()), executor.evidence._ACTIONS, "", ""
        )[0]
        result = executor.validate_fixed_carrier_history(
            live,
            db,
            view,
            actions,
            protocol,
            policy_id="policy",
            action_finals=executor.evidence._records(
                live.ledger, _instant(live.clock()), executor.evidence._ACTIONS, "", ""
            )[2],
            now=live.clock(),
        )
        assert all(len(item["nav_proofs"]) == 1 for item in result["accounts"].values())
        assert all(
            item["cash"]["historical_decimal_context_authentication"] == "unknown"
            for item in result["accounts"].values()
        )
        with pytest.raises(ValueError, match="fixed history action proof unavailable"):
            executor.validate_fixed_carrier_history(
                live,
                db,
                view,
                actions,
                protocol,
                policy_id="policy",
                action_finals={},
                now=live.clock(),
            )
        state = next(iter(view["accounts"].values()))
        saved_cash = state["cash"]
        state["cash"] = "999999"
        with pytest.raises(ValueError, match="cash or accumulated fees mismatch"):
            executor.validate_fixed_carrier_history(
                live,
                db,
                view,
                actions,
                protocol,
                policy_id="policy",
                action_finals=executor.evidence._records(
                    live.ledger, _instant(live.clock()), executor.evidence._ACTIONS, "", ""
                )[2],
                now=live.clock(),
            )

        state["cash"] = saved_cash
        proof = next(iter(next(iter(result["accounts"].values()))["nav_proofs"].values()))
        Path(proof["snapshot_path"]).unlink()
        with pytest.raises(ValueError, match="verified execution NAV batch unavailable"):
            executor.validate_fixed_carrier_history(
                live,
                db,
                view,
                actions,
                protocol,
                policy_id="policy",
                action_finals=executor.evidence._records(
                    live.ledger, _instant(live.clock()), executor.evidence._ACTIONS, "", ""
                )[2],
                now=live.clock(),
            )


@pytest.mark.parametrize("failure", ["sync_error", "cross_deadline"])
def test_observation_sync_failure_or_late_has_no_completion(execution, monkeypatch, failure):
    live, clock, path = execution
    sync = executor.paired._sync_file_and_directory
    count = []

    def fail_second(value):
        count.append(1)
        if len(count) == 2:
            if failure == "sync_error":
                raise OSError("synthetic observation sync failure")
            clock[0] = _instant("2026-04-27T20:21:00+08:00")
        return sync(value)

    monkeypatch.setattr(executor.paired, "_sync_file_and_directory", fail_second)
    if failure == "sync_error":
        with pytest.raises(OSError, match="observation sync failure"):
            executor.apply_fixed_action(live, path, policy_id="policy", action_id="action")
    else:
        assert (
            executor.apply_fixed_action(live, path, policy_id="policy", action_id="action")[
                "observation_status"
            ]
            == "unknown"
        )
    again = executor.apply_fixed_action(live, path, policy_id="policy", action_id="action")
    assert not again["created"] and again["observation_status"] == "unknown"
    assert again["observation"] is not None and again["completion"] is None
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 2


def test_second_fund_uses_observed_first_action(execution, monkeypatch):
    from copy import deepcopy

    live, _, path = execution
    first = executor.apply_fixed_action(live, path, policy_id="policy", action_id="action")
    assert first["observation_status"] == "observed"
    original_records = executor.evidence._records
    policies = original_records(
        live.ledger, _instant(live.clock()), executor.evidence._POLICIES, "", ""
    )
    saved_actions, saved_obs, saved_finals = original_records(
        live.ledger, _instant(live.clock()), executor.evidence._ACTIONS, "", ""
    )
    first_event = saved_actions["action-event"]
    policy = policies[0]["policy-event"]["identity"]["policy"]
    fund = next(
        code for code in policy["funds"] if code != first_event["identity"]["decision"]["fund_code"]
    )
    verified = executor.forecasts.verify_forecast_prediction(None, None)
    pred = verified["prediction"].model_copy(
        update={"fund_code": fund, "prediction_id": "prediction-2"}
    )
    verified = {**verified, "prediction": pred}
    monkeypatch.setattr(
        executor.forecasts, "verify_forecast_prediction", lambda *_a, **_k: verified
    )
    decision = executor.mapping.compare_fixed_horizon_actions(
        policy, pred, intent_id="intent-2", observed_at=live.clock()
    )
    second = deepcopy(first_event)
    second.update(event_id="action-event-2", record_id="action-2", event_sha256="action-hash-2")
    second["identity"].update(
        intent_id="intent-2", prediction_id="prediction-2", fund_code=fund, decision=decision
    )
    events = {**saved_actions, "action-event-2": second}
    obs = {**saved_obs, "action-event-2": {"synthetic": True}}
    finals = {**saved_finals, "action-event-2": {"observed_at": "2026-04-27T20:10:59+08:00"}}
    monkeypatch.setattr(
        executor.evidence,
        "_records",
        lambda _l, _n, name, *_a: (
            policies if name == executor.evidence._POLICIES else (events, obs, finals)
        ),
    )
    monkeypatch.setattr(
        executor.guard,
        "_binding",
        lambda *_: {
            "binding": {"sha256": "binding"},
            "protocol": {
                "protocol_id": first_event["identity"]["carrier_protocol_id"],
                "allocation": {"fund_order": sorted(policy["funds"])},
            },
        },
    )
    result = executor.apply_fixed_action(live, path, policy_id="policy", action_id="action-2")
    assert result["created"] and result["observation_status"] == "observed"
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 4


@pytest.mark.parametrize("signal_changes", [False, True])
def test_valid_v2_signal_executes_frozen_gate(execution, tmp_path, monkeypatch, signal_changes):
    from test_fixed_horizon_paired_policy import inputs as policy_inputs
    from test_provisional_candidate_selection import completed_run
    from test_shadow_counterfactual_evaluation_signal import prepared as evaluation_prepared
    from test_shadow_counterfactual_future_signal import available
    from test_shadow_counterfactual_scenario import cold_setup

    live, clock, path = execution
    import importlib

    importlib.reload(executor.forecasts)
    shadow_dir = tmp_path / "shadow-independent"
    shadow_dir.mkdir()
    run = completed_run.__wrapped__(shadow_dir, monkeypatch)
    cold = cold_setup.__wrapped__(run)
    model_setup = available.__wrapped__(cold, monkeypatch)
    evaluated = evaluation_prepared.__wrapped__(cold, model_setup)
    shadow_live, policy, prediction, intent_id, report, model_status = policy_inputs.__wrapped__(
        evaluated
    )
    clock[0] = shadow_live.clock()
    prediction = Forecast.model_validate(prediction)
    decision = executor.mapping.compare_fixed_horizon_actions(
        policy,
        prediction,
        intent_id=intent_id,
        signal=report,
        model_status=model_status,
        observed_at=live.clock(),
    )
    assert decision["signal_status"] == "signal_available"
    decision_event = {
        "event_id": "v2-action-event",
        "record_id": "v2-action",
        "event_sha256": "v2-action-hash",
        "identity": {
            "policy_id": "policy",
            "carrier_protocol_id": executor.guard._read(None, None)["identity"][
                "carrier_protocol_id"
            ],
            "fund_code": prediction.fund_code,
            "target_date": prediction.target_nav_date.isoformat(),
            "prediction_observation_sha256": "proof",
            "policy_event_sha256": "policy-hash",
            "policy_final_sha256": "policy-final",
            "intent_id": intent_id,
            "prediction_id": prediction.prediction_id,
            "signal_opportunity_sha256": report["opportunity"]["event_sha256"],
            "signal_completion_sha256": report["completion"]["completion_sha256"],
            "decision": decision,
        },
    }
    p = {
        "event_id": "policy-event",
        "record_id": "policy",
        "event_sha256": "policy-hash",
        "identity": {
            "policy": policy,
            "source_identity": executor.evidence._LOADED_SOURCE,
            "evaluation": {"fixture": True},
        },
    }
    final = {
        "observed_at": (
            _instant(decision["observed_at"]) - __import__("datetime").timedelta(microseconds=1)
        ).isoformat()
    }
    monkeypatch.setattr(
        executor.evidence,
        "_records",
        lambda _l, _n, name, *_a: (
            (
                {"policy-event": p},
                {"policy-event": {}},
                {"policy-event": {"final_sha256": "policy-final"}},
            )
            if name == executor.evidence._POLICIES
            else (
                {"v2-action-event": decision_event},
                {"v2-action-event": {}},
                {"v2-action-event": final},
            )
        ),
    )
    monkeypatch.setattr(executor.evidence, "_fixed_binding", lambda *_: {"fixture": True})
    monkeypatch.setattr(executor.evidence, "_model_event", lambda *_: {"evaluation": {}})
    monkeypatch.setattr(
        executor.evidence.model_load, "inspect_counterfactual_model", lambda *_: model_status
    )
    signal_reads = []
    monkeypatch.setattr(executor.evidence.signal, "read_evaluation_signals", lambda *_: [report])

    def signal_snapshot(_session):
        signal_reads.append(1)
        items = (
            {}
            if signal_changes and len(signal_reads) > 1
            else {report["opportunity"]["opportunity_id"]: report["opportunity"]}
        )
        return ("available", (items,), ())

    monkeypatch.setattr(executor.evidence, "_signal_records", signal_snapshot)
    monkeypatch.setattr(
        executor.evidence.trusted_model_bytes, "read_bytes", lambda *_: b"synthetic"
    )
    monkeypatch.setattr(
        executor.forecasts,
        "verify_forecast_prediction",
        lambda *_a, **_k: {
            "prediction": prediction,
            "persistence_observation": {"proof_sha256": "proof"},
            "prediction_persistence_status": "within_deadline",
        },
    )
    monkeypatch.setattr(
        executor.guard,
        "_binding",
        lambda *_: {
            "binding": {"sha256": "binding"},
            "protocol": {"allocation": {"fund_order": sorted(policy["funds"])}},
        },
    )
    assert prediction.fund_code == sorted(policy["funds"])[0]
    if signal_changes:
        with pytest.raises(ValueError, match="fixed signal changed during execution"):
            executor.apply_fixed_action(live, path, policy_id="policy", action_id="v2-action")
        with sqlite3.connect(path) as db:
            assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 0
        return
    result = executor.apply_fixed_action(live, path, policy_id="policy", action_id="v2-action")
    assert result["observation_status"] == "observed"
    assert result["arms"]["candidate"]["intent"]["action"] == decision["candidate_action"]


def test_real_archived_case_alone_cannot_produce_model(cold_setup):
    from datetime import timedelta

    from test_shadow_counterfactual_audit import _completed
    from test_shadow_counterfactual_training import POLICY

    from fund_research import shadow_counterfactual_archive as archive
    from fund_research import shadow_counterfactual_training as training

    live, clock, plan, *_ = cold_setup
    _, scenario_key, _, _ = _completed(cold_setup)
    archived = archive.archive_scenario(live, scenario_key=scenario_key)
    assert archived["event"]["case"]["status"] == "observed"
    clock[0] += timedelta(seconds=1)
    evaluated = training.evaluate_counterfactual_candidates(
        live, plan_id=plan["plan_id"], training_cutoff=clock[0], policy=POLICY
    )
    assert evaluated["status"] == "waiting"


def test_two_real_opposite_cases_share_one_cold_plan(cold_setup):
    import json
    from datetime import date, datetime, timedelta
    from zoneinfo import ZoneInfo

    import pandas as pd

    from fund_research import sentiment_input_registry as inputs
    from fund_research import shadow_counterfactual_archive as archive
    from fund_research import shadow_counterfactual_exit as exits
    from fund_research import shadow_counterfactual_scenario as scenarios
    from fund_research.models import EvidenceInput, ForecastInput
    from fund_research.paper import _offset

    live, clock, plan, _, first_intent, first_prediction = cold_setup
    codes = sorted(live.funds)
    code = codes[1]
    cycle = json.loads((live.root / "cycle-latest.json").read_bytes())
    item = live.ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/synthetic-second",
            content="合成第二条观点",
            query="fixture",
            observed_at=live.clock(),
            related_funds=[code],
        )
    )
    cutoff = live.clock() + timedelta(seconds=10)
    bundle = inputs.freeze_sentiment_inputs(
        live.ledger,
        live.paper,
        cycle_id=cycle["registry"]["cycle_id"],
        fund_code=code,
        method_id=first_prediction.method_id,
        evidence_ids=[item.evidence_id],
        information_cutoff=cutoff,
    )
    req = ForecastInput(
        fund_code=code,
        base_nav_date=cycle["base_nav_date"],
        target_nav_date=cycle["target_nav_date"],
        information_cutoff=cutoff,
        deadline=cycle["deadline"],
        p_up=0.8,
        method_id=first_prediction.method_id,
        evidence_ids=[item.evidence_id],
        data_snapshot_sha256=cycle["snapshot_sha256"],
        rationale="synthetic second",
    )
    intent = executor.forecasts.freeze_forecast_intent(
        live.ledger, live.paper, bundle_id=bundle["event"]["bundle_id"], request=req
    )
    clock[0] = cutoff + timedelta(seconds=1)
    second = executor.forecasts.add_sentiment_forecast(
        live.ledger, live.paper, intent_id=intent["event"]["intent_id"]
    )["prediction"]
    keys = []
    for source_intent, pred in [(first_intent, first_prediction), (intent, second)]:
        entry = scenarios.create_scenario(
            live,
            plan_id=plan["plan_id"],
            intent_id=source_intent["event"]["intent_id"],
            prediction_id=pred.prediction_id,
        )
        keys.append(entry["event"]["scenario_key"])
    base = date(2026, 5, 18)

    def fetch(fund):
        dates = pd.bdate_range(end=clock[0].date(), periods=25)

        def price(day):
            if day <= base:
                return 1.24 + (len(pd.bdate_range(day, base)) - 1) * -0.01
            return 1.24 + (day - base).days * (0.015 if fund == codes[0] else -0.015)

        return pd.DataFrame(
            dict(
                fund_code=fund,
                nav_date=dates,
                unit_nav=[price(d.date()) for d in dates],
                observed_at=live.clock().isoformat(),
                source="synthetic",
            )
        )

    live.fetcher = fetch
    rules = live.funds[codes[0]].rules
    planned = _offset(first_prediction.target_nav_date, plan["protocol"]["holding_sessions"], rules)
    submit = exits._previous_session(planned, rules)
    payment = _offset(planned, rules.redemption_payment_sessions, rules)
    for day in (
        first_prediction.target_nav_date,
        _offset(first_prediction.target_nav_date, 1, rules),
        submit,
        planned,
        payment,
    ):
        clock[0] = datetime.combine(
            day, datetime.min.time(), ZoneInfo("Asia/Shanghai")
        ) + timedelta(hours=20, minutes=30)
        batch = live._capture_refresh_history()[3]
        for key in keys:
            exits.refresh_scenario(live, scenario_key=key, nav_batch=batch)
    results = [archive.archive_scenario(live, scenario_key=key) for key in keys]
    assert all(row["event"]["case"]["status"] == "observed" for row in results)
    assert {row["event"]["case"]["binary_label"] for row in results} == {0, 1}
    assert all(row["event"]["case"]["plan_id"] == plan["plan_id"] for row in results)


def real_prepared_pair(
    completed_run,
    monkeypatch,
    *,
    generic_carrier=False,
    with_promotion=False,
    short_window=False,
    min_excess="0",
    generic_version="v2",
):
    """真实生成同计划的两类影子结果，再按时间折训练。"""
    import json
    from datetime import date, datetime, timedelta
    from zoneinfo import ZoneInfo

    import pandas as pd
    from test_shadow_counterfactual_scenario import cold_setup

    from fund_research import sentiment_input_registry as inputs
    from fund_research import shadow_counterfactual_archive as archive
    from fund_research import shadow_counterfactual_exit as exits
    from fund_research import shadow_counterfactual_protocol as plans
    from fund_research import shadow_counterfactual_scenario as scenarios
    from fund_research import shadow_counterfactual_training as training
    from fund_research.models import EvidenceInput, ForecastInput
    from fund_research.paper import _offset

    original_register = plans.register_plan

    def register_short(session, policy):
        adjusted = {**policy, "holding_sessions": 3, "end_date": "2026-08-31"}
        return original_register(session, adjusted)

    with monkeypatch.context() as context:
        context.setattr(plans, "register_plan", register_short)
        live, clock, plan, legacy_run, first_intent, first_prediction = cold_setup.__wrapped__(
            completed_run
        )
    codes = sorted(live.funds)[:2]
    base = date(2026, 5, 18)

    def fetch(fund):
        dates = pd.bdate_range(end=clock[0].date(), periods=25)

        def price(day):
            if day <= base:
                return 1.24 - (len(pd.bdate_range(day, base)) - 1) * 0.01
            return 1.24 + (day - base).days * (0.015 if fund == codes[0] else -0.015)

        return pd.DataFrame(
            dict(
                fund_code=fund,
                nav_date=dates,
                unit_nav=[price(d.date()) for d in dates],
                observed_at=live.clock().isoformat(),
                source="synthetic",
            )
        )

    live.fetcher = fetch
    rules = live.funds[codes[0]].rules
    archived = []
    payment = first_prediction.target_nav_date
    for group in range(4):
        if group:
            clock[0] = datetime.combine(
                _offset(payment, 1, rules), datetime.min.time(), ZoneInfo("Asia/Shanghai")
            ) + timedelta(hours=20, minutes=31)
            live.cycle()
        cycle = json.loads((live.root / "cycle-latest.json").read_bytes())
        rows = [(first_intent, first_prediction)] if group == 0 else []
        for code in codes[1:] if group == 0 else codes:
            item = live.ledger.add_evidence(
                EvidenceInput(
                    url=f"https://example.org/group-{group}-{code}",
                    content="synthetic rising" if code == codes[0] else "synthetic falling",
                    query="fixture",
                    observed_at=live.clock(),
                    related_funds=[code],
                )
            )
            cutoff = live.clock() + timedelta(seconds=10)
            bundle = inputs.freeze_sentiment_inputs(
                live.ledger,
                live.paper,
                cycle_id=cycle["registry"]["cycle_id"],
                fund_code=code,
                method_id=first_prediction.method_id,
                evidence_ids=[item.evidence_id],
                information_cutoff=cutoff,
            )
            req = ForecastInput(
                fund_code=code,
                base_nav_date=cycle["base_nav_date"],
                target_nav_date=cycle["target_nav_date"],
                information_cutoff=cutoff,
                deadline=cycle["deadline"],
                p_up=0.8 if code == codes[0] else 0.99,
                method_id=first_prediction.method_id,
                evidence_ids=[item.evidence_id],
                data_snapshot_sha256=cycle["snapshot_sha256"],
                rationale="synthetic grouped case",
            )
            intent = executor.forecasts.freeze_forecast_intent(
                live.ledger, live.paper, bundle_id=bundle["event"]["bundle_id"], request=req
            )
            clock[0] = cutoff + timedelta(seconds=1)
            prediction = executor.forecasts.add_sentiment_forecast(
                live.ledger, live.paper, intent_id=intent["event"]["intent_id"]
            )["prediction"]
            rows.append((intent, prediction))
        keys = [
            scenarios.create_scenario(
                live,
                plan_id=plan["plan_id"],
                intent_id=intent["event"]["intent_id"],
                prediction_id=prediction.prediction_id,
            )["event"]["scenario_key"]
            for intent, prediction in rows
        ]
        target = rows[0][1].target_nav_date
        planned = _offset(target, 3, rules)
        submit = exits._previous_session(planned, rules)
        payment = _offset(planned, rules.redemption_payment_sessions, rules)
        for day in (target, _offset(target, 1, rules), submit, planned, payment):
            clock[0] = datetime.combine(
                day, datetime.min.time(), ZoneInfo("Asia/Shanghai")
            ) + timedelta(hours=20, minutes=30)
            batch = live._capture_refresh_history()[3]
            for key in keys:
                exits.refresh_scenario(live, scenario_key=key, nav_batch=batch)
        archived.extend(archive.archive_scenario(live, scenario_key=key) for key in keys)
    assert len(archived) == 8
    assert {row["event"]["case"]["binary_label"] for row in archived} == {0, 1}
    clock[0] += timedelta(seconds=1)
    policy = {
        "min_cases": 2,
        "min_dates": 1,
        "min_per_class": 1,
        "min_brier_improvement": 0.0,
        "candidate_order": ["numeric_logistic"],
        "evaluation_mode": "development_only",
        "status": "provisional",
    }
    result = training.evaluate_counterfactual_candidates(
        live,
        plan_id=plan["plan_id"],
        training_cutoff=clock[0],
        policy=policy,
        n_splits=2,
        min_train_samples=2,
    )
    assert result["status"] == "completed", result["reasons"]
    assert result["selected"] != "baseline", result
    from fund_research import shadow_counterfactual_model_registry as model_registry

    published = model_registry.publish_counterfactual_model(
        live,
        evaluation=result,
        policy=policy,
        plan_id=plan["plan_id"],
        training_cutoff=result["training_cutoff"],
        n_splits=2,
        min_train_samples=2,
    )
    assert published["status"] == "confirmed", published
    from fund_research import shadow_counterfactual_evaluation_plan as evaluation_plan

    start_at = live.clock() + timedelta(days=1)
    evaluation = evaluation_plan.register_future_evaluation(
        live,
        {
            "plan_id": plan["plan_id"],
            "model_id": published["event"]["model_id"],
            "start_at": start_at.isoformat(),
            "end_target_date": plan["protocol"]["end_date"],
        },
    )
    assert evaluation["status"] == "registered", evaluation
    import ast

    from test_provisional_candidate_selection import POLICY as LEGACY_POLICY
    from test_provisional_comparison_policy import policy as carrier_template

    from fund_research import fixed_horizon_paired_evidence as fixed_evidence
    from fund_research import fixed_horizon_paired_guard as fixed_guard
    from fund_research import provisional_model_registry as legacy_models
    from fund_research import provisional_paired_control as carrier_control
    from fund_research import provisional_paired_lot_liquidation as lot_terms

    carrier = carrier_template()
    carrier.update(
        nav_method_id=first_prediction.method_id,
        frozen_at=live.clock().isoformat(),
        start_at=start_at.isoformat(),
        end_date=plan["protocol"]["end_date"],
        buy_threshold=plan["protocol"]["buy_threshold"],
        funds={
            code: {"initial_budget": item["amount"], "rules": item["rules"]}
            for code, item in plan["protocol"]["funds"].items()
        },
    )
    if generic_carrier:
        from decimal import Decimal

        budget = Decimal(str(live.settings.initial_cash)) / len(carrier["funds"])
        for fund in carrier["funds"].values():
            fund["initial_budget"] = str(budget)
    if short_window:
        assert generic_carrier and with_promotion
        carrier["end_date"] = _offset(
            start_at.astimezone(ZoneInfo("Asia/Shanghai")).date(), 1, rules
        ).isoformat()
        carrier["evaluation"] = {
            **carrier["evaluation"],
            "min_completed": 1,
            "min_dates": 1,
            "min_excess_return": min_excess,
            "max_unknown_fraction": "0",
        }
    fixed_policy = {
        "policy_name": "real-synthetic",
        "shadow_plan_id": plan["plan_id"],
        "evaluation_plan_id": evaluation["event"]["plan_id"],
        "model_id": published["event"]["model_id"],
        "model_sha256": published["event"]["model_sha256"],
        "nav_method_id": first_prediction.method_id,
        "frozen_at": live.clock().isoformat(),
        "start_at": start_at.isoformat(),
        "end_date": carrier["end_date"],
        "observation_cutoff": plan["protocol"]["observation_cutoff"],
        "funds": carrier["funds"],
        "holding_sessions": plan["protocol"]["holding_sessions"],
        "buy_threshold": carrier["buy_threshold"],
        "sell_threshold": carrier["sell_threshold"],
        "min_fixed_horizon_probability": 0.6,
        "unavailable_buy_fallback": "hold",
    }
    parse = ast.parse

    def assume_ready(source, filename="<unknown>", *args, **kwargs):
        tree = parse(source, filename, *args, **kwargs)
        marker = (
            "EXECUTOR_IMPLEMENTATION_READY"
            if filename == "fixed_horizon_paired_executor.py"
            else "EVALUATOR_IMPLEMENTATION_READY"
            if with_promotion and filename == "fixed_horizon_promotion_v2_evaluation.py"
            else None
        )
        if marker:
            tree.body.append(
                ast.Assign(
                    targets=[ast.Name(id=marker, ctx=ast.Store())],
                    value=ast.Constant(value=True),
                )
            )
        return tree

    monkeypatch.setattr(fixed_guard.ast, "parse", assume_ready)
    monkeypatch.setattr(
        fixed_guard, "_LOADED_EXECUTOR_IDENTITY", fixed_guard._current_executor_identity()
    )
    if generic_carrier:
        from fund_research import fixed_horizon_paired_auto_plan as automatic
        from fund_research import fixed_horizon_paired_policy as fixed_policy_model
        from fund_research import paired_portfolio_protocol as directories
        from fund_research.generic_paired_carrier_policy import (
            GenericPairedCarrierPolicy,
            GenericPairedCarrierPolicyV3,
        )

        template = fixed_policy_model.FixedHorizonPairedPolicy.model_validate(
            fixed_policy
        ).model_dump(mode="json", exclude={"frozen_at"})
        generic_data = {
            **{
                key: carrier[key]
                for key in (
                    "nav_method_id",
                    "frozen_at",
                    "start_at",
                    "end_date",
                    "funds",
                    "buy_threshold",
                    "sell_threshold",
                    "evaluation",
                )
            },
            "fixed_template_sha256": directories._digest(template),
        }
        if generic_version == "v3":
            from decimal import Decimal

            generic_data.update(
                schema_version="generic_paired_carrier_v3",
                initial_cash=str(live.settings.initial_cash),
                equal_sleeve_cap=str(
                    (Decimal(str(live.settings.initial_cash)) / len(carrier["funds"])).quantize(
                        Decimal("0.01")
                    )
                ),
                cash_reserve=str(
                    Decimal(str(live.settings.initial_cash))
                    - sum(
                        (Decimal(item["initial_budget"]) for item in carrier["funds"].values()),
                        Decimal(0),
                    )
                ),
            )
            carrier = GenericPairedCarrierPolicyV3.model_validate(generic_data).model_dump(
                mode="json"
            )
        else:
            assert generic_version == "v2"
            carrier = GenericPairedCarrierPolicy.model_validate(generic_data).model_dump(
                mode="json"
            )
        prepared = automatic.reserve_plan(
            live,
            carrier_policy=carrier,
            fixed_policy_template=template,
            executor_identity=fixed_guard.executor_identity(),
        )
        initialized = carrier_control.initialize_comparison(
            live, carrier, preplan_id=prepared["plan_id"]
        )
    else:
        legacy_model = legacy_models.publish_provisional_candidate(
            live, legacy_run["run_id"], LEGACY_POLICY
        )
        carrier.update(
            candidate_model_id=legacy_model["model_id"],
            candidate_model_sha256=legacy_model["model_sha256"],
        )
        initialized = carrier_control.initialize_comparison(live, carrier)
    carrier_id = initialized["protocol"]["protocol_id"]
    assert lot_terms.register_lot_terms(live, carrier_id)["status"] == "ready"
    if generic_carrier:
        finalized = automatic.finalize_plan(
            live, plan_id=prepared["plan_id"], paired_path=initialized["paired_path"]
        )
        assert finalized["status"] == "ready", finalized
        fixed_policy = finalized["event"]["identity"]["fixed_policy"]
    else:
        fixed_policy["frozen_at"] = live.clock().isoformat()
    registered = fixed_evidence.register_policy(
        live, initialized["paired_path"], carrier_protocol_id=carrier_id, policy=fixed_policy
    )
    assert registered["status"] == "observed", registered
    if with_promotion:
        assert generic_carrier
        from fund_research import fixed_horizon_promotion_evaluator_binding as bindings
        from fund_research import fixed_horizon_promotion_v2 as promotion_v2

        monkeypatch.setattr(bindings, "_LOADED_IDENTITY", bindings._current_identity())
        limits = {
            **carrier["evaluation"],
            "min_opportunities": carrier["evaluation"]["min_completed"],
            "min_opportunity_dates": carrier["evaluation"]["min_dates"],
            "max_single_loss": "0.1",
        }
        policy_result = promotion_v2.register_promotion(
            live,
            initialized["paired_path"],
            fixed_policy_id=registered["event"]["record_id"],
            thresholds=limits,
        )
        assert policy_result["status"] == "observed", policy_result
        bound = bindings.register_binding(
            live, initialized["paired_path"], promotion_id=policy_result["event"]["record_id"]
        )
        assert bound["status"] == "observed", bound
        live._synthetic_v2_promotion = (
            policy_result["event"]["record_id"],
            bound["event"]["record_id"],
        )
    from fund_research import shadow_counterfactual_evaluation_signal as evaluation_signal

    clock[0] = start_at + timedelta(minutes=1)
    live.cycle()
    future_cycle = json.loads((live.root / "cycle-latest.json").read_bytes())
    code = sorted(live.funds)[0]
    evidence_row = live.ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/future-v2",
            content="synthetic rising",
            query="fixture",
            observed_at=live.clock(),
            related_funds=[code],
        )
    )
    cutoff = live.clock() + timedelta(seconds=10)
    bundle = inputs.freeze_sentiment_inputs(
        live.ledger,
        live.paper,
        cycle_id=future_cycle["registry"]["cycle_id"],
        fund_code=code,
        method_id=first_prediction.method_id,
        evidence_ids=[evidence_row.evidence_id],
        information_cutoff=cutoff,
    )
    request = ForecastInput(
        fund_code=code,
        base_nav_date=future_cycle["base_nav_date"],
        target_nav_date=future_cycle["target_nav_date"],
        information_cutoff=cutoff,
        deadline=future_cycle["deadline"],
        p_up=0.8,
        method_id=first_prediction.method_id,
        evidence_ids=[evidence_row.evidence_id],
        data_snapshot_sha256=future_cycle["snapshot_sha256"],
        rationale="future v2 synthetic",
    )
    future_intent = executor.forecasts.freeze_forecast_intent(
        live.ledger, live.paper, bundle_id=bundle["event"]["bundle_id"], request=request
    )
    clock[0] = cutoff + timedelta(seconds=1)
    forecast = executor.forecasts.add_sentiment_forecast(
        live.ledger, live.paper, intent_id=future_intent["event"]["intent_id"]
    )["prediction"]
    signal = evaluation_signal.record_evaluation_signal(
        live,
        evaluation_plan_id=evaluation["event"]["plan_id"],
        intent_id=future_intent["event"]["intent_id"],
        prediction_id=forecast.prediction_id,
    )
    assert signal["status"] == "predicted", signal
    action = fixed_evidence.freeze_action(
        live,
        initialized["paired_path"],
        policy_id=registered["event"]["record_id"],
        intent_id=future_intent["event"]["intent_id"],
        prediction_id=forecast.prediction_id,
    )
    assert action["status"] == "observed", action
    result = executor.apply_fixed_action(
        live,
        initialized["paired_path"],
        policy_id=registered["event"]["record_id"],
        action_id=action["event"]["record_id"],
    )
    assert result["observation_status"] == "observed"
    assert action["event"]["identity"]["decision"]["signal_status"] == "signal_available"
    if short_window:
        second_code = sorted(live.funds)[1]
        second_evidence = live.ledger.add_evidence(
            EvidenceInput(
                url="https://example.org/future-v2-losing",
                content="synthetic falling",
                query="fixture",
                observed_at=live.clock(),
                related_funds=[second_code],
            )
        )
        second_cutoff = live.clock() + timedelta(seconds=10)
        second_bundle = inputs.freeze_sentiment_inputs(
            live.ledger,
            live.paper,
            cycle_id=future_cycle["registry"]["cycle_id"],
            fund_code=second_code,
            method_id=first_prediction.method_id,
            evidence_ids=[second_evidence.evidence_id],
            information_cutoff=second_cutoff,
        )
        second_request = ForecastInput(
            fund_code=second_code,
            base_nav_date=future_cycle["base_nav_date"],
            target_nav_date=future_cycle["target_nav_date"],
            information_cutoff=second_cutoff,
            deadline=future_cycle["deadline"],
            p_up=0.8,
            method_id=first_prediction.method_id,
            evidence_ids=[second_evidence.evidence_id],
            data_snapshot_sha256=future_cycle["snapshot_sha256"],
            rationale="synthetic losing fund and missing signal",
        )
        second_intent = executor.forecasts.freeze_forecast_intent(
            live.ledger,
            live.paper,
            bundle_id=second_bundle["event"]["bundle_id"],
            request=second_request,
        )
        clock[0] = second_cutoff + timedelta(seconds=1)
        second_forecast = executor.forecasts.add_sentiment_forecast(
            live.ledger, live.paper, intent_id=second_intent["event"]["intent_id"]
        )["prediction"]
        second_action = fixed_evidence.freeze_action(
            live,
            initialized["paired_path"],
            policy_id=registered["event"]["record_id"],
            intent_id=second_intent["event"]["intent_id"],
            prediction_id=second_forecast.prediction_id,
        )
        assert second_action["status"] == "observed", second_action
        assert second_action["event"]["identity"]["decision"]["signal_status"] != "signal_available"
        second_result = executor.apply_fixed_action(
            live,
            initialized["paired_path"],
            policy_id=registered["event"]["record_id"],
            action_id=second_action["event"]["record_id"],
        )
        assert second_result["observation_status"] == "observed"
        assert second_result["arms"]["baseline"]["intent"]["action"] == "buy"
        assert second_result["arms"]["candidate"]["intent"]["action"] == "hold"
    from fund_research import provisional_paired_refresh as paired_refresh

    for day in (forecast.target_nav_date, _offset(forecast.target_nav_date, 1, rules)):
        clock[0] = datetime.combine(
            day, datetime.min.time(), ZoneInfo("Asia/Shanghai")
        ) + timedelta(hours=20, minutes=30)
        batch = live._capture_refresh_history()[3]
        paired_refresh.refresh_paired(live, initialized["paired_path"], batch)
    if short_window:
        return live, clock, initialized, plan, fetch, rules
    clock[0] += timedelta(minutes=1)
    live.cycle()
    cycle2 = json.loads((live.root / "cycle-latest.json").read_bytes())
    evidence2 = live.ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/future-v2-next",
            content="synthetic rising next",
            query="fixture",
            observed_at=live.clock(),
            related_funds=[code],
        )
    )
    cutoff2 = live.clock() + timedelta(seconds=10)
    bundle2 = inputs.freeze_sentiment_inputs(
        live.ledger,
        live.paper,
        cycle_id=cycle2["registry"]["cycle_id"],
        fund_code=code,
        method_id=first_prediction.method_id,
        evidence_ids=[evidence2.evidence_id],
        information_cutoff=cutoff2,
    )
    request2 = ForecastInput(
        fund_code=code,
        base_nav_date=cycle2["base_nav_date"],
        target_nav_date=cycle2["target_nav_date"],
        information_cutoff=cutoff2,
        deadline=cycle2["deadline"],
        p_up=0.8,
        method_id=first_prediction.method_id,
        evidence_ids=[evidence2.evidence_id],
        data_snapshot_sha256=cycle2["snapshot_sha256"],
        rationale="future v2 synthetic next",
    )
    intent2 = executor.forecasts.freeze_forecast_intent(
        live.ledger, live.paper, bundle_id=bundle2["event"]["bundle_id"], request=request2
    )
    clock[0] = cutoff2 + timedelta(seconds=1)
    forecast2 = executor.forecasts.add_sentiment_forecast(
        live.ledger, live.paper, intent_id=intent2["event"]["intent_id"]
    )["prediction"]
    signal2 = evaluation_signal.record_evaluation_signal(
        live,
        evaluation_plan_id=evaluation["event"]["plan_id"],
        intent_id=intent2["event"]["intent_id"],
        prediction_id=forecast2.prediction_id,
    )
    assert signal2["status"] == "predicted", signal2
    action2 = fixed_evidence.freeze_action(
        live,
        initialized["paired_path"],
        policy_id=registered["event"]["record_id"],
        intent_id=intent2["event"]["intent_id"],
        prediction_id=forecast2.prediction_id,
    )
    assert action2["status"] == "observed", action2
    result2 = executor.apply_fixed_action(
        live,
        initialized["paired_path"],
        policy_id=registered["event"]["record_id"],
        action_id=action2["event"]["record_id"],
    )
    assert result2["observation_status"] == "observed"
    assert result2["arms"]["baseline"]["advice"]["status"] == "blocked"
    assert result2["arms"]["baseline"]["advice"]["result"]["reason"] == "already_holding"
    return live, clock, initialized, plan, fetch, rules


def test_real_shadow_cases_support_temporal_training(completed_run, monkeypatch):
    real_prepared_pair(completed_run, monkeypatch)


@pytest.mark.parametrize("observed", [True, False])
def test_later_fund_requires_observed_skip(execution, monkeypatch, observed):
    from copy import deepcopy

    from fund_research import fixed_horizon_paired_skip as skip

    live, _, path = execution
    original = executor.evidence._records
    policies = original(live.ledger, _instant(live.clock()), executor.evidence._POLICIES, "", "")
    actions, _, _ = original(
        live.ledger, _instant(live.clock()), executor.evidence._ACTIONS, "", ""
    )
    first = actions["action-event"]
    policy = policies[0]["policy-event"]["identity"]["policy"]
    code = sorted(policy["funds"])[1]
    verified = executor.forecasts.verify_forecast_prediction(None, None)
    prediction = verified["prediction"].model_copy(
        update={"fund_code": code, "prediction_id": "later-prediction"}
    )
    monkeypatch.setattr(
        executor.forecasts,
        "verify_forecast_prediction",
        lambda *_a, **_k: {**verified, "prediction": prediction},
    )
    decision = executor.mapping.compare_fixed_horizon_actions(
        policy, prediction, intent_id="later-intent", observed_at=live.clock()
    )
    action = deepcopy(first)
    action["identity"].update(
        fund_code=code,
        prediction_id="later-prediction",
        intent_id="later-intent",
        decision=decision,
    )
    monkeypatch.setattr(
        executor.evidence,
        "_records",
        lambda _l, _n, name, *_a: (
            policies
            if name == executor.evidence._POLICIES
            else (
                {"action-event": action},
                {"action-event": {}},
                {"action-event": {"observed_at": "2026-04-27T20:10:59+08:00"}},
            )
        ),
    )
    skipped = {
        "event_id": "skip-event",
        "identity": {
            "policy_id": "policy",
            "carrier_protocol_id": action["identity"]["carrier_protocol_id"],
            "fund_code": sorted(policy["funds"])[0],
            "target_date": action["identity"]["target_date"],
            "policy_event_sha256": "policy-hash",
            "policy_final_sha256": "policy-final",
        },
    }
    monkeypatch.setattr(
        skip,
        "records",
        lambda *_: (
            {"skip-event": skipped},
            {},
            {"skip-event": {"observed_at": "2026-04-27T20:10:58+08:00"}} if observed else {},
        ),
    )
    if not observed:
        with pytest.raises(ValueError, match="observed skip unavailable"):
            executor.apply_fixed_action(live, path, policy_id="policy", action_id="action")
    else:
        result = executor.apply_fixed_action(live, path, policy_id="policy", action_id="action")
        assert result["observation_status"] == "observed"


@pytest.mark.parametrize(
    "case", ["valid", "orphan", "wrong_account", "wrong_order", "wrong_fund", "v1"]
)
def test_liquidation_requests_require_matched_v2_proofs(case):
    rules = {"calendar": "XSHG"}
    order = {
        "order_id": "o1",
        "fund_code": "003096",
        "side": "sell",
        "execution_date": "2026-05-01",
        "prediction_id": None,
        "rules": rules,
        "amount": None,
        "units": "2",
    }
    state = {"account_id": "a", "policy": {"arm": "baseline"}, "orders": [order], "advices": []}
    view = {
        "identity": {"protocol": {"funds": {"003096": {"rules": rules}}}},
        "accounts": {"a": state},
    }
    payload = {
        key: order[key]
        for key in (
            "fund_code",
            "side",
            "execution_date",
            "prediction_id",
            "rules",
            "amount",
            "units",
        )
    }
    proofs = {("a", "o1"): {"kind": "liquidation_v2", "order_id": "o1", "request_id": "r1"}}
    if case == "orphan":
        proofs = {}
    elif case == "wrong_account":
        proofs = {("other", "o1"): next(iter(proofs.values()))}
    elif case == "wrong_order":
        proofs = {("a", "other"): next(iter(proofs.values()))}
    elif case == "wrong_fund":
        order["fund_code"] = "999999"
    elif case == "v1":
        proofs[("a", "o1")]["kind"] = "liquidation_v1"
    with sqlite3.connect(":memory:") as db:
        db.execute(
            "CREATE TABLE requests (account TEXT, request TEXT, payload TEXT, order_id TEXT)"
        )
        executor._table(db)
        db.execute(
            "INSERT INTO requests VALUES (?, ?, ?, ?)", ("a", "r1", json.dumps(payload), "o1")
        )
        if case == "valid":
            executor._validate_results(
                db, view, {}, allow_settled=True, verified_liquidation_requests=proofs
            )
        else:
            with pytest.raises(ValueError):
                executor._validate_results(
                    db, view, {}, allow_settled=True, verified_liquidation_requests=proofs
                )
