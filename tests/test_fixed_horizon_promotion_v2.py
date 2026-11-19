"""隔离账本验证通用载体晋升政策的事前身份、时间与恢复。"""

import json
import socket
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import timedelta

import pytest
from filelock import Timeout
from test_fixed_horizon_paired_auto_plan import setup_plan as setup_plan
from test_fixed_horizon_paired_defaults import automatic as automatic
from test_fixed_horizon_paired_evidence import fixed as fixed
from test_fixed_horizon_paired_evidence import register as register_fixed
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_liquidation_terms import controlled as controlled
from test_provisional_paired_control import ticking_prepared as ticking_prepared

from fund_research import fixed_horizon_promotion_v2 as promotion
from fund_research import generic_paired_carrier_registry as generic
from fund_research import paired_portfolio_protocol as directories
from fund_research import provisional_paired_control as control
from fund_research import provisional_paired_lot_liquidation as lots
from fund_research.paper import _instant


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic promotion attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


@pytest.fixture
def v2_registered(automatic):
    live, clock, prepare = automatic
    result = prepare()
    assert result["status"] == "ready", result
    path = live.root / "provisional-paired" / f"{result['protocol_id']}.sqlite3"
    event = live.ledger._read(generic._EVENTS)[0]
    limits = {
        **event["identity"]["policy"]["evaluation"],
        "min_opportunities": event["identity"]["policy"]["evaluation"]["min_completed"],
        "min_opportunity_dates": event["identity"]["policy"]["evaluation"]["min_dates"],
        "max_single_loss": "0.1",
    }
    return live, clock, result, path, limits


def _register(case, limits=None):
    live, _, result, path, original = case
    return promotion.register_promotion(
        live,
        path,
        fixed_policy_id=result["policy_id"],
        thresholds=original if limits is None else limits,
    )


def test_v2_policy_binds_existing_proofs_and_is_idempotent(v2_registered):
    live, _, original, path, limits = v2_registered
    saved = _register(v2_registered)
    assert saved["status"] == "observed", saved
    again = _register(v2_registered)
    assert not again["created"] and again["event"] == saved["event"]
    registered = promotion.read_promotion(live, path, saved["event"]["record_id"])
    assert registered["status"] == "registered", registered
    assert registered["lot_terms_completion_durability_authentication"] == "unknown"
    assert registered["lot_terms_prior_failure_resolution"] == "unknown"
    policy = registered["promotion"]
    assert policy["schema_version"] == promotion._SCHEMA
    assert policy["fixed_policy_id"] == original["policy_id"]
    assert policy["carrier_protocol_id"] == original["protocol_id"]
    assert policy["thresholds"] == promotion.PromotionThresholds.model_validate(limits).model_dump(
        mode="json"
    )
    assert policy["fixed_policy"]["model_id"] and policy["fixed_policy"]["evaluation_plan_id"]
    assert policy["liquidation"]["completion_observation_sha256"]
    assert policy["evaluation_implementation"] == "not_yet_frozen"
    assert (
        registered["final_sync_observation"]["final_sha256"] == registered["final"]["final_sha256"]
    )
    assert policy["single_loss_scope"] == "candidate_batch_net_profit_over_buy_amount"
    assert registered["evaluation_implementation_authentication"] == "unknown"
    assert not registered["formal_model_authorization"] and not registered["execution_authorized"]
    assert registered["independent_time_authentication"] == "unknown"
    assert len(live.ledger._read(promotion._EVENTS)) == 1
    live.settings = live.settings.model_copy(update={"enabled": False})
    assert (
        promotion.read_promotion(live, path, saved["event"]["record_id"])["status"] == "registered"
    )


def test_changed_thresholds_cannot_replace_same_policy(v2_registered):
    saved = _register(v2_registered)
    limits = deepcopy(v2_registered[4])
    limits["max_single_loss"] = "0.2"
    with pytest.raises(ValueError, match="already fixed"):
        _register(v2_registered, limits)
    assert len(v2_registered[0].ledger._read(promotion._EVENTS)) == 1
    assert saved["status"] == "observed"


def test_mismatched_carrier_thresholds_refused_before_write(v2_registered):
    limits = deepcopy(v2_registered[4])
    limits["max_drawdown"] = "0.9"
    with pytest.raises(ValueError, match="differ from frozen carrier"):
        _register(v2_registered, limits)
    assert not v2_registered[0].ledger._read(promotion._EVENTS)


@pytest.mark.parametrize("change", ["missing", "extra", "negative_loss", "few_opportunities"])
def test_complete_valid_thresholds_are_required(v2_registered, change):
    limits = deepcopy(v2_registered[4])
    if change == "missing":
        del limits["max_single_loss"]
    elif change == "extra":
        limits["unrecognized"] = "x"
    elif change == "negative_loss":
        limits["max_single_loss"] = "-0.1"
    else:
        limits["min_opportunities"] = 0
    with pytest.raises(ValueError):
        _register(v2_registered, limits)
    assert not v2_registered[0].ledger._read(promotion._EVENTS)


def test_late_policy_cannot_be_backfilled(v2_registered):
    live, clock, _, _, _ = v2_registered
    events = live.ledger._read(generic._EVENTS)
    clock[0] = _instant(events[0]["identity"]["policy"]["start_at"]) + timedelta(seconds=1)
    result = _register(v2_registered)
    assert result["status"] == "waiting" and result["reason"] == "promotion_window_unavailable"
    assert not live.ledger._read(promotion._EVENTS)


def test_incomplete_policy_is_unknown_and_cannot_be_replaced(v2_registered, monkeypatch):
    live, _, _, path, _ = v2_registered
    original_sync = control._sync

    def fail(ledger, name, check):
        if name == promotion._OBSERVATIONS:
            raise OSError("synthetic interruption")
        return original_sync(ledger, name, check)

    monkeypatch.setattr(control, "_sync", fail)
    with pytest.raises(OSError, match="synthetic interruption"):
        _register(v2_registered)
    monkeypatch.setattr(control, "_sync", original_sync)
    retry = _register(v2_registered)
    assert retry["status"] == "unknown" and not retry["created"]
    assert promotion.read_promotion(live, path, retry["event"]["record_id"])["status"] == "unknown"
    assert len(live.ledger._read(promotion._EVENTS)) == 1
    assert not live.ledger._read(promotion._FINALS)


def test_final_sync_crossing_start_is_unknown(v2_registered, monkeypatch):
    live, clock, _, path, _ = v2_registered
    original_sync = control._sync
    deadline = _instant(live.ledger._read(generic._EVENTS)[0]["identity"]["policy"]["start_at"])

    def crossing(ledger, name, check):
        result = original_sync(ledger, name, check)
        if name == promotion._FINALS:
            clock[0] = deadline
        return result

    monkeypatch.setattr(control, "_sync", crossing)
    result = _register(v2_registered)
    assert result["status"] == "unknown"
    monkeypatch.setattr(control, "_sync", original_sync)
    assert promotion.read_promotion(live, path, result["event"]["record_id"])["status"] == "unknown"


@pytest.mark.parametrize("failure", ["append_final", "sync_final", "sync_and_marker"])
def test_final_write_failure_never_creates_a_second_policy(v2_registered, monkeypatch, failure):
    live, _, _, path, _ = v2_registered
    append, sync = live.ledger._append, control._sync

    def interrupted_append(name, row):
        if name == promotion._FINALS + "_uncertainties" and failure == "sync_and_marker":
            raise OSError("synthetic uncertainty interruption")
        result = append(name, row)
        if name == promotion._FINALS and failure == "append_final":
            raise OSError("synthetic final append interruption")
        return result

    def interrupted_sync(ledger, name, check):
        if name == promotion._FINALS and failure in {"sync_final", "sync_and_marker"}:
            raise OSError("synthetic final sync interruption")
        return sync(ledger, name, check)

    monkeypatch.setattr(live.ledger, "_append", interrupted_append)
    monkeypatch.setattr(control, "_sync", interrupted_sync)
    with pytest.raises(OSError):
        _register(v2_registered)
    monkeypatch.setattr(live.ledger, "_append", append)
    monkeypatch.setattr(control, "_sync", sync)
    retry = _register(v2_registered)
    assert retry["status"] == "unknown" and not retry["created"]
    assert promotion.read_promotion(live, path, retry["event"]["record_id"])["status"] == "unknown"
    assert len(live.ledger._read(promotion._EVENTS)) == 1


def test_concurrent_registration_produces_one_identity(v2_registered):
    live, _, _, path, _ = v2_registered

    def register():
        try:
            return _register(v2_registered)
        except Timeout:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: register(), range(2)))
    successes = [result for result in results if result is not None]
    assert successes and sum(result["created"] for result in successes) == 1
    assert len({result["event"]["record_id"] for result in successes}) == 1
    assert len(live.ledger._read(promotion._EVENTS)) == 1
    assert (
        promotion.read_promotion(live, path, successes[0]["event"]["record_id"])["status"]
        == "registered"
    )


def test_liquidation_proof_loss_invalidates_read(v2_registered):
    live, _, _, path, _ = v2_registered
    saved = _register(v2_registered)
    (live.ledger.root / f"{lots._V2_OBS}.jsonl").unlink()
    result = promotion.read_promotion(live, path, saved["event"]["record_id"])
    assert result["status"] == "unknown"
    assert result["reason"] == "promotion_binding_unavailable"


def test_model_file_unavailable_invalidates_read(v2_registered, monkeypatch):
    live, _, _, path, _ = v2_registered
    saved = _register(v2_registered)
    read = promotion.trusted_model_bytes.read_bytes

    def unavailable(folder, digest):
        if folder.name == "shadow-counterfactual-models":
            raise OSError("synthetic missing model bytes")
        return read(folder, digest)

    monkeypatch.setattr(promotion.trusted_model_bytes, "read_bytes", unavailable)
    result = promotion.read_promotion(live, path, saved["event"]["record_id"])
    assert result["status"] == "unknown" and result["reason"] == "promotion_binding_unavailable"
    assert "synthetic missing model bytes" in result["detail"]


def test_carrier_source_change_during_registration_keeps_unknown(v2_registered, monkeypatch):
    live, _, _, path, _ = v2_registered
    sync, source = control._sync, generic._source

    def changing(ledger, name, check):
        result = sync(ledger, name, check)
        if name == promotion._OBSERVATIONS:
            monkeypatch.setattr(generic, "_source", lambda: "f" * 64)
        return result

    monkeypatch.setattr(control, "_sync", changing)
    with pytest.raises(ValueError, match="carrier binding unavailable"):
        _register(v2_registered)
    monkeypatch.setattr(control, "_sync", sync)
    monkeypatch.setattr(generic, "_source", source)
    retry = _register(v2_registered)
    assert retry["status"] == "unknown" and not retry["created"]
    assert promotion.read_promotion(live, path, retry["event"]["record_id"])["status"] == "unknown"
    assert len(live.ledger._read(promotion._EVENTS)) == 1


def test_unknown_promotion_schema_is_rejected(v2_registered):
    live, _, _, path, _ = v2_registered
    saved = _register(v2_registered)
    ledger_file = live.ledger.root / f"{promotion._EVENTS}.jsonl"
    row = live.ledger._read(promotion._EVENTS)[0]
    row["identity"]["promotion"]["schema_version"] = "unknown"
    row["record_id"] = directories._digest(row["identity"])
    row["event_sha256"] = directories._digest(
        {key: value for key, value in row.items() if key != "event_sha256"}
    )
    ledger_file.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError):
        promotion.read_promotion(live, path, saved["event"]["record_id"])


def test_legacy_carrier_cannot_be_relabelled_as_generic(fixed):
    live, _, initialized, _ = fixed
    policy = register_fixed(fixed)
    limits = {
        **initialized["protocol"]["protocol"]["evaluation"],
        "min_opportunities": 10,
        "min_opportunity_dates": 10,
        "max_single_loss": "0.1",
    }
    with pytest.raises(ValueError):
        promotion.register_promotion(
            live,
            initialized["paired_path"],
            fixed_policy_id=policy["event"]["record_id"],
            thresholds=limits,
        )
    assert not live.ledger._read(promotion._EVENTS)
