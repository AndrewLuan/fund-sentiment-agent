"""离线验证 v2 评价器事前源码、环境和政策证明绑定。"""

import socket
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import pytest
from filelock import Timeout
from test_fixed_horizon_paired_auto_plan import setup_plan as setup_plan
from test_fixed_horizon_paired_defaults import automatic as automatic
from test_fixed_horizon_promotion_v2 import _register as register_policy
from test_fixed_horizon_promotion_v2 import v2_registered as v2_registered
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_paired_control import ticking_prepared as ticking_prepared

from fund_research import fixed_horizon_promotion_evaluator_binding as binder
from fund_research import fixed_horizon_promotion_v2 as policy
from fund_research import provisional_paired_control as control
from fund_research.paper import _instant


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic evaluator binding attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


@pytest.fixture
def source_tree(tmp_path, monkeypatch):
    folder = tmp_path / "synthetic-evaluator"
    folder.mkdir()
    for name in binder._MODULES:
        functions = binder._REQUIRED_ENTRIES.get(name, ())
        text = "\n".join(f"def {entry}():\n    return None\n" for entry in functions) or "pass\n"
        if name == binder._RUNTIME_MODULE:
            text += "\nEVALUATOR_IMPLEMENTATION_READY = True\n"
        (folder / name).write_text(text)
    monkeypatch.setattr(binder, "_SOURCE_ROOT", folder.resolve())
    monkeypatch.setattr(binder, "_LOADED_IDENTITY", binder._current_identity())
    return folder


@pytest.fixture
def policy_case(v2_registered, source_tree):
    live, clock, _, path, _ = v2_registered
    saved = register_policy(v2_registered)
    assert saved["status"] == "observed"
    return live, clock, path, saved["event"]["record_id"], saved


def _register(case):
    live, _, path, policy_id, _ = case
    return binder.register_binding(live, path, promotion_id=policy_id)


def test_prestart_binding_pins_actual_policy_and_current_implementation(policy_case):
    live, _, path, promotion_id, proof = policy_case
    saved = _register(policy_case)
    assert saved["status"] == "observed", saved
    assert saved["created"]
    same = _register(policy_case)
    assert same["status"] == "observed" and not same["created"]
    assert same["event"] == saved["event"]
    actual = binder.read_binding(live, path, saved["event"]["record_id"])
    assert actual["status"] == "registered", actual
    body = actual["binding"]
    assert body["promotion_id"] == promotion_id
    assert body["promotion_event_sha256"] == proof["event"]["event_sha256"]
    assert body["promotion_final_sha256"] == proof["final_observation"]["final_sha256"]
    assert (
        body["promotion_final_sync_sha256"]
        == proof["final_sync_observation"]["sync_observation_sha256"]
    )
    assert (
        body["promotion_final_sync_observed_at"] == proof["final_sync_observation"]["observed_at"]
    )
    assert (
        _instant(body["promotion_final_sync_observed_at"])
        < _instant(saved["event"]["recorded_at"])
        < _instant(body["promotion_deadline"])
    )
    assert actual["final_sync_observation"]["final_sha256"] == actual["final"]["final_sha256"]
    assert body["implementation"] == binder.evaluator_identity()
    assert body["implementation"]["entrypoint"]["function"] == "evaluate_promotion"
    assert actual["independent_time_authentication"] == "unknown"
    assert actual["runtime_source_equivalence"] == "unknown"
    assert actual["transitive_dependency_authentication"] == "unknown"
    assert actual["final_observation_durability_authentication"] == "unknown"
    assert not actual["execution_authorized"] and not actual["formal_model_authorization"]
    assert len(live.ledger._read(binder._EVENTS)) == 1
    live.settings = live.settings.model_copy(update={"enabled": False})
    assert binder.read_binding(live, path, saved["event"]["record_id"])["status"] == "registered"


@pytest.mark.parametrize("damage", ["missing_file", "missing_entry", "not_ready", "syntax"])
def test_missing_or_incomplete_evaluator_never_records(policy_case, source_tree, damage):
    live, _, _, _, _ = policy_case
    path = source_tree / binder._RUNTIME_MODULE
    if damage == "missing_file":
        path.unlink()
    elif damage == "missing_entry":
        path.write_text("EVALUATOR_IMPLEMENTATION_READY = True\n")
    elif damage == "not_ready":
        path.write_text("def evaluate_promotion():\n    pass\n")
    else:
        path.write_text("not valid !!!")
    result = _register(policy_case)
    assert result["status"] == "waiting" and result["reason"] == "evaluator_or_policy_unavailable"
    assert not live.ledger._read(binder._EVENTS)


def test_evaluator_source_change_rejects_read_and_new_identity(
    policy_case, source_tree, monkeypatch
):
    live, _, path, _, _ = policy_case
    saved = _register(policy_case)
    target = source_tree / "provisional_paired_evaluation.py"
    target.write_text(target.read_text() + "\n# changed source\n")
    assert binder.read_binding(live, path, saved["event"]["record_id"])["status"] == "unknown"
    assert _register(policy_case)["status"] == "waiting"
    # 模拟进程在实际源码变化后重新加载，已冻结身份仍不允许替换。
    monkeypatch.setattr(binder, "_LOADED_IDENTITY", binder._current_identity())
    changed = _register(policy_case)
    assert (
        changed["status"] == "unknown" and changed["reason"] == "evaluator_identity_already_fixed"
    )
    assert len(live.ledger._read(binder._EVENTS)) == 1


def test_late_registration_and_missing_policy_observation_never_backfill(policy_case):
    live, clock, path, policy_id, proof = policy_case
    clock[0] = _instant(
        proof["event"]["identity"]["promotion"]["registration_deadline"]
    ) + timedelta(seconds=1)
    result = _register(policy_case)
    assert (
        result["status"] == "waiting"
        and result["reason"] == "evaluator_registration_window_unavailable"
    )
    assert not live.ledger._read(binder._EVENTS)
    (live.ledger.root / f"{policy._FINALS}_sync_observations.jsonl").unlink()
    result = binder.register_binding(live, path, promotion_id=policy_id)
    assert result["status"] == "waiting"
    assert not live.ledger._read(binder._EVENTS)


@pytest.mark.parametrize(
    "failure",
    ["final_append", "final_sync", "sync_and_marker", "cross_deadline", "observation_sync"],
)
def test_interrupted_completion_stays_unknown_without_duplicate(policy_case, monkeypatch, failure):
    live, clock, path, _, proof = policy_case
    append, sync = live.ledger._append, control._sync
    deadline = _instant(proof["event"]["identity"]["promotion"]["registration_deadline"])

    def interrupted_append(name, value):
        if name == binder._FINALS + "_uncertainties" and failure == "sync_and_marker":
            raise OSError("synthetic marker failure")
        result = append(name, value)
        if name == binder._FINALS and failure == "final_append":
            raise OSError("synthetic append failure")
        return result

    def interrupted_sync(ledger, name, check):
        if name == binder._FINALS and failure in {"final_sync", "sync_and_marker"}:
            raise OSError("synthetic sync failure")
        if name == binder._FINALS + "_sync_observations" and failure == "observation_sync":
            raise OSError("synthetic sync observation failure")
        result = sync(ledger, name, check)
        if name == binder._FINALS and failure == "cross_deadline":
            clock[0] = deadline
        return result

    monkeypatch.setattr(live.ledger, "_append", interrupted_append)
    monkeypatch.setattr(control, "_sync", interrupted_sync)
    result = _register(policy_case)
    assert result["status"] == "unknown"
    monkeypatch.setattr(live.ledger, "_append", append)
    monkeypatch.setattr(control, "_sync", sync)
    events = live.ledger._read(binder._EVENTS)
    assert len(events) == 1
    assert binder.read_binding(live, path, events[0]["record_id"])["status"] == "unknown"
    retry = _register(policy_case)
    assert retry["status"] in {"unknown", "waiting"}
    assert len(live.ledger._read(binder._EVENTS)) == 1


def test_source_changes_after_event_are_not_accepted(policy_case, source_tree, monkeypatch):
    live, _, path, _, _ = policy_case
    target = source_tree / "provisional_paired_evaluation.py"
    original_content = target.read_text()
    sync = control._sync

    def changing(ledger, name, check):
        result = sync(ledger, name, check)
        if name == binder._OBSERVATIONS:
            target.write_text(original_content + "\n# changed during registration\n")
        return result

    monkeypatch.setattr(control, "_sync", changing)
    result = _register(policy_case)
    assert result["status"] == "unknown"
    monkeypatch.setattr(control, "_sync", sync)
    target.write_text(original_content)
    events = live.ledger._read(binder._EVENTS)
    assert len(events) == 1
    assert binder.read_binding(live, path, events[0]["record_id"])["status"] == "unknown"
    assert _register(policy_case)["status"] == "unknown"
    assert len(live.ledger._read(binder._EVENTS)) == 1


def test_policy_final_observation_loss_invalidates_binding(policy_case):
    live, _, path, _, _ = policy_case
    saved = _register(policy_case)
    (live.ledger.root / f"{policy._FINALS}_sync_observations.jsonl").unlink()
    result = binder.read_binding(live, path, saved["event"]["record_id"])
    assert result["status"] == "unknown"


def test_concurrent_registration_keeps_one_identity(policy_case):
    live, _, path, _, _ = policy_case

    def run(_):
        try:
            return _register(policy_case)
        except Timeout:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, range(2)))
    assert all(item is None or item["status"] in {"waiting", "observed"} for item in results)
    successes = [item for item in results if item is not None and item["status"] == "observed"]
    assert successes and sum(item.get("created", False) for item in successes) == 1
    assert len(live.ledger._read(binder._EVENTS)) == 1
    assert (
        binder.read_binding(live, path, successes[0]["event"]["record_id"])["status"]
        == "registered"
    )
