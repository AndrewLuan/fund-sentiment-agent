"""离线验证单条影子建议的到账案例归档。"""

import inspect
import os
from contextlib import nullcontext
from datetime import datetime, time, timedelta
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4
from zoneinfo import ZoneInfo

import pytest
from test_shadow_advice_horizon_binding import bound as bound
from test_shadow_advice_horizon_execution import _ready
from test_shadow_advice_horizon_protocol import configured as configured

from fund_research import provisional_paired_refresh as nav_batches
from fund_research import shadow_advice_horizon_archive as archive
from fund_research import shadow_advice_horizon_execution as execution
from fund_research import shadow_advice_horizon_protocol as protocols
from fund_research.paired_portfolio_protocol import _digest
from fund_research.paper import _offset
from fund_research.shadow import ShadowStore


def test_archive_version_chain_preserves_prior_case():
    now = datetime.fromisoformat("2025-03-04T12:40:00+00:00")
    content = {
        "result": {
            "status": "observed",
            "training_eligible": False,
            "included_in_main_account_win_rate": False,
        }
    }

    def event(revision, previous):
        case = {
            "binding_id": "binding",
            "kind": "buy",
            "revision": revision,
            "previous_event_sha256": previous,
            "content": content,
            "content_sha256": _digest(content),
        }
        identity = {
            "policy_id": f"binding:buy:{revision}",
            "fund_code": "000001",
            "target_date": "2025-03-04",
            "decision": {
                "observed_at": now.isoformat(),
                "deadline": (now + timedelta(minutes=1)).isoformat(),
                "write_budget_seconds": 60,
            },
            "case": case,
        }
        value = {
            "event_id": str(uuid4()),
            "record_id": _digest(identity),
            "identity": identity,
            "recorded_at": now.isoformat(),
        }
        value["event_sha256"] = _digest(value)
        return value

    first = event(1, None)
    second = event(2, first["event_sha256"])
    rows = {archive._EVENTS: [first, second]}
    ledger = SimpleNamespace(_read=lambda name: rows.get(name, []))
    records, _, _, latest = archive._records(SimpleNamespace(ledger=ledger), now)
    assert len(records) == 2
    assert latest[("binding", "buy")] == second
    broken = event(2, "wrong")
    rows[archive._EVENTS] = [first, broken]
    with pytest.raises(ValueError, match="version chain"):
        archive._records(SimpleNamespace(ledger=ledger), now)


def test_process_completion_binds_event_and_all_receipts(monkeypatch):
    key = ("ledger", "binding", "buy")
    event = {"event_id": "same-id", "event_sha256": "event-hash"}
    observation = {"observation_sha256": "observation-hash"}
    final = {"final_sha256": "final-hash"}
    sync = {"sync_observation_sha256": "sync-hash"}
    monkeypatch.setitem(
        archive._COMPLETED,
        key,
        {
            "event_id": "same-id",
            "event_sha256": "event-hash",
            "observation_sha256": "observation-hash",
            "final_sha256": "final-hash",
            "sync_sha256": "sync-hash",
            "observed_at": "2025-03-04T12:40:00+00:00",
        },
    )
    assert archive._completed_matches(key, event, observation, final, sync)
    for target, field in (
        (event, "event_sha256"),
        (observation, "observation_sha256"),
        (final, "final_sha256"),
        (sync, "sync_observation_sha256"),
    ):
        old = target[field]
        target[field] = "tampered"
        assert not archive._completed_matches(key, event, observation, final, sync)
        target[field] = old


@pytest.mark.parametrize("value", [0, -1, 86401, True, 1.5, "900"])
def test_archive_rejects_invalid_write_budget(value):
    with pytest.raises(ValueError, match="write budget"):
        archive._write_budget(value)


@pytest.mark.parametrize("operation", ["record", "read"])
def test_archive_rechecks_uncertainty_after_lock_wait(tmp_path, monkeypatch, operation):
    key = (str(tmp_path.absolute()), "binding", "buy")

    class Lock:
        def __enter__(self):
            archive._UNCERTAIN.add(key)

        def __exit__(self, *_args):
            return False

    session = SimpleNamespace(
        ledger=SimpleNamespace(root=tmp_path, lock=nullcontext()), lock=Lock()
    )
    monkeypatch.setattr(archive.directories, "_pinned_root", lambda _ledger: nullcontext())
    try:
        if operation == "record":
            result = archive.record_buy(session, "binding", sale_batch={})
        else:
            result = archive.read_latest(
                session, "binding", kind="buy", before="2025-03-04T12:40:00+00:00"
            )
        assert result["status"] == "unknown"
        assert result["reason"] == "previous_archive_write_uncertain"
    finally:
        archive._UNCERTAIN.discard(key)


def test_paid_buy_archive_and_cutoff(bound, monkeypatch):
    live, saved, entry, current = _ready(bound)
    submitted = execution.submit_exit(
        live, saved["binding_id"], entry_batch=entry, current_batch=current
    )
    item = saved["event"]["identity"]["binding"]
    plan = protocols.read_historical_protocol(live, item["protocol_id"])
    policy = protocols._policy(plan["event"]["identity"]["policy"])
    rules = policy.funds[item["fund_code"]].rules
    target = datetime.fromisoformat(submitted["completion_event"]["identity"]["target_date"]).date()
    store = ShadowStore(live.root / "shadow.sqlite3", clock=live.clock).paper
    clock = bound[1]

    def capture(day):
        clock[0] = datetime.combine(day, time(20, 30), ZoneInfo("Asia/Shanghai"))
        batch = live._capture_refresh_history()[3]
        store.advance(
            nav_batches._read_batch(live, batch, policy.funds, live.clock())[1], record_equity=False
        )
        return batch

    sale_batch = capture(target)
    waiting = archive.record_buy(live, saved["binding_id"], sale_batch=sale_batch)
    assert waiting["status"] == "waiting"
    capture(_offset(target, rules.redemption_payment_sessions, rules))
    start = perf_counter()
    result = archive.record_buy(
        live, saved["binding_id"], sale_batch=sale_batch, write_budget_seconds=1200
    )
    print(f"BUY_ARCHIVE_SECONDS={perf_counter() - start:.3f}")
    assert result["status"] == "observed", result
    assert result["event"]["identity"]["decision"]["write_budget_seconds"] == 1200
    assert result["created"] is True
    assert result["training_eligible"] is False
    assert result["included_in_main_account_win_rate"] is False
    later = live.clock() + timedelta(seconds=1)
    loaded = archive.read_latest(live, saved["binding_id"], kind="buy", before=later)
    assert loaded["status"] == "observed", loaded
    assert loaded["event"] == result["event"]
    early = archive.read_latest(
        live, saved["binding_id"], kind="buy", before=loaded["sync_observation"]["observed_at"]
    )
    assert early["status"] == "unknown"
    repeated = archive.record_buy(live, saved["binding_id"], sale_batch=sale_batch)
    assert repeated["status"] == "observed" and repeated["created"] is False
    assert repeated["event"] == result["event"]
    proof_path = live.ledger.root / f"{archive._FINALS}_sync_observations.jsonl"
    proof = proof_path.read_bytes()
    proof_path.unlink()
    assert (
        archive.read_latest(live, saved["binding_id"], kind="buy", before=later)["status"]
        == "unknown"
    )
    proof_path.write_bytes(proof)
    nav_path = Path(
        next(
            row["snapshot"]["path"]
            for row in sale_batch["results"]
            if row["fund_code"] == item["fund_code"]
        )
    )
    original_nav = nav_path.read_bytes()
    nav_path.unlink()
    assert (
        archive.read_latest(live, saved["binding_id"], kind="buy", before=later)["status"]
        == "unknown"
    )
    nav_path.write_bytes(original_nav)
    first_completion = result["same_process_completion_observed_at"]
    key = (str(live.ledger.root.absolute()), saved["binding_id"], "buy")
    archive._COMPLETED.pop(key)
    assert (
        archive.read_latest(live, saved["binding_id"], kind="buy", before=later)["status"]
        == "unknown"
    )
    assert (
        archive.record_buy(live, saved["binding_id"], sale_batch=sale_batch)["status"] == "unknown"
    )

    # 在写入同步观察之后、实际 fsync 之前模拟进程中断。
    real_fsync = os.fsync
    interrupted = []

    def crash_during_final_sync(fd):
        frame = inspect.currentframe().f_back
        if (
            frame.f_code.co_name == "_sync"
            and frame.f_locals.get("name") == archive._FINALS + "_sync_observations"
        ):
            interrupted.append(True)
            raise SystemExit("synthetic interruption")
        return real_fsync(fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", crash_during_final_sync)
        with pytest.raises(SystemExit, match="synthetic interruption"):
            archive.fresh_review_buy(live, saved["binding_id"], sale_batch=sale_batch)
    assert interrupted
    assert (
        archive.read_latest(live, saved["binding_id"], kind="buy", before=later)["status"]
        == "unknown"
    )
    start = perf_counter()
    reviewed = archive.fresh_review_buy(live, saved["binding_id"], sale_batch=sale_batch)
    print(f"BUY_FRESH_REVIEW_SECONDS={perf_counter() - start:.3f}")
    assert reviewed["status"] == "observed", reviewed
    assert reviewed["event"]["identity"]["case"]["revision"] == 3
    assert reviewed["event"]["identity"]["case"]["previous_completion_authentication"] == "unknown"
    assert (
        archive.read_latest(live, saved["binding_id"], kind="buy", before=first_completion)[
            "status"
        ]
        == "unknown"
    )
    assert (
        archive.read_latest(
            live, saved["binding_id"], kind="buy", before=live.clock() + timedelta(seconds=1)
        )["status"]
        == "observed"
    )
