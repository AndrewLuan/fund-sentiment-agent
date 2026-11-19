"""验证暂定案例开发训练的版本身份、隔离与失败恢复。"""

import json
import uuid
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import test_live
from test_workflow_proof_audit import frozen_trades as frozen_trades

from fund_research import provisional_trade_research as research


def test_empty_cases_are_insufficient_and_retry_reuses_result(tmp_path):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    first = research.research_provisional_trade_cases(live)
    assert first["created"] and first["status"] == "insufficient_data"
    assert first["identity"]["case_events"] == []
    assert first["identity"]["protocol"]["label_quality"] == "provisional_simulated_ledger"
    assert first["result"]["label_quality"] == "provisional_simulated_ledger"
    assert first["result"]["formal_model_authorization"] is False
    again = research.research_provisional_trade_cases(live)
    assert not again["created"] and again["event_id"] == first["event_id"]
    changed = research.research_provisional_trade_cases(live, min_train_samples=5)
    assert changed["created"] and changed["run_id"] != first["run_id"]


def test_completed_case_binds_version_receipt_and_provisional_label(frozen_trades):
    live, _ = frozen_trades
    result = research.research_provisional_trade_cases(live)
    assert result["status"] == "insufficient_data"
    reference = result["identity"]["case_events"][0]
    event = live.ledger._read("provisional_trade_case_events")[0]
    receipt = live.ledger._read("provisional_trade_case_receipts")[0]
    assert reference["event_id"] == event["event_id"]
    assert reference["content_sha256"] == event["content_sha256"]
    assert reference["receipt_observed_at"] == receipt["observed_at"]
    assert (
        result["result"]["case_input_manifest"]["label_quality"] == "provisional_simulated_ledger"
    )
    assert all(
        candidate["label_quality"] == "provisional_simulated_ledger"
        for candidate in result["result"]["candidates"].values()
    )


def test_invalid_protocol_has_no_case_or_research_write(tmp_path):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    for options in ({"n_splits": 1}, {"n_splits": True}, {"min_train_samples": 1}):
        with pytest.raises(ValueError):
            research.research_provisional_trade_cases(live, **options)
    assert live.ledger._read("provisional_trade_research") == []
    assert live.ledger._read("provisional_trade_case_events") == []


def test_case_change_during_training_marks_result_stale(frozen_trades, monkeypatch):
    live, _ = frozen_trades
    original_train = research.trade_training.evaluate_trade_candidates
    original_snapshot = research.provisional_trade_cases.verified_provisional_case_snapshot

    @contextmanager
    def changed_snapshot(session):
        with original_snapshot(session) as refs:
            yield [*refs, {"buy_order_id": "synthetic-new-buy"}]

    def mutate_after_freeze(data, **kwargs):
        assert not live.lock.is_locked and not live.ledger.lock.is_locked
        result = original_train(data, **kwargs)
        monkeypatch.setattr(
            research.provisional_trade_cases, "verified_provisional_case_snapshot", changed_snapshot
        )
        return result

    monkeypatch.setattr(research.trade_training, "evaluate_trade_candidates", mutate_after_freeze)
    result = research.research_provisional_trade_cases(live)
    assert result["status"] == "stale"
    assert "changed during evaluation" in result["result"]["invalidation"]
    assert result["result"]["label_quality"] == "provisional_simulated_ledger"


def test_interruption_after_append_reuses_durable_result(tmp_path, monkeypatch):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    append = live.ledger._append

    def fail_after_write(name, item):
        result = append(name, item)
        if name == "provisional_trade_research":
            monkeypatch.setattr(live.ledger, "_append", append)
            raise OSError("synthetic interruption after write")
        return result

    monkeypatch.setattr(live.ledger, "_append", fail_after_write)
    with pytest.raises(OSError, match="synthetic interruption"):
        research.research_provisional_trade_cases(live)
    recovered = research.research_provisional_trade_cases(live)
    assert not recovered["created"] and recovered["status"] == "insufficient_data"
    assert len(live.ledger._read("provisional_trade_research")) == 1


def test_changed_source_blocks_archive(tmp_path, monkeypatch):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    monkeypatch.setattr(research, "_source_hash", lambda: "changed")
    with pytest.raises(RuntimeError, match="source changed"):
        research.research_provisional_trade_cases(live)
    assert live.ledger._read("provisional_trade_case_events") == []


@pytest.mark.parametrize(
    "module_name",
    [
        "ledger_net_audit",
        "context_adjustment",
        "nav_snapshot_csv",
        "paired_action_rules",
        "sentiment_timing_score",
        "settlement_input_registry",
        "partial_nav_capture",
        "sentiment",
    ],
)
def test_dependency_source_changes_method_fingerprint(tmp_path, monkeypatch, module_name):
    module = getattr(research, module_name)
    copied = tmp_path / f"{module_name}.py"
    copied.write_bytes(Path(module.__file__).read_bytes())
    original = research._source_hash()
    monkeypatch.setattr(module, "__file__", str(copied))
    assert research._source_hash() == original
    with copied.open("ab") as handle:
        handle.write(b"\n# synthetic source change\n")
    assert research._source_hash() != original


@pytest.mark.parametrize("field", ["generated_at", "recorded_at"])
def test_future_stored_run_is_rejected_without_append(tmp_path, field):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    research.research_provisional_trade_cases(live)
    path = live.ledger.root / "provisional_trade_research.jsonl"
    item = json.loads(path.read_text())
    item[field] = "2999-01-01T00:00:00+00:00"
    item["event_sha256"] = research._digest({k: v for k, v in item.items() if k != "event_sha256"})
    path.write_text(json.dumps(item) + "\n")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="invalid provisional research archive"):
        research.research_provisional_trade_cases(live)
    assert path.read_bytes() == before


def test_run_attempt_cannot_be_recorded_before_previous_attempt(tmp_path):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    research.research_provisional_trade_cases(live)
    path = live.ledger.root / "provisional_trade_research.jsonl"
    first = json.loads(path.read_text())
    second = deepcopy(first)
    second["attempt"] = 2
    second["event_id"] = uuid.uuid4().hex
    second["status"] = "stale"
    second["result"]["invalidation"] = "synthetic stale"
    second["result_sha256"] = research._digest(second["result"])
    past = datetime.fromisoformat(first["recorded_at"]) - timedelta(seconds=1)
    second["generated_at"] = past.isoformat()
    second["recorded_at"] = past.isoformat()
    second["event_sha256"] = research._digest(
        {k: v for k, v in second.items() if k != "event_sha256"}
    )
    path.write_text(json.dumps(first) + "\n" + json.dumps(second) + "\n")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="invalid provisional research archive"):
        research.research_provisional_trade_cases(live)
    assert path.read_bytes() == before


def test_future_record_for_another_run_also_blocks_without_append(tmp_path):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    research.research_provisional_trade_cases(live)
    path = live.ledger.root / "provisional_trade_research.jsonl"
    first = json.loads(path.read_text())
    other = deepcopy(first)
    other["identity"]["protocol"]["n_splits"] = 3
    other["run_id"] = research._digest(other["identity"])
    other["event_id"] = uuid.uuid4().hex
    other["generated_at"] = "2999-01-01T00:00:00+00:00"
    other["recorded_at"] = "2999-01-01T00:00:00+00:00"
    other["event_sha256"] = research._digest(
        {k: v for k, v in other.items() if k != "event_sha256"}
    )
    path.write_text(json.dumps(first) + "\n" + json.dumps(other) + "\n")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="invalid provisional research archive"):
        research.research_provisional_trade_cases(live)
    assert path.read_bytes() == before


def test_rehashed_failed_run_cannot_be_claimed_completed(tmp_path, monkeypatch):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()

    def fail(*args, **kwargs):
        raise ValueError("synthetic training failure")

    monkeypatch.setattr(research.trade_training, "evaluate_trade_candidates", fail)
    assert research.research_provisional_trade_cases(live)["status"] == "failed"
    path = live.ledger.root / "provisional_trade_research.jsonl"
    item = json.loads(path.read_text())
    item["status"] = "completed"
    item["event_sha256"] = research._digest({k: v for k, v in item.items() if k != "event_sha256"})
    path.write_text(json.dumps(item) + "\n")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="invalid provisional research archive"):
        research.research_provisional_trade_cases(live)
    assert path.read_bytes() == before


@pytest.mark.parametrize("package", ["pydantic", "jsonlines", "filelock", "exchange-calendars"])
def test_dependency_version_changes_research_identity(tmp_path, monkeypatch, package):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    first = research.research_provisional_trade_cases(live)
    real_version = research.version
    monkeypatch.setattr(
        research,
        "version",
        lambda name: "synthetic-version" if name == package else real_version(name),
    )
    second = research.research_provisional_trade_cases(live)
    assert second["created"] and second["run_id"] != first["run_id"]
    assert second["identity"]["environment"]["libraries"][package] == "synthetic-version"


def test_directory_sync_failure_after_append_recovers(tmp_path, monkeypatch):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    directories = research.paired_portfolio_protocol
    sync = directories._sync_ledger_directory

    def fail_once(ledger_store):
        if (ledger_store.root / "provisional_trade_research.jsonl").exists():
            monkeypatch.setattr(directories, "_sync_ledger_directory", sync)
            raise OSError("synthetic directory sync failure")
        return sync(ledger_store)

    monkeypatch.setattr(directories, "_sync_ledger_directory", fail_once)
    with pytest.raises(OSError, match="directory sync failure"):
        research.research_provisional_trade_cases(live)
    restored = research.research_provisional_trade_cases(live)
    assert restored["created"] is False and restored["status"] == "insufficient_data"
    assert len(live.ledger._read("provisional_trade_research")) == 1
