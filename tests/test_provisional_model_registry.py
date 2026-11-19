"""用临时账户和模拟案例验证模型登记、写后回执与训练版本状态。"""

import json
from copy import deepcopy
from datetime import timedelta
from pathlib import Path

import pytest
from test_provisional_candidate_selection import POLICY
from test_provisional_candidate_selection import completed_run as completed_run
from test_trade_learning import case

from fund_research import provisional_model_registry as registry
from fund_research import provisional_trade_cases as cases


def test_registers_with_frozen_training_identity_and_reuses_model(completed_run):
    live, _, _, run = completed_run
    first = registry.publish_provisional_candidate(live, run["run_id"], POLICY)
    assert first["created"] is True
    assert first["timing_status"] == "recorded"
    assert first["identity"]["training_cutoff"] == run["recorded_at"]
    assert first["identity"]["label_quality"] == "provisional_simulated_ledger"
    assert first["identity"]["formal_model_authorization"] is False
    assert first["identity"]["probability_target"] == (
        "positive_final_net_profit_among_completed_nonzero_cases"
    )
    assert first["identity"]["selection_policy"] == POLICY
    assert len(first["identity"]["training_case_refs"]) == 12
    assert all(
        row["workflow_identity"] == {"fixture": "local"}
        for row in first["identity"]["training_case_refs"]
    )
    second = registry.publish_provisional_candidate(live, run["run_id"], POLICY)
    assert second["created"] is False
    assert second["model_id"] == first["model_id"]
    assert second["durability_receipt"] == first["durability_receipt"]
    status = registry.inspect_provisional_candidate(live, first["model_id"])
    assert status["status"] == "available"
    assert status["formal_model_authorization"] is False


def test_new_case_does_not_invalidate_frozen_model(completed_run):
    live, clock, synthetic, run = completed_run
    item = registry.publish_provisional_candidate(live, run["run_id"], POLICY)
    extra = case(13)
    extra.update(
        account_id="sentiment",
        status="holding",
        label="unknown",
        label_quality="provisional_simulated_ledger",
        label_available_at=None,
        final_profit_exact=None,
        workflow_status="not_completed",
        workflow_identity=None,
        reasons=[],
    )
    synthetic.append(extra)
    clock[0] += timedelta(days=20)
    status = registry.inspect_provisional_candidate(live, item["model_id"])
    assert status["status"] == "available"
    assert status["training_cases_changed"] == []
    cases.archive_provisional_trade_cases(live, min_train_samples=2)
    status = registry.inspect_provisional_candidate(live, item["model_id"])
    assert status["status"] == "available"
    assert status["training_cases_changed"] == []


def test_training_correction_is_reported_without_rewriting_history(completed_run):
    live, _, synthetic, run = completed_run
    item = registry.publish_provisional_candidate(live, run["run_id"], POLICY)
    event_path = live.ledger.root / f"{registry._NAME}.jsonl"
    data_path = live.root / "provisional-trade-models" / f"{item['model_sha256']}.bin"
    before = event_path.read_bytes(), data_path.read_bytes()
    synthetic[0]["final_profit_exact"] = "-2"
    status = registry.inspect_provisional_candidate(live, item["model_id"])
    assert status["status"] == "training_case_changed"
    assert status["training_cases_changed"] == [{"account_id": "sentiment", "buy_order_id": "b0"}]
    assert (event_path.read_bytes(), data_path.read_bytes()) == before


def test_missing_receipt_does_not_get_recreated(completed_run, monkeypatch):
    live, _, _, run = completed_run
    append = live.ledger._append

    def interrupted(name, item):
        result = append(name, item)
        if name == registry._NAME:
            monkeypatch.setattr(live.ledger, "_append", append)
            raise OSError("synthetic interruption")
        return result

    monkeypatch.setattr(live.ledger, "_append", interrupted)
    with pytest.raises(OSError, match="synthetic interruption"):
        registry.publish_provisional_candidate(live, run["run_id"], POLICY)
    existing = registry.publish_provisional_candidate(live, run["run_id"], POLICY)
    assert existing["created"] is False
    assert existing["timing_status"] == "unknown"
    assert existing["durability_receipt"] is None
    assert live.ledger._read(registry._RECEIPTS) == []
    assert (
        registry.inspect_provisional_candidate(live, existing["model_id"])["status"]
        == "timing_unknown"
    )


def test_case_change_during_fitting_prevents_registration(completed_run, monkeypatch):
    live, _, synthetic, run = completed_run
    fit = registry.trade_candidate_fit.fit_candidate

    def changed(*args, **kwargs):
        model, manifest = fit(*args, **kwargs)
        synthetic[0]["final_profit_exact"] = "-2"
        return model, manifest

    monkeypatch.setattr(registry.trade_candidate_fit, "fit_candidate", changed)
    with pytest.raises(ValueError, match="case version"):
        registry.publish_provisional_candidate(live, run["run_id"], POLICY)
    assert live.ledger._read(registry._NAME) == []


def test_corrupted_model_bytes_are_rejected(completed_run):
    live, _, _, run = completed_run
    item = registry.publish_provisional_candidate(live, run["run_id"], POLICY)
    path = live.root / "provisional-trade-models" / f"{item['model_sha256']}.bin"
    path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="sha256"):
        registry.inspect_provisional_candidate(live, item["model_id"])


def test_model_bytes_changed_during_inspection_are_rejected(completed_run, monkeypatch):
    live, _, _, run = completed_run
    item = registry.publish_provisional_candidate(live, run["run_id"], POLICY)
    path = live.root / "provisional-trade-models" / f"{item['model_sha256']}.bin"
    build = cases._build_reserved

    def change_model(*args, **kwargs):
        result = build(*args, **kwargs)
        path.write_bytes(b"changed during inspection")
        return result

    monkeypatch.setattr(cases, "_build_reserved", change_model)
    with pytest.raises(ValueError, match="sha256"):
        registry.inspect_provisional_candidate(live, item["model_id"])


@pytest.mark.parametrize("operation", ["retry", "inspect"])
def test_model_directory_sync_failure_requires_recovery(completed_run, monkeypatch, operation):
    live, _, _, run = completed_run
    item = registry.publish_provisional_candidate(live, run["run_id"], POLICY)
    before = {
        name: (live.ledger.root / f"{name}.jsonl").read_bytes()
        for name in (registry._NAME, registry._RECEIPTS)
    }
    original = registry._sync_model_directory

    def fail_sync(_root):
        raise OSError("synthetic model directory sync failure")

    monkeypatch.setattr(registry, "_sync_model_directory", fail_sync)

    def invoke():
        if operation == "retry":
            return registry.publish_provisional_candidate(live, run["run_id"], POLICY)
        return registry.inspect_provisional_candidate(live, item["model_id"])

    with pytest.raises(OSError, match="synthetic model directory sync failure"):
        invoke()
    assert all(
        (live.ledger.root / f"{name}.jsonl").read_bytes() == data for name, data in before.items()
    )
    monkeypatch.setattr(registry, "_sync_model_directory", original)
    recovered = invoke()
    assert recovered["model_id"] == item["model_id"]
    if operation == "retry":
        assert recovered["created"] is False
    else:
        assert recovered["status"] == "available"


def test_source_change_is_reported_without_destroying_model(completed_run, monkeypatch):
    live, _, _, run = completed_run
    item = registry.publish_provisional_candidate(live, run["run_id"], POLICY)
    monkeypatch.setattr(registry, "_source_hash", lambda: "different")
    status = registry.inspect_provisional_candidate(live, item["model_id"])
    assert status["status"] == "source_changed"
    assert status["model_event_id"] == item["event_id"]


def test_publisher_dependency_changes_method_fingerprint(tmp_path, monkeypatch):
    original = registry._source_hash()
    source = Path(registry.trade_model_publish.__file__)
    changed = tmp_path / "trade_model_publish.py"
    changed.write_bytes(source.read_bytes() + b"\n# modified dependency\n")
    monkeypatch.setattr(registry.trade_model_publish, "__file__", str(changed))
    assert registry._source_hash() != original


def test_source_change_during_inspection_is_reported(completed_run, monkeypatch):
    live, _, _, run = completed_run
    item = registry.publish_provisional_candidate(live, run["run_id"], POLICY)
    build = cases._build_reserved

    def change_source(*args, **kwargs):
        result = build(*args, **kwargs)
        monkeypatch.setattr(registry, "_source_hash", lambda: "different")
        return result

    monkeypatch.setattr(cases, "_build_reserved", change_source)
    status = registry.inspect_provisional_candidate(live, item["model_id"])
    assert status["status"] == "source_changed"


def test_environment_change_during_inspection_is_reported(completed_run, monkeypatch):
    live, _, _, run = completed_run
    item = registry.publish_provisional_candidate(live, run["run_id"], POLICY)
    build = cases._build_reserved
    environment = registry.research._environment

    def change_environment(*args, **kwargs):
        result = build(*args, **kwargs)
        monkeypatch.setattr(
            registry.research, "_environment", lambda: {**environment(), "synthetic": "changed"}
        )
        return result

    monkeypatch.setattr(cases, "_build_reserved", change_environment)
    status = registry.inspect_provisional_candidate(live, item["model_id"])
    assert status["status"] == "source_changed"


def test_rehashed_policy_cannot_exclude_registered_candidate(completed_run, monkeypatch):
    live, _, _, run = completed_run
    published = registry.publish_provisional_candidate(live, run["run_id"], POLICY)
    event = deepcopy(
        {
            key: value
            for key, value in published.items()
            if key not in {"durability_receipt", "timing_status", "created"}
        }
    )
    identity = event["identity"]
    other = (
        "numeric_logistic"
        if identity["candidate"] == "char_tfidf_logistic"
        else "char_tfidf_logistic"
    )
    identity["selection_policy"]["candidate_order"] = [other]
    identity["policy_sha256"] = registry.research._digest(identity["selection_policy"])
    event["model_id"] = registry.research._digest(identity)
    event["event_sha256"] = registry.research._digest(
        {key: value for key, value in event.items() if key != "event_sha256"}
    )
    original = live.ledger._read
    monkeypatch.setattr(
        live.ledger,
        "_read",
        lambda name: (
            [event]
            if name == registry._NAME
            else []
            if name == registry._RECEIPTS
            else original(name)
        ),
    )
    with pytest.raises(ValueError, match="invalid provisional model registry"):
        registry._records(live.ledger, registry._instant(live.clock()))


def test_changed_policy_does_not_silently_reuse_model(completed_run):
    live, _, _, run = completed_run
    original = registry.publish_provisional_candidate(live, run["run_id"], POLICY)
    policy = deepcopy(POLICY)
    policy["min_cases"] = 100
    with pytest.raises(ValueError, match="candidate unavailable"):
        registry.publish_provisional_candidate(live, run["run_id"], policy)
    assert len(live.ledger._read(registry._NAME)) == 1
    assert (
        registry.inspect_provisional_candidate(live, original["model_id"])["status"] == "available"
    )


def test_distinct_eligible_policy_gets_distinct_registered_identity(completed_run):
    live, _, _, run = completed_run
    first = registry.publish_provisional_candidate(live, run["run_id"], POLICY)
    second = registry.publish_provisional_candidate(live, run["run_id"], {**POLICY, "min_cases": 3})
    assert second["created"] is True
    assert second["model_id"] != first["model_id"]
    assert second["model_sha256"] == first["model_sha256"]
    assert len(live.ledger._read(registry._NAME)) == 2


def test_corrupted_registry_is_rejected_without_rewriting(completed_run):
    live, _, _, run = completed_run
    item = registry.publish_provisional_candidate(live, run["run_id"], POLICY)
    path = live.ledger.root / f"{registry._NAME}.jsonl"
    event = json.loads(path.read_text())
    event["identity"]["probability_target"] = "next_day_nav"
    path.write_text(json.dumps(event) + "\n")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="invalid provisional model registry"):
        registry.inspect_provisional_candidate(live, item["model_id"])
    assert path.read_bytes() == before


def test_receipt_sync_interruption_recovers_existing_receipt(completed_run, monkeypatch):
    live, _, _, run = completed_run
    original_sync = registry._sync_ledger

    def fail_once(ledger, name):
        if name == registry._RECEIPTS:
            monkeypatch.setattr(registry, "_sync_ledger", original_sync)
            raise OSError("synthetic receipt sync failure")
        return original_sync(ledger, name)

    monkeypatch.setattr(registry, "_sync_ledger", fail_once)
    with pytest.raises(OSError, match="receipt sync failure"):
        registry.publish_provisional_candidate(live, run["run_id"], POLICY)
    recovered = registry.publish_provisional_candidate(live, run["run_id"], POLICY)
    assert recovered["created"] is False
    assert recovered["timing_status"] == "recorded"
    assert len(live.ledger._read(registry._NAME)) == 1
    assert len(live.ledger._read(registry._RECEIPTS)) == 1


def test_source_change_during_fitting_prevents_publication(completed_run, monkeypatch):
    live, _, _, run = completed_run
    fit = registry.trade_candidate_fit.fit_candidate

    def change_source(*args, **kwargs):
        result = fit(*args, **kwargs)
        monkeypatch.setattr(registry, "_source_hash", lambda: "synthetic change")
        return result

    monkeypatch.setattr(registry.trade_candidate_fit, "fit_candidate", change_source)
    with pytest.raises(ValueError, match="changed during fitting"):
        registry.publish_provisional_candidate(live, run["run_id"], POLICY)
    assert live.ledger._read(registry._NAME) == []


def test_rehashed_manifest_with_false_receipt_time_is_rejected(completed_run, monkeypatch):
    live, _, _, run = completed_run
    published = registry.publish_provisional_candidate(live, run["run_id"], POLICY)
    event = {
        key: value
        for key, value in published.items()
        if key not in {"durability_receipt", "timing_status", "created"}
    }
    event = deepcopy(event)
    row = event["manifest"]["cases"][0]
    row["label_available_at"] = (
        registry._instant(row["label_available_at"]) + timedelta(seconds=1)
    ).isoformat()
    event["manifest_sha256"] = registry.research._digest(event["manifest"])
    event["identity"]["manifest_sha256"] = event["manifest_sha256"]
    event["model_id"] = registry.research._digest(event["identity"])
    event["event_sha256"] = registry.research._digest(
        {key: value for key, value in event.items() if key != "event_sha256"}
    )
    original = live.ledger._read
    monkeypatch.setattr(
        live.ledger,
        "_read",
        lambda name: (
            [event]
            if name == registry._NAME
            else []
            if name == registry._RECEIPTS
            else original(name)
        ),
    )
    with pytest.raises(ValueError, match="invalid provisional model registry"):
        registry._records(live.ledger, registry._instant(live.clock()))
