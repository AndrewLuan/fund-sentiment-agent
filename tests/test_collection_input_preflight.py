"""验证冻结前预检复用证据关联与输入材料规则，保持账本只读。"""

import json
import sqlite3
from datetime import timedelta
from pathlib import Path

import pytest
from test_collection_input_audit import freeze, report
from test_collection_input_audit import rig as rig

from fund_research import collection_input_audit as audit
from fund_research import collection_input_preflight as preflight
from fund_research import sentiment as sentiment_module
from fund_research.models import EvidenceInput
from fund_research.sentiment import AnnotationInput, SnapshotInput


def check(live, cycle, method, plan, evidence, **kwargs):
    return preflight.preflight_collection_input(
        live,
        dispatch_id=plan["dispatch_id"],
        cycle_id=cycle["registry"]["cycle_id"],
        fund_code="000001",
        method_id=method.method_id,
        evidence_ids=[item.evidence_id for item in evidence],
        information_cutoff=plan["information_cutoff"],
        **kwargs,
    )


def ledger_files(live):
    return {
        p.relative_to(live.ledger.root): p.read_bytes() for p in live.ledger.root.rglob("*.jsonl")
    }


def test_ready_duplicates_direct_evidence_and_preview_are_read_only(rig):
    live, clock, cycle, method, plan, rows = rig
    for row in rows:
        report(live, clock, plan, row)
    direct = live.ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/direct", content="direct", query="q", observed_at=clock[0]
        )
    )
    clock[0] += timedelta(seconds=1)
    evidence = [*(r["evidence"] for r in rows), direct]
    before = ledger_files(live)
    with sqlite3.connect(live.paper.path) as db:
        account_before = list(db.iterdump())
    result = check(live, cycle, method, plan, evidence, direct_evidence_ids=[direct.evidence_id])
    assert result["status"] == "ready"
    assert result["on_time_evidence_ids"] == [item.evidence_id for item in evidence]
    assert result["evidence"][0]["search_run_id"] != result["evidence"][1]["search_run_id"]
    assert result["evidence"][2]["association"] == "caller_declared_direct"
    assert result["source_authentication"] == "unknown"
    assert result["execution_enforced"] is False
    assert ledger_files(live) == before
    with sqlite3.connect(live.paper.path) as db:
        assert list(db.iterdump()) == account_before
    bundle = freeze(live, clock, cycle, method, plan, evidence)
    assert result["proposed_bundle_id"] == bundle


def test_unreported_worker_is_reviewable_and_does_not_freeze_input(rig):
    live, clock, cycle, method, plan, rows = rig
    report(live, clock, plan, rows[0])
    clock[0] += timedelta(seconds=1)
    result = check(live, cycle, method, plan, [r["evidence"] for r in rows])
    assert result["status"] == "review_needed"
    assert [item["status"] for item in result["evidence"]] == ["on_time", "unknown"]
    assert result["material_error"] is None
    assert live.ledger._read("sentiment_input_events") == []


def test_existing_complete_input_is_reused_and_changed_proposal_conflicts(rig):
    live, clock, cycle, method, plan, rows = rig
    for row in rows:
        report(live, clock, plan, row)
    evidence = [r["evidence"] for r in rows]
    existing = freeze(live, clock, cycle, method, plan, evidence)
    clock[0] += timedelta(seconds=1)
    reused = check(live, cycle, method, plan, evidence)
    assert reused["status"] == "existing_input_reuse"
    assert reused["existing_bundle_id"] == reused["proposed_bundle_id"] == existing
    conflict = check(
        live,
        cycle,
        method,
        plan,
        evidence,
        raw_artifacts=[
            {"evidence_id": evidence[0].evidence_id, "kind": "tool_response", "bytes": b"new"}
        ],
    )
    assert conflict["status"] == "existing_input_conflict"
    assert conflict["existing_bundle_id"] == existing
    assert len(live.ledger._read("sentiment_input_events")) == 1


def test_existing_input_with_corrupt_bundle_is_not_reported_reusable(rig):
    live, clock, cycle, method, plan, rows = rig
    for row in rows:
        report(live, clock, plan, row)
    evidence = [r["evidence"] for r in rows]
    existing = freeze(live, clock, cycle, method, plan, evidence)
    (live.ledger.root / "sentiment-input-artifacts" / f"{existing}.bin").write_bytes(b"corrupt")
    clock[0] += timedelta(seconds=1)
    result = check(live, cycle, method, plan, evidence)
    assert result["status"] == "existing_input_unusable"
    assert result["existing_input_status"] == "unusable"
    assert result["existing_input_error"]
    assert len(live.ledger._read("sentiment_input_events")) == 1


def test_existing_bundle_changed_during_preflight_is_rejected(rig, monkeypatch):
    live, clock, cycle, method, plan, rows = rig
    for row in rows:
        report(live, clock, plan, row)
    evidence = [r["evidence"] for r in rows]
    existing = freeze(live, clock, cycle, method, plan, evidence)
    clock[0] += timedelta(seconds=1)
    original = preflight.dispatch._results
    calls = 0

    def corrupt(*args, **kwargs):
        nonlocal calls
        result = original(*args, **kwargs)
        calls += 1
        if calls == 2:
            (live.ledger.root / "sentiment-input-artifacts" / f"{existing}.bin").write_bytes(
                b"corrupt"
            )
        return result

    monkeypatch.setattr(preflight.dispatch, "_results", corrupt)
    with pytest.raises(ValueError):
        check(live, cycle, method, plan, evidence)


def test_all_evidence_are_validated_before_snapshot_dependencies(rig):
    live, clock, cycle, method, plan, rows = rig
    for row in rows:
        report(live, clock, plan, row)
    annotation_method = live.ledger.add_method(
        name="annotation", hypothesis="fixture", files={"rubric": "fixture"}
    )
    feature_method = live.ledger.add_method(
        name="features",
        hypothesis="fixture",
        files={"sentiment.py": Path(sentiment_module.__file__).read_text()},
    )
    annotations = [
        live.ledger.add_annotation(
            AnnotationInput(
                evidence_id=row["evidence"].evidence_id,
                fund_code="000001",
                method_id=annotation_method.method_id,
                polarity=-1,
                panic_level=0.5,
                relevance=0.5,
                rationale="fixture",
            )
        )
        for row in rows
    ]
    snapshot = live.ledger.build_sentiment(
        SnapshotInput(
            annotation_ids=[item.annotation_id for item in annotations],
            fund_code="000001",
            base_nav_date=cycle["base_nav_date"],
            cutoff_at=clock[0],
            annotation_method_id=annotation_method.method_id,
            feature_method_id=feature_method.method_id,
        )
    )
    clock[0] += timedelta(seconds=1)
    result = check(
        live,
        cycle,
        method,
        plan,
        [r["evidence"] for r in rows],
        sentiment_snapshot_ids=[snapshot["snapshot_id"]],
    )
    assert result["status"] == "ready"
    assert result["material_error"] is None
    assert len(result["on_time_evidence_ids"]) == 2


def test_unknown_source_is_local_review_not_global_authentication_gate(rig):
    live, clock, cycle, method, plan, rows = rig
    for row in rows:
        report(live, clock, plan, row)
    rows[0]["path"].write_text("changed", encoding="utf-8")
    clock[0] += timedelta(seconds=1)
    result = check(live, cycle, method, plan, [r["evidence"] for r in rows])
    assert result["status"] == "review_needed"
    assert [item["status"] for item in result["evidence"]] == ["unknown", "on_time"]
    assert result["material_error"] is None


def test_result_log_changed_during_preflight_is_rejected(rig, monkeypatch):
    live, clock, cycle, method, plan, rows = rig
    for row in rows:
        report(live, clock, plan, row)
    clock[0] += timedelta(seconds=1)
    original = audit._source_matches
    changed = False

    def mutate(capture, run):
        nonlocal changed
        result = original(capture, run)
        if not changed:
            path = live.ledger.root / "collection_dispatch_results.jsonl"
            records = [json.loads(line) for line in path.read_text().splitlines()]
            records[0]["usage"]["search"] = 0
            path.write_text("".join(json.dumps(item) + "\n" for item in records))
            changed = True
        return result

    monkeypatch.setattr(audit, "_source_matches", mutate)
    with pytest.raises(ValueError):
        check(live, cycle, method, plan, [r["evidence"] for r in rows])
    assert live.ledger._read("sentiment_input_events") == []


def test_wal_account_commit_during_preflight_is_detected_after_snapshot(rig, monkeypatch):
    live, clock, cycle, method, plan, rows = rig
    for row in rows:
        report(live, clock, plan, row)
    clock[0] += timedelta(seconds=1)
    with sqlite3.connect(live.paper.path) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
    original = preflight.dispatch._results
    calls = 0

    def change_account(*args, **kwargs):
        nonlocal calls
        result = original(*args, **kwargs)
        calls += 1
        if calls == 2:
            with sqlite3.connect(live.paper.path) as db:
                db.execute("UPDATE accounts SET state = state || ' ' WHERE id = 'sentiment'")
        return result

    monkeypatch.setattr(preflight.dispatch, "_results", change_account)
    with pytest.raises(ValueError, match="account changed during preflight"):
        check(live, cycle, method, plan, [r["evidence"] for r in rows])
    assert live.ledger._read("sentiment_input_events") == []


def test_preflight_crossing_cutoff_is_expired(rig, monkeypatch):
    live, clock, cycle, method, plan, rows = rig
    for row in rows:
        report(live, clock, plan, row)
    clock[0] += timedelta(seconds=1)
    original = preflight.inputs._material
    changed = False

    def advance(*args, **kwargs):
        nonlocal changed
        result = original(*args, **kwargs)
        if not changed:
            clock[0] += timedelta(minutes=8)
            changed = True
        return result

    monkeypatch.setattr(preflight.inputs, "_material", advance)
    result = check(live, cycle, method, plan, [r["evidence"] for r in rows])
    assert result["status"] == "expired"
    assert live.ledger._read("sentiment_input_events") == []


def test_future_evidence_before_cutoff_is_unknown_not_late(rig):
    live, clock, cycle, method, plan, rows = rig
    clock[0] = rows[1]["evidence"].recorded_at - timedelta(seconds=1)
    result = check(live, cycle, method, plan, [r["evidence"] for r in rows])
    assert result["status"] == "material_invalid"
    assert result["evidence"][1]["status"] == "unknown"
    assert "evidence after information cutoff" in result["evidence"][1]["reason"]


def test_invalid_or_duplicate_identities_rejected(rig):
    live, _, cycle, method, plan, rows = rig
    evidence = rows[0]["evidence"]
    with pytest.raises(ValueError, match="evidence identities"):
        check(live, cycle, method, plan, [evidence, evidence])
    with pytest.raises(ValueError, match="direct evidence must belong"):
        check(live, cycle, method, plan, [evidence], direct_evidence_ids=["not-in-input"])
