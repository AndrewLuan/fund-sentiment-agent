"""以临时前向账本验证派发、证据与输入包的逐条关联。"""

import json
from datetime import datetime, timedelta

import pytest
import test_live

from fund_research import collection_dispatch as dispatch
from fund_research import collection_input_audit as audit_module
from fund_research import sentiment_input_registry as inputs
from fund_research import terra_handoff, terra_handoff_live
from fund_research.collection_input_audit import audit_collection_input
from fund_research.models import EvidenceInput, SearchRunInput


@pytest.fixture
def rig(tmp_path):
    live, clock, market = test_live.rig.__wrapped__(tmp_path)
    live.cycle()
    live._fixture_market_state = market
    clock[0] += timedelta(seconds=1)
    cycle = json.loads((live.root / "cycle-latest.json").read_bytes())
    method = live.ledger.add_method(name="sentiment", hypothesis="fixture", files={"prompt": "x"})
    handoff = terra_handoff_live.freeze(live, {"search": 2, "open": 0, "read": 0})
    root = tmp_path / "collection"
    workers = [
        {
            "worker_id": worker,
            "scope": "开放来源",
            "output_dir": str(root / worker),
            "budget": {"search": 1, "open": 0, "read": 0},
        }
        for worker in ("a", "b")
    ]
    plan = dispatch.freeze_dispatch(
        live.ledger,
        handoff_plan_id=handoff["plan_id"],
        output_root=root,
        join_deadline=clock[0] + timedelta(minutes=4),
        information_cutoff=clock[0] + timedelta(minutes=7),
        workers=workers,
    )
    rows = []
    for worker in workers:
        clock[0] += timedelta(seconds=1)
        started = clock[0]
        run = live.ledger.add_search_run(
            SearchRunInput(
                provider="synthetic",
                query="same query",
                started_at=started,
                completed_at=started,
                outcome="completed",
                results=[{"url": "https://example.org/same", "title": "same"}],
                parameters={"search_query": [{"q": "same query"}]},
                raw_response="same expression",
            )
        )
        folder = root / worker["worker_id"]
        folder.mkdir(parents=True)
        raw = folder / "response.txt"
        raw.write_text("same expression", encoding="utf-8")
        clock[0] += timedelta(seconds=1)
        terra_handoff.record_capture(
            live.ledger,
            plan_id=handoff["plan_id"],
            kind="search",
            search_run_id=str(run.search_run_id),
            path=raw,
        )
        evidence = live.ledger.add_evidence(
            EvidenceInput(
                url="https://example.org/same",
                content="same expression",
                query="same query",
                observed_at=clock[0],
                related_funds=["000001"],
                search_run_id=run.search_run_id,
                search_result_index=0,
            )
        )
        rows.append(
            {
                "worker": worker["worker_id"],
                "started": started,
                "run": run,
                "evidence": evidence,
                "path": raw,
            }
        )
    return live, clock, cycle, method, plan, rows


def report(live, clock, plan, row):
    clock[0] += timedelta(seconds=1)
    return dispatch.record_worker_result(
        live.ledger,
        dispatch_id=plan["dispatch_id"],
        worker_id=row["worker"],
        status="completed",
        started_at=row["started"],
        completed_at=clock[0],
        usage={"search": 1, "open": 0, "read": 0},
        capture_ids=[str(row["run"].search_run_id)],
    )


def freeze(live, clock, cycle, method, plan, evidence, *, cutoff=None):
    clock[0] += timedelta(seconds=1)
    return inputs.freeze_sentiment_inputs(
        live.ledger,
        live.paper,
        cycle_id=cycle["registry"]["cycle_id"],
        fund_code="000001",
        method_id=method.method_id,
        evidence_ids=[item.evidence_id for item in evidence],
        information_cutoff=cutoff or plan["information_cutoff"],
    )["event"]["bundle_id"]


def test_associates_duplicate_expressions_and_explicit_direct_evidence(rig):
    live, clock, cycle, method, plan, rows = rig
    for row in rows:
        report(live, clock, plan, row)
    direct = live.ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/direct", content="direct", query="q", observed_at=clock[0]
        )
    )
    bundle_id = freeze(live, clock, cycle, method, plan, [*(r["evidence"] for r in rows), direct])
    result = audit_collection_input(
        live, plan["dispatch_id"], bundle_id, direct_evidence_ids=[direct.evidence_id]
    )
    assert [row["status"] for row in result["evidence"]] == ["on_time", "on_time", "on_time"]
    assert [row["association"] for row in result["evidence"]] == [
        "local_dispatch_records",
        "local_dispatch_records",
        "caller_declared_direct",
    ]
    assert result["evidence"][0]["search_run_id"] != result["evidence"][1]["search_run_id"]
    assert result["source_authentication"] == "unknown"
    assert result["evidence_content_authentication"] == "caller_declared"
    assert result["execution_enforced"] is False


def test_unreported_worker_is_unknown_and_cannot_be_relabelled_direct(rig):
    live, clock, cycle, method, plan, rows = rig
    report(live, clock, plan, rows[0])
    bundle_id = freeze(live, clock, cycle, method, plan, [r["evidence"] for r in rows])
    result = audit_collection_input(
        live, plan["dispatch_id"], bundle_id, direct_evidence_ids=[rows[1]["evidence"].evidence_id]
    )
    assert [row["status"] for row in result["evidence"]] == ["on_time", "unknown"]
    assert result["evidence"][1]["reason"] == "dispatch_persistence_observation_missing"


def test_after_cutoff_worker_result_is_late_without_rewriting_bundle(rig):
    live, clock, cycle, method, plan, rows = rig
    report(live, clock, plan, rows[0])
    bundle_id = freeze(live, clock, cycle, method, plan, [r["evidence"] for r in rows])
    clock[0] += timedelta(minutes=8)
    report(live, clock, plan, rows[1])
    result = audit_collection_input(live, plan["dispatch_id"], bundle_id)
    assert [row["status"] for row in result["evidence"]] == ["on_time", "late"]
    assert result["evidence"][1]["reason"] == "capture_or_result_after_cutoff"


def test_worker_result_after_input_is_not_claimed_available_at_freeze(rig):
    live, clock, cycle, method, plan, rows = rig
    report(live, clock, plan, rows[0])
    bundle_id = freeze(live, clock, cycle, method, plan, [r["evidence"] for r in rows])
    report(live, clock, plan, rows[1])
    result = audit_collection_input(live, plan["dispatch_id"], bundle_id)
    assert [row["status"] for row in result["evidence"]] == ["on_time", "unknown"]
    assert result["evidence"][1]["reason"] == "dispatch_input_order_unknown"


def test_changed_one_raw_source_does_not_hide_other_evidence(rig):
    live, clock, cycle, method, plan, rows = rig
    for row in rows:
        report(live, clock, plan, row)
    bundle_id = freeze(live, clock, cycle, method, plan, [r["evidence"] for r in rows])
    rows[0]["path"].write_text("changed", encoding="utf-8")
    result = audit_collection_input(live, plan["dispatch_id"], bundle_id)
    assert [row["status"] for row in result["evidence"]] == ["unknown", "on_time"]
    assert result["evidence"][0]["reason"] == "source_changed_during_audit"


def test_source_changed_while_reading_only_invalidates_affected_record(rig, monkeypatch):
    live, clock, cycle, method, plan, rows = rig
    for row in rows:
        report(live, clock, plan, row)
    bundle_id = freeze(live, clock, cycle, method, plan, [r["evidence"] for r in rows])
    original = audit_module._source_matches
    changed = False

    def check(capture, run):
        nonlocal changed
        matched = original(capture, run)
        if capture["search_run_id"] == str(rows[0]["run"].search_run_id) and not changed:
            rows[0]["path"].write_text("changed", encoding="utf-8")
            changed = True
        return matched

    monkeypatch.setattr(audit_module, "_source_matches", check)
    result = audit_collection_input(live, plan["dispatch_id"], bundle_id)
    assert [row["status"] for row in result["evidence"]] == ["unknown", "on_time"]
    assert result["evidence"][0]["reason"] == "source_changed_during_audit"


def test_frozen_handoff_keeps_historical_evidence_after_next_real_synthetic_cycle(rig):
    live, clock, cycle, method, plan, rows = rig
    for row in rows:
        report(live, clock, plan, row)
    bundle_id = freeze(live, clock, cycle, method, plan, [r["evidence"] for r in rows])
    before = audit_collection_input(live, plan["dispatch_id"], bundle_id)
    assert [row["status"] for row in before["evidence"]] == ["on_time", "on_time"]
    clock[0] += timedelta(days=1)
    live._fixture_market_state["last"] = clock[0].date()
    live.cycle()
    after = audit_collection_input(live, plan["dispatch_id"], bundle_id)
    assert [row["status"] for row in after["evidence"]] == ["on_time", "on_time"]


def test_same_day_latest_cycle_tampering_does_not_become_historical_match(rig):
    live, clock, cycle, method, plan, rows = rig
    for row in rows:
        report(live, clock, plan, row)
    bundle_id = freeze(live, clock, cycle, method, plan, [r["evidence"] for r in rows])
    path = live.root / "cycle-latest.json"
    current = json.loads(path.read_bytes())
    current["sentiment_status"] = "tampered"
    path.write_text(json.dumps(current), encoding="utf-8")
    result = audit_collection_input(live, plan["dispatch_id"], bundle_id)
    assert [row["status"] for row in result["evidence"]] == ["unknown", "unknown"]
    assert all(row["reason"] == "source_changed_during_audit" for row in result["evidence"])


@pytest.mark.parametrize("kind", ["worker_result", "dispatch_plan", "result_observation"])
def test_records_changed_during_audit_are_rejected(rig, monkeypatch, kind):
    live, clock, cycle, method, plan, rows = rig
    for row in rows:
        report(live, clock, plan, row)
    bundle_id = freeze(live, clock, cycle, method, plan, [r["evidence"] for r in rows])
    original = audit_module._source_matches
    changed = False

    def check(capture, run):
        nonlocal changed
        matched = original(capture, run)
        if not changed:
            name = {
                "worker_result": dispatch._RESULTS,
                "dispatch_plan": dispatch._PLANS,
                "result_observation": dispatch._RESULT_OBSERVATIONS,
            }[kind]
            path = live.ledger.root / f"{name}.jsonl"
            records = [json.loads(line) for line in path.read_text().splitlines()]
            if kind == "worker_result":
                records[0]["usage"]["search"] = 0
            elif kind == "dispatch_plan":
                records[0]["workers"][0]["scope"] = "changed"
            else:
                observed = datetime.fromisoformat(records[0]["observed_at"])
                records[0]["observed_at"] = (observed + timedelta(microseconds=1)).isoformat()
                records[0]["observation_sha256"] = terra_handoff._hash(
                    {key: value for key, value in records[0].items() if key != "observation_sha256"}
                )
            path.write_text("".join(json.dumps(item) + "\n" for item in records))
            changed = True
        return matched

    monkeypatch.setattr(audit_module, "_source_matches", check)
    with pytest.raises(ValueError):
        audit_collection_input(live, plan["dispatch_id"], bundle_id)


def test_direct_declarations_must_belong_to_bundle(rig):
    live, clock, cycle, method, plan, rows = rig
    bundle_id = freeze(live, clock, cycle, method, plan, [r["evidence"] for r in rows])
    with pytest.raises(ValueError, match="must belong"):
        audit_collection_input(live, plan["dispatch_id"], bundle_id, direct_evidence_ids=["other"])


@pytest.mark.parametrize("offset", [-60, 60])
def test_distinct_fund_cutoff_uses_earlier_relevant_deadline(rig, offset):
    live, clock, cycle, method, plan, rows = rig
    for row in rows:
        report(live, clock, plan, row)
    cutoff = datetime.fromisoformat(plan["information_cutoff"]) + timedelta(seconds=offset)
    bundle_id = freeze(
        live, clock, cycle, method, plan, [r["evidence"] for r in rows], cutoff=cutoff
    )
    result = audit_collection_input(live, plan["dispatch_id"], bundle_id)
    assert [row["status"] for row in result["evidence"]] == ["on_time", "on_time"]
    assert result["information_cutoff"] != result["dispatch_information_cutoff"]
