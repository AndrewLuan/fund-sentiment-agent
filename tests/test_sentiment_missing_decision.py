"""用临时账本和合成时间测试缺证决策的周期、基线及派发约束。"""

import json
from datetime import timedelta

import pytest
import test_live

from fund_research import collection_dispatch, terra_handoff_live
from fund_research import sentiment_missing_decision as missing
from fund_research import sentiment_missing_policy as policy


def _make_rig(tmp_path, action="baseline", ticking=False, falling=False):
    live, clock, state = test_live.rig.__wrapped__(tmp_path)
    live._test_fetch_state = state
    if ticking:

        def tick():
            value = clock[0]
            clock[0] += timedelta(microseconds=1)
            return value

        live.clock = live.ledger.clock = live.paper.clock = tick
    live.initialize()
    clock[0] -= timedelta(minutes=2)
    registered = policy.register_missing_policy(
        live,
        {
            "start_at": (clock[0] + timedelta(minutes=1)).isoformat(),
            "end_at": (clock[0] + timedelta(days=10)).isoformat(),
            "action": action,
        },
    )
    clock[0] += timedelta(minutes=2)
    if falling:
        fetch = live.fetcher

        def fetch_falling(code):
            frame = fetch(code)
            frame["unit_nav"] = [1.5 - index * 0.01 for index in range(len(frame))]
            return frame

        live.fetcher = fetch_falling
    live.cycle()
    manifest = json.loads((live.root / "cycle-latest.json").read_text())
    clock[0] += timedelta(microseconds=1)
    handoff = terra_handoff_live.freeze(live, {"search": 2, "open": 1, "read": 1})
    plan = collection_dispatch.freeze_dispatch(
        live.ledger,
        handoff_plan_id=handoff["plan_id"],
        output_root=tmp_path / "collection",
        join_deadline=clock[0] + timedelta(minutes=3),
        information_cutoff=clock[0] + timedelta(minutes=5),
        workers=[
            {
                "worker_id": "web",
                "scope": "open sources",
                "output_dir": str(tmp_path / "collection" / "web"),
                "budget": {"search": 2, "open": 1, "read": 1},
            }
        ],
    )
    ids = {
        "policy_id": registered["event"]["record_id"],
        "cycle_id": manifest["registry"]["cycle_id"],
        "fund_code": "000001",
        "dispatch_id": plan["dispatch_id"],
    }
    return live, clock, plan, ids


@pytest.fixture
def missing_rig(tmp_path):
    return _make_rig(tmp_path)


def test_missing_decision_reuses_frequency_and_preserves_unfinished_worker(missing_rig):
    live, clock, _, ids = missing_rig
    clock[0] += timedelta(minutes=5)
    before = live.ledger._read("predictions")
    result = missing.freeze_missing_decision(live, **ids)
    assert result["status"] == "observed", result
    event = result["event"]["identity"]
    assert event["collection"]["evidence_status"] == "missing_for_current_round"
    baseline = next(
        row
        for row in before
        if row["prediction_id"] == event["baseline_prediction"]["prediction_id"]
    )
    assert event["baseline_prediction"] == baseline
    assert event["mode"] == "baseline"
    assert event["action"] in {"buy", "sell", "hold"}
    assert (
        event["collection"]["collection_summary"]["workers"][0]["status"]
        == "awaiting_or_unreported"
    )
    assert event["collection"]["material_review"]["semantic_authentication"] == "caller_declared"
    assert live.ledger._read("predictions") == before
    assert not live.ledger._read("evidence")
    assert missing.read_missing_decision(live, result["event"]["record_id"])["status"] == "recorded"
    retry = missing.freeze_missing_decision(live, **ids)
    assert retry["created"] is False


def test_decision_waits_for_cutoff_and_rejects_after_deadline(missing_rig):
    live, clock, _, ids = missing_rig
    with pytest.raises(ValueError, match="cutoff not reached"):
        missing.freeze_missing_decision(live, **ids)
    clock[0] += timedelta(minutes=15)
    with pytest.raises(ValueError, match="deadline passed"):
        missing.freeze_missing_decision(live, **ids)
    assert not live.ledger._read(missing._EVENTS)


def test_direct_recorded_evidence_requires_explicit_rejection(missing_rig):
    from fund_research.models import EvidenceInput

    live, clock, _, ids = missing_rig
    evidence = live.ledger.add_evidence(
        EvidenceInput(
            url="https://fixture.invalid/post",
            content="synthetic body",
            observed_at=clock[0],
            query="fixture",
            related_funds=["000001"],
        )
    )
    clock[0] += timedelta(minutes=5)
    with pytest.raises(ValueError, match="unreviewed eligible evidence"):
        missing.freeze_missing_decision(live, **ids, direct_evidence_ids=[evidence.evidence_id])
    rejected = {
        evidence.evidence_id: {
            "reason": "outside_horizon",
            "detail": "historical synthetic example",
        }
    }
    result = missing.freeze_missing_decision(
        live, **ids, rejected_evidence=rejected, direct_evidence_ids=[evidence.evidence_id]
    )
    review = result["event"]["identity"]["collection"]["material_review"]
    assert review["evidence"][0]["record"]["evidence_id"] == evidence.evidence_id
    assert review["evidence"][0]["rejection"] == rejected[evidence.evidence_id]
    assert review["semantic_authentication"] == "caller_declared"


@pytest.mark.parametrize("source", ["direct", "dispatch"])
def test_unscoped_market_material_requires_explicit_review(missing_rig, tmp_path, source):
    from fund_research.models import EvidenceInput, SearchRunInput
    from fund_research.terra_handoff import record_capture

    live, clock, _, ids = missing_rig
    url = "https://fixture.invalid/market"
    request = {"url": url, "content": "market mood", "observed_at": clock[0], "query": "market"}
    direct = []
    if source == "dispatch":
        plan = collection_dispatch._read_plan(live.ledger, ids["dispatch_id"])
        folder = tmp_path / "collection" / "web"
        folder.mkdir(parents=True, exist_ok=True)
        raw = folder / "market.txt"
        raw.write_text("market mood")
        run = live.ledger.add_search_run(
            SearchRunInput(
                provider="synthetic",
                query="market",
                started_at=clock[0],
                completed_at=clock[0],
                outcome="completed",
                results=[{"url": url}],
            )
        )
        record_capture(
            live.ledger,
            plan_id=plan["handoff_plan_id"],
            kind="search",
            search_run_id=run.search_run_id,
            path=raw,
        )
        request.update(search_run_id=run.search_run_id, search_result_index=0)
    evidence = live.ledger.add_evidence(EvidenceInput(**request))
    if source == "direct":
        direct.append(evidence.evidence_id)
    clock[0] += timedelta(minutes=5)
    with pytest.raises(ValueError, match="unreviewed eligible evidence"):
        missing.freeze_missing_decision(live, **ids, direct_evidence_ids=direct)
    result = missing.freeze_missing_decision(
        live,
        **ids,
        direct_evidence_ids=direct,
        rejected_evidence={evidence.evidence_id: {"reason": "other", "detail": "reviewed fixture"}},
    )
    review = result["event"]["identity"]["collection"]["material_review"]
    assert review["evidence"][0]["record"]["evidence_id"] == evidence.evidence_id


def test_capture_without_registered_evidence_remains_unreviewed(missing_rig, tmp_path):
    from fund_research.models import SearchRunInput
    from fund_research.terra_handoff import record_capture

    live, clock, _, ids = missing_rig
    plan = collection_dispatch._read_plan(live.ledger, ids["dispatch_id"])
    folder = tmp_path / "collection" / "web"
    folder.mkdir(parents=True, exist_ok=True)
    raw = folder / "unreviewed.txt"
    raw.write_text("unreviewed market text")
    run = live.ledger.add_search_run(
        SearchRunInput(
            provider="synthetic",
            query="market",
            started_at=clock[0],
            completed_at=clock[0],
            outcome="completed",
            results=[{"url": "https://fixture.invalid/unreviewed"}],
        )
    )
    record_capture(
        live.ledger,
        plan_id=plan["handoff_plan_id"],
        kind="search",
        search_run_id=run.search_run_id,
        path=raw,
    )
    clock[0] += timedelta(minutes=5)
    result = missing.freeze_missing_decision(live, **ids)
    review = result["event"]["identity"]["collection"]["material_review"]
    assert review["assessment"] == "caller_declared_no_registered_usable_evidence"
    assert review["capture_review"][0]["review_status"] == "unknown"
    assert review["capture_review"][0]["reason"] == "capture_semantic_review_not_recorded"
    assert review["capture_review"][0]["registered_evidence_review"] == "none"
    assert review["capture_review"][0]["reported_result_count"] == 1
    assert missing.read_missing_decision(live, result["event"]["record_id"])["status"] == "recorded"


@pytest.mark.parametrize("second_status", [None, "unreadable"])
def test_capture_reviews_bind_each_raw_source_and_preserve_unknown(
    missing_rig, tmp_path, second_status
):
    from fund_research.models import SearchRunInput
    from fund_research.terra_handoff import record_capture

    live, clock, _, ids = missing_rig
    plan = collection_dispatch._read_plan(live.ledger, ids["dispatch_id"])
    folder = tmp_path / "collection" / "web"
    folder.mkdir(parents=True, exist_ok=True)
    run_ids = []
    for index in range(2):
        raw = folder / f"capture-{index}.txt"
        raw.write_text(f"synthetic raw {index}")
        run = live.ledger.add_search_run(
            SearchRunInput(
                provider="synthetic",
                query=f"market {index}",
                started_at=clock[0],
                completed_at=clock[0],
                outcome="completed",
                results=[{"url": f"https://fixture.invalid/{index}"}],
            )
        )
        record_capture(
            live.ledger,
            plan_id=plan["handoff_plan_id"],
            kind="search",
            search_run_id=run.search_run_id,
            path=raw,
        )
        run_ids.append(str(run.search_run_id))
    claims = {run_ids[0]: {"status": "reviewed", "detail": "read the saved result"}}
    if second_status:
        claims[run_ids[1]] = {"status": second_status, "detail": "source could not be parsed"}
    clock[0] += timedelta(minutes=5)
    result = missing.freeze_missing_decision(live, **ids, capture_reviews=claims)
    identity = result["event"]["identity"]
    assert identity["proof_contract"] == "sentiment_missing_proof_v4"
    rows = {row["search_run_id"]: row for row in identity["capture_declarations"]}
    assert rows[run_ids[0]]["status"] == "reviewed"
    assert rows[run_ids[0]]["authentication"] == "caller_declared"
    assert rows[run_ids[1]]["status"] == (second_status or "unknown")
    assert rows[run_ids[1]]["authentication"] == ("caller_declared" if second_status else "unknown")
    assert all(len(row["source_sha256"]) == 64 for row in rows.values())
    assert missing.read_missing_decision(live, result["event"]["record_id"])["status"] == "recorded"
    assert not missing.freeze_missing_decision(live, **ids, capture_reviews=claims)["created"]
    claims[run_ids[1]] = {"status": "reviewed", "detail": "changed review"}
    with pytest.raises(ValueError, match="decision conflicts"):
        missing.freeze_missing_decision(live, **ids, capture_reviews=claims)
    (folder / "capture-0.txt").write_text("changed original capture")
    with pytest.raises(ValueError, match="collection source changed"):
        missing.read_missing_decision(live, result["event"]["record_id"])


@pytest.mark.parametrize(
    "claims",
    [
        {"missing": {"status": "reviewed", "detail": "read"}},
        {"missing": {"status": "unknown", "detail": "unknown"}},
        {"missing": {"status": "unreadable", "detail": ""}},
    ],
)
def test_capture_review_requires_frozen_capture_identity(missing_rig, claims):
    live, clock, _, ids = missing_rig
    clock[0] += timedelta(minutes=5)
    with pytest.raises(ValueError, match="capture review"):
        missing.freeze_missing_decision(live, **ids, capture_reviews=claims)
    assert not live.ledger._read(missing._EVENTS)


def test_missing_decision_requires_unchanged_baseline_snapshot(missing_rig):
    from pathlib import Path

    live, clock, _, ids = missing_rig
    clock[0] += timedelta(minutes=5)
    result = missing.freeze_missing_decision(live, **ids)
    manifest = json.loads((live.root / "cycle-latest.json").read_text())
    Path(manifest["snapshot"]).write_text("changed synthetic data", encoding="utf-8")
    with pytest.raises(ValueError):
        missing.read_missing_decision(live, result["event"]["record_id"])


def test_policy_completed_after_daily_start_cannot_backfill(tmp_path):
    live, clock, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    clock[0] -= timedelta(seconds=30)
    spec = {
        "start_at": (clock[0] + timedelta(seconds=1)).isoformat(),
        "end_at": (clock[0] + timedelta(days=3)).isoformat(),
    }
    registered = policy.register_missing_policy(live, spec)
    clock[0] += timedelta(seconds=30)
    live.cycle()
    manifest = json.loads((live.root / "cycle-latest.json").read_text())
    with pytest.raises(ValueError, match="policy and cycle"):
        missing.freeze_missing_decision(
            live,
            policy_id=registered["event"]["record_id"],
            cycle_id=manifest["registry"]["cycle_id"],
            fund_code="000001",
            dispatch_id="unavailable",
        )
    assert not live.ledger._read(missing._EVENTS)


def test_hold_mode_is_frozen_and_does_not_change_baseline_probability(tmp_path):
    live, clock, _, ids = _make_rig(tmp_path, action="hold")
    clock[0] += timedelta(minutes=5)
    result = missing.freeze_missing_decision(live, **ids)
    identity = result["event"]["identity"]
    assert identity["mode"] == "hold"
    assert identity["action"] == "hold"
    assert identity["baseline_prediction"]["p_up"] > 0
    assert result["execution_authorized"] is False


def test_existing_sentiment_advice_blocks_fallback(missing_rig):
    live, clock, _, ids = missing_rig
    manifest = json.loads((live.root / "cycle-latest.json").read_text())
    baseline = next(p for p in live.ledger._read("predictions") if p["fund_code"] == "000001")
    live.paper.record_advice_batch(
        "sentiment",
        [
            {
                "request_id": f"sentiment:000001:{manifest['target_nav_date']}",
                "fund_code": "000001",
                "prediction_id": baseline["prediction_id"],
                "execution_date": manifest["target_nav_date"],
                "deadline": manifest["deadline"],
                "probability": baseline["p_up"],
                "action": "hold",
            }
        ],
    )
    clock[0] += timedelta(minutes=5)
    with pytest.raises(ValueError, match="advice already exists"):
        missing.freeze_missing_decision(live, **ids)
    assert not live.ledger._read(missing._EVENTS)


def test_repeated_material_retained_as_separate_review_records(missing_rig):
    from fund_research.models import EvidenceInput

    live, clock, _, ids = missing_rig
    request = EvidenceInput(
        url="https://fixture.invalid/repeated",
        content="same text",
        observed_at=clock[0],
        query="fixture",
        related_funds=["000001"],
    )
    records = [live.ledger.add_evidence(request), live.ledger.add_evidence(request)]
    assert records[0].evidence_id != records[1].evidence_id
    ids_to_review = [item.evidence_id for item in records]
    rejections = {
        item: {"reason": "outside_horizon", "detail": "old material"} for item in ids_to_review
    }
    clock[0] += timedelta(minutes=5)
    result = missing.freeze_missing_decision(
        live, **ids, rejected_evidence=rejections, direct_evidence_ids=ids_to_review
    )
    review = result["event"]["identity"]["collection"]["material_review"]["evidence"]
    assert len(review) == 2
    assert {x["record"]["evidence_id"] for x in review} == set(ids_to_review)
    assert result["event"]["identity"]["sentiment_success_eligible"] is False


def test_decision_uses_archived_cycle_after_next_cycle_replaces_manifest(missing_rig):
    from datetime import date

    live, clock, _, ids = missing_rig
    clock[0] += timedelta(minutes=5)
    decision = missing.freeze_missing_decision(live, **ids)
    clock[0] += timedelta(days=1, minutes=-5)
    live._test_fetch_state["last"] = date(2025, 3, 4)
    live.cycle()
    loaded = missing.read_missing_decision(live, decision["event"]["record_id"])
    assert loaded["status"] == "recorded"
    assert loaded["event"]["identity"]["cycle_id"] == ids["cycle_id"]


def test_late_worker_result_preserves_original_cutoff_snapshot(missing_rig):
    from fund_research.paper import _instant

    live, clock, plan, ids = missing_rig
    clock[0] += timedelta(minutes=3)
    started = _instant(plan["recorded_at"]) + timedelta(microseconds=1)
    collection_dispatch.record_worker_result(
        live.ledger,
        dispatch_id=ids["dispatch_id"],
        worker_id="web",
        status="timed_out",
        started_at=started,
        completed_at=None,
        usage={"search": None, "open": None, "read": None},
        capture_ids=[],
        error="not returned before join",
    )
    clock[0] += timedelta(minutes=2)
    decision = missing.freeze_missing_decision(live, **ids)
    clock[0] += timedelta(seconds=1)
    collection_dispatch.record_worker_result(
        live.ledger,
        dispatch_id=ids["dispatch_id"],
        worker_id="web",
        status="completed",
        started_at=started,
        completed_at=clock[0],
        usage={"search": 0, "open": 0, "read": 0},
        capture_ids=[],
    )
    recovered = missing.read_missing_decision(live, decision["event"]["record_id"])
    worker = recovered["event"]["identity"]["collection"]["collection_summary"]["workers"][0]
    assert worker["status"] == "timed_out"
    assert worker["result"]["error"] == "not returned before join"


def test_original_capture_mutation_invalidates_missing_decision(missing_rig, tmp_path):
    from test_collection_dispatch import capture

    from fund_research import terra_handoff

    live, clock, plan, ids = missing_rig
    handoff = terra_handoff._read_plan(live.ledger, plan["handoff_plan_id"])
    source = tmp_path / "collection" / "web" / "capture.txt"
    capture(live.ledger, clock, handoff, source.parent, source.name)
    clock[0] += timedelta(minutes=5)
    decision = missing.freeze_missing_decision(live, **ids)
    source.write_text("changed synthetic bytes", encoding="utf-8")
    with pytest.raises(ValueError, match="source changed"):
        missing.read_missing_decision(live, decision["event"]["record_id"])


def test_decision_can_be_read_while_account_is_reserved(missing_rig):
    from fund_research.provisional_trade_cases import _reserve_account

    live, clock, _, ids = missing_rig
    clock[0] += timedelta(minutes=5)
    decision = missing.freeze_missing_decision(live, **ids)
    with _reserve_account(live):
        result = missing.read_missing_decision(live, decision["event"]["record_id"])
    assert result["status"] == "recorded"
