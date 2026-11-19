"""用临时账本验证舆情输入事前冻结、依赖一致性和恢复边界。"""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from threading import Barrier

import pytest
import test_forward_cycle_registry as fixtures

import fund_research.sentiment as sentiment_module
from fund_research import forward_cycle_registry as cycles
from fund_research import sentiment_input_registry as registry
from fund_research.ledger import Ledger
from fund_research.models import EvidenceInput, ForecastInput, SearchRunInput
from fund_research.paper import PaperStore
from fund_research.sentiment import AnnotationInput, SnapshotInput


@pytest.fixture
def setup(tmp_path):
    ledger, paper, context, now = fixtures.rig.__wrapped__(tmp_path)
    paper.create_account("sentiment", "sentiment", 100)
    method = ledger.add_method(
        name="sentiment", hypothesis="synthetic", files={"prompt": "fixture"}
    )
    first = ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/a",
            content="same",
            query="q",
            observed_at=now[0],
            related_funds=["000001"],
        )
    )
    second = ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/a",
            content="same",
            query="q",
            observed_at=now[0],
            related_funds=["000001"],
        )
    )
    cycle = cycles.freeze_cycle(ledger, paper, context)
    return ledger, paper, context, now, method, [first, second], cycle


def freeze(setup, **changes):
    ledger, paper, context, now, method, evidence, cycle = setup
    args = dict(
        cycle_id=cycle["cycle_id"],
        fund_code="000001",
        method_id=method.method_id,
        evidence_ids=[x.evidence_id for x in evidence],
        information_cutoff=now[0] + timedelta(minutes=1),
    )
    args.update(changes)
    return registry.freeze_sentiment_inputs(ledger, paper, **args)


def test_freezes_duplicate_content_and_retries_after_baseline(setup):
    ledger, paper, context, now, method, evidence, cycle = setup
    fixtures.record_forecast(ledger, context)
    raw = [
        {
            "evidence_id": evidence[0].evidence_id,
            "kind": "tool_response",
            "bytes": b"actual tool text",
        }
    ]
    result = freeze(setup, raw_artifacts=raw)
    assert result["created"] is True
    bundle = result["bundle"]
    assert [x["evidence_id"] for x in bundle["material"]["evidence"]] == [
        x.evidence_id for x in evidence
    ]
    assert [x["content"] for x in bundle["material"]["evidence"]] == ["same", "same"]
    assert result["source_authentication"] == "unknown"
    assert result["inference_authentication"] == "caller_declared"
    assert result["raw_artifacts"][0]["bytes"] == b"actual tool text"
    assert freeze(setup, raw_artifacts=raw)["created"] is False
    assert len(ledger._read(registry._EVENTS)) == len(ledger._read(registry._PROOFS)) == 1


def test_modified_or_missing_dependency_fails_read(setup):
    ledger, paper, _, _, _, _, _ = setup
    result = freeze(setup)
    rows = ledger._read("evidence")
    rows[0]["content"] = "changed"
    (ledger.root / "evidence.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    with pytest.raises(ValueError, match="dependency changed"):
        registry.read_sentiment_inputs(ledger, paper, result["event"]["bundle_id"])


def test_evidence_recorded_before_observation_is_rejected(setup):
    ledger, _, _, now, _, _, _ = setup
    rows = ledger._read("evidence")
    rows[0]["recorded_at"] = (now[0] - timedelta(seconds=1)).isoformat()
    (ledger.root / "evidence.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    with pytest.raises(ValueError, match="evidence recorded before observation"):
        freeze(setup)
    assert ledger._read(registry._EVENTS) == []


def test_real_sentiment_snapshot_freezes_annotations_and_methods(setup):
    ledger, paper, context, now, _, evidence, _ = setup
    annotation_method = ledger.add_method(
        name="annotation", hypothesis="fixture", files={"rubric": "fixture"}
    )
    feature_method = ledger.add_method(
        name="features",
        hypothesis="fixture",
        files={"sentiment.py": Path(sentiment_module.__file__).read_text()},
    )
    annotation = ledger.add_annotation(
        AnnotationInput(
            evidence_id=evidence[0].evidence_id,
            fund_code="000001",
            method_id=annotation_method.method_id,
            polarity=-1,
            panic_level=0.5,
            relevance=0.5,
            rationale="fixture",
        )
    )
    saved = ledger.build_sentiment(
        SnapshotInput(
            annotation_ids=[annotation.annotation_id],
            fund_code="000001",
            base_nav_date=context["base_nav_date"],
            cutoff_at=now[0],
            annotation_method_id=annotation_method.method_id,
            feature_method_id=feature_method.method_id,
        )
    )
    result = freeze(setup, sentiment_snapshot_ids=[saved["snapshot_id"]])
    material = result["bundle"]["material"]
    assert material["snapshots"] == [saved]
    assert material["annotations"][0]["annotation_id"] == annotation.annotation_id
    assert {m["method_id"] for m in material["methods"]} >= {
        annotation_method.method_id,
        feature_method.method_id,
    }
    rows = ledger._read("annotations")
    rows[0]["rationale"] = "changed"
    (ledger.root / "annotations.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    with pytest.raises(ValueError, match="dependency changed"):
        registry.read_sentiment_inputs(ledger, paper, result["event"]["bundle_id"])


def test_linked_search_preserves_full_tool_return(setup):
    ledger, _, _, now, _, _, _ = setup
    run = ledger.add_search_run(
        SearchRunInput(
            provider="synthetic",
            query="q",
            started_at=now[0],
            completed_at=now[0],
            outcome="completed",
            results=[{"url": "https://example.org/result", "title": "fixture"}],
            raw_response="full synthetic result",
        )
    )
    linked = ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/result",
            content="fixture",
            observed_at=now[0],
            query="q",
            related_funds=["000001"],
            search_run_id=run.search_run_id,
            search_result_index=0,
        )
    )
    result = freeze(setup, evidence_ids=[linked.evidence_id])
    assert result["bundle"]["material"]["search_runs"][0]["raw_response"] == "full synthetic result"


@pytest.mark.parametrize("phase", ["freeze", "read"])
def test_search_must_be_recorded_before_referencing_evidence(setup, phase):
    ledger, paper, _, now, _, _, _ = setup
    run = ledger.add_search_run(
        SearchRunInput(
            provider="synthetic",
            query="q",
            started_at=now[0],
            completed_at=now[0],
            outcome="completed",
            results=[{"url": "https://example.org/result"}],
        )
    )
    evidence = ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/result",
            content="fixture",
            observed_at=now[0],
            query="q",
            related_funds=["000001"],
            search_run_id=run.search_run_id,
            search_result_index=0,
        )
    )
    if phase == "read":
        result = freeze(setup, evidence_ids=[evidence.evidence_id])
    rows = ledger._read("search_runs")
    rows[0]["recorded_at"] = (now[0] + timedelta(seconds=1)).isoformat()
    (ledger.root / "search_runs.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    now[0] += timedelta(seconds=2)
    with pytest.raises(ValueError, match="search run identity or time mismatch"):
        if phase == "freeze":
            freeze(setup, evidence_ids=[evidence.evidence_id])
        else:
            registry.read_sentiment_inputs(ledger, paper, result["event"]["bundle_id"])
    if phase == "freeze":
        assert ledger._read(registry._EVENTS) == []


@pytest.mark.parametrize("change", ["missing", "content"])
def test_linked_search_method_is_frozen_and_rechecked(setup, change):
    ledger, paper, _, now, _, _, _ = setup
    search_method = ledger.add_method(name="search", hypothesis="fixture", files={"query": "v1"})
    run = ledger.add_search_run(
        SearchRunInput(
            provider="synthetic",
            query="q",
            started_at=now[0],
            completed_at=now[0],
            outcome="completed",
            results=[{"url": "https://example.org/result"}],
            method_id=search_method.method_id,
        )
    )
    evidence = ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/result",
            content="fixture",
            observed_at=now[0],
            query="q",
            related_funds=["000001"],
            search_run_id=run.search_run_id,
            search_result_index=0,
        )
    )
    result = freeze(setup, evidence_ids=[evidence.evidence_id])
    assert search_method.method_id in {
        m["method_id"] for m in result["bundle"]["material"]["methods"]
    }
    methods = ledger._read("methods")
    if change == "missing":
        methods = [m for m in methods if m["method_id"] != search_method.method_id]
        expected = "dependency method unavailable"
    else:
        next(m for m in methods if m["method_id"] == search_method.method_id)["files"] = {
            "query": "v2"
        }
        expected = "method identity or information cutoff mismatch"
    (ledger.root / "methods.jsonl").write_text("".join(json.dumps(x) + "\n" for x in methods))
    with pytest.raises(ValueError, match=expected):
        registry.read_sentiment_inputs(ledger, paper, result["event"]["bundle_id"])


def test_search_method_must_precede_search_start(setup):
    ledger, _, _, now, _, _, _ = setup
    method = ledger.add_method(name="search", hypothesis="fixture", files={"query": "v1"})
    run = ledger.add_search_run(
        SearchRunInput(
            provider="synthetic",
            query="q",
            started_at=now[0],
            completed_at=now[0],
            outcome="completed",
            results=[{"url": "https://example.org/result"}],
            method_id=method.method_id,
        )
    )
    evidence = ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/result",
            content="fixture",
            observed_at=now[0],
            query="q",
            related_funds=["000001"],
            search_run_id=run.search_run_id,
            search_result_index=0,
        )
    )
    rows = ledger._read("search_runs")
    rows[0]["started_at"] = (now[0] - timedelta(seconds=1)).isoformat()
    (ledger.root / "search_runs.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    with pytest.raises(ValueError, match="search method recorded after search start"):
        freeze(setup, evidence_ids=[evidence.evidence_id])


@pytest.mark.parametrize(
    "corruption", ["orphan_request", "orphan_order", "duplicate_request", "payload"]
)
def test_requests_and_orders_must_match_within_transaction(setup, corruption):
    ledger, paper, context, _, _, _, _ = setup
    fund_code = "000001" if corruption == "orphan_request" else "000002"
    paper.submit_order(
        "sentiment",
        "original",
        fund_code,
        "buy",
        context["target_nav_date"],
        context["funds"][fund_code],
        amount="1",
    )
    with paper._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        if corruption == "orphan_request":
            state = paper._load(db, "sentiment")
            state["orders"] = []
            paper._save(db, state)
        elif corruption == "orphan_order":
            db.execute("DELETE FROM requests WHERE account=?", ("sentiment",))
        elif corruption == "duplicate_request":
            _, payload, order_id = db.execute(
                "SELECT request,payload,order_id FROM requests WHERE account=?", ("sentiment",)
            ).fetchone()
            db.execute(
                "INSERT INTO requests VALUES (?,?,?,?)",
                ("sentiment", "duplicate", payload, order_id),
            )
        else:
            _, raw, _ = db.execute(
                "SELECT request,payload,order_id FROM requests WHERE account=?", ("sentiment",)
            ).fetchone()
            payload = json.loads(raw)
            payload["fund_code"] = "000001"
            db.execute(
                "UPDATE requests SET payload=? WHERE account=?", (json.dumps(payload), "sentiment")
            )
        db.commit()
    with pytest.raises(ValueError, match="paper request and order"):
        freeze(setup)
    assert ledger._read(registry._EVENTS) == []


def test_consistent_other_fund_order_does_not_block(setup):
    _, paper, context, _, _, _, _ = setup
    paper.submit_order(
        "sentiment",
        "other",
        "000002",
        "buy",
        context["target_nav_date"],
        context["funds"]["000002"],
        amount="1",
    )
    assert freeze(setup)["created"] is True


def test_equal_completion_and_prediction_time_remains_unknown(setup):
    ledger, paper, context, now, method, evidence, _ = setup
    frozen = freeze(setup, information_cutoff=now[0])
    prediction = ledger.add_forecast(
        ForecastInput(
            fund_code="000001",
            base_nav_date=context["base_nav_date"],
            target_nav_date=context["target_nav_date"],
            information_cutoff=now[0],
            deadline=context["deadline"],
            p_up=0.7,
            method_id=method.method_id,
            evidence_ids=[evidence[0].evidence_id],
            data_snapshot_sha256=context["snapshot_sha256"],
            rationale="fixture",
        ),
        snapshot=Path(context["snapshot_path"]),
    )
    assert registry._instant(frozen["completion"]["observed_at"]) == prediction.issued_at
    checked = registry.read_sentiment_inputs(ledger, paper, frozen["event"]["bundle_id"])
    assert checked["prediction_order_authentication"] == "unknown"


@pytest.mark.parametrize(
    "stage", [registry._EVENTS, registry._RECEIPTS, registry._PROOFS, registry._COMPLETIONS]
)
def test_interruption_recovers_before_cutoff_without_actions(setup, monkeypatch, stage):
    ledger = setup[0]
    append = ledger._append

    def interrupted(name, item):
        if name == stage:
            raise OSError("interrupted")
        return append(name, item)

    monkeypatch.setattr(ledger, "_append", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        freeze(setup)
    monkeypatch.setattr(ledger, "_append", append)
    result = freeze(setup)
    assert result["created"] is (stage == registry._EVENTS)
    assert len(ledger._read(registry._PROOFS)) == len(ledger._read(registry._COMPLETIONS)) == 1


def test_existing_sentiment_advice_prevents_retroactive_freeze(setup):
    _, paper, context, _, _, _, _ = setup
    paper.record_advice_batch(
        "sentiment",
        [
            dict(
                request_id="r",
                fund_code="000001",
                prediction_id="p",
                execution_date=context["target_nav_date"],
                deadline=context["deadline"],
                probability=0.8,
                action="buy",
            )
        ],
    )
    with pytest.raises(ValueError, match="advice already exists"):
        freeze(setup)


def test_expired_cutoff_does_not_create_event(setup):
    ledger, _, _, now, _, _, _ = setup
    now[0] += timedelta(seconds=2)
    with pytest.raises(ValueError, match="cutoff expired"):
        freeze(setup, information_cutoff=now[0] - timedelta(seconds=1))
    assert ledger._read(registry._EVENTS) == []


def test_existing_sentiment_forecast_prevents_retroactive_freeze(setup):
    ledger, _, context, now, method, evidence, _ = setup
    ledger.add_forecast(
        ForecastInput(
            fund_code="000001",
            base_nav_date=context["base_nav_date"],
            target_nav_date=context["target_nav_date"],
            information_cutoff=now[0],
            deadline=context["deadline"],
            p_up=0.7,
            method_id=method.method_id,
            evidence_ids=[evidence[0].evidence_id],
            data_snapshot_sha256=context["snapshot_sha256"],
            rationale="fixture",
        ),
        snapshot=Path(context["snapshot_path"]),
    )
    with pytest.raises(ValueError, match="forecast already exists"):
        freeze(setup)
    assert ledger._read(registry._PROOFS) == []


def test_incomplete_registration_cannot_recover_after_advice(setup, monkeypatch):
    ledger, paper, context, _, _, _, _ = setup
    append = ledger._append

    def interrupted(name, item):
        if name == registry._RECEIPTS:
            raise OSError("interrupted")
        return append(name, item)

    monkeypatch.setattr(ledger, "_append", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        freeze(setup)
    monkeypatch.setattr(ledger, "_append", append)
    paper.record_advice_batch(
        "sentiment",
        [
            dict(
                request_id="r",
                fund_code="000001",
                prediction_id="p",
                execution_date=context["target_nav_date"],
                deadline=context["deadline"],
                probability=0.8,
                action="buy",
            )
        ],
    )
    with pytest.raises(ValueError, match="advice already exists"):
        freeze(setup)
    assert ledger._read(registry._PROOFS) == []


def test_proof_written_after_cutoff_cannot_be_reused_as_completed(setup, monkeypatch):
    ledger, paper, _, now, _, _, _ = setup
    cutoff = now[0] + timedelta(seconds=1)
    append = ledger._append

    def cross_cutoff(name, item):
        if name == registry._PROOFS:
            now[0] = cutoff + timedelta(seconds=1)
        return append(name, item)

    monkeypatch.setattr(ledger, "_append", cross_cutoff)
    with pytest.raises(ValueError, match="cutoff expired"):
        freeze(setup, information_cutoff=cutoff)
    assert len(ledger._read(registry._PROOFS)) == 1
    assert ledger._read(registry._COMPLETIONS) == []
    event = ledger._read(registry._EVENTS)[0]
    with pytest.raises(ValueError, match="proof unavailable"):
        registry.read_sentiment_inputs(ledger, paper, event["bundle_id"])
    monkeypatch.setattr(ledger, "_append", append)
    with pytest.raises(ValueError, match="cutoff expired"):
        freeze(setup, information_cutoff=cutoff)


def test_raw_artifact_tampering_is_rejected(setup):
    ledger, paper, _, _, _, evidence, _ = setup
    result = freeze(
        setup,
        raw_artifacts=[
            {"evidence_id": evidence[0].evidence_id, "kind": "tool_response", "bytes": b"original"}
        ],
    )
    digest = result["bundle"]["raw_artifacts"][0]["sha256"]
    (ledger.root / registry._ARTIFACTS / f"{digest}.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        registry.read_sentiment_inputs(ledger, paper, result["event"]["bundle_id"])


def test_concurrent_freeze_reuses_one_proof(setup):
    ledger, paper, _, now, method, evidence, cycle = setup
    barrier = Barrier(2)
    cutoff = now[0] + timedelta(minutes=1)

    def run(_):
        local_ledger = Ledger(ledger.root, clock=lambda: now[0])
        local_paper = PaperStore(paper.path, clock=lambda: now[0])
        barrier.wait(timeout=10)
        return registry.freeze_sentiment_inputs(
            local_ledger,
            local_paper,
            cycle_id=cycle["cycle_id"],
            fund_code="000001",
            method_id=method.method_id,
            evidence_ids=[x.evidence_id for x in evidence],
            information_cutoff=cutoff,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, range(2)))
    assert sorted(x["created"] for x in results) == [False, True]
    assert results[0]["event"]["bundle_id"] == results[1]["event"]["bundle_id"]
    assert len(ledger._read(registry._EVENTS)) == len(ledger._read(registry._PROOFS)) == 1


def test_completion_sync_after_cutoff_never_retroactively_gains_observation(setup, monkeypatch):
    ledger, paper, _, now, _, _, _ = setup
    cutoff = now[0] + timedelta(seconds=5)
    original = ledger._append

    def cross_cutoff(name, item):
        result = original(name, item)
        if name == registry._COMPLETIONS:
            now[0] = cutoff + timedelta(seconds=1)
        return result

    monkeypatch.setattr(ledger, "_append", cross_cutoff)
    with pytest.raises(ValueError, match="completion persistence unknown"):
        freeze(setup, information_cutoff=cutoff)
    monkeypatch.setattr(ledger, "_append", original)
    event = ledger._read(registry._EVENTS)[0]
    assert ledger._read(registry._COMPLETION_OBSERVATIONS) == []
    read = registry.read_sentiment_inputs(ledger, paper, event["bundle_id"])
    assert read["completion_persistence_status"] == "unknown"
    assert read["completion_observation"] is None
    for instant in (cutoff + timedelta(seconds=1), cutoff - timedelta(seconds=1)):
        now[0] = instant
        with pytest.raises(ValueError, match="completion persistence unknown"):
            freeze(setup, information_cutoff=cutoff)
    assert ledger._read(registry._COMPLETION_OBSERVATIONS) == []


def test_completion_write_error_before_observation_stays_unknown(setup, monkeypatch):
    ledger, paper, _, now, _, _, _ = setup
    cutoff = now[0] + timedelta(seconds=10)
    original = ledger._append

    def interrupted(name, item):
        result = original(name, item)
        if name == registry._COMPLETIONS:
            raise OSError("postwrite interruption")
        return result

    monkeypatch.setattr(ledger, "_append", interrupted)
    with pytest.raises(OSError, match="postwrite"):
        freeze(setup, information_cutoff=cutoff)
    monkeypatch.setattr(ledger, "_append", original)
    event = ledger._read(registry._EVENTS)[0]
    assert (
        registry.read_sentiment_inputs(ledger, paper, event["bundle_id"])[
            "completion_persistence_status"
        ]
        == "unknown"
    )
    with pytest.raises(ValueError, match="completion persistence unknown"):
        freeze(setup, information_cutoff=cutoff)
    assert ledger._read(registry._COMPLETION_OBSERVATIONS) == []


def test_existing_legacy_observation_absent_preserves_identity_as_unknown(setup):
    ledger, paper, _, _, _, evidence, _ = setup
    original = freeze(setup)
    path = ledger.root / f"{registry._COMPLETION_OBSERVATIONS}.jsonl"
    path.unlink()
    read = registry.read_sentiment_inputs(ledger, paper, original["event"]["bundle_id"])
    assert read["completion_persistence_status"] == "unknown"
    assert read["event"]["event_id"] == original["event"]["event_id"]
    assert [item["evidence_id"] for item in read["bundle"]["material"]["evidence"]] == [
        item.evidence_id for item in evidence
    ]
    with pytest.raises(ValueError, match="completion persistence unknown"):
        freeze(setup)


def test_missing_completion_observation_with_existing_forecast_cannot_be_backfilled(
    setup, monkeypatch
):
    ledger, paper, context, now, method, evidence, _ = setup
    cutoff = now[0] + timedelta(seconds=5)
    original = ledger._append

    def interrupted(name, item):
        result = original(name, item)
        if name == registry._COMPLETIONS:
            raise OSError("completion written without observation")
        return result

    monkeypatch.setattr(ledger, "_append", interrupted)
    with pytest.raises(OSError, match="completion written"):
        freeze(setup, information_cutoff=cutoff)
    monkeypatch.setattr(ledger, "_append", original)
    now[0] = cutoff + timedelta(seconds=1)
    request = ForecastInput(
        fund_code="000001",
        base_nav_date=context["base_nav_date"],
        target_nav_date=context["target_nav_date"],
        information_cutoff=cutoff,
        deadline=context["deadline"],
        p_up=0.7,
        method_id=method.method_id,
        evidence_ids=[item.evidence_id for item in evidence],
        data_snapshot_sha256=context["snapshot_sha256"],
        rationale="synthetic historical forecast",
    )
    prediction = ledger.add_forecast(request, snapshot=Path(context["snapshot_path"]))
    prediction_path = ledger.root / "predictions.jsonl"
    before = prediction_path.read_bytes()
    event = ledger._read(registry._EVENTS)[0]
    assert (
        registry.read_sentiment_inputs(ledger, paper, event["bundle_id"])[
            "completion_persistence_status"
        ]
        == "unknown"
    )
    with pytest.raises(ValueError, match="completion persistence unknown"):
        freeze(setup, information_cutoff=cutoff)
    assert ledger._read(registry._COMPLETION_OBSERVATIONS) == []
    assert prediction_path.read_bytes() == before
    assert ledger.records("predictions")[0]["prediction_id"] == prediction.prediction_id
