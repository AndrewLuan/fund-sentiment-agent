"""合成验证前向采集范围、时间和预测对齐；真实账本与网络均不参与。

使用 Ledger 临时账本、注入时钟和独立基金日期，覆盖重复搜索结果、未知发布时间、
不完整审阅、证据及关系时间、过期登记及预测共同截止；CLI 使用相同账本接口。
快照测试检查实际所选标注、未选标注及损坏快照的拒绝，使用临时账本与合成净值。
"""

import json
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

import fund_research.sentiment as sentiment_module
from fund_research.cli import app
from fund_research.collection_review import (
    CollectionPlanInput,
    CollectionReviewInput,
    _matches_query,
)
from fund_research.evaluation_plan import EvaluationPlanInput
from fund_research.ledger import Ledger
from fund_research.models import EvidenceInput, ForecastInput, SearchRunInput
from fund_research.sentiment import AnnotationInput, SnapshotInput
from fund_research.web_capture import prepare_web_capture, prepare_web_evidence_draft

BASE = datetime(2026, 1, 5, 10, tzinfo=timezone.utc)


@pytest.fixture
def context(tmp_path):
    clock = [BASE]
    store = Ledger(tmp_path / "ledger", clock=lambda: clock[0])
    candidate = store.add_method(name="candidate", hypothesis="测试", files={"method": "candidate"})
    reference = store.add_method(name="baseline", hypothesis="测试", files={"method": "baseline"})
    collection = store.add_method(
        name="collection", hypothesis="测试", files={"protocol": "固定范围及关系规则"}
    )
    annotation = store.add_method(name="annotation", hypothesis="测试", files={"method": "human"})
    parent = store.add_evaluation_plan(
        EvaluationPlanInput(
            name="评价",
            hypothesis="测试",
            candidate_method_id=candidate.method_id,
            reference_method_id=reference.method_id,
            starts_at=BASE + timedelta(minutes=10),
            expected_panel=[
                {
                    "fund_code": "003096",
                    "base_nav_date": "2026-01-05",
                    "target_nav_date": "2026-01-06",
                    "deadline": BASE + timedelta(hours=3),
                }
            ],
            minimum_brier_improvement=0.01,
        )
    )
    req = CollectionPlanInput(
        evaluation_plan_id=parent.plan_id,
        fund_code="003096",
        target_nav_date="2026-01-06",
        information_cutoff=BASE + timedelta(hours=2),
        collection_method_id=collection.method_id,
        slots=[
            {"slot": "a", "query": "市场观点", "max_results": 2},
            {"slot": "b", "query": "市场观点", "max_results": 1},
        ],
    )
    plan = store.add_collection_plan(req)
    clock[0] = BASE + timedelta(minutes=20)

    def run(outcome="completed"):
        return store.add_search_run(
            SearchRunInput(
                provider="test",
                query="市场观点",
                method_id=collection.method_id,
                started_at=clock[0],
                completed_at=clock[0],
                outcome=outcome,
                error="失败" if outcome != "completed" else None,
                results=[]
                if outcome == "failed"
                else [
                    {"url": "https://example.org/post", "title": "一"},
                    {"url": "https://example.org/post", "title": "二"},
                ],
                raw_response="完整合成返回",
            )
        )

    runs = [run(), run()]

    def make_view(index):
        item = store.add_evidence(
            EvidenceInput(
                url="https://example.org/post",
                content="我考虑买入",
                query="市场观点",
                observed_at=clock[0],
                search_run_id=runs[0].search_run_id,
                search_result_index=index,
                related_funds=["003096"],
            )
        )
        label = store.add_annotation(
            AnnotationInput(
                evidence_id=item.evidence_id,
                fund_code="003096",
                method_id=annotation.method_id,
                polarity=0.4,
                panic_level=None,
                relevance=0.5,
                rationale="观点测试",
            )
        )
        return {
            "annotation_id": label.annotation_id,
            "relation_kind": "direct",
            "relation_evidence_id": item.evidence_id,
            "relation_reason": "合成直接关系",
            "quote": "考虑买入",
        }, item

    return store, clock, plan, parent, candidate, runs, make_view, tmp_path


def request(plan, runs, *, views=(), complete=True, indices=(0, 1)):
    return CollectionReviewInput(
        collection_plan_id=plan.collection_plan_id,
        reviewed_slots=[
            {
                "slot": "a",
                "search_run_id": runs[0].search_run_id,
                "reviewed_indices": list(indices),
            },
            {"slot": "b", "search_run_id": runs[1].search_run_id, "reviewed_indices": [0]},
        ],
        views=list(views),
        review_complete=complete,
        gaps=[] if complete else ["部分页面不可访问"],
    )


def test_complete_no_views_and_incomplete_are_distinct(context):
    store, _, plan, _, _, runs, _, _ = context
    complete = store.add_collection_review(request(plan, runs))
    assert complete.status == "reviewed_no_views" and complete.coverage_complete
    assert complete.slot_saturated == {"a": True, "b": True}
    assert complete.source_audits == {"a": "self_reported", "b": "self_reported"}
    incomplete = store.add_collection_review(request(plan, runs, complete=False))
    assert incomplete.status == "incomplete" and not incomplete.coverage_complete
    short = store.add_collection_review(request(plan, runs, indices=(0,)))
    assert short.status == "incomplete" and not short.coverage_complete


def test_repeated_urls_and_unknown_publication_are_retained(context):
    store, _, plan, _, _, runs, make_view, _ = context
    first, source1 = make_view(0)
    second, source2 = make_view(1)
    review = store.add_collection_review(request(plan, runs, views=[first, second], complete=False))
    assert review.status == "views_present" and not review.coverage_complete
    assert len(review.views) == 2 and source1.published_at is None and source2.published_at is None
    assert source1.evidence_id != source2.evidence_id


def test_rejects_unreviewed_view_and_after_cutoff(context):
    store, clock, plan, _, _, runs, make_view, _ = context
    view, _ = make_view(1)
    with pytest.raises(ValueError, match="已审阅"):
        store.add_collection_review(request(plan, runs, views=[view], indices=(0,)))
    clock[0] = plan.information_cutoff + timedelta(seconds=1)
    with pytest.raises(ValueError, match="截止前"):
        store.add_collection_review(request(plan, runs))


def test_rejects_search_with_unregistered_protocol(context):
    store, clock, plan, _, _, runs, _, _ = context
    wrong = store.add_search_run(
        SearchRunInput(
            provider="test",
            query="市场观点",
            started_at=clock[0],
            completed_at=clock[0],
            outcome="completed",
            results=[],
            raw_response="结果为空",
        )
    )
    with pytest.raises(ValueError, match="检索方法"):
        store.add_collection_review(request(plan, [wrong, runs[1]], indices=()))


def test_real_capture_single_query_parameters_match_slot(context):
    store, clock, plan, _, _, runs, _, _ = context
    params = {"search_query": [{"q": "市场观点"}], "response_length": "long"}
    wrapped = store.add_search_run(
        SearchRunInput(
            provider="test",
            query=json.dumps(params, ensure_ascii=False, sort_keys=True),
            parameters=params,
            started_at=clock[0],
            completed_at=clock[0],
            outcome="completed",
            results=[],
            raw_response="Empty search results\nNo results were found for the provided queries",
            method_id=plan.collection_method_id,
        )
    )
    result = store.add_collection_review(request(plan, [wrapped, runs[1]], indices=()))
    assert result.coverage_complete
    assert result.source_audits["a"] == "matched"
    assert not result.slot_saturated["a"]


@pytest.mark.parametrize(
    "raw, expected_audit",
    [
        ("未知格式", "unverifiable"),
        (
            "结果 (https://example.org/post)\n\ue200cite\ue202sample\ue201 [wordlim: 200]\n摘要",
            "mismatched",
        ),
    ],
)
def test_search_capture_without_matching_result_list_is_incomplete(context, raw, expected_audit):
    store, clock, plan, _, _, runs, _, _ = context
    params = {"search_query": [{"q": "市场观点"}], "response_length": "long"}
    run = store.add_search_run(
        SearchRunInput(
            provider="test",
            query=json.dumps(params, ensure_ascii=False, sort_keys=True),
            parameters=params,
            started_at=clock[0],
            completed_at=clock[0],
            outcome="completed",
            results=[],
            raw_response=raw,
            method_id=plan.collection_method_id,
        )
    )
    result = store.add_collection_review(request(plan, [run, runs[1]], indices=()))
    assert result.status == "incomplete" and not result.coverage_complete
    assert result.source_audits["a"] == expected_audit


def test_merged_queries_are_not_assigned_to_individual_slots(context):
    store, clock, plan, _, _, runs, _, _ = context
    params = {"search_query": [{"q": "市场观点"}, {"q": "另一查询"}]}
    wrapped = store.add_search_run(
        SearchRunInput(
            provider="test",
            query=json.dumps(params, ensure_ascii=False, sort_keys=True),
            parameters=params,
            started_at=clock[0],
            completed_at=clock[0],
            outcome="completed",
            results=[],
            raw_response="搜索返回",
            method_id=plan.collection_method_id,
        )
    )
    with pytest.raises(ValueError, match="检索查询"):
        store.add_collection_review(request(plan, [wrapped, runs[1]], indices=()))
    assert _matches_query(wrapped, json.dumps(params, ensure_ascii=False, sort_keys=True))


def test_search_before_evaluation_starts_is_rejected(context):
    store, _, plan, parent, _, runs, _, _ = context
    early_time = parent.starts_at - timedelta(seconds=1)
    early = store.add_search_run(
        SearchRunInput(
            provider="test",
            query="市场观点",
            started_at=early_time,
            completed_at=early_time,
            outcome="completed",
            results=[],
            raw_response="搜索返回",
            method_id=plan.collection_method_id,
        )
    )
    with pytest.raises(ValueError, match="评价开始"):
        store.add_collection_review(request(plan, [early, runs[1]], indices=()))


def test_opened_page_evidence_keeps_search_and_page_identities(context):
    store, clock, plan, _, _, runs, _, _ = context
    capture = {
        "started_at": clock[0].isoformat(),
        "completed_at": clock[0].isoformat(),
        "parameters": {"open": [{"ref_id": "https://example.org/post"}], "response_length": "long"},
        "result": "页面标题 (https://example.org/post)\n\ue200cite\ue202sample\ue201 [wordlim: 200]\nL0: 我考虑买入",
    }
    page_request = prepare_web_capture(
        capture, outcome="completed", method_id=plan.collection_method_id
    )["search_run"]
    page = store.add_search_run(SearchRunInput.model_validate(page_request))
    draft = prepare_web_evidence_draft(
        capture,
        store,
        str(page.search_run_id),
        source_index=0,
        start_line=0,
        end_line=1,
        related_funds=["003096"],
    )
    source = store.add_evidence(EvidenceInput.model_validate(draft["evidence"]))
    annotation_method = next(
        x["method_id"] for x in store.records("methods") if x["name"] == "annotation"
    )
    label = store.add_annotation(
        AnnotationInput(
            evidence_id=source.evidence_id,
            fund_code="003096",
            method_id=annotation_method,
            polarity=0.4,
            panic_level=None,
            relevance=0.5,
            rationale="合成观点",
        )
    )
    view = {
        "annotation_id": label.annotation_id,
        "relation_kind": "direct",
        "relation_evidence_id": source.evidence_id,
        "relation_reason": "合成关系",
        "quote": "考虑买入",
        "opened_page": {
            "discovery_slot": "a",
            "discovery_result_index": 0,
            "source_index": 0,
            "start_line": 0,
            "end_line": 1,
        },
    }
    review = store.add_collection_review(request(plan, runs, views=[view]))
    assert review.status == "views_present" and review.coverage_complete
    assert source.search_run_id == page.search_run_id != runs[0].search_run_id
    wrong = dict(view, opened_page={**view["opened_page"], "discovery_slot": "missing"})
    with pytest.raises(ValueError, match="发现槽位"):
        store.add_collection_review(request(plan, runs, views=[wrong]))
    wrong = dict(view, opened_page={**view["opened_page"], "start_line": 1, "end_line": 2})
    with pytest.raises(ValueError, match="缺行"):
        store.add_collection_review(request(plan, runs, views=[wrong]))

    bad_capture = {**capture, "parameters": {"open": [{"ref_id": "https://other.example/"}]}}
    bad_request = prepare_web_capture(
        bad_capture, outcome="completed", method_id=plan.collection_method_id
    )["search_run"]
    bad_page = store.add_search_run(SearchRunInput.model_validate(bad_request))
    bad_draft = prepare_web_evidence_draft(
        bad_capture,
        store,
        str(bad_page.search_run_id),
        source_index=0,
        start_line=0,
        end_line=1,
        related_funds=["003096"],
    )
    bad_source = store.add_evidence(EvidenceInput.model_validate(bad_draft["evidence"]))
    bad_label = store.add_annotation(
        AnnotationInput(
            evidence_id=bad_source.evidence_id,
            fund_code="003096",
            method_id=annotation_method,
            polarity=0.4,
            panic_level=None,
            relevance=0.5,
            rationale="合成观点",
        )
    )
    wrong = dict(
        view, annotation_id=bad_label.annotation_id, relation_evidence_id=bad_source.evidence_id
    )
    with pytest.raises(ValueError, match="相同 URL"):
        store.add_collection_review(request(plan, runs, views=[wrong]))

    no_method_request = prepare_web_capture(capture, outcome="completed")["search_run"]
    no_method_page = store.add_search_run(SearchRunInput.model_validate(no_method_request))
    no_method_draft = prepare_web_evidence_draft(
        capture,
        store,
        str(no_method_page.search_run_id),
        source_index=0,
        start_line=0,
        end_line=1,
        related_funds=["003096"],
    )
    no_method_source = store.add_evidence(EvidenceInput.model_validate(no_method_draft["evidence"]))
    no_method_label = store.add_annotation(
        AnnotationInput(
            evidence_id=no_method_source.evidence_id,
            fund_code="003096",
            method_id=annotation_method,
            polarity=0.4,
            panic_level=None,
            relevance=0.5,
            rationale="合成观点",
        )
    )
    wrong = dict(
        view,
        annotation_id=no_method_label.annotation_id,
        relation_evidence_id=no_method_source.evidence_id,
    )
    with pytest.raises(ValueError, match="页面调用方法"):
        store.add_collection_review(request(plan, runs, views=[wrong]))


def test_future_relation_evidence_is_rejected(context):
    store, clock, plan, _, _, runs, make_view, _ = context
    view, _ = make_view(0)
    original = clock[0]
    clock[0] += timedelta(minutes=1)
    later = store.add_evidence(
        EvidenceInput(
            url="https://example.org/relation", content="依据", query="依据", observed_at=clock[0]
        )
    )
    view["relation_evidence_id"] = later.evidence_id
    clock[0] = original
    with pytest.raises(ValueError, match="审阅前可用"):
        store.add_collection_review(request(plan, runs, views=[view]))


def test_empty_results_can_finish_declared_slot(context):
    store, clock, plan, _, _, runs, _, _ = context
    empty = store.add_search_run(
        SearchRunInput(
            provider="test",
            query="市场观点",
            started_at=clock[0],
            completed_at=clock[0],
            outcome="completed",
            results=[],
            raw_response="没有搜索结果",
            method_id=plan.collection_method_id,
        )
    )
    result = store.add_collection_review(request(plan, [empty, runs[1]], indices=()))
    assert result.status == "reviewed_no_views" and result.coverage_complete


def test_new_plan_cannot_be_created_after_start(context):
    store, _, plan, _, _, _, _, _ = context
    changed = plan.model_dump(exclude={"collection_plan_id", "recorded_at"})
    changed["slots"][0]["query"] = "临时改动的查询"
    with pytest.raises(ValueError, match="评价开始前"):
        store.add_collection_plan(CollectionPlanInput.model_validate(changed))


@pytest.mark.parametrize("offset, aligned", [(0, True), (1, False)])
def test_forecast_alignment(context, offset, aligned):
    store, clock, plan, parent, candidate, runs, make_view, tmp_path = context
    view, source = make_view(0)
    review = store.add_collection_review(request(plan, runs, views=[view]))
    clock[0] = plan.information_cutoff + timedelta(seconds=offset)
    path = tmp_path / "history.csv"
    pd.DataFrame(
        [
            {
                "fund_code": "003096",
                "nav_date": "2026-01-05",
                "unit_nav": 1.0,
                "observed_at": BASE.isoformat(),
                "source": "synthetic",
            }
        ]
    ).to_csv(path, index=False)
    prediction = store.add_forecast(
        ForecastInput(
            **parent.expected_panel[0].model_dump(),
            information_cutoff=plan.information_cutoff + timedelta(seconds=offset),
            method_id=candidate.method_id,
            evidence_ids=[source.evidence_id],
            p_up=0.5,
            data_snapshot_sha256=sha256(path.read_bytes()).hexdigest(),
            rationale="合成",
            mode="forward",
        ),
        snapshot=path,
    )
    result = store.compare_collection_forecast(review.review_id, prediction.prediction_id)
    assert result["aligned"] is aligned
    assert result["checks"]["information_cutoff"] is aligned
    assert "不证明标注" in result["scope"]
    assert result["annotation_snapshots"]["forecast_snapshot_ids"] == []
    assert result["annotation_snapshots"]["missing_annotation_ids"] == [view["annotation_id"]]
    assert result["annotation_snapshots"]["status"] == "none_referenced"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "--data-dir",
            str(store.root),
            "collection-compare",
            str(review.review_id),
            prediction.prediction_id,
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["aligned"] is aligned


@pytest.mark.parametrize("include_second", [False, True])
def test_snapshot_annotation_membership_and_integrity(context, include_second):
    store, clock, plan, parent, candidate, runs, make_view, tmp_path = context
    view1, source1 = make_view(0)
    view2, source2 = make_view(1)
    review = store.add_collection_review(request(plan, runs, views=[view1, view2]))
    annotation = next(
        item
        for item in store.records("annotations")
        if item["annotation_id"] == view1["annotation_id"]
    )
    feature_method = store.add_method(
        name="features",
        hypothesis="合成特征",
        files={"sentiment.py": Path(sentiment_module.__file__).read_text()},
    )
    clock[0] = plan.information_cutoff
    sentiment_snapshot = store.build_sentiment(
        SnapshotInput(
            annotation_ids=[view1["annotation_id"]],
            fund_code=plan.fund_code,
            base_nav_date=parent.expected_panel[0].base_nav_date,
            cutoff_at=plan.information_cutoff,
            annotation_method_id=annotation["method_id"],
            feature_method_id=feature_method.method_id,
        )
    )
    snapshot_ids = [sentiment_snapshot["snapshot_id"]]
    if include_second:
        second_snapshot = store.build_sentiment(
            SnapshotInput(
                annotation_ids=[view2["annotation_id"]],
                fund_code=plan.fund_code,
                base_nav_date=parent.expected_panel[0].base_nav_date,
                cutoff_at=plan.information_cutoff,
                annotation_method_id=annotation["method_id"],
                feature_method_id=feature_method.method_id,
            )
        )
        snapshot_ids.append(second_snapshot["snapshot_id"])
    path = tmp_path / "history.csv"
    pd.DataFrame(
        [
            {
                "fund_code": "003096",
                "nav_date": "2026-01-05",
                "unit_nav": 1.0,
                "observed_at": BASE.isoformat(),
                "source": "synthetic",
            }
        ]
    ).to_csv(path, index=False)
    prediction = store.add_forecast(
        ForecastInput(
            **parent.expected_panel[0].model_dump(),
            information_cutoff=plan.information_cutoff,
            method_id=candidate.method_id,
            evidence_ids=[source1.evidence_id, source2.evidence_id],
            sentiment_snapshot_ids=snapshot_ids,
            p_up=0.5,
            data_snapshot_sha256=sha256(path.read_bytes()).hexdigest(),
            rationale="合成",
            mode="forward",
        ),
        snapshot=path,
    )
    result = store.compare_collection_forecast(review.review_id, prediction.prediction_id)
    membership = result["annotation_snapshots"]
    assert membership["references"][view1["annotation_id"]] == [sentiment_snapshot["snapshot_id"]]
    assert membership["missing_annotation_ids"] == (
        [] if include_second else [view2["annotation_id"]]
    )
    assert membership["status"] == ("all_referenced" if include_second else "partially_referenced")
    assert "不证明" in membership["scope"]
    empty_review = store.add_collection_review(request(plan, runs))
    empty_result = store.compare_collection_forecast(
        empty_review.review_id, prediction.prediction_id
    )
    assert empty_result["annotation_snapshots"]["status"] == "no_reviewed_views"
    assert set(empty_result["annotation_snapshots"]["other_annotation_ids"]) == (
        {view1["annotation_id"], view2["annotation_id"]}
        if include_second
        else {view1["annotation_id"]}
    )
    ledger_file = store.root / "sentiment_snapshots.jsonl"
    records = [json.loads(line) for line in ledger_file.read_text().splitlines()]
    record = records[0]
    clock[0] += timedelta(minutes=1)
    record["recorded_at"] = clock[0].isoformat()
    ledger_file.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records))
    with pytest.raises(ValueError, match="晚于预测登记时间"):
        store.compare_collection_forecast(review.review_id, prediction.prediction_id)
    record["recorded_at"] = sentiment_snapshot["recorded_at"]
    record["result"]["csv"] += "损坏"
    ledger_file.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records))
    with pytest.raises(ValueError, match="哈希"):
        store.compare_collection_forecast(review.review_id, prediction.prediction_id)


def test_strict_non_ascii_url_equivalence():
    from fund_research.collection_review import _same_encoded_path

    encoded = "https://example.org/%E5%9F%BA%E9%87%91?q=1#part"
    assert _same_encoded_path(encoded, "https://example.org/基金?q=1#part")
    for other in (
        "https://other.org/基金?q=1#part",
        "http://example.org/基金?q=1#part",
        "HTTPS://example.org/基金?q=1#part",
        "https://example.org/基金?q=2#part",
        "https://example.org/基金?q=1#other",
    ):
        assert not _same_encoded_path(encoded, other)
    for encoded_path, plain in (
        ("%2F", "/"),
        ("%2E", "."),
        ("%3F", "?"),
        ("%FF", "�"),
        ("%25E5%259F%25BA", "基"),
    ):
        assert not _same_encoded_path(
            "https://example.org/" + encoded_path, "https://example.org/" + plain
        )


def test_encoded_url_review_full_chain_and_legacy_replay(context):
    from fund_research.collection_review import CollectionReview

    store, clock, plan, _, _, runs, _, _ = context
    encoded = "https://example.org/%E5%9F%BA%E9%87%91?q=1"
    search = store.add_search_run(
        SearchRunInput(
            provider="test",
            query="市场观点",
            method_id=plan.collection_method_id,
            started_at=clock[0],
            completed_at=clock[0],
            outcome="completed",
            results=[{"url": encoded, "title": "发现"}],
            raw_response="合成搜索",
        )
    )
    paired = [search, runs[1]]
    method = next(x["method_id"] for x in store.records("methods") if x["name"] == "annotation")

    def make_view(page_url):
        capture = {
            "started_at": clock[0].isoformat(),
            "completed_at": clock[0].isoformat(),
            "parameters": {"open": [{"ref_id": encoded}]},
            "result": f"页面 ({page_url})\n\ue200cite\ue202sample\ue201 [wordlim: 200]\nL0: 我考虑买入",
        }
        page = store.add_search_run(
            SearchRunInput.model_validate(
                prepare_web_capture(
                    capture, outcome="completed", method_id=plan.collection_method_id
                )["search_run"]
            )
        )
        draft = prepare_web_evidence_draft(
            capture,
            store,
            str(page.search_run_id),
            source_index=0,
            start_line=0,
            end_line=1,
            related_funds=["003096"],
        )
        source = store.add_evidence(EvidenceInput.model_validate(draft["evidence"]))
        label = store.add_annotation(
            AnnotationInput(
                evidence_id=source.evidence_id,
                fund_code="003096",
                method_id=method,
                polarity=0.4,
                panic_level=None,
                relevance=0.5,
                rationale="合成",
            )
        )
        declaration = {
            "discovery_url": encoded,
            "open_url": encoded,
            "page_url": page_url,
            "reason": "url_equivalent",
        }
        return {
            "annotation_id": label.annotation_id,
            "relation_kind": "direct",
            "relation_evidence_id": source.evidence_id,
            "relation_reason": "合成",
            "quote": "考虑买入",
            "opened_page": {
                "discovery_slot": "a",
                "discovery_result_index": 0,
                "source_index": 0,
                "start_line": 0,
                "end_line": 1,
                "url_equivalence": declaration,
            },
        }

    view = make_view("https://example.org/基金?q=1")
    missing = json.loads(json.dumps(view))
    del missing["opened_page"]["url_equivalence"]
    with pytest.raises(ValueError, match="编码等价"):
        store.add_collection_review(request(plan, paired, views=[missing], indices=(0,)))
    review = store.add_collection_review(request(plan, paired, views=[view], indices=(0,)))
    stored = next(
        r for r in store.records("collection_reviews") if r["review_id"] == str(review.review_id)
    )
    assert (
        stored["views"][0]["opened_page"]["url_equivalence"]
        == view["opened_page"]["url_equivalence"]
    )
    assert CollectionReview.model_validate(stored).review_id == review.review_id
    legacy_view = json.loads(json.dumps(stored))
    del legacy_view["views"][0]["opened_page"]["url_equivalence"]
    assert CollectionReview.model_validate(legacy_view).views[0].opened_page.url_equivalence is None
    for url in ("https://example.org/%2F基金?q=1", "https://example.org/基金?q=2"):
        with pytest.raises(ValueError, match="编码等价"):
            store.add_collection_review(request(plan, paired, views=[make_view(url)], indices=(0,)))
    legacy = store.add_collection_review(request(plan, runs))
    raw = next(
        r for r in store.records("collection_reviews") if r["review_id"] == str(legacy.review_id)
    )
    assert CollectionReview.model_validate(raw).review_id == legacy.review_id
