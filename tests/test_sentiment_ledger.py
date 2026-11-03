# 功能概述：验证真实 Ledger 中舆情标注、修订与特征快照的同步持久化契约。
# 主要职责：case 提供可控时钟和已登记的合成证据/方法；_snapshot_request 生成明确
# 选取标注的请求。测试检查调用者不能指定身份或时间、重试不重复写入、修订只追加、
# 引用及基金匹配、旧版本不能分叉，以及晚标注不能回填历史 cutoff。
# 部分标注经过真实序列化、重新读取和修订，核对 null 保留且旧快照不随补全而变化。
# 代码库关系：直接组合 ledger.Ledger、models.EvidenceInput 与 sentiment 的输入契约，
# 通过新建 Ledger 重读磁盘验证 CSV、manifest 和哈希一致；重复内容的不同 evidence_id
# 全部进入聚合。篡改测试只破坏 tmp_path 中的记录，确认读取拒绝且不自动修复。
# sentiment_report 测试混合原文范围、缺失日期、重复材料、旧修订及只读 CLI；
# 损坏引用或截止不被概览统计静默过滤，报告不重新调用聚合器。
# 可选语境通过真实追加、重读和修订保存；原句不匹配时拒绝写入或报告，旧记录不迁移。
# 输入输出与副作用：仅使用合成文本、固定时间和 pytest 临时目录；不读取项目 data，
# 不访问网络、不调用 LLM、不训练模型，不依赖 sleep 或异步时序。

import json
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from io import StringIO
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

import fund_research.sentiment as sentiment_module
from fund_research.cli import app
from fund_research.ledger import Ledger
from fund_research.models import EvidenceInput
from fund_research.sentiment import AnnotationInput, SnapshotInput


@pytest.fixture
def case(tmp_path):
    start = datetime(2026, 10, 28, 10, tzinfo=timezone.utc)
    clock = [start]
    store = Ledger(tmp_path / "records", clock=lambda: clock[0])
    annotation_method = store.add_method(
        name="synthetic-annotation",
        hypothesis="合成语义标注",
        files={"rubric.md": "分别标注情绪、恐慌和相关性"},
    )
    feature_method = store.add_method(
        name="synthetic-features",
        hypothesis="合成等权特征",
        files={"sentiment.py": Path(sentiment_module.__file__).read_text(encoding="utf-8")},
    )
    clock[0] = start + timedelta(minutes=1)
    evidence_request = EvidenceInput(
        url="https://example.com/post",
        content="快跑",
        query="合成基金舆情",
        related_funds=["000001"],
        observed_at=start,
        published_at=start - timedelta(days=1),
    )
    evidence = store.add_evidence(evidence_request)
    clock[0] = start + timedelta(minutes=2)
    request = AnnotationInput(
        evidence_id=evidence.evidence_id,
        fund_code="000001",
        method_id=annotation_method.method_id,
        polarity=-1,
        panic_level=0.9,
        relevance=0.6,
        rationale="合成恐慌表达",
    )
    return {
        "store": store,
        "clock": clock,
        "start": start,
        "evidence_request": evidence_request,
        "request": request,
        "annotation_method": annotation_method,
        "feature_method": feature_method,
    }


def _snapshot_request(case, annotations, *, cutoff=None):
    return SnapshotInput(
        annotation_ids=[item.annotation_id for item in annotations],
        fund_code="000001",
        base_nav_date=date(2026, 10, 28),
        cutoff_at=cutoff or case["clock"][0],
        annotation_method_id=case["annotation_method"].method_id,
        feature_method_id=case["feature_method"].method_id,
    )


def test_context_revision_roundtrip_and_legacy_retry(case):
    store = case["store"]
    old = store.add_annotation(case["request"])
    # 模拟新增字段前的真实格式；默认空语境不能破坏幂等身份。
    path = store.root / "annotations.jsonl"
    legacy = old.model_dump(mode="json")
    legacy.pop("contexts")
    path.write_text(json.dumps(legacy) + "\n")
    legacy_bytes = path.read_bytes()
    assert store.add_annotation(case["request"]) == old
    assert path.read_bytes() == legacy_bytes
    saved = store.build_sentiment(_snapshot_request(case, [old]))
    snapshot_bytes = (store.root / "sentiment_snapshots.jsonl").read_bytes()
    case["clock"][0] += timedelta(minutes=1)
    data = case["request"].model_dump()
    data.update(
        supersedes_id=old.annotation_id,
        contexts=[
            {
                "quote": "快跑",
                "speaker": "原帖发言者",
                "target": "合成基金",
                "horizon": None,
                "condition": None,
                "expression_type": "退出表达",
            }
        ],
    )
    revision = store.add_annotation(AnnotationInput.model_validate(data))
    reopened = Ledger(store.root, clock=lambda: case["clock"][0])
    assert reopened.add_annotation(AnnotationInput.model_validate(data)) == revision
    assert path.read_bytes().startswith(legacy_bytes)
    assert (store.root / "sentiment_snapshots.jsonl").read_bytes() == snapshot_bytes
    assert (
        reopened.sentiment_report(saved["snapshot_id"])["cases"][0]["annotation"]["contexts"] == []
    )
    new_snapshot = reopened.build_sentiment(_snapshot_request(case, [revision]))
    report = reopened.sentiment_report(new_snapshot["snapshot_id"])
    assert report["cases"][0]["annotation"]["contexts"] == data["contexts"]


def test_bad_context_quote_does_not_write(case):
    data = case["request"].model_dump()
    data["contexts"] = [{"quote": "其他文章原句"}]
    store = case["store"]
    before = {p: p.read_bytes() for p in store.root.glob("*.jsonl")}
    with pytest.raises(ValueError, match="逐字出现在绑定证据"):
        store.add_annotation(AnnotationInput.model_validate(data))
    assert {p: p.read_bytes() for p in store.root.glob("*.jsonl")} == before


def test_report_rejects_damaged_context_without_rewriting(case):
    store = case["store"]
    annotation = store.add_annotation(case["request"])
    saved = store.build_sentiment(_snapshot_request(case, [annotation]))
    path = store.root / "annotations.jsonl"
    row = json.loads(path.read_bytes())
    row["contexts"] = [{"quote": "不存在的引文"}]
    path.write_text(json.dumps(row) + "\n")
    before = {p: p.read_bytes() for p in store.root.glob("*.jsonl")}
    with pytest.raises(ValueError, match="逐字出现在绑定证据"):
        store.sentiment_report(saved["snapshot_id"])
    assert {p: p.read_bytes() for p in store.root.glob("*.jsonl")} == before


def test_partial_annotation_roundtrip_and_revision_do_not_fill_old_snapshot(case):
    store, clock = case["store"], case["clock"]
    data = case["request"].model_dump()
    data["polarity"] = None
    request = AnnotationInput.model_validate(data)
    original = store.add_annotation(request)
    saved = store.build_sentiment(_snapshot_request(case, [original]))
    frozen = (store.root / "sentiment_snapshots.jsonl").read_bytes()
    reopened = Ledger(store.root, clock=lambda: clock[0])
    assert reopened.records("annotations")[0]["polarity"] is None
    assert reopened.add_annotation(request) == original
    clock[0] += timedelta(minutes=1)
    data.update(polarity=-1, supersedes_id=original.annotation_id, rationale="补充态度判断")
    revision = reopened.add_annotation(AnnotationInput.model_validate(data))
    updated = reopened.build_sentiment(_snapshot_request(case, [revision]))
    assert reopened.sentiment_snapshot(saved["snapshot_id"]) == saved
    assert (store.root / "sentiment_snapshots.jsonl").read_bytes().startswith(frozen)
    old_row = pd.read_csv(StringIO(saved["result"]["csv"])).iloc[0]
    new_row = pd.read_csv(StringIO(updated["result"]["csv"])).iloc[0]
    assert pd.isna(old_row.polarity_mean) and pd.isna(old_row.negative_share)
    assert old_row.panic_mean == new_row.panic_mean == 0.9
    assert new_row.polarity_mean == -1 and new_row.negative_share == 1


@pytest.mark.parametrize("field", ["recorded_at", "annotation_id"])
def test_annotation_identity_and_time_cannot_be_supplied_or_rewritten(case, field):
    store, request = case["store"], case["request"]
    value = case["start"] if field == "recorded_at" else "caller-chosen-id"
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        AnnotationInput.model_validate({**request.model_dump(), field: value})
    assert store.records("annotations") == []

    annotation = store.add_annotation(request)
    assert annotation.recorded_at == case["clock"][0]
    frozen = (store.root / "annotations.jsonl").read_bytes()
    with pytest.raises(ValidationError, match="frozen"):
        setattr(annotation, field, value)
    assert (store.root / "annotations.jsonl").read_bytes() == frozen


def test_retry_and_revision_preserve_original_records_and_reject_old_branch(case):
    store, request, clock = case["store"], case["request"], case["clock"]
    original = store.add_annotation(request)
    original_bytes = (store.root / "annotations.jsonl").read_bytes()
    clock[0] += timedelta(minutes=1)
    assert store.add_annotation(request) == original
    assert (store.root / "annotations.jsonl").read_bytes() == original_bytes

    changed = request.model_copy(update={"polarity": 0.5, "rationale": "修订语义判断"})
    with pytest.raises(ValueError, match="supersedes_id"):
        store.add_annotation(changed)
    assert (store.root / "annotations.jsonl").read_bytes() == original_bytes

    revision_request = changed.model_copy(update={"supersedes_id": original.annotation_id})
    revision = store.add_annotation(revision_request)
    assert revision.recorded_at == clock[0]
    assert revision.annotation_id != original.annotation_id
    revised_bytes = (store.root / "annotations.jsonl").read_bytes()
    assert revised_bytes.startswith(original_bytes)
    clock[0] += timedelta(minutes=1)
    assert store.add_annotation(request) == original
    assert store.add_annotation(revision_request) == revision
    assert (store.root / "annotations.jsonl").read_bytes() == revised_bytes

    with pytest.raises(ValueError, match="已有修订"):
        store.add_annotation(revision_request.model_copy(update={"polarity": 0.2}))
    assert (store.root / "annotations.jsonl").read_bytes() == revised_bytes

    latest = store.add_annotation(
        revision_request.model_copy(
            update={"supersedes_id": revision.annotation_id, "polarity": 0.2}
        )
    )
    records = store.records("annotations")
    assert [item["annotation_id"] for item in records] == [
        original.annotation_id,
        revision.annotation_id,
        latest.annotation_id,
    ]
    assert records[0] == original.model_dump(mode="json")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"evidence_id": "missing-evidence"}, "已登记的证据和方法"),
        ({"method_id": "missing-method"}, "已登记的证据和方法"),
        ({"fund_code": "000002"}, "相关基金不一致"),
        ({"supersedes_id": "missing-annotation"}, "被修订标注不存在"),
    ],
)
def test_bad_annotation_references_and_wrong_fund_do_not_write(case, change, message):
    with pytest.raises(ValueError, match=message):
        case["store"].add_annotation(case["request"].model_copy(update=change))
    assert case["store"].records("annotations") == []


def test_revision_cannot_change_evidence_or_precede_original(case):
    store, clock = case["store"], case["clock"]
    original = store.add_annotation(case["request"])
    another = store.add_evidence(case["evidence_request"])
    revision = case["request"].model_copy(
        update={"supersedes_id": original.annotation_id, "polarity": 0.2}
    )
    with pytest.raises(ValueError, match="不能改换证据或基金"):
        store.add_annotation(revision.model_copy(update={"evidence_id": another.evidence_id}))

    clock[0] -= timedelta(seconds=1)
    with pytest.raises(ValueError, match="不能早于旧标注"):
        store.add_annotation(revision)
    assert store.records("annotations") == [original.model_dump(mode="json")]


def test_old_page_annotated_after_cutoff_cannot_backfill_historical_features(case):
    store, clock = case["store"], case["clock"]
    cutoff = case["start"] + timedelta(minutes=10)
    clock[0] = cutoff + timedelta(seconds=1)
    late = store.add_annotation(case["request"])
    clock[0] += timedelta(minutes=1)
    with pytest.raises(ValueError, match="cutoff_at 之后"):
        store.build_sentiment(_snapshot_request(case, [late], cutoff=cutoff))
    assert store.records("sentiment_snapshots") == []

    record = store.build_sentiment(_snapshot_request(case, [late], cutoff=late.recorded_at))
    assert record["result"]["manifest"]["observed_at"] == late.recorded_at.isoformat()
    assert (
        record["result"]["manifest"]["latest_annotation_recorded_at"]
        == late.recorded_at.isoformat()
    )


def test_duplicate_content_is_preserved_and_saved_snapshot_reloads_with_same_hash(case):
    store, clock = case["store"], case["clock"]
    first = store.add_annotation(case["request"])
    duplicate = store.add_evidence(case["evidence_request"])
    second = store.add_annotation(
        case["request"].model_copy(update={"evidence_id": duplicate.evidence_id})
    )
    positive_evidence = store.add_evidence(
        case["evidence_request"].model_copy(update={"content": "看涨", "query": "合成正向表达"})
    )
    positive = store.add_annotation(
        case["request"].model_copy(
            update={"evidence_id": positive_evidence.evidence_id, "polarity": 1, "panic_level": 0}
        )
    )
    clock[0] += timedelta(minutes=1)
    saved = store.build_sentiment(_snapshot_request(case, [positive, second, first]))
    reopened = Ledger(store.root, clock=lambda: clock[0])
    recovered = reopened.sentiment_snapshot(saved["snapshot_id"])
    assert recovered == saved
    assert reopened.records("sentiment_snapshots") == [saved]
    result, manifest = recovered["result"], recovered["result"]["manifest"]
    assert manifest["csv_sha256"] == sha256(result["csv"].encode()).hexdigest()
    assert (
        manifest["methods"]["annotation"]["snapshot_sha256"] == case["annotation_method"].method_id
    )
    assert manifest["methods"]["feature"]["snapshot_sha256"] == case["feature_method"].method_id
    assert set(manifest["annotation_ids"]) == {
        item.annotation_id for item in [first, second, positive]
    }
    assert set(manifest["evidence_ids"]) == {item.evidence_id for item in [first, second, positive]}
    assert manifest["diagnostics"]["evidence_count"] == 3
    assert manifest["diagnostics"]["annotation_count"] == 3
    assert [item["content"] for item in store.records("evidence")] == ["快跑", "快跑", "看涨"]

    row = pd.read_csv(StringIO(result["csv"]), dtype={"fund_code": str}).iloc[0]
    assert row["fund_code"] == "000001"
    assert row["negative_share"] == pytest.approx(2 / 3)
    assert row["panic_mean"] == pytest.approx(0.6)
    assert row["polarity_mean"] == pytest.approx(-1 / 3)
    assert row["observed_at"] == first.recorded_at.isoformat()
    json.dumps(saved, allow_nan=False)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"annotation_ids": ["missing-annotation"]}, "标注不存在"),
        ({"fund_code": "000002"}, "请求基金不一致"),
        ({"annotation_method_id": "missing-method"}, "annotation 方法不存在"),
        ({"feature_method_id": "missing-method"}, "feature 方法不存在"),
    ],
)
def test_snapshot_bad_references_and_wrong_fund_do_not_write(case, change, message):
    store = case["store"]
    annotation = store.add_annotation(case["request"])
    request = _snapshot_request(case, [annotation]).model_copy(update=change)
    with pytest.raises(ValueError, match=message):
        store.build_sentiment(request)
    assert store.records("sentiment_snapshots") == []


def test_saved_snapshot_survives_later_revision_without_selecting_it(case):
    store, clock = case["store"], case["clock"]
    original = store.add_annotation(case["request"])
    snapshot_request = _snapshot_request(case, [original])
    saved = store.build_sentiment(snapshot_request)
    snapshot_bytes = (store.root / "sentiment_snapshots.jsonl").read_bytes()
    clock[0] += timedelta(minutes=1)
    revision = store.add_annotation(
        case["request"].model_copy(update={"supersedes_id": original.annotation_id, "polarity": 1})
    )
    assert store.sentiment_snapshot(saved["snapshot_id"]) == saved
    assert (store.root / "sentiment_snapshots.jsonl").read_bytes() == snapshot_bytes
    explicit_old = store.build_sentiment(snapshot_request)
    assert explicit_old["result"]["csv"] == saved["result"]["csv"]
    assert explicit_old["result"]["manifest"]["annotation_ids"] == [original.annotation_id]
    assert revision.annotation_id not in explicit_old["result"]["manifest"]["annotation_ids"]


def test_snapshot_lookup_rejects_unknown_id_and_corrupted_csv_without_repair(case):
    store = case["store"]
    annotation = store.add_annotation(case["request"])
    saved = store.build_sentiment(_snapshot_request(case, [annotation]))
    with pytest.raises(ValueError, match="快照不存在"):
        store.sentiment_snapshot("unknown-snapshot")
    path = store.root / "sentiment_snapshots.jsonl"
    corrupted = json.loads(path.read_text(encoding="utf-8"))
    corrupted["result"]["csv"] = "corrupted,csv\n"
    path.write_text(json.dumps(corrupted, ensure_ascii=False) + "\n", encoding="utf-8")
    damaged_bytes = path.read_bytes()
    reopened = Ledger(store.root, clock=lambda: case["clock"][0])
    with pytest.raises(ValueError, match="CSV 与清单哈希不一致"):
        reopened.sentiment_snapshot(saved["snapshot_id"])
    assert path.read_bytes() == damaged_bytes


@pytest.mark.parametrize("feature_set", ["basic", "dispersion"])
def test_sentiment_report_preserves_selected_context_and_old_revision(
    case, monkeypatch, feature_set
):
    store, clock = case["store"], case["clock"]
    first = store.add_annotation(case["request"])
    second_source = store.add_evidence(
        EvidenceInput.model_validate(
            {
                **case["evidence_request"].model_dump(mode="json"),
                "url": "https://other.example/post",
                "source_kind": "unverified_search_snippet",
                "published_at": None,
                "related_funds": [],
                "provenance": {
                    "content_scope": "search_snippet",
                    "source_times": [{"role": "publication", "text": "昨天"}],
                },
            }
        )
    )
    second = store.add_annotation(
        case["request"].model_copy(
            update={
                "evidence_id": second_source.evidence_id,
                "polarity": None,
                "rationale": "片段中的虚构场景；不认证本人实际退出",
            }
        )
    )
    request = _snapshot_request(case, [second, first]).model_copy(
        update={"feature_set": feature_set}
    )
    saved = store.build_sentiment(request)
    clock[0] += timedelta(minutes=1)
    store.add_annotation(
        case["request"].model_copy(update={"supersedes_id": first.annotation_id, "polarity": 1})
    )
    store.add_evidence(case["evidence_request"].model_copy(update={"content": "未选中的后来材料"}))
    before = {p: p.read_bytes() for p in store.root.glob("*.jsonl")}

    def cannot_recompute(*args, **kwargs):
        raise AssertionError("报告不得调用当前聚合算法重算旧快照")

    monkeypatch.setattr("fund_research.ledger.build_snapshot", cannot_recompute)
    report = store.sentiment_report(saved["snapshot_id"])
    assert report["manifest"] == saved["result"]["manifest"]
    cases = {x["annotation"]["annotation_id"]: x for x in report["cases"]}
    assert set(cases) == {first.annotation_id, second.annotation_id}
    assert cases[first.annotation_id]["annotation"]["polarity"] == -1
    assert cases[second.annotation_id]["annotation"]["polarity"] is None
    assert cases[second.annotation_id]["annotation"]["rationale"] == second.rationale
    assert [x["evidence"]["content"] for x in report["cases"]] == ["快跑", "快跑"]
    coverage = report["source_coverage"]
    assert coverage["input_records"] == 2
    assert coverage["excluded_records"] == 0
    assert coverage["summary"]["content_scopes"] == {"search_snippet": 1, "unknown": 1}
    assert [group["source_host"] for group in coverage["by_source_host"]] == [
        "example.com",
        "other.example",
    ]
    assert coverage["summary"]["unknown_published_at_records"] == 1
    assert coverage["summary"]["declared_account_keys"] == 0
    assert coverage["selected_evidence_ids"] == report["manifest"]["evidence_ids"]
    result = CliRunner().invoke(
        app, ["--data-dir", str(store.root), "sentiment-report", saved["snapshot_id"]]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == report
    assert {p: p.read_bytes() for p in store.root.glob("*.jsonl")} == before


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("missing_annotation", "标注不存在"),
        ("missing_evidence", "证据不存在"),
        ("wrong_fund", "标注基金或方法"),
        ("wrong_method", "标注基金或方法"),
        ("wrong_evidence_ids", "证据引用"),
        ("late_annotation", "标注晚于"),
        ("source_after_annotation", "早于所用证据"),
        ("wrong_source_fund", "证据相关基金"),
        ("duplicate_annotation", "annotation_id 存在重复"),
        ("bad_csv", "CSV 与清单哈希"),
    ],
)
def test_sentiment_report_rejects_damaged_inputs_without_mutation(case, damage, message):
    store = case["store"]
    annotation = store.add_annotation(case["request"])
    saved = store.build_sentiment(_snapshot_request(case, [annotation]))
    path = store.root / "sentiment_snapshots.jsonl"
    snapshot = json.loads(path.read_text())
    manifest = snapshot["result"]["manifest"]
    if damage == "missing_annotation":
        manifest["annotation_ids"] = ["missing"]
    elif damage == "wrong_fund":
        manifest["fund_code"] = "000002"
    elif damage == "wrong_method":
        manifest["annotation_method_id"] = "other-method"
    elif damage == "wrong_evidence_ids":
        manifest["evidence_ids"] = ["unrelated"]
    elif damage == "bad_csv":
        snapshot["result"]["csv"] += "changed"
    elif damage in {"late_annotation", "duplicate_annotation"}:
        ann_path = store.root / "annotations.jsonl"
        row = json.loads(ann_path.read_text())
        if damage == "late_annotation":
            row["recorded_at"] = (case["clock"][0] + timedelta(seconds=1)).isoformat()
        ann_path.write_text(json.dumps(row) + "\n")
        if damage == "duplicate_annotation":
            with ann_path.open("a") as handle:
                handle.write(json.dumps(row) + "\n")
    else:
        ev_path = store.root / "evidence.jsonl"
        row = json.loads(ev_path.read_text())
        if damage == "source_after_annotation":
            row["recorded_at"] = (case["clock"][0] + timedelta(seconds=1)).isoformat()
        elif damage == "wrong_source_fund":
            row["related_funds"] = ["000002"]
        ev_path.write_text("" if damage == "missing_evidence" else json.dumps(row) + "\n")
    path.write_text(json.dumps(snapshot) + "\n")
    before = {p: p.read_bytes() for p in store.root.glob("*.jsonl")}
    with pytest.raises(ValueError, match=message):
        store.sentiment_report(saved["snapshot_id"])
    assert {p: p.read_bytes() for p in store.root.glob("*.jsonl")} == before


def test_sentiment_report_missing_snapshot_cli(case):
    result = CliRunner().invoke(
        app, ["--data-dir", str(case["store"].root), "sentiment-report", "missing"]
    )
    assert result.exit_code != 0
    assert "舆情特征快照不存在" in result.output
