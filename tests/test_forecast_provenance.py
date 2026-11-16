# 功能概述：验证正式预测固定舆情快照及标注版本，并按实际账本时间拒绝迟到依赖。
# 主要职责：case 用可控时钟登记合成证据、方法、标注、行情和截止后生成的特征快照；
# _save_snapshot 固定显式 annotation ID。测试覆盖晚聚合允许、晚依赖拒绝、replay
# 隔离、可选离散度及旧清单缺省兼容、引用和哈希一致性、显式证据子集、旧记录默认值及跨日幂等重试。
# 代码库关系：组合 models.ForecastInput、sentiment.SnapshotInput 与真实 Ledger；
# 不训练或加载模型。故障注入只修改 tmp_path 内账本，检验写入失败不产生正式预测。
# 快照消费重新核验标注逐字引用及方法内容身份，保护损坏记录的失败边界。
# 输入输出与副作用：使用固定日期和合成文本；所有文件限于临时目录，不读取 data、
# 不联网、不调用 LLM，不修改已有测试文件或真实研究记录。

import json
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

import fund_research.sentiment as sentiment_module
from fund_research.ledger import Ledger
from fund_research.models import EvidenceInput, Forecast, ForecastInput
from fund_research.sentiment import AnnotationInput, SnapshotInput


def _save_snapshot(
    case, *, annotation=None, cutoff=None, feature_method=None, base_date=None, feature_set="basic"
):
    annotation = annotation or case["annotation"]
    return case["store"].build_sentiment(
        SnapshotInput(
            feature_set=feature_set,
            annotation_ids=[annotation.annotation_id],
            fund_code=annotation.fund_code,
            base_nav_date=base_date or date(2026, 10, 28),
            cutoff_at=cutoff or case["cutoff"],
            annotation_method_id=annotation.method_id,
            feature_method_id=(feature_method or case["feature_method"]).method_id,
        )
    )


@pytest.fixture
def case(tmp_path):
    start = datetime(2026, 10, 28, 10, tzinfo=timezone.utc)
    clock = [start]
    store = Ledger(tmp_path / "records", clock=lambda: clock[0])
    forecast_method = store.add_method(
        name="synthetic-forecast", hypothesis="合成预测", files={"forecast.md": "固定概率示例"}
    )
    annotation_method = store.add_method(
        name="synthetic-annotation", hypothesis="合成语义", files={"rubric.md": "固定语义尺度"}
    )
    feature_method = store.add_method(
        name="synthetic-features",
        hypothesis="合成特征",
        files={"sentiment.py": Path(sentiment_module.__file__).read_text(encoding="utf-8")},
    )
    clock[0] = start + timedelta(minutes=1)
    evidence = store.add_evidence(
        EvidenceInput(
            url="https://example.com/post",
            content="快跑（合成文本）",
            query="合成基金舆情",
            related_funds=["000001"],
            observed_at=start,
            published_at=start - timedelta(days=1),
        )
    )
    clock[0] += timedelta(minutes=1)
    annotation_input = AnnotationInput(
        evidence_id=evidence.evidence_id,
        fund_code="000001",
        method_id=annotation_method.method_id,
        polarity=-1,
        panic_level=0.8,
        relevance=0.6,
        rationale="合成恐慌判断",
    )
    annotation = store.add_annotation(annotation_input)
    history = pd.DataFrame(
        [
            {
                "fund_code": fund,
                "nav_date": day,
                "unit_nav": 1.0,
                "observed_at": start.isoformat(),
                "source": "synthetic-test",
            }
            for fund in ("000001", "000002")
            for day in ("2026-10-27", "2026-10-28")
        ]
    )
    nav = tmp_path / "nav.csv"
    history.to_csv(nav, index=False)
    cutoff = start + timedelta(minutes=10)
    clock[0] = cutoff + timedelta(minutes=5)
    context = {
        "start": start,
        "clock": clock,
        "cutoff": cutoff,
        "store": store,
        "forecast_method": forecast_method,
        "annotation_method": annotation_method,
        "feature_method": feature_method,
        "evidence": evidence,
        "annotation_input": annotation_input,
        "annotation": annotation,
        "nav": nav,
    }
    snapshot = _save_snapshot(context)
    context["snapshot"] = snapshot
    context["request"] = ForecastInput(
        fund_code="000001",
        base_nav_date=date(2026, 10, 28),
        target_nav_date=date(2026, 10, 29),
        information_cutoff=cutoff,
        deadline=cutoff + timedelta(minutes=10),
        p_up=0.8,
        method_id=forecast_method.method_id,
        evidence_ids=[evidence.evidence_id],
        sentiment_snapshot_ids=[snapshot["snapshot_id"]],
        data_snapshot_sha256=sha256(nav.read_bytes()).hexdigest(),
        rationale="固定合成快照的预测",
    )
    return context


def test_forward_allows_late_aggregation_and_keeps_explicit_snapshot_and_revision(case):
    store, request = case["store"], case["request"]
    before = request.model_dump()
    snapshot = case["snapshot"]
    assert datetime.fromisoformat(snapshot["recorded_at"]) > request.information_cutoff
    first = store.add_forecast(request, snapshot=case["nav"])
    assert request.model_dump() == before
    assert first.sentiment_snapshot_ids == [snapshot["snapshot_id"]]
    saved = store.records("predictions")
    original_bytes = (store.root / "predictions.jsonl").read_bytes()

    case["clock"][0] += timedelta(minutes=1)
    revision = store.add_annotation(
        case["annotation_input"].model_copy(
            update={"supersedes_id": case["annotation"].annotation_id, "polarity": 1}
        )
    )
    assert revision.annotation_id != case["annotation"].annotation_id
    frozen = store.sentiment_snapshot(first.sentiment_snapshot_ids[0])
    assert frozen == snapshot
    assert frozen["result"]["manifest"]["annotation_ids"] == [case["annotation"].annotation_id]
    case["clock"][0] += timedelta(days=2)
    reopened = Ledger(store.root, clock=lambda: case["clock"][0])
    assert reopened.add_forecast(request, snapshot=case["nav"]) == first
    assert reopened.records("predictions") == saved
    assert (store.root / "predictions.jsonl").read_bytes() == original_bytes
    with pytest.raises(ValueError, match="已有预测"):
        reopened.add_forecast(
            request.model_copy(update={"sentiment_snapshot_ids": []}), snapshot=case["nav"]
        )


@pytest.mark.parametrize("mode", ["forward", "replay"])
@pytest.mark.parametrize("damage", ["quote", "annotation_method", "feature_method"])
def test_snapshot_dependency_corruption_rejected_before_forecast_write(case, mode, damage):
    store = case["store"]
    if damage == "quote":
        path = store.root / "annotations.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["contexts"] = [{"quote": "不在证据中的文字"}]
    else:
        path = store.root / "methods.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        target = next(row for row in rows if row["method_id"] == case[damage].method_id)
        target["files"][next(iter(target["files"]))] += "损坏"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    with pytest.raises(ValueError, match="quote|方法内容与身份"):
        store.add_forecast(case["request"].model_copy(update={"mode": mode}), snapshot=case["nav"])
    assert store.records("predictions") == []
    assert not (store.root / "snapshots").exists()


def test_legacy_forecast_without_snapshot_field_loads_and_retries_without_rewrite(case):
    store = case["store"]
    request = case["request"].model_copy(update={"sentiment_snapshot_ids": []})
    original = store.add_forecast(request, snapshot=case["nav"])
    legacy = original.model_dump(mode="json")
    legacy.pop("sentiment_snapshot_ids")
    path = store.root / "predictions.jsonl"
    path.write_text(json.dumps(legacy) + "\n", encoding="utf-8")
    legacy_bytes = path.read_bytes()
    assert Forecast.model_validate(legacy).sentiment_snapshot_ids == []
    legacy_request = request.model_dump(exclude={"sentiment_snapshot_ids"})
    case["clock"][0] += timedelta(days=2)
    reopened = Ledger(store.root, clock=lambda: case["clock"][0])
    retry = reopened.add_forecast(
        ForecastInput.model_validate(legacy_request), snapshot=case["nav"]
    )
    assert retry.prediction_id == original.prediction_id
    assert retry.issued_at == original.issued_at
    assert path.read_bytes() == legacy_bytes
    assert reopened.score()["groups"][f"forward_on_time/{request.method_id}"]["issued"] == 1


def test_duplicate_snapshot_ids_are_rejected_by_input_contract(case):
    values = case["request"].model_dump()
    values["sentiment_snapshot_ids"] *= 2
    with pytest.raises(ValidationError, match="sentiment_snapshot_ids 不能重复"):
        ForecastInput.model_validate(values)
    assert case["store"].records("predictions") == []


@pytest.mark.parametrize("mismatch", ["fund", "base_date"])
@pytest.mark.parametrize("mode", ["forward", "replay"])
def test_snapshot_fund_and_base_date_must_match_forecast_in_both_modes(case, mismatch, mode):
    request = case["request"].model_copy(update={"mode": mode})
    if mismatch == "fund":
        request = request.model_copy(update={"fund_code": "000002"})
    else:
        snapshot = _save_snapshot(case, base_date=date(2026, 10, 27))
        request = request.model_copy(update={"sentiment_snapshot_ids": [snapshot["snapshot_id"]]})
    with pytest.raises(ValueError, match="基金或基础净值日期与预测不一致"):
        case["store"].add_forecast(request, snapshot=case["nav"])
    assert case["store"].records("predictions") == []


def test_snapshot_evidence_must_be_explicit_without_mutating_request(case):
    request = case["request"].model_copy(update={"evidence_ids": []})
    before = request.model_dump()
    with pytest.raises(ValueError, match="必须全部列入预测 evidence_ids"):
        case["store"].add_forecast(request, snapshot=case["nav"])
    assert request.model_dump() == before
    assert case["store"].records("predictions") == []


@pytest.mark.parametrize(
    "dependency", ["annotation", "annotation_method", "feature_method", "forecast_method"]
)
def test_late_dependencies_rejected_in_forward_but_retained_as_replay(case, dependency):
    store, clock = case["store"], case["clock"]
    clock[0] += timedelta(minutes=1)
    request = case["request"]
    annotation = case["annotation"]
    feature_method = case["feature_method"]
    if dependency == "forecast_method":
        method = store.add_method(
            name="late-forecast", hypothesis="截止后形成的策略", files={"method.md": "修订策略"}
        )
        request = request.model_copy(update={"method_id": method.method_id})
    else:
        if dependency in {"annotation", "annotation_method"}:
            method = case["annotation_method"]
            if dependency == "annotation_method":
                method = store.add_method(
                    name="late-annotation",
                    hypothesis="新语义尺度",
                    files={"rubric.md": "新判断方法"},
                )
            annotation = store.add_annotation(
                case["annotation_input"].model_copy(
                    update={
                        "supersedes_id": annotation.annotation_id,
                        "method_id": method.method_id,
                        "polarity": 0.5,
                    }
                )
            )
        else:
            feature_method = store.add_method(
                name="late-features",
                hypothesis="新聚合方法",
                files=case["feature_method"].files,
            )
        snapshot = _save_snapshot(
            case, annotation=annotation, cutoff=clock[0], feature_method=feature_method
        )
        request = request.model_copy(update={"sentiment_snapshot_ids": [snapshot["snapshot_id"]]})
    with pytest.raises(ValueError, match="截止时间之后"):
        store.add_forecast(request, snapshot=case["nav"])
    assert store.records("predictions") == []
    replay = store.add_forecast(request.model_copy(update={"mode": "replay"}), snapshot=case["nav"])
    assert replay.sentiment_snapshot_ids == request.sentiment_snapshot_ids
    assert replay.information_cutoff == request.information_cutoff
    assert set(store.score()["groups"]) == {f"replay/{request.method_id}"}


def test_later_snapshot_cutoff_is_rejected_even_when_all_dependencies_are_early(case):
    snapshot = _save_snapshot(case, cutoff=case["clock"][0])
    request = case["request"].model_copy(
        update={"sentiment_snapshot_ids": [snapshot["snapshot_id"]]}
    )
    with pytest.raises(ValueError, match="截止时间之后的舆情快照"):
        case["store"].add_forecast(request, snapshot=case["nav"])
    assert case["store"].records("predictions") == []


@pytest.mark.parametrize("mode", ["forward", "replay"])
def test_future_snapshot_record_is_rejected_even_with_early_dependencies(case, mode):
    case["clock"][0] = case["cutoff"] + timedelta(minutes=1)
    request = case["request"].model_copy(update={"mode": mode})
    with pytest.raises(ValueError, match="生成或登记时间顺序无效"):
        case["store"].add_forecast(request, snapshot=case["nav"])
    assert case["store"].records("predictions") == []


@pytest.mark.parametrize("mode", ["forward", "replay"])
def test_unknown_snapshot_and_corrupted_csv_are_rejected_in_both_modes(case, mode):
    store = case["store"]
    request = case["request"].model_copy(update={"mode": mode})
    with pytest.raises(ValueError, match="快照不存在"):
        store.add_forecast(
            request.model_copy(update={"sentiment_snapshot_ids": ["unknown"]}), snapshot=case["nav"]
        )
    path = store.root / "sentiment_snapshots.jsonl"
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved["result"]["csv"] += "corrupted\n"
    path.write_text(json.dumps(saved) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="CSV 与清单哈希不一致"):
        store.add_forecast(request, snapshot=case["nav"])
    assert store.records("predictions") == []


@pytest.mark.parametrize("missing", ["annotation", "annotation_method", "feature_method"])
def test_snapshot_dependencies_must_still_resolve_to_registered_records(case, missing):
    store = case["store"]
    if missing == "annotation":
        (store.root / "annotations.jsonl").write_text("", encoding="utf-8")
        message = "标注不存在"
    else:
        absent_id = case[missing].method_id
        rows = [row for row in store.records("methods") if row["method_id"] != absent_id]
        (store.root / "methods.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        message = "标注或特征方法未登记"
    with pytest.raises(ValueError, match=message):
        store.add_forecast(case["request"], snapshot=case["nav"])
    assert store.records("predictions") == []


@pytest.mark.parametrize("change", ["evidence_ids", "observed_at", "csv_cutoff"])
def test_snapshot_manifest_and_csv_must_agree_with_actual_registered_dependencies(case, change):
    store = case["store"]
    path = store.root / "sentiment_snapshots.jsonl"
    saved = json.loads(path.read_text(encoding="utf-8"))
    result = saved["result"]
    if change == "evidence_ids":
        result["manifest"]["evidence_ids"] = ["different-evidence"]
        message = "证据引用与已登记标注不一致"
    elif change == "observed_at":
        result["manifest"]["observed_at"] = case["start"].isoformat()
        message = "有效可用时间与账本依赖不一致"
    else:
        result["csv"] = result["csv"].replace(
            case["cutoff"].isoformat(), (case["cutoff"] - timedelta(minutes=1)).isoformat()
        )
        result["manifest"]["csv_sha256"] = sha256(result["csv"].encode()).hexdigest()
        message = "时间与清单不一致"
    path.write_text(json.dumps(saved) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        store.add_forecast(case["request"], snapshot=case["nav"])
    assert store.records("predictions") == []


@pytest.mark.parametrize("mode", ["forward", "replay"])
@pytest.mark.parametrize("feature_set", ["basic", "dispersion"])
def test_forecast_uses_optional_feature_selection_without_rewriting_snapshot(
    case, mode, feature_set
):
    snapshot = _save_snapshot(case, feature_set=feature_set)
    manifest = snapshot["result"]["manifest"]
    if feature_set == "basic":
        assert "feature_set" not in manifest  # 旧快照没有该可选字段。
    else:
        assert manifest["feature_set"] == "dispersion"
        assert "polarity_std" in manifest["feature_columns"]
    store = case["store"]
    before = (store.root / "sentiment_snapshots.jsonl").read_bytes()
    request = case["request"].model_copy(
        update={"mode": mode, "sentiment_snapshot_ids": [snapshot["snapshot_id"]]}
    )
    forecast = store.add_forecast(request, snapshot=case["nav"])
    assert forecast.sentiment_snapshot_ids == [snapshot["snapshot_id"]]
    assert (store.root / "sentiment_snapshots.jsonl").read_bytes() == before


@pytest.mark.parametrize("feature_set", [None, "unknown"])
def test_stored_invalid_feature_selection_cannot_create_forecast(case, feature_set):
    store = case["store"]
    path = store.root / "sentiment_snapshots.jsonl"
    saved = json.loads(path.read_text())
    saved["result"]["manifest"]["feature_set"] = feature_set
    path.write_text(json.dumps(saved) + "\n")
    with pytest.raises(ValidationError):
        store.add_forecast(case["request"], snapshot=case["nav"])
    assert store.records("predictions") == []
