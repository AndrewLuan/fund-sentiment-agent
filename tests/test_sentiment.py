# 功能概述：用合成证据和固定账本时钟验证舆情标注到数值特征的最小契约。
# fixture 复用 Ledger.add_method 生成真实内容哈希，其他输入均在内存或 tmp_path 中；
# 测试覆盖晚标注/晚方法拒绝、明确选取 revision、重复表达保留、无标注拒绝、
# 方法全文绑定和 CSV/manifest 一致性，并检验未知引用、基金及时间约束。
# 可选离散度验证不同强度、重复权重、缺失与已有加载器交接；默认四列保持不变。
# 部分标注测试区分显式未知、零值与遗漏字段，检查逐特征分母及整列缺失的CSV交接。
# 语境测试核对逐字引用、未知字段和重复保留，并确认它不改变聚合样本及数值。
# 调用 sentiment 的模型、build_snapshot 及既有研究特征加载器；不读取项目 data、
# 不访问网络、不训练或调用 LLM。

import io
import json
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

import fund_research.sentiment as sentiment_module
from fund_research.ledger import Ledger
from fund_research.models import Evidence
from fund_research.sentiment import Annotation, AnnotationInput, SnapshotInput, build_snapshot


def test_context_preserves_duplicates_without_changing_features(case):
    before = build_snapshot(**case)
    data = case["annotations"][0].model_dump()
    quote = case["evidence"][0].content
    data["contexts"] = [{"quote": quote, "speaker": "发言者", "horizon": None}] * 2
    case["annotations"] = [Annotation.model_validate(data)]
    after = build_snapshot(**case)
    assert after == before
    assert len(case["annotations"][0].contexts) == 2
    assert case["annotations"][0].contexts[0].horizon is None


def test_snapshot_rejects_context_quote_from_other_source(case):
    data = case["annotations"][0].model_dump()
    data["contexts"] = [{"quote": "这不是所选证据的文字"}]
    case["annotations"] = [Annotation.model_validate(data)]
    with pytest.raises(ValueError, match="逐字出现在绑定证据"):
        build_snapshot(**case)


@pytest.mark.parametrize(
    "field", ["quote", "speaker", "target", "horizon", "condition", "expression_type"]
)
def test_context_rejects_blank_instead_of_unknown(case, field):
    data = case["annotations"][0].model_dump()
    data["contexts"] = [{"quote": "原句", field: " \n"}]
    with pytest.raises(ValidationError, match="不能仅为空白"):
        Annotation.model_validate(data)


@pytest.fixture
def case(tmp_path):
    start = datetime(2026, 10, 28, 10, tzinfo=timezone.utc)
    clock = [start]
    ledger = Ledger(tmp_path / "records", clock=lambda: clock[0])
    annotation_method = ledger.add_method(
        name="synthetic-annotation", hypothesis="合成语义尺度", files={"rubric.md": "测试尺度"}
    )
    feature_method = ledger.add_method(
        name="synthetic-features",
        hypothesis="合成聚合方法",
        files={"any/name.py": Path(sentiment_module.__file__).read_text(encoding="utf-8")},
    )
    evidence = Evidence(
        evidence_id="e1",
        recorded_at=start + timedelta(minutes=2),
        url="https://example.com/post",
        content="快跑",
        query="行业情绪",
        observed_at=start + timedelta(minutes=1),
        published_at=start - timedelta(days=1),
        related_funds=["000001"],
    )
    annotation = Annotation(
        annotation_id="a1",
        recorded_at=start + timedelta(minutes=3),
        evidence_id=evidence.evidence_id,
        fund_code="000001",
        method_id=annotation_method.method_id,
        polarity=-1,
        panic_level=0.9,
        relevance=0.2,
        rationale="合成恐慌表达",
    )
    return {
        "annotations": [annotation],
        "evidence": [evidence],
        "methods": [annotation_method, feature_method],
        "annotation_ids": [annotation.annotation_id],
        "fund_code": "000001",
        "base_nav_date": date(2026, 10, 28),
        "cutoff_at": start + timedelta(hours=1),
        "annotation_method_id": annotation_method.method_id,
        "feature_method_id": feature_method.method_id,
        "generated_at": start + timedelta(hours=2),
    }


def test_snapshot_csv_manifest_and_effective_time(case):
    result = build_snapshot(**case)
    frame = pd.read_csv(io.StringIO(result["csv"]), dtype={"fund_code": str})
    manifest = result["manifest"]
    assert frame.columns.tolist() == [
        "fund_code",
        "base_nav_date",
        "observed_at",
        "cutoff_at",
        "negative_share",
        "panic_mean",
        "polarity_mean",
        "relevance_mean",
    ]
    assert len(frame) == 1
    assert frame.loc[0, "fund_code"] == "000001"
    assert frame.loc[0, "negative_share"] == 1
    assert frame.loc[0, "panic_mean"] == pytest.approx(0.9)
    assert frame.loc[0, "observed_at"] == case["annotations"][0].recorded_at.isoformat()
    assert manifest["csv_sha256"] == sha256(result["csv"].encode()).hexdigest()
    assert (
        manifest["code_sha256"] == sha256(Path(sentiment_module.__file__).read_bytes()).hexdigest()
    )
    assert manifest["asof_status"] == "recorded_asof_verified"
    assert manifest["annotation_ids"] == ["a1"]
    assert manifest["evidence_ids"] == ["e1"]
    assert manifest["methods"]["annotation"]["snapshot_sha256"] == case["annotation_method_id"]
    assert manifest["diagnostics"]["distinct_query_strings"] == ["行业情绪"]
    assert "查询执行次数" in manifest["diagnostics"]["note"]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "source", ["annotation", "evidence_observed", "evidence_recorded", "feature_method"]
)
@pytest.mark.parametrize("feature_set", ["basic", "dispersion"])
def test_late_input_cannot_be_backdated_by_old_publication(case, source, feature_set):
    case["feature_set"] = feature_set
    late = case["cutoff_at"] + timedelta(seconds=1)
    if source == "feature_method":
        case["methods"][1] = case["methods"][1].model_copy(update={"recorded_at": late})
    else:
        case["annotations"][0] = case["annotations"][0].model_copy(update={"recorded_at": late})
        if source.startswith("evidence_"):
            field = "observed_at" if source == "evidence_observed" else "recorded_at"
            case["evidence"][0] = case["evidence"][0].model_copy(update={field: late})
    with pytest.raises(ValueError, match="cutoff_at 之后"):
        build_snapshot(**case)


@pytest.mark.parametrize("feature_set", ["basic", "dispersion"])
def test_one_revision_per_evidence_and_explicit_historical_selection(case, feature_set):
    case["feature_set"] = feature_set
    original = case["annotations"][0]
    revision = original.model_copy(
        update={
            "annotation_id": "a2",
            "supersedes_id": "a1",
            "polarity": 1,
            "recorded_at": original.recorded_at + timedelta(minutes=1),
        }
    )
    case["annotations"].append(revision)
    case["annotation_ids"] = ["a1", "a2"]
    with pytest.raises(ValueError, match="一个标注 revision"):
        build_snapshot(**case)
    case["annotation_ids"] = ["a1"]
    first = build_snapshot(**case)
    assert pd.read_csv(io.StringIO(first["csv"])).loc[0, "negative_share"] == 1
    case["annotation_ids"] = ["a2"]
    revised = build_snapshot(**case)
    assert pd.read_csv(io.StringIO(revised["csv"])).loc[0, "negative_share"] == 0
    assert first["manifest"]["annotation_ids"] == ["a1"]


def test_repeated_content_has_distinct_evidence_and_remains_in_aggregation(case):
    original = case["annotations"][0]
    # 两条相同原文都保留；相关度为零的选入项也不被自动过滤。
    case["evidence"].append(case["evidence"][0].model_copy(update={"evidence_id": "e2"}))
    case["annotations"].append(
        original.model_copy(
            update={
                "annotation_id": "a2",
                "evidence_id": "e2",
                "polarity": 1,
                "panic_level": 0.1,
                "relevance": 0,
            }
        )
    )
    case["annotation_ids"] = ["a2", "a1"]
    result = build_snapshot(**case)
    row = pd.read_csv(io.StringIO(result["csv"])).iloc[0]
    assert row.negative_share == 0.5
    assert row.panic_mean == 0.5
    assert row.polarity_mean == 0
    assert row.relevance_mean == pytest.approx(0.1)
    assert result["manifest"]["diagnostics"]["evidence_count"] == 2
    assert result["manifest"]["diagnostics"]["domain_count"] == 1
    assert result["manifest"]["diagnostics"]["distinct_query_string_count"] == 1
    case["annotation_ids"].reverse()
    assert build_snapshot(**case) == result


@pytest.mark.parametrize("ids", [[], ["a1", "a1"]])
def test_explicit_selection_is_nonempty_and_unique(case, ids):
    case["annotation_ids"] = ids
    with pytest.raises(ValidationError):
        build_snapshot(**case)


def test_future_cutoff_and_cutoff_before_base_date_rejected(case):
    case["cutoff_at"] = case["generated_at"] + timedelta(seconds=1)
    with pytest.raises(ValueError, match="不能晚于 generated_at"):
        build_snapshot(**case)
    case["cutoff_at"] -= timedelta(days=2)
    with pytest.raises(ValueError, match="当地日期不能早于"):
        build_snapshot(**case)


@pytest.mark.parametrize("field", ["cutoff_at", "generated_at"])
def test_naive_times_rejected(case, field):
    case[field] = case[field].replace(tzinfo=None)
    with pytest.raises(ValidationError):
        build_snapshot(**case)


def test_feature_method_must_contain_current_source_even_with_valid_hash(case):
    feature = case["methods"][1]
    data = feature.model_dump(exclude={"method_id", "recorded_at"})
    data["files"] = {"sentiment.py": "old implementation"}
    digest = sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    case["methods"][1] = feature.model_copy(update={"files": data["files"], "method_id": digest})
    case["feature_method_id"] = digest
    with pytest.raises(ValueError, match="完整文本"):
        build_snapshot(**case)


def test_method_content_hash_mismatch_rejected(case):
    case["methods"][0] = case["methods"][0].model_copy(update={"files": {"rubric.md": "tampered"}})
    with pytest.raises(ValueError, match="哈希不符"):
        build_snapshot(**case)


@pytest.mark.parametrize(
    "violation", ["annotation", "evidence", "method", "fund", "related_funds", "mixed_method"]
)
def test_reference_and_fund_constraints(case, violation):
    if violation == "annotation":
        case["annotation_ids"] = ["missing"]
    elif violation == "evidence":
        case["evidence"] = []
    elif violation == "method":
        case["annotation_method_id"] = "missing"
    elif violation == "fund":
        case["annotations"][0] = case["annotations"][0].model_copy(update={"fund_code": "000002"})
    elif violation == "related_funds":
        case["evidence"][0] = case["evidence"][0].model_copy(update={"related_funds": ["000002"]})
    else:
        case["annotations"][0] = case["annotations"][0].model_copy(update={"method_id": "other"})
    with pytest.raises(ValueError):
        build_snapshot(**case)


def test_missing_revision_reference_and_annotation_before_evidence_rejected(case):
    original = case["annotations"][0]
    case["annotations"][0] = original.model_copy(update={"supersedes_id": "missing"})
    with pytest.raises(ValueError, match="被替代标注不存在"):
        build_snapshot(**case)
    case["annotations"][0] = original.model_copy(
        update={"recorded_at": case["evidence"][0].recorded_at - timedelta(seconds=1)}
    )
    with pytest.raises(ValueError, match="标注登记时间不能早于"):
        build_snapshot(**case)


@pytest.mark.parametrize(
    "field,value", [("polarity", 2), ("panic_level", -0.1), ("relevance", float("nan"))]
)
def test_annotation_scores_are_bounded_and_finite(case, field, value):
    data = case["annotations"][0].model_dump(exclude={"annotation_id", "recorded_at"})
    data[field] = value
    with pytest.raises(ValidationError):
        AnnotationInput.model_validate(data)


def test_snapshot_input_roundtrip_can_be_passed_to_builder(case):
    request = SnapshotInput.model_validate(
        {key: value for key, value in case.items() if key in SnapshotInput.model_fields}
    )
    result = build_snapshot(
        case["annotations"],
        case["evidence"],
        case["methods"],
        **request.model_dump(),
        generated_at=case["generated_at"],
    )
    assert result["manifest"]["fund_code"] == "000001"


@pytest.mark.parametrize("unknown_field", ["polarity", "panic_level"])
def test_partial_annotation_requires_explicit_null_and_one_known_signal(case, unknown_field):
    data = case["annotations"][0].model_dump(exclude={"annotation_id", "recorded_at"})
    data[unknown_field] = None
    partial = AnnotationInput.model_validate(data)
    assert getattr(partial, unknown_field) is None
    assert AnnotationInput.model_validate_json(partial.model_dump_json()) == partial
    del data[unknown_field]
    with pytest.raises(ValidationError, match="Field required"):
        AnnotationInput.model_validate(data)
    data.update(polarity=None, panic_level=None)
    with pytest.raises(ValidationError, match="至少一项已知"):
        AnnotationInput.model_validate(data)


def test_partial_features_use_separate_denominators_and_retain_zero(case):
    original = case["annotations"][0]
    case["annotations"] = []
    case["evidence"] = [
        case["evidence"][0].model_copy(update={"evidence_id": f"e{i}"}) for i in range(3)
    ]
    for i, (polarity, panic) in enumerate([(-1, None), (None, 0.8), (0, 0)]):
        data = original.model_dump()
        data.update(
            annotation_id=f"a{i}", evidence_id=f"e{i}", polarity=polarity, panic_level=panic
        )
        case["annotations"].append(Annotation.model_validate(data))
    case["annotation_ids"] = ["a2", "a0", "a1"]
    result = build_snapshot(**case)
    row = pd.read_csv(io.StringIO(result["csv"])).iloc[0]
    assert row.negative_share == 0.5  # 未知不进入分母，明确中性仍进入。
    assert row.polarity_mean == -0.5
    assert row.panic_mean == 0.4
    counts = result["manifest"]["diagnostics"]
    assert counts["annotation_count"] == 3
    assert counts["feature_known_counts"] == {
        "negative_share": 2,
        "polarity_mean": 2,
        "panic_mean": 2,
        "relevance_mean": 3,
    }
    assert counts["feature_missing_counts"] == {
        "negative_share": 1,
        "polarity_mean": 1,
        "panic_mean": 1,
        "relevance_mean": 0,
    }
    case["annotation_ids"].reverse()
    assert build_snapshot(**case) == result
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "unknown_field,empty_features",
    [
        ("polarity", ["negative_share", "polarity_mean"]),
        ("panic_level", ["panic_mean"]),
    ],
)
def test_all_unknown_feature_is_blank_and_still_respects_time(case, unknown_field, empty_features):
    from fund_research.experiment import _add_sentiment

    data = case["annotations"][0].model_dump()
    data[unknown_field] = None
    case["annotations"] = [Annotation.model_validate(data)]
    result = build_snapshot(**case)
    strings = pd.read_csv(io.StringIO(result["csv"]), keep_default_na=False)
    for feature in empty_features:
        assert strings.loc[0, feature] == ""
        assert result["manifest"]["diagnostics"]["feature_known_counts"][feature] == 0
        assert result["manifest"]["diagnostics"]["feature_missing_counts"][feature] == 1
    # 既有研究加载器保留缺失；没有在聚合/加载时把未知当零或补成整体均值。
    frame = pd.read_csv(io.StringIO(result["csv"]), dtype={"fund_code": str})
    samples = pd.DataFrame(
        {"fund_code": [case["fund_code"]], "base_nav_date": [pd.Timestamp(case["base_nav_date"])]}
    )
    joined, _ = _add_sentiment(samples, frame)
    assert joined[empty_features].isna().all().all()
    json.dumps(result, allow_nan=False)
    case["annotations"][0] = case["annotations"][0].model_copy(
        update={"recorded_at": case["cutoff_at"] + timedelta(seconds=1)}
    )
    with pytest.raises(ValueError, match="cutoff_at 之后"):
        build_snapshot(**case)


@pytest.mark.parametrize(
    "scores,expected",
    [
        ([-0.2, 0.2], 0.2),
        ([-1, 1], 1),
        ([-1, 1, 1], (8 / 9) ** 0.5),
        ([0, 0, None], 0),
        ([0, None], None),
        ([None, None], None),
    ],
)
def test_optional_dispersion_preserves_strength_repeats_and_unknowns(case, scores, expected):
    from fund_research.experiment import _add_sentiment

    original_annotation, original_evidence = case["annotations"][0], case["evidence"][0]
    case["annotations"] = [
        original_annotation.model_copy(
            update={"annotation_id": f"a{i}", "evidence_id": f"e{i}", "polarity": score}
        )
        for i, score in enumerate(scores)
    ]
    # 原文相同仍是显式选入的不同证据；聚合不按内容去重。
    case["evidence"] = [
        original_evidence.model_copy(update={"evidence_id": f"e{i}"}) for i in range(len(scores))
    ]
    case["annotation_ids"] = [item.annotation_id for item in case["annotations"]]
    basic = build_snapshot(**case)
    assert basic == build_snapshot(**case, feature_set="basic")
    assert "feature_set" not in basic["manifest"]
    result = build_snapshot(**case, feature_set="dispersion")
    frame = pd.read_csv(io.StringIO(result["csv"]), dtype={"fund_code": str})
    pd.testing.assert_frame_equal(
        frame.drop(columns="polarity_std"),
        pd.read_csv(io.StringIO(basic["csv"]), dtype={"fund_code": str}),
    )
    if expected is None:
        assert pd.isna(frame.loc[0, "polarity_std"])
    else:
        assert frame.loc[0, "polarity_std"] == pytest.approx(expected)
    if scores in ([-0.2, 0.2], [-1, 1]):
        assert frame.loc[0, "negative_share"] == 0.5
        assert frame.loc[0, "polarity_mean"] == 0
    manifest = result["manifest"]
    diagnostics = manifest["diagnostics"]
    known = sum(score is not None for score in scores)
    assert diagnostics["evidence_count"] == len(scores)
    assert diagnostics["feature_known_counts"]["polarity_std"] == known
    assert diagnostics["feature_missing_counts"]["polarity_std"] == len(scores) - known
    assert diagnostics["insufficient_feature_values"] == (["polarity_std"] if known < 2 else [])
    assert manifest["feature_parameters"] == {"polarity_std": {"ddof": 0, "min_known": 2}}
    assert manifest["feature_set"] == "dispersion"
    samples = pd.DataFrame(
        {"fund_code": [case["fund_code"]], "base_nav_date": [pd.Timestamp(case["base_nav_date"])]}
    )
    joined, features = _add_sentiment(samples, frame)
    assert "polarity_std" in features
    pd.testing.assert_series_equal(joined["polarity_std"], frame["polarity_std"])
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("feature_set", [None, "unknown"])
def test_unknown_or_null_feature_selection_rejected(case, feature_set):
    with pytest.raises(ValidationError):
        build_snapshot(**case, feature_set=feature_set)
